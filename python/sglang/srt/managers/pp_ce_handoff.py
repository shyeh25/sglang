"""Copy-engine PP activation handoff (MSPARK_PP_CE_HANDOFF=1, executor mode).

Without it, stage k sends its proxy (hidden, residual, DFlash taps) to k+1 on
a per-edge NCCL group (pp_executor._ProxyEdges): one send and one receive
kernel per proxy, each holding SMs next to a forward while it moves the data,
and the send kernel stays resident until stage k+1's host has posted the
receive.

With the flag on, and all PP ranks on one node with tp_size 1:
  * stage k+1 owns N = max(2, pp_async_batch_depth) receive slots per edge,
    one cudaMalloc shared with stage k by CUDA IPC;
  * right after launching forward j, stage k enqueues, on its own copy stream,
    a wait on that forward, a wait on stage k+1's slot-free event of message
    j-N, one cudaMemcpyAsync per proxy tensor into slot j%N (copy engine, no
    SMs), and the copy-done IPC event of slot j%N. Then it sends the metadata
    on the shm ring;
  * stage k+1's forward j waits on that copy-done event and nothing else; the
    proxy tensors are views of the slot. After launching it, stage k+1 records
    the slot-free IPC event of slot j%N on its forward stream.
An IPC event wait binds to the last record issued before it. The ring orders
copy-done records before their waits; a shm counter per slot (freed) orders
slot-free records before the sender's wait. It is the last message the
receiver freed, so the sender's check passes at once unless the receiver's
host is N messages behind. N follows the loop depth so that the ring never
caps how far stage k runs ahead below what the executor's L slots allow.

The slots are sized at the first proxy of the edge (per-token bytes times the
chunked prefill size): the sender asks in that message's metadata, the
receiver allocates when it reads it, and the sender copies once the handle is
published (one host handshake per edge, at the first forward). A larger
message later grows the slots the same way.

This tree's non-tensor proxy entries (batch layout, failed linker loads)
ride the metadata as they are.

Off: nothing is installed and the executor does not run (it needs this
handoff); the stock PP loop runs.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import socket
import time
from typing import Any, List, NamedTuple, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# Control block of one edge k -> k+1, in /dev/shm, created by k+1.
_MAGIC = 0x50504345  # 'PPCE'
_O_MAGIC = 0
_O_GEN = 8  # receiver: bumped after publishing an allocation
_O_SLOT = 16  # receiver: bytes per slot of the published allocation
_O_REC = 24  # sender: last grow message whose copy-done record was issued
_O_HANDLE = 128  # receiver: cudaIpcMemHandle_t of the allocation
_O_FREED = 256  # receiver: freed[s] at 256 + 8 s, last message slot s freed
_CTRL = 4096
_ALIGN = 256


def _env_on(name: str) -> bool:
    return (os.environ.get(name, "") or "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class CETensor(NamedTuple):
    """Metadata of one proxy tensor in a slot."""

    off: int
    nbytes: int
    dtype: torch.dtype
    shape: Tuple[int, ...]


class CEMsg(NamedTuple):
    seq: int
    slot: int
    grow: int  # bytes per slot the sender asks for (0: none)


class _CAI:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 2,
        }


class _Ctrl:
    def __init__(self, path: str, create: bool, nslots: int):
        if create:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, _CTRL)
        else:
            fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(fd, _CTRL)
        os.close(fd)
        self.path = path
        freed = [_O_FREED + 8 * s for s in range(nslots)]
        self._w = {
            o: ctypes.c_int64.from_buffer(self.mm, o)
            for o in [_O_MAGIC, _O_GEN, _O_SLOT, _O_REC] + freed
        }
        if create:
            for o in [_O_REC] + freed:
                self._w[o].value = -1
            self._w[_O_MAGIC].value = _MAGIC
        elif self._w[_O_MAGIC].value != _MAGIC:
            raise RuntimeError(f"pp-ce control block {path}: bad magic")

    def get(self, off: int) -> int:
        return self._w[off].value

    def put(self, off: int, v: int) -> None:
        _fence()
        self._w[off].value = v

    def wait(self, off: int, at_least: int, what: str) -> float:
        if self._w[off].value >= at_least:
            return 0.0
        t0 = time.monotonic()
        while self._w[off].value < at_least:
            dt = time.monotonic() - t0
            if dt > _TIMEOUT_S:
                raise RuntimeError(
                    f"pp-ce {self.path}: timed out after {dt:.0f} s waiting for {what} "
                    f">= {at_least} (now {self._w[off].value})"
                )
            time.sleep(0 if dt < 0.05 else 50e-6)
        _fence()
        return time.monotonic() - t0


def _fence() -> None:
    from sglang.srt.managers.pp_shm_handoff import _fence as f

    f()


_TIMEOUT_S = float(os.environ.get("SGLANG_PP_CE_TIMEOUT_S", "") or 1800)


class PPCEHandoff:
    """The copy-engine proxy edges of one PP rank: send to k+1, receive from k-1."""

    def __init__(
        self,
        sched,
        rt,
        tx: Optional[_Ctrl],
        rx: Optional[_Ctrl],
        done_ev,
        free_ev,
        peer_done,
        peer_free,
        nslots: int,
    ):
        self.rt = rt
        self.tx, self.rx = tx, rx
        self.done_ev, self.free_ev = done_ev, free_ev  # mine (IPC exported)
        self.peer_done, self.peer_free = peer_done, peer_free  # opened from k-1 / k+1
        self.N = nslots
        self.dev = torch.cuda.current_device()
        self.next = sched.pp_group.rank_in_group + 1
        self.max_rows = (
            sched.chunked_prefill_size
            if (sched.chunked_prefill_size or 0) > 0
            else sched.max_prefill_tokens
        )
        self.stream = None
        if tx is not None:
            from sglang.srt.managers.utils import allocate_distinct_stream

            avoid = [sched.schedule_stream, sched.forward_stream, sched.copy_stream]
            if sched.pp_comm_stream is not None:
                avoid.append(sched.pp_comm_stream)
            self.stream = allocate_distinct_stream(sched.device_module, avoid)
        # sender state
        self.tx_seq = 0
        self.tx_gen = 0
        self.tx_base = 0
        self.tx_slot = 0
        # receiver state
        self.rx_read = 0  # next message seq to read
        self.rx_slot = 0
        self.rx_buf: Optional[torch.Tensor] = None
        self.rx_keep: List[Any] = []  # every allocation stays mapped for the run
        self.rx_bufs = {}  # seq -> slot allocation it was read against
        self.consume: Optional[Tuple[int, int]] = None
        # stats
        self.n = 0
        self.nbytes = 0
        self.wait_n = 0
        self.wait_s = 0.0
        memcpy = rt.lib.cudaMemcpyAsync
        memcpy.restype = ctypes.c_int
        memcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._memcpy = memcpy

    # ------------------------------------------------------------------ send
    def send(self, sched, result) -> None:
        """Right after launching the forward that produced ``result``."""
        d = result.pp_hidden_states_proxy_tensors.tensors
        items = [(k, t) for k, t in d.items() if isinstance(t, torch.Tensor)]
        meta, layout, off = [("__msg_type__", "proxy")], [], 0
        for k, t in items:
            nb = t.numel() * t.element_size()
            meta.append((k, CETensor(off, nb, t.dtype, tuple(t.shape))))
            layout.append((t, off, nb))
            off += (nb + _ALIGN - 1) // _ALIGN * _ALIGN
        m, s = self.tx_seq, self.tx_seq % self.N
        grow = 0
        if off > self.tx_slot:
            rows = max(1, items[0][1].shape[0] if items and items[0][1].dim() else 1)
            per_row = (off + rows - 1) // rows
            grow = per_row * max(rows, self.max_rows) + _ALIGN * len(items)
            grow = (grow + (2 << 20) - 1) // (2 << 20) * (2 << 20)
        # This tree's batch layout and failed linker loads ride as they are.
        from sglang.srt.managers.scheduler_pp_mixin import (
            _PP_BATCH_LAYOUT_KEY,
            _PP_FAILED_LOAD_KEY,
        )

        meta.extend((k, d[k]) for k in (_PP_BATCH_LAYOUT_KEY, _PP_FAILED_LOAD_KEY) if k in d)
        meta.append(("__ce__", CEMsg(m, s, grow)))
        if grow:
            # The receiver allocates when it reads this metadata; copy after it publishes.
            work = sched.pp_group.send_object(meta, dst=self.next, async_send=True)
            self.wait_s += self.tx.wait(_O_GEN, self.tx_gen + 1, "slot allocation")
            self.tx_gen = self.tx.get(_O_GEN)
            self.tx_slot = self.tx.get(_O_SLOT)
            from sglang.srt.distributed.device_communicators.cuda_wrapper import (
                cudaIpcMemHandle_t,
            )

            h = cudaIpcMemHandle_t.from_buffer_copy(
                bytes(
                    self.tx.mm[
                        _O_HANDLE : _O_HANDLE + ctypes.sizeof(cudaIpcMemHandle_t)
                    ]
                )
            )
            self.tx_base = self.rt.cudaIpcOpenMemHandle(h).value
            self._copy(sched, result, layout, m, s, fresh=True)
            self.tx.put(_O_REC, m)
        else:
            if m >= self.N:
                w = self.tx.wait(_O_FREED + 8 * s, m - self.N, f"slot {s} free")
                if w:
                    self.wait_n += 1
                    self.wait_s += w
            self._copy(sched, result, layout, m, s, fresh=False)
            work = sched.pp_group.send_object(meta, dst=self.next, async_send=True)
        sched.send_proxy_work = list(work or [])
        sched.send_proxy_requires_forward_fence = False
        self.tx_seq += 1
        self.n += 1
        self.nbytes += off

    def _copy(self, sched, result, layout, m: int, s: int, fresh: bool) -> None:
        cs = self.stream
        cs.wait_event(sched.launch_event)
        if m >= self.N and not fresh:
            cs.wait_event(self.peer_free[s])
        dst = self.tx_base + s * self.tx_slot
        with torch.cuda.stream(cs):
            for t, off, nb in layout:
                if not nb:
                    continue
                if not t.is_contiguous():
                    t = t.contiguous()
                rc = self._memcpy(dst + off, t.data_ptr(), nb, 4, cs.cuda_stream)
                if rc:
                    self.rt.CUDART_CHECK(rc)
                t.record_stream(cs)
        self.done_ev[s].record(cs)
        if result.can_run_cuda_graph:
            # Graph outputs are replay-owned buffers: the next forward waits for the copy.
            ev = torch.cuda.Event()
            ev.record(cs)
            sched.pp_send_done_event = ev

    # --------------------------------------------------------------- receive
    def on_meta(self, msg: CEMsg) -> None:
        """At read time: serves a grow before the forward needs the slot."""
        if msg.seq != self.rx_read:
            raise RuntimeError(
                f"pp-ce: read message {msg.seq}, expected {self.rx_read}"
            )
        self.rx_read += 1
        if msg.grow:
            from sglang.srt.distributed.device_communicators.cuda_wrapper import (
                cudaIpcMemHandle_t,
            )

            ptr = self.rt.cudaMalloc(self.N * msg.grow)
            h = self.rt.cudaIpcGetMemHandle(ptr)
            self.rx_buf = torch.as_tensor(
                _CAI(ptr.value, self.N * msg.grow),
                device=torch.device("cuda", self.dev),
            )
            self.rx_keep.append(ptr)
            self.rx_slot = msg.grow
            self.rx.mm[_O_HANDLE : _O_HANDLE + ctypes.sizeof(cudaIpcMemHandle_t)] = (
                bytes(h)
            )
            self.rx.put(_O_SLOT, msg.grow)
            self.rx.put(_O_GEN, self.rx.get(_O_GEN) + 1)
            logger.info(
                "PP CE handoff: PP%d receive slots %d x %.1f MiB (message %d)",
                self.next - 1,
                self.N,
                msg.grow / 2**20,
                msg.seq,
            )
        self.rx_bufs[msg.seq] = (self.rx_buf, self.rx_slot)

    def recv(self, sched):
        """Stage k+1, before launching the forward that consumes the proxy."""
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        meta = sched.pp_group.recv_object(src=self.next - 2)
        last = meta[-1]
        if not (type(last) is tuple and last[0] == "__ce__"):
            raise RuntimeError(f"pp-ce: proxy metadata without __ce__: {last!r}")
        self.on_meta(last[1])
        proxy = PPProxyTensors(dict(meta))
        self.materialize(sched, proxy)
        return proxy

    def materialize(self, sched, proxy) -> None:
        """Turn slot metadata into slot views; the forward waits on copy-done."""
        d = proxy.tensors
        msg = d.pop("__ce__")
        buf, slot_bytes = self.rx_bufs.pop(msg.seq)
        if msg.grow:
            self.rx.wait(_O_REC, msg.seq, "first copy record")
        base = msg.slot * slot_bytes
        for k, v in d.items():
            if type(v) is CETensor:
                d[k] = (
                    buf[base + v.off : base + v.off + v.nbytes]
                    .view(v.dtype)
                    .view(v.shape)
                )
        sched.pp_proxy_recv_event = self.peer_done[msg.slot]
        self.consume = (msg.seq, msg.slot)

    def consumed(self, sched) -> None:
        """Right after launching the forward that read the slot."""
        m, s = self.consume
        self.consume = None
        self.free_ev[s].record(sched.forward_stream)
        self.rx.put(_O_FREED + 8 * s, m)


def maybe_install_pp_ce_handoff(sched) -> Optional[PPCEHandoff]:
    """Every PP rank calls this at the same point (executor mode, before the
    loop); collectives run on the PP CPU group."""
    if not _env_on("MSPARK_PP_CE_HANDOFF"):
        return None
    import torch.distributed as dist

    from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
    from sglang.srt.managers.pp_shm_handoff import _unsupported

    reason = _unsupported(sched)
    if reason:
        logger.warning("MSPARK_PP_CE_HANDOFF ignored: %s", reason)
        return None
    from sglang.srt.runtime_context import get_parallel

    pg = sched.pp_group
    k, n = pg.rank_in_group, pg.world_size
    N = max(2, get_parallel().pp_async_batch_depth)
    group = pg.cpu_group
    shm_dir = os.environ.get("SGLANG_PP_SHM_DIR", "/dev/shm")
    me = (socket.gethostname(), f"{os.getpid():x}{time.time_ns() & 0xFFFFFFFF:x}")
    allv: List[Any] = [None] * n
    dist.all_gather_object(allv, me, group=group)
    if len({a[0] for a in allv}) != 1:
        logger.warning(
            "MSPARK_PP_CE_HANDOFF ignored: PP ranks on hosts %s", {a[0] for a in allv}
        )
        return None
    token = allv[0][1]

    def path(dst: int) -> str:
        return os.path.join(shm_dir, f"sglppce-{token}-{dst - 1}to{dst}")

    rx = _Ctrl(path(k), True, N) if k > 0 else None
    done_ev = [
        torch.cuda.Event(interprocess=True) for _ in range(N if k < n - 1 else 0)
    ]
    free_ev = [torch.cuda.Event(interprocess=True) for _ in range(N if k > 0 else 0)]
    handles: List[Any] = [None] * n
    dist.all_gather_object(
        handles,
        ([e.ipc_handle() for e in done_ev], [e.ipc_handle() for e in free_ev]),
        group=group,
    )
    err = None
    tx = None
    try:
        tx = _Ctrl(path(k + 1), False, N) if k < n - 1 else None
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    errs: List[Any] = [None] * n
    dist.all_gather_object(errs, err, group=group)
    if rx is not None:
        os.unlink(rx.path)  # every peer has mapped it (or failed)
    if any(errs):
        raise RuntimeError(f"MSPARK_PP_CE_HANDOFF setup failed on some PP rank: {errs}")
    dev = torch.cuda.current_device()
    peer_done = (
        [torch.cuda.Event.from_ipc_handle(dev, h) for h in handles[k - 1][0]]
        if k > 0
        else []
    )
    peer_free = (
        [torch.cuda.Event.from_ipc_handle(dev, h) for h in handles[k + 1][1]]
        if k < n - 1
        else []
    )
    ce = PPCEHandoff(
        sched, CudaRTLibrary(), tx, rx, done_ev, free_ev, peer_done, peer_free, N
    )
    logger.info(
        "PP CE handoff on: PP%d %s%s, %d slots, max rows %d",
        k,
        f"send->PP{k + 1} " if tx is not None else "",
        f"recv<-PP{k - 1}" if rx is not None else "",
        N,
        ce.max_rows,
    )
    return ce
