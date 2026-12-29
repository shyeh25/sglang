"""Same-node shared-memory PP handoff (SGLANG_PP_SHM_HANDOFF=1), w9.

Today every host-side object that crosses a PP edge goes over gloo TCP:
  * raw requests, capacity digests, verdicts, replay decisions
    (point_to_point_pyobj on the world CPU group, tags 0 / 1 / 0x5250);
  * tensor-dict metadata of the proxy and output dicts, and the disagg
    bootstrap / transfer poll forwards (GroupCoordinator.send_object /
    recv_object on the PP CPU group, tags 0 / PpBs / PpTr / PpGr).
A gloo send completes only when the receiver posts its recv (rendezvous), so a
sender that waits on its send is tied to the receiver's loop position, and
every recv costs two TCP messages and two wakeups of the gloo IO thread.

With the flag on, and all PP ranks on one node with tp_size 1, each
(channel, edge) gets a single-producer single-consumer byte ring in
/dev/shm. A send pickles into the ring and returns at once (no P2PWork to
wait on: the ring owns the bytes). A recv spins (time.sleep(0), GIL
released) and then backs off to short sleeps. Messages larger than a quarter
of the ring go through a one-off side file whose name rides the ring, so the
per-channel FIFO order holds for any size. Ring slots are reused as soon as
the reader advances its tail (no per-message handle, unlike TRT's
send_schedule_handles, because the copy into the ring is the completion).

NCCL tensors are untouched: send_tensor_dict still sends the tensors on NCCL
after the metadata, with the existing parity ordering.

Fail loudly: every record carries the channel sequence number (header and
trailer) and the sender's forward_ct. A reader that sees a bad magic, a
sequence gap or a torn trailer raises with both sides' counters. A reader
that waits more than 1 s checks that the peer pid is alive and raises if it
is not; it raises after SGLANG_PP_SHM_TIMEOUT_S (default 1800 s) in any case.

Flag off: nothing is installed and every call takes the original path.
Unknown tags or non-adjacent peers always take the original (gloo) path; a
given (group, tag) channel uses exactly one transport for the whole run.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import pickle
import socket
import struct
import threading
import time
import types
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_MAGIC = 0x50505348  # 'PPSH'
_F_DATA = 1
_F_WRAP = 2
_F_SIDE = 3
_TRL_XOR = 0x5A5A_A5A5_5A5A_A5A5
_HDR = struct.Struct("<IIQQQ")  # magic, flags, seq, nbytes, sender_iter (32 B)
_TRL = struct.Struct("<Q")
_HDR_SZ = 32
_TRL_SZ = 8
_ALIGN = 64
_DATA_OFF = 4096  # control block: head @64, tail @128, pids @192/@200, cap @8
_fence_lock = threading.Lock()


def _fence() -> None:
    # A lock acquire/release pair: CPython's lock is built on atomics / a
    # semaphore, which orders the plain mmap stores around it on aarch64.
    _fence_lock.acquire()
    _fence_lock.release()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_on(name: str) -> bool:
    return (os.environ.get(name, "") or "0").strip().lower() in ("1", "true", "yes", "on")


class PPShmDesync(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie (not yet reaped by its parent) still answers kill(pid, 0)
        with open(f"/proc/{pid}/stat", "rb") as f:
            st = f.read().rsplit(b")", 1)[1].split()[0]
        return st not in (b"Z", b"X")
    except (OSError, IndexError):
        return True


class ShmRing:
    """SPSC byte ring over an mmap'ed file. Monotonic 64-bit head (writer) and
    tail (reader) byte counters; records are 64-byte aligned:
    [hdr 32 B][payload][trailer 8 B = seq ^ XOR]. A WRAP record pads to the end
    of the buffer when the next record does not fit contiguously."""

    def __init__(self, path: str, cap: int, create: bool, name: str):
        self.path = path
        self.name = name
        self.cap = cap
        size = _DATA_OFF + cap
        if create:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, size)
        else:
            fd = os.open(path, os.O_RDWR)
            if os.fstat(fd).st_size != size:
                os.close(fd)
                raise RuntimeError(f"pp-shm ring {path}: size mismatch")
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.mv = memoryview(self.mm)
        self._cap_v = ctypes.c_uint64.from_buffer(self.mm, 8)
        self._head = ctypes.c_uint64.from_buffer(self.mm, 64)
        self._tail = ctypes.c_uint64.from_buffer(self.mm, 128)
        self._wpid = ctypes.c_int64.from_buffer(self.mm, 192)
        self._rpid = ctypes.c_int64.from_buffer(self.mm, 200)
        if create:
            self._cap_v.value = cap
            self._wpid.value = os.getpid()
        elif self._cap_v.value != cap:
            raise RuntimeError(f"pp-shm ring {path}: cap mismatch")
        self.pos = 0  # local copy of head (writer) or tail (reader)
        self.seq = 0  # next seq to write / expected seq to read
        self.side_n = 0
        # stats
        self.n = 0
        self.nbytes = 0
        self.t_op = 0.0  # pickle + copy (send) or unpickle (recv)
        self.t_wait = 0.0  # ring full (send) or empty (recv)
        self.n_side = 0

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _load(v: ctypes.c_uint64) -> int:
        a = v.value
        b = v.value
        while a != b:  # guard a torn 64-bit read
            a, b = b, v.value
        return a

    def _wait(self, ready: Callable[[], bool], what: str, peer_pid: int, it_fn) -> float:
        if ready():
            return 0.0
        t0 = time.monotonic()
        spin = _SPIN_S
        last_chk = t0
        while True:
            if ready():
                return time.monotonic() - t0
            now = time.monotonic()
            if now - t0 < spin:
                time.sleep(0)
            else:
                time.sleep(_BACKOFF_S)
            if now - last_chk > 1.0:
                last_chk = now
                if not _pid_alive(peer_pid):
                    raise PPShmDesync(
                        f"pp-shm {self.name}: peer pid {peer_pid} is gone while waiting ({what}); "
                        f"local seq={self.seq} pos={self.pos} iter={it_fn()}"
                    )
                if now - t0 > _TIMEOUT_S:
                    raise PPShmDesync(
                        f"pp-shm {self.name}: timed out after {now - t0:.0f} s waiting ({what}); "
                        f"local seq={self.seq} pos={self.pos} iter={it_fn()}"
                    )

    # ------------------------------------------------------------------ send
    def send(self, obj: Any, sender_iter: int, it_fn) -> None:
        self.send_bytes(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL), sender_iter, it_fn)

    def send_bytes(self, payload: bytes, sender_iter: int, it_fn) -> None:
        t0 = time.perf_counter()
        flags = _F_DATA
        if len(payload) > self.cap // 4:
            side = f"{self.path}.side{self.side_n}"
            self.side_n += 1
            fd = os.open(side, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                mvp = memoryview(payload)
                while mvp:
                    k = os.write(fd, mvp)
                    mvp = mvp[k:]
            finally:
                os.close(fd)
            self.n_side += 1
            self.nbytes += len(payload)
            payload = side.encode()
            flags = _F_SIDE
        n = len(payload)
        need = (_HDR_SZ + n + _TRL_SZ + _ALIGN - 1) // _ALIGN * _ALIGN
        if need > self.cap // 2:
            raise RuntimeError(f"pp-shm {self.name}: record {need} B too large for ring {self.cap}")
        off = self.pos % self.cap
        pad = self.cap - off if off + need > self.cap else 0
        end = self.pos + pad + need
        t1 = time.perf_counter()
        self.t_wait += self._wait(
            lambda: end - self._load(self._tail) <= self.cap, "ring full", self._rpid.value, it_fn
        )
        t2 = time.perf_counter()
        mv = self.mv
        if pad:
            _HDR.pack_into(mv, _DATA_OFF + off, _MAGIC, _F_WRAP, self.seq, 0, sender_iter)
            off = 0
        base = _DATA_OFF + off
        mv[base + _HDR_SZ : base + _HDR_SZ + n] = payload
        _TRL.pack_into(mv, base + _HDR_SZ + n, self.seq ^ _TRL_XOR)
        _HDR.pack_into(mv, base, _MAGIC, flags, self.seq, n, sender_iter)
        _fence()
        self.pos = end
        self._head.value = end
        self.seq += 1
        self.n += 1
        if flags == _F_DATA:
            self.nbytes += n
        self.t_op += (t1 - t0) + (time.perf_counter() - t2)

    # ------------------------------------------------------------------ recv
    def ready(self) -> bool:
        return self._load(self._head) > self.pos

    def recv(self, it_fn) -> Any:
        t0 = time.perf_counter()
        pos = self.pos
        self.t_wait += self._wait(
            lambda: self._load(self._head) > pos, "ring empty", self._wpid.value, it_fn
        )
        t1 = time.perf_counter()
        _fence()
        mv = self.mv
        off = pos % self.cap
        magic, flags, seq, n, s_iter = _HDR.unpack_from(mv, _DATA_OFF + off)
        if magic == _MAGIC and flags == _F_WRAP:
            pos += self.cap - off
            off = 0
            magic, flags, seq, n, s_iter = _HDR.unpack_from(mv, _DATA_OFF)
        base = _DATA_OFF + off
        ok = magic == _MAGIC and flags in (_F_DATA, _F_SIDE) and seq == self.seq
        if ok:
            ok = n <= self.cap and _TRL.unpack_from(mv, base + _HDR_SZ + n)[0] == seq ^ _TRL_XOR
        if not ok:
            # One re-read after another fence, in case the stores were not yet visible.
            time.sleep(0.001)
            _fence()
            magic, flags, seq, n, s_iter = _HDR.unpack_from(mv, base)
            ok = (
                magic == _MAGIC
                and flags in (_F_DATA, _F_SIDE)
                and seq == self.seq
                and n <= self.cap
                and _TRL.unpack_from(mv, base + _HDR_SZ + n)[0] == seq ^ _TRL_XOR
            )
            if not ok:
                raise PPShmDesync(
                    f"pp-shm {self.name}: DESYNC reader expected seq={self.seq} at byte {pos} "
                    f"(local iter={it_fn()}), found magic={magic:#x} flags={flags} seq={seq} "
                    f"nbytes={n} sender_iter={s_iter}; head={self._load(self._head)}"
                )
        body = mv[base + _HDR_SZ : base + _HDR_SZ + n]
        if flags == _F_SIDE:
            side = bytes(body).decode()
            with open(side, "rb") as f:
                raw = f.read()
            os.unlink(side)
            obj = pickle.loads(raw)
            self.n_side += 1
            self.nbytes += len(raw)
        else:
            obj = pickle.loads(body)
            self.nbytes += n
        body.release()
        need = (_HDR_SZ + n + _TRL_SZ + _ALIGN - 1) // _ALIGN * _ALIGN
        _fence()
        self.pos = pos + need
        self._tail.value = self.pos
        self.seq += 1
        self.n += 1
        self.t_op += time.perf_counter() - t1
        return obj


_SPIN_S = _env_int("SGLANG_PP_SHM_SPIN_US", 50000) / 1e6
_BACKOFF_S = _env_int("SGLANG_PP_SHM_BACKOFF_US", 50) / 1e6
_TIMEOUT_S = float(_env_int("SGLANG_PP_SHM_TIMEOUT_S", 1800))


class PPShmHandoff:
    """The rings of one PP rank: sends to (k+1)%pp, receives from (k-1)%pp."""

    # (group kind, tag) -> ring MB. 'w' = world CPU group (point_to_point_pyobj),
    # 'p' = PP CPU group (GroupCoordinator.send_object / recv_object).
    @staticmethod
    def channel_table() -> Dict[Tuple[str, int], int]:
        from sglang.srt.distributed.communication_tags import P2PTag

        big = _env_int("SGLANG_PP_SHM_RING_MB", 64)
        small = _env_int("SGLANG_PP_SHM_SMALL_RING_MB", 8)
        return {
            ("w", 0): big,  # raw requests, capacity digests
            ("w", 1): small,  # verdicts
            ("w", 0x5250): small,  # w8 replay decisions
            ("p", 0): small,  # proxy / output tensor-dict metadata
            ("p", int(P2PTag.DISAGG_BOOTSTRAP_PP_SYNC)): small,
            ("p", int(P2PTag.DISAGG_TRANSFER_PP_SYNC)): small,
            ("p", int(P2PTag.GRAMMAR_PP_SYNC)): small,
        }

    def __init__(self, pp_rank: int, pp_size: int, token: str, pids: List[int], it_fn, shm_dir: str):
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.next = (pp_rank + 1) % pp_size
        self.prev = (pp_rank - 1) % pp_size
        self.pids = pids
        self.it_fn = it_fn
        self.dir = shm_dir
        self.token = token
        self.table = self.channel_table()
        self.tx: Dict[Tuple[str, int], ShmRing] = {}
        self.rx: Dict[Tuple[str, int], ShmRing] = {}

    def _path(self, kind: str, tag: int, src: int, dst: int) -> str:
        return os.path.join(self.dir, f"sglpp-{self.token}-{kind}{tag:x}-{src}to{dst}")

    def create_tx(self) -> None:
        for (kind, tag), mb in self.table.items():
            p = self._path(kind, tag, self.pp_rank, self.next)
            self.tx[(kind, tag)] = ShmRing(p, mb << 20, True, f"{kind}{tag:#x} {self.pp_rank}->{self.next}")

    def open_rx(self) -> None:
        for (kind, tag), mb in self.table.items():
            p = self._path(kind, tag, self.prev, self.pp_rank)
            r = ShmRing(p, mb << 20, False, f"{kind}{tag:#x} {self.prev}->{self.pp_rank}")
            r._rpid.value = os.getpid()
            self.rx[(kind, tag)] = r

    def unlink_tx(self) -> None:
        for r in self.tx.values():
            try:
                os.unlink(r.path)
            except FileNotFoundError:
                pass

    def send(self, kind: str, tag: int, obj: Any) -> None:
        self.tx[(kind, tag)].send(obj, self.it_fn(), self.it_fn)

    def recv(self, kind: str, tag: int) -> Any:
        return self.rx[(kind, tag)].recv(self.it_fn)


def _unsupported(sched) -> Optional[str]:
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    if par.pp_size <= 1:
        return "pp_size == 1"
    if par.tp_size != 1 or par.attn_dp_enabled or getattr(par, "attn_cp_size", 1) != 1:
        return "only tp_size 1 (pure PP) is supported"
    if sched.world_group.world_size != par.pp_size:
        return "world size != pp size"
    return None


def maybe_install_pp_shm_handoff(sched) -> Optional[PPShmHandoff]:
    """Called by every PP rank at the same point (after init_pp_loop_state).
    Collectives here are on the PP CPU group, so every rank must call it."""
    if not _env_on("SGLANG_PP_SHM_HANDOFF"):
        return None
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    reason = _unsupported(sched)  # config-derived: every rank agrees
    if reason:
        logger.warning("SGLANG_PP_SHM_HANDOFF ignored: %s", reason)
        return None
    par = get_parallel()
    group = sched.pp_group.cpu_group
    shm_dir = os.environ.get("SGLANG_PP_SHM_DIR", "/dev/shm")
    me = (socket.gethostname(), os.getpid(), f"{os.getpid():x}{time.time_ns() & 0xFFFFFFFF:x}", os.path.isdir(shm_dir))
    allv: List[Any] = [None] * par.pp_size
    dist.all_gather_object(allv, me, group=group)
    hosts = {a[0] for a in allv}
    if len(hosts) != 1 or not all(a[3] for a in allv):
        logger.warning("SGLANG_PP_SHM_HANDOFF ignored: PP ranks on hosts %s (need one node with %s)", hosts, shm_dir)
        return None
    token = allv[0][2]
    pids = [a[1] for a in allv]
    h = PPShmHandoff(par.pp_rank, par.pp_size, token, pids, lambda: sched.forward_ct, shm_dir)
    err = None
    try:
        h.create_tx()
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    errs: List[Any] = [None] * par.pp_size
    dist.all_gather_object(errs, err, group=group)
    if not any(errs):
        try:
            h.open_rx()
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        dist.all_gather_object(errs, err, group=group)
    h.unlink_tx()  # every peer has mapped it (or failed): no files left behind
    if any(errs):
        raise RuntimeError(f"SGLANG_PP_SHM_HANDOFF setup failed on some PP rank: {errs}")
    _install_hooks(sched, h)
    logger.info(
        "PP shm handoff on: PP%d tx->PP%d rx<-PP%d, %d channels, dir %s, token %s, spin %.0f us, backoff %.0f us",
        par.pp_rank, h.next, h.prev, len(h.table), shm_dir, token, _SPIN_S * 1e6, _BACKOFF_S * 1e6,
    )
    return h


def _install_hooks(sched, h: PPShmHandoff) -> None:
    from sglang.srt.managers import scheduler_pp_mixin as mixin_mod
    from sglang.srt.managers.scheduler_components import request_receiver as rr_mod

    world_cpu = sched.world_group.cpu_group
    pp = sched.pp_group
    me = h.pp_rank
    chans = h.table

    orig_p2p = mixin_mod.point_to_point_pyobj
    orig_p2p_rr = rr_mod.point_to_point_pyobj

    def make_p2p(orig):
        def p2p(data, rank, group=None, src=0, dst=1, async_send=False, tag=0):
            if group is world_cpu and ("w", tag) in chans:
                if rank == src == me and dst == h.next:
                    h.send("w", tag, data)
                    return []
                if rank == dst == me and src == h.prev:
                    return h.recv("w", tag)
            return orig(data, rank, group, src, dst, async_send=async_send, tag=tag)

        return p2p

    mixin_mod.point_to_point_pyobj = make_p2p(orig_p2p)
    rr_mod.point_to_point_pyobj = make_p2p(orig_p2p_rr)

    orig_send = pp.send_object
    orig_recv = pp.recv_object

    def send_object(self, obj, dst, async_send=False, tag=0):
        if ("p", int(tag)) in chans and dst == h.next:
            h.send("p", int(tag), obj)
            return []
        return orig_send(obj, dst, async_send=async_send, tag=tag)

    def recv_object(self, src, tag=0):
        if ("p", int(tag)) in chans and src == h.prev:
            return h.recv("p", int(tag))
        return orig_recv(src, tag=tag)

    pp.send_object = types.MethodType(send_object, pp)
    pp.recv_object = types.MethodType(recv_object, pp)


class PPOutputFanout:
    """Output return of the PP executor (w11 PPX): the last stage writes the host
    copy of every launched batch's output dict, as soon as that copy is done, to
    one ring per other stage. No relay, no NCCL and no comm stream, so an output
    never queues behind a proxy. Records carry the launch seq; readers take them
    in launch order."""

    def __init__(self, h: PPShmHandoff):
        self.h = h
        self.last = h.pp_size - 1
        self.is_last = h.pp_rank == self.last
        self.tx: List[ShmRing] = []
        self.rx: Optional[ShmRing] = None
        self.err: Optional[BaseException] = None
        self._q = None

    def _path(self, dst: int) -> str:
        return os.path.join(self.h.dir, f"sglpp-{self.h.token}-out-{self.last}to{dst}")

    # ------------------------------------------------------- last stage
    def start(self) -> None:
        import queue

        self._q = queue.SimpleQueue()
        threading.Thread(target=self._run, name="pp-out-fanout", daemon=True).start()

    def push(self, seq: int, copy_done, host: Dict[str, Any]) -> None:
        self._q.put((seq, copy_done, host))

    def _run(self) -> None:
        from sglang.srt.managers.utils import pp_output_rows_to_lists

        try:
            while True:
                seq, copy_done, host = self._q.get()
                copy_done.synchronize()  # releases the GIL
                if host is not None:  # None: a batch whose output is not sent
                    pp_output_rows_to_lists(host, copy_done)
                payload = pickle.dumps({"seq": seq, "d": host}, protocol=pickle.HIGHEST_PROTOCOL)
                it = self.h.it_fn()
                for r in self.tx:
                    r.send_bytes(payload, it, self.h.it_fn)
        except BaseException as e:  # noqa: BLE001 - re-raised by the loop (check)
            self.err = e
            logger.exception("pp-shm output fan-out sender failed")
            # Readers may be blocked on the next record: make them fail with the cause.
            poison = pickle.dumps({"seq": -1, "err": repr(e)})
            for r in self.tx:
                try:
                    r.send_bytes(poison, self.h.it_fn(), self.h.it_fn)
                except Exception:  # noqa: BLE001
                    pass

    def check(self) -> None:
        if self.err is not None:
            raise RuntimeError("pp-shm output fan-out sender failed") from self.err

    # ------------------------------------------------------- other stages
    def ready(self) -> bool:
        return self.rx.ready()

    def recv(self, seq: int) -> Dict[str, Any]:
        msg = self.rx.recv(self.h.it_fn)
        if msg["seq"] != seq:
            raise PPShmDesync(
                f"pp-shm output fan-out: PP{self.h.pp_rank} expected the output of launch {seq}, "
                f"got {msg['seq']} (local iter={self.h.it_fn()}; sender error: {msg.get('err')})"
            )
        return msg["d"]


def open_output_fanout(sched, h: PPShmHandoff) -> PPOutputFanout:
    """Collective on the PP CPU group: every PP rank calls it at the same point."""
    import torch.distributed as dist

    group = sched.pp_group.cpu_group
    fo = PPOutputFanout(h)
    cap = _env_int("SGLANG_PP_SHM_RING_MB", 64) << 20
    errs: List[Any] = [None] * h.pp_size
    err = None
    try:
        if fo.is_last:
            for k in range(fo.last):
                fo.tx.append(ShmRing(fo._path(k), cap, True, f"out {fo.last}->{k}"))
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    dist.all_gather_object(errs, err, group=group)
    if not any(errs):
        try:
            if not fo.is_last:
                fo.rx = ShmRing(fo._path(h.pp_rank), cap, False, f"out {fo.last}->{h.pp_rank}")
                fo.rx._rpid.value = os.getpid()
        except Exception as e:  # noqa: BLE001
            err = repr(e)
        dist.all_gather_object(errs, err, group=group)
    for r in fo.tx:
        try:
            os.unlink(r.path)
        except FileNotFoundError:
            pass
    if any(errs):
        raise RuntimeError(f"PP output fan-out setup failed on some PP rank: {errs}")
    for k, r in enumerate(fo.tx):
        h.tx[("o", k)] = r
    if fo.rx is not None:
        h.rx[("o", fo.last)] = fo.rx
    if fo.is_last:
        fo.start()
    return fo
