"""PP disagg-prefill executor mode (SGLANG_PP_EXECUTOR_MODE=1, w11).

TRT-style loop for the PP prefill server: stage 0 is the only scheduler (it
ranks the queue); stages 1..pp-1 replay its decision, and every stage launches
its forward first and does its host work while the GPU runs.

Per loop iteration (slot s = iteration mod L, or see MSPARK_PP_LAUNCH_FIRST
below), on every stage:

  results (in launch order, at the same logical point on every stage):
    stage 0 processes every in-flight result whose output is already back
    (non-blocking) and blocks only if slot s still holds an unprocessed batch
    (at most L batches in flight); the count it has processed rides in its
    decision ("done"). Stage k>0 receives the decision first and processes
    exactly through "done". When no launch is allowed (pause), every stage
    drains all in-flight results.
  pre-launch (critical path):
    1. chunk bookkeeping / pending chunk aborts / hicache events
    2. schedule: stage 0 ranks (SPF order from matches refreshed at the end
       of the previous iteration, no radix mutation) + admits; stage k>0
       adopts stage 0's order, admits on its own pool and checks the result
       against stage 0's
    3. stage k>0: take the proxy (activation) as views of a receive slot that
       stage k-1 fills by copy engine (pp_ce_handoff), its metadata over the
       shm ring
    4. launch the forward; send its proxy to the next stage at once; the last
       stage copies its output dict to host on its own stream and a sender
       thread writes it, when the copy is done, to a shm ring per other stage
       (pp_shm_handoff.PPOutputFanout): outputs never share the proxy stream,
       the NCCL group or a loop position
  post-launch (overlaps the forward):
    5. ingest this iteration's new requests (stage 0: tokenizer; k>0: relay
       from k-1) and relay them on; they are ranked from the next iteration
       on, so their unpickling is off the critical path
    6. bootstrapped queue (PP consensus), transfer queue, verdicts, flush
    7. ranking-match refresh on every stage, same point, same queue: new
       arrivals' first match + the mw2 throttled refresh. All radix mutations
       of the ranking happen here, identically on every stage, so the trees
       stay mirrored and stage 0's ranking at the next iteration is a pure
       read.

MSPARK_PP_LAUNCH_FIRST=1: slot s = launches mod L. An iteration that launches
nothing no longer uses up a slot, so s holds a batch only when all L are in
flight: stage 0 never blocks on a result while a slot is free, and a runnable
batch launches before older results are back. Every stage counts the same
launches, so every stage uses the same slot for a batch.

Every cross-stage message keeps its (group, tag) channel and its per-channel
program order on sender and receiver; only the interleaving between channels
changes. Proxies use the copy-engine handoff (MSPARK_PP_CE_HANDOFF, required
here); outputs use the shm fan-out, so no NCCL message needs demultiplexing.

MSPARK_PP_RESULT_ON_ARRIVAL=1 (stages k>0): a result waits only for its own
micro-batch's forward, not for the batches launched after it. The last sends
it makes take the pages and state rows copied to host before its launch
(copy_last_sends_at_launch); _send_kv re-reads them when the range moved or an
insert rebound the row since. Stage 0 keeps the full wait: it paces how far
ahead of its GPU it schedules.

Off: maybe_run_pp_executor_loop returns False and the stock loop runs.
Unsupported configs (not shortest-prefill-first, its small class or age caps,
prefill delayer, dllm, attention DP, pp_size 1, no SGLANG_PP_SHM_HANDOFF) log a
warning and run the stock loop. Without the copy-engine handoff it raises.
Desync: the replay check (strict by default, SGLANG_PP_REPLAY_STRICT) raises
with both stages' iteration counters and the first differing rid.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)


def _env_on(name: str) -> bool:
    return (os.environ.get(name, "0") or "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def maybe_run_pp_executor_loop(sched: "Scheduler") -> bool:
    """Called at the top of event_loop_pp_disagg_prefill (after
    init_pp_loop_state, rp/ho/trace setup). Runs the executor loop forever and
    returns True, or returns False to fall through to the stock loop."""
    if not _env_on("SGLANG_PP_EXECUTOR_MODE"):
        return False
    from sglang.srt.managers.pp_schedule_replay import PPScheduleReplay
    from sglang.srt.runtime_context import get_parallel

    reason = PPScheduleReplay._unsupported(sched)
    if reason is None and get_parallel().pp_async_batch_depth < 1:
        reason = "--pp-async-batch-depth 0 (executor mode needs >= 1 slot of slack)"
    if reason is None and sched._pp_shm_handoff is None:
        reason = "no SGLANG_PP_SHM_HANDOFF (the output return rides its shm rings)"
    if reason is not None:
        logger.warning("SGLANG_PP_EXECUTOR_MODE ignored: %s; stock PP loop", reason)
        return False
    sched._pp_replay = PPScheduleReplay(
        sched, replay=True, timing=_env_on("SGLANG_PP_SCHED_TIMING"), ex=True
    )
    from sglang.srt.managers.pp_ce_handoff import maybe_install_pp_ce_handoff
    from sglang.srt.managers.pp_shm_handoff import open_output_fanout

    sched._pp_out_fanout = open_output_fanout(sched, sched._pp_shm_handoff)
    # The CE decision is the same on every PP rank (it needs one node, tp 1).
    sched._pp_ce = maybe_install_pp_ce_handoff(sched)
    if sched._pp_ce is None:
        raise RuntimeError(
            "SGLANG_PP_EXECUTOR_MODE needs MSPARK_PP_CE_HANDOFF=1 in this tree "
            "(the per-edge NCCL proxy path is not ported)"
        )
    logger.info(
        "PP executor mode on: pp_rank=%d loop slots=%d (pp %d + depth %d); stage 0 "
        "schedules, stages 1..%d replay; launch first, host work after",
        get_parallel().pp_rank,
        sched.pp_loop_size,
        get_parallel().pp_size,
        get_parallel().pp_async_batch_depth,
        get_parallel().pp_size - 1,
    )
    _event_loop_pp_disagg_prefill_ex(sched)
    return True


class _InFlight:
    __slots__ = ("seq", "slot", "host", "copy_done", "kv_copies")

    def __init__(self, seq: int, slot: int, host, copy_done, kv_copies=()):
        self.seq = seq
        self.slot = slot
        self.host = host  # last stage: its own output dict on host (None: no dict)
        self.copy_done = copy_done
        self.kv_copies = kv_copies  # (req, launch copy of its last send)


def _ex_has_output(batch) -> bool:
    from sglang.srt.managers.scheduler_pp_mixin import _pp_can_skip_output_comm

    return not batch.forward_mode.is_prebuilt() and not _pp_can_skip_output_comm(batch)


def _ex_output_to_host(self: "Scheduler", stream, ready_event, tensors: dict):
    """Last stage: copy the output dict to host on the fan-out stream, behind the
    forward (and its row copies)."""
    host = {}
    with self.device_module.stream(stream):
        stream.wait_event(ready_event)
        for k, v in tensors.items():
            if torch.is_tensor(v) and not v.is_cpu:
                v.record_stream(stream)
                host[k] = v.to("cpu", non_blocking=True)
            else:
                host[k] = v
        copy_done = self.device_module.Event()
        copy_done.record(stream)
    host["__msg_type__"] = "output"
    return host, copy_done


def _ex_process_one(
    self: "Scheduler", e: _InFlight, fo, is_last: bool, on_arrival: bool = False
) -> None:
    """Prepare and process the result of the oldest in-flight micro-batch."""
    from sglang.srt.managers.utils import pp_output_rows_to_lists
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

    s = e.slot
    target = self.mbs[s]
    md = self.mb_metadata[s]
    if is_last:
        host = e.host
        if host is not None:
            pp_output_rows_to_lists(host, e.copy_done)
            e.copy_done.synchronize()
    else:
        host = fo.recv(e.seq)
    if host is None:
        _, batch_result, d2h_event = self._pp_make_skip_output_result(target, md)
        if on_arrival:
            # Reading the device placeholder would drain the schedule stream.
            batch_result.next_token_ids = torch.zeros(
                len(target.reqs), dtype=torch.int64
            )
    else:
        with self.copy_stream_ctx:
            if on_arrival:
                # This micro-batch's forward waited for its launch-time work on
                # the schedule stream; later launches' work is not needed here.
                self.copy_stream.wait_event(md.forward_done)
            else:
                self.copy_stream.wait_stream(self.schedule_stream)
            outputs = PPProxyTensors(
                {
                    k: v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in host.items()
                }
            )
            batch_result = self._pp_prep_batch_result(target, md, outputs)
            d2h_event = self._pp_result_done_event(md)
            if (
                batch_result.logits_output is not None
                and batch_result.logits_output.sampling_mask_output is not None
            ):
                batch_result.copy_done = d2h_event
                batch_result.copy_to_cpu(
                    return_logprob=target.return_logprob,
                    return_hidden_states=False,
                )
        if on_arrival:
            batch_result.next_token_ids = host["next_token_ids"]
    d2h_event.synchronize()
    # Only this result may use the copies made at its launch, sent or not.
    for req, copy in e.kv_copies:
        req.kv_launch_copy = copy
    self._pp_process_batch_result(target, batch_result)
    for req, _ in e.kv_copies:
        req.kv_launch_copy = None
    self.last_mbs[s] = target
    self.mbs[s] = None


def _event_loop_pp_disagg_prefill_ex(self: "Scheduler") -> None:
    from collections import deque

    from sglang.srt.managers.scheduler_components.state_check import CheckPhase
    from sglang.srt.runtime_context import get_parallel

    pp = get_parallel()
    is_first = self.pp_group.is_first_rank
    is_last = self.pp_group.is_last_rank
    rp = self._pp_replay
    fo = self._pp_out_fanout
    ce = self._pp_ce
    out_stream = self.device_module.Stream() if is_last else None
    L = self.pp_loop_size
    inflight = deque()  # _InFlight, launch order
    n_launched = n_done = 0
    launch_first = _env_on("MSPARK_PP_LAUNCH_FIRST")
    if launch_first:
        logger.info("MSPARK_PP_LAUNCH_FIRST: slot = launches mod %d", L)
    on_arrival = _env_on("MSPARK_PP_RESULT_ON_ARRIVAL") and not is_first
    if on_arrival:
        logger.info("MSPARK_PP_RESULT_ON_ARRIVAL: results wait for their own forward")

    while True:
        server_is_idle = True
        for it in range(L):
            mb_id = n_launched % L if launch_first else it
            self.increment_scheduler_iterations()
            fo.check()
            # Results processed below send on the newest forward launched
            # before this iteration (the checkpoint may have rebound rows to it).
            self.disagg_prefill_result_wait_event = self.launch_event

            # ---------------- results ----------------
            may_launch = self.pause_state.may_launch()
            upto = None  # process through this count (None: as on stage 0)
            if not may_launch:
                upto = n_done + len(inflight)
            elif not is_first:
                upto = rp.recv_early(self)["done"]
            if upto is None:
                while inflight and fo.ready():
                    _ex_process_one(self, inflight.popleft(), fo, is_last)
                    n_done += 1
                while self.mbs[mb_id] is not None:
                    _ex_process_one(self, inflight.popleft(), fo, is_last)
                    n_done += 1
                rp.done = n_done
            else:
                while n_done < upto:
                    _ex_process_one(self, inflight.popleft(), fo, is_last, on_arrival)
                    n_done += 1
                if may_launch and self.mbs[mb_id] is not None:
                    raise RuntimeError(
                        f"PP executor: pp_rank {pp.pp_rank} slot {mb_id} still holds an "
                        f"unprocessed batch after processing through stage 0's done={upto}"
                    )
            self.running_batch = self.running_mbs[mb_id]
            self.last_batch = self.last_mbs[mb_id]

            # ---------------- pre-launch ----------------
            self.process_pending_chunked_abort()
            self.process_prefill_chunk(
                last_batch=self.last_batch,
                running_batch=self.running_batch,
                hold_chunk=(
                    self.enable_unified_cache_external_linker
                    and self.chunked_req is not None
                    and self.chunked_req.pp_linker_verdict_pending
                ),
            )
            self._process_hicache_events()

            batch = None
            if may_launch:
                plan = self.get_new_batch_prefill(self.running_batch)
                batch = plan.batch_to_run
                self.running_batch = plan.running_batch
                batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(batch)
            self.mbs[mb_id] = batch
            self.running_mbs[mb_id] = self.running_batch
            cur_batch = batch
            self.cur_batch_for_debug = cur_batch

            pp_proxy_tensors = None
            if cur_batch:
                server_is_idle = False
                if not is_first:
                    pp_proxy_tensors = ce.recv(self)
            self._pp_commit_proxy_send_work()
            if cur_batch:
                if self.enable_staging:
                    self.maybe_prefetch_staging_for_batch(cur_batch)
                kv_copies = (
                    self.copy_last_sends_at_launch(cur_batch) if on_arrival else ()
                )
                result, self.launch_event = self._pp_launch_batch(
                    mb_id,
                    cur_batch,
                    pp_proxy_tensors,
                    self.mb_metadata,
                    self.last_rank_comm_queue,
                )
                n_launched += 1
                if pp_proxy_tensors is not None:
                    ce.consumed(self)  # before this stage's own send may wait
                host = copy_done = None
                if is_last:
                    ready_event, outputs = self.last_rank_comm_queue.popleft()
                    copy_done = ready_event
                    if _ex_has_output(cur_batch):
                        host, copy_done = _ex_output_to_host(
                            self, out_stream, ready_event, outputs.tensors
                        )
                    fo.push(n_launched, copy_done, None if host is None else dict(host))
                else:
                    ce.send(self, result)
                inflight.append(
                    _InFlight(n_launched, mb_id, host, copy_done, kv_copies)
                )

            # ---------------- post-launch (overlaps the forward) ----------------
            self._pp_mark_capacity_digest()
            recv_reqs = self._pp_ingest_requests()
            self._pp_check_capacity_digest()
            if not is_last:
                self._pp_commit_comm_work(self.send_req_work)
                self.send_req_work = self._pp_send_reqs_to_next_stage(recv_reqs)
                self._pp_send_capacity_digest()

            self.process_bootstrapped_queue()
            self.process_disagg_prefill_transfer_queue()

            self._pp_answer_verdict_requests()
            self._pp_finish_flush()
            self._pp_finish_checkpoint()
            # Ranking-match refresh (budgeted; + first match of new arrivals),
            # same point and queue on every stage.
            rp.end_of_iteration(self)

            if cur_batch:
                self._pp_apply_war_barrier()
            self.running_batch.batch_is_full = False
            self.invariant_checker.run(CheckPhase.BUSY, cur_batch)

        if server_is_idle:
            self._sched_idled = True
            if len(self.disagg_prefill_transfer_queue) == 0:
                self.on_idle()
