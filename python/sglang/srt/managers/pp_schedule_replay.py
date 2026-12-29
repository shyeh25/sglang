"""PP prefill schedule replay of the PP executor (SGLANG_PP_EXECUTOR_MODE=1).

Under pipeline parallelism every stage runs get_new_batch_prefill on its own
copy of the queue and radix tree, and the copies agree because every stage
makes the same tree mutations in the same order. Under shortest-prefill-first
most of that host time is the ranking match (a radix walk per waiting request
per pass), which sits on the critical path of stages 1..pp-1.

In executor mode:
- Stage 0 ranks from the matches of the last refresh, without any radix
  mutation; it sends its queue order (a permutation of its pre-rank queue)
  plus the admitted (rid, prefix_len, extend_end) and the number of results it
  had processed to stage 1 on a dedicated gloo tag. Stage k forwards it to
  stage k+1.
- Stage k>0 adopts stage 0's order instead of ranking, then admits as usual
  (the adder still allocates its own KV) and checks its admitted batch against
  stage 0's.
- The ranking match is not read-only (radix splits, LRU clock, SWA LRU), so
  every match of the ranking (new arrivals and a budgeted refresh of the
  others) runs at the end of each loop iteration on every stage, after the
  launch. All stages mutate their trees at the same points in the same order,
  so they stay mirrored.

SGLANG_PP_REPLAY_STRICT=1 (default) raises on a mismatch; 0 logs it.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

# Dedicated gloo tag for the decision messages (verdicts use tag 1).
PP_REPLAY_TAG = 0x5250


def _env_on(name: str, default: str = "0") -> bool:
    return (os.environ.get(name, default) or default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class PPScheduleReplay:
    def __init__(
        self, sched: "Scheduler", replay: bool, timing: bool, ex: bool = False
    ):
        from sglang.srt.runtime_context import get_parallel

        if not (replay and ex):
            raise ValueError(
                "this tree runs the PP schedule replay only in executor mode "
                "(SGLANG_PP_EXECUTOR_MODE)"
            )
        self.replay = replay
        # Kept for the constructor's signature; this tree logs no schedule timing.
        self.timing = timing
        # No radix mutation at ranking time on any stage; new arrivals get their
        # first match in end_of_iteration (after launch), like the refresh.
        self.ex = ex
        self.strict = _env_on("SGLANG_PP_REPLAY_STRICT", "1")
        self.is_first = sched.pp_group.is_first_rank
        self.is_last = sched.pp_group.is_last_rank
        self.pp_rank = get_parallel().pp_rank
        self._decision: Optional[Dict[str, Any]] = None
        self._perm: Optional[List[int]] = None
        self._reached_rank = False
        self._seq = 0
        # Results stage 0 had processed when it scheduled (carried as "done"),
        # and a decision a stage k>0 received before its processing.
        self.done = 0
        self._early: Optional[Dict[str, Any]] = None
        self.n_pass = 0
        self.n_checked = 0
        self.n_mismatch = 0
        sched.schedule_planner._pp_ex_active = True
        logger.info(
            "PP schedule replay: executor mode, strict=%s pp_rank=%d",
            self.strict,
            self.pp_rank,
        )

    # ---------------------------------------------------------------- setup
    @staticmethod
    def _unsupported(sched: "Scheduler") -> Optional[str]:
        from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
            ShortestPrefillFirstRanker,
        )
        from sglang.srt.runtime_context import get_parallel

        if get_parallel().pp_size <= 1:
            return "pp_size == 1"
        planner = sched.schedule_planner
        if not isinstance(planner.ranker, ShortestPrefillFirstRanker):
            return "schedule policy is not shortest-prefill-first"
        if planner._tiers is not None:
            # The tiers stamp each stage's queue clock at ranking time.
            return "shortest-prefill-first small class or age caps are on"
        if getattr(sched, "prefill_delayer", None):
            return "prefill delayer is on"
        if getattr(sched, "dllm_config", None) is not None:
            return "dllm"
        if get_parallel().attn_dp_enabled:
            return "attention DP"
        return None

    # ------------------------------------------------------------ messaging
    def _send(self, sched: "Scheduler", decision: Dict[str, Any]) -> None:
        if self.is_last:
            return
        works = sched._pp_send_pyobj_to_next_stage(
            [decision], async_send=True, tag=PP_REPLAY_TAG
        )
        # Join this iteration's request-send works (_pp_send_reqs_to_next_stage
        # folds _pp_verdict_send_work into send_req_work), so the decision is
        # committed with them. Gloo keeps per-tag FIFO order and P2PWork holds
        # the payload.
        sched._pp_verdict_send_work += works

    def _recv(self, sched: "Scheduler") -> Dict[str, Any]:
        (decision,) = sched._pp_recv_pyobj_from_prev_stage(tag=PP_REPLAY_TAG)
        return decision

    def recv_early(self, sched: "Scheduler") -> Dict[str, Any]:
        """Stage k>0: take this iteration's decision before result processing
        (it says how many results to process) and forward it at once."""
        d = self._recv(sched)
        self._send(sched, d)
        self._early = d
        return d

    # ------------------------------------------------------------ hooks
    def before_schedule(self, sched: "Scheduler") -> None:
        self._reached_rank = False
        self._perm = None
        if self.is_first:
            self._decision = None
            return
        if self._early is not None:
            d, self._early = self._early, None
        else:
            d = self._recv(sched)
            # Forward at once: the next stage needs it before its own scheduling.
            self._send(sched, d)
        self._decision = d

    def calc_priority(self, sched: "Scheduler", waiting, *args, **kwargs):
        """Called in place of schedule_planner.calc_priority."""
        self._reached_rank = True
        planner = sched.schedule_planner
        pre = list(waiting)
        if self.is_first:
            order = planner.calc_priority(pre, *args, **kwargs)
            pos = {id(r): i for i, r in enumerate(pre)}
            self._perm = [pos[id(r)] for r in order]
            return order
        d = self._decision
        if d.get("perm") is None or d.get("qlen") != len(pre):
            self._mismatch(
                sched,
                f"stage 0 {'did not rank' if d.get('perm') is None else 'ranked a queue of ' + str(d.get('qlen'))}"
                f" but this stage ranks a queue of {len(pre)}",
            )
            # Fall back to a local ranking (only reached with strict off).
            return planner.calc_priority(pre, *args, **kwargs)
        return [pre[i] for i in d["perm"]]

    def after_schedule(self, sched: "Scheduler", batch) -> None:
        adm = (
            [(r.rid, r.prefix_len, r.extend_end) for r in batch.reqs]
            if batch is not None
            else []
        )
        if self.is_first:
            self._seq += 1
            self._send(
                sched,
                {
                    "seq": self._seq,
                    "fct": sched.forward_ct,
                    "perm": self._perm,
                    "qlen": len(self._perm) if self._perm is not None else -1,
                    "adm": adm,
                    "done": self.done,
                },
            )
        else:
            d = self._decision
            self.n_checked += 1
            if (d.get("perm") is not None) != self._reached_rank:
                self._mismatch(
                    sched,
                    f"stage 0 ranked={d.get('perm') is not None}, "
                    f"this stage ranked={self._reached_rank}",
                )
            elif d["adm"] != adm:
                theirs, mine = d["adm"], adm
                k = next(
                    (
                        i
                        for i in range(max(len(theirs), len(mine)))
                        if i >= len(theirs) or i >= len(mine) or theirs[i] != mine[i]
                    ),
                    0,
                )
                t = theirs[k] if k < len(theirs) else None
                m = mine[k] if k < len(mine) else None
                self._mismatch(
                    sched,
                    f"admitted batch differs at index {k}: first differing "
                    f"(rid, prefix_len, extend_end) stage0={t} here={m}; "
                    f"batch sizes stage0={len(theirs)} here={len(mine)}",
                )
        self.n_pass += 1

    def end_of_iteration(self, sched: "Scheduler") -> None:
        """Every stage, every loop iteration, after the iteration's sends."""
        sched.schedule_planner.pp_replay_match(list(sched.waiting_queue))

    # ------------------------------------------------------------ misc
    def _mismatch(self, sched: "Scheduler", msg: str) -> None:
        self.n_mismatch += 1
        d = self._decision or {}
        full = (
            f"PP schedule replay MISMATCH #{self.n_mismatch} on pp_rank {self.pp_rank}: "
            f"stage-0 decision seq={d.get('seq')} stage-0 forward_ct={d.get('fct')} | "
            f"local pass={self.n_pass + 1} local forward_ct={sched.forward_ct} | {msg}"
        )
        if self.n_mismatch <= 20 or self.strict:
            logger.error(full)
        if self.strict:
            raise RuntimeError(full)
