"""Placement of decode requests over attention-DP ranks by the step work they add.

All DP ranks of a decode server step together, so the slowest rank sets the step. A rank's step work is, per running
or queued request, a read of its context's KV plus fixed per-request work (dense layers, window attention, norms).
A new request goes to the rank with the least ``context_tokens + req_cost_tokens * requests``, its own included,
among the ranks where it fits (KV pool and running cap); if it fits nowhere, to the cheapest rank.

The controller learns a rank's load from that rank's scheduler snapshots. Between snapshots each dispatch sits in an
in-flight ledger, so a burst spreads. The controller numbers its dispatches to each rank and stamps the number on the
request (``dp_dispatch_seq``); each rank's snapshot reports the last number it received (``last_dispatch_seq``, read
with the snapshot's loads). An entry leaves the ledger once a snapshot reports its number or a later one: the loads
then hold the request, or it has finished, or it never arrived. A scheduler that reports no number drops an entry once
it reports a snapshot taken ``margin_s`` after the dispatch.

Enable with ``SGLANG_DP_DECODE_PLACEMENT=1`` on the decode server together with ``--load-balance-method total_tokens``.

This module holds the placement core and the decode ranks' load reporting it reads. The DP controller's use of it
(placing at dispatch, binding at landing under ``SGLANG_DP_DECODE_BIND_AT_LANDING``) is wired separately.
"""

import logging
import os
import time
from collections import deque

logger = logging.getLogger(__name__)

ENABLE_ENV = "SGLANG_DP_DECODE_PLACEMENT"
REQ_COST_ENV = "SGLANG_DP_DECODE_REQ_COST_TOKENS"
MARGIN_ENV = "SGLANG_DP_DECODE_INFLIGHT_MARGIN_S"
# Bind at landing: the controller is the decode request's bootstrap endpoint and places it when its prefill completes.
BIND_AT_LANDING_ENV = "SGLANG_DP_DECODE_BIND_AT_LANDING"

# Fixed per-request work in context-token equivalents: 0.206 ms per request per step over a KV read of
# 0.176 ms per step per 140.5k tokens (Muse Spark DEP16 decode step model, an estimate).
DEFAULT_REQ_COST_TOKENS = 164_448
# For a scheduler that reports no dispatch number: longer than a decode step plus the snapshot's trip, so a snapshot
# that drops an entry has seen its request.
DEFAULT_MARGIN_S = 0.25


def placement_enabled() -> bool:
    return os.environ.get(ENABLE_ENV, "0") == "1"


def bind_at_landing_enabled() -> bool:
    return os.environ.get(BIND_AT_LANDING_ENV, "0") == "1"


def _env_float(name: str, default: float) -> float:
    value = float(os.environ.get(name, default))
    if not value >= 0:
        raise ValueError(f"{name}={value} must be a non-negative number")
    return value


def fits(r, tokens, reqs, cap_tokens, cap_reqs, new_tokens) -> bool:
    """Whether a request of ``new_tokens`` fits rank ``r``'s KV pool and running cap. A cap of 0 is unknown and never
    excludes a rank."""
    return (cap_tokens[r] <= 0 or tokens[r] + new_tokens <= cap_tokens[r]) and (cap_reqs[r] <= 0 or reqs[r] < cap_reqs[r])


def pick_rank(candidates, tokens, reqs, cap_tokens, cap_reqs, new_tokens, req_cost_tokens, pool=None) -> int:
    """The candidate where the request fits with the least cost; ties to fewer requests, the least KV pool in use
    (``pool``, held pages included), then the lower rank."""
    pool = pool or [0] * len(tokens)
    best, best_key = -1, None
    for r in candidates:
        key = (not fits(r, tokens, reqs, cap_tokens, cap_reqs, new_tokens), tokens[r] + req_cost_tokens * reqs[r],
               reqs[r], pool[r], r)
        if best_key is None or key < best_key:
            best, best_key = r, key
    return best


def step_pick(candidates, tokens, reqs, cap_tokens, cap_reqs, new_tokens, req_cost_tokens, pool=None) -> int:
    """The candidate that leaves the lockstep step cheapest once it holds the request: ``req_cost_tokens *
    max(requests) + max(context tokens)`` over the candidates, since the step pays the padded batch at the busiest
    request count and attention at the busiest context separately. Among equal steps, the one that leaves the fullest
    KV pool (``pool``: pages in use, held ones included) least full, since a rank copies held pages out only once its
    pool nears the limit; then the least own load, the least own pool, the lower rank. A rank where the request does
    not fit (KV pool, running cap) only when it fits nowhere.

    The candidates are the ranks that take requests: an inactive rank's loads are stale and a draining rank's leave."""
    pool = pool or [0] * len(tokens)
    max_reqs, max_tokens = max(reqs[r] for r in candidates), max(tokens[r] for r in candidates)
    max_pool = max(pool[r] for r in candidates)
    best, best_key = -1, None
    for r in candidates:
        n, c, p = reqs[r] + 1, tokens[r] + new_tokens, pool[r] + new_tokens
        key = (not fits(r, tokens, reqs, cap_tokens, cap_reqs, new_tokens),
               req_cost_tokens * max(max_reqs, n) + max(max_tokens, c), max(max_pool, p), req_cost_tokens * n + c, p, r)
        if best_key is None or key < best_key:
            best, best_key = r, key
    return best


class DecodePlacementBudget:
    """Per-rank load from scheduler snapshots plus the in-flight ledger; O(ranks) per dispatch."""

    def __init__(self, num_dp_ranks, req_cost_tokens=DEFAULT_REQ_COST_TOKENS, margin_s=DEFAULT_MARGIN_S,
                 clock=time.time):
        n = num_dp_ranks
        self.req_cost_tokens = req_cost_tokens
        self.margin_s = margin_s
        # Wall clock: snapshot timestamps are the schedulers' time.time().
        self.clock = clock
        self.last_timestamp = [0.0] * n
        self.snap_tokens = [0] * n
        self.snap_reqs = [0] * n
        self.cap_tokens = [0] * n
        self.cap_reqs = [0] * n
        # Dispatches no snapshot holds yet: (time, tokens, number of the dispatch to its rank).
        self.inflight = [deque() for _ in range(n)]
        self.inflight_tokens = [0] * n
        # Requests sent to each rank; the last one's number, stamped on it (TokenizedGenerateReqInput.dp_dispatch_seq).
        self.dispatched = [0] * n
        self.tokens = [0] * n
        self.reqs = [0] * n
        # KV pool in use, pages a finished request left held included (num_total_tokens), plus the in-flight tokens.
        self.pool = [0] * n
        self._warned_no_context = False

    def update_budget(self, loads):
        for load in loads:
            r = load.dp_rank
            if load.timestamp == self.last_timestamp[r]:
                continue
            self.last_timestamp[r] = load.timestamp
            context, context_reqs = getattr(load, "num_context_tokens", None), getattr(load, "num_context_reqs", None)
            if context is None:
                # A scheduler without the matching load_inquirer: pool usage, which also counts held pages.
                if not self._warned_no_context:
                    self._warned_no_context = True
                    logger.warning("decode placement: rank %d reports no num_context_tokens; using num_total_tokens", r)
                context = load.num_total_tokens
            self.snap_tokens[r] = context
            # The requests the context counts; running plus queued from a scheduler that reports no such number.
            self.snap_reqs[r] = load.num_running_reqs + load.num_waiting_reqs if context_reqs is None else context_reqs
            self.cap_tokens[r] = load.max_total_num_tokens
            self.cap_reqs[r] = load.max_running_requests
            # Requests numbered up to the last one the rank received are in the snapshot's loads (or finished, or
            # lost); without a number, those sent margin_s before it.
            ledger, acked = self.inflight[r], load.last_dispatch_seq
            key, bound = (2, acked) if acked is not None else (0, load.timestamp - self.margin_s)
            while ledger and ledger[0][key] <= bound:
                self.inflight_tokens[r] -= ledger.popleft()[1]
            self.tokens[r] = context + self.inflight_tokens[r]
            self.reqs[r] = self.snap_reqs[r] + len(ledger)
            self.pool[r] = load.num_total_tokens + self.inflight_tokens[r]

    def record(self, rank, new_tokens):
        """A request about to be sent to ``rank``, numbered ``dispatched[rank]``: every controller path that sends a
        rank a request (health checks aside) records it once and stamps that number on it."""
        self.dispatched[rank] += 1
        self.inflight[rank].append((self.clock(), new_tokens, self.dispatched[rank]))

        self.inflight_tokens[rank] += new_tokens
        self.tokens[rank] += new_tokens
        self.reqs[rank] += 1
        self.pool[rank] += new_tokens

    def dispatch(self, candidates, new_tokens) -> int:
        rank = pick_rank(candidates, self.tokens, self.reqs, self.cap_tokens, self.cap_reqs, new_tokens,
                         self.req_cost_tokens, self.pool)
        self.record(rank, new_tokens)
        return rank

    def place_at_landing(self, candidates, new_tokens) -> int:
        """A request whose prefill just completed: ``step_pick`` on the snapshot loads plus the in-flight ledger
        (under bind at landing the loads count only requests whose KV has landed or is landing)."""
        rank = step_pick(candidates, self.tokens, self.reqs, self.cap_tokens, self.cap_reqs, new_tokens,
                         self.req_cost_tokens, self.pool)
        self.record(rank, new_tokens)
        return rank


def decode_placement_from_env(num_dp_ranks, load_balance_method, disaggregation_mode, clock=time.time):
    """The decode server's placement budget, or None when off or not a decode server."""
    if not placement_enabled() or disaggregation_mode != "decode":
        return None
    if load_balance_method != "total_tokens":
        # Only load-aware methods have the controller read snapshots (and own the multi-node snapshot collector).
        raise ValueError(f"{ENABLE_ENV}=1 needs --load-balance-method total_tokens (got {load_balance_method})")
    budget = DecodePlacementBudget(
        num_dp_ranks,
        req_cost_tokens=_env_float(REQ_COST_ENV, DEFAULT_REQ_COST_TOKENS),
        margin_s=_env_float(MARGIN_ENV, DEFAULT_MARGIN_S),
        clock=clock,
    )
    logger.info("decode placement over %d DP ranks: req_cost_tokens=%s margin_s=%s", num_dp_ranks,
                budget.req_cost_tokens, budget.margin_s)
    return budget
