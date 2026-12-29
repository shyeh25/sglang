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

Bind at landing (``SGLANG_DP_DECODE_BIND_AT_LANDING=1`` on top, prefill_complete, decode PP1 and attention TP1): the
controller is each decode request's bootstrap endpoint. It sends the BOOTSTRAP for the room itself and holds the
request until the prefill reports it complete, then places it once by ``step_pick`` on the ranks' landed loads and
dispatches it marked landed: the rank sends no BOOTSTRAP and allocates and sends the TransferInfo at once, so the KV
goes straight to that rank and no rank holds a request before its KV lands. Each prefill rank the BOOTSTRAP went to
(every PP stage) reports its own completion; the first report releases the request, or with
``MSPARK_DP_LAND_AFTER_ALL_STAGES=1`` the last distinct one, so every stage sends its KV as soon as the rank's
TransferInfo arrives and the pages wait for no stage. Any other prefill message for a held room
(a failure, an eager-recompute control), its waiting timeout or a client abort dispatches it at once as bootstrapped
(the rank acts as if it had sent the BOOTSTRAP) with the message relayed behind it; later messages for a dispatched
room are relayed to its rank. Such a request adds no step work until its KV lands, so its rank's loads leave it out
until then (``num_context_tokens`` and ``num_context_reqs``). A prefill's stage endpoints come from the first rank
that resolves them; until then its requests are placed at arrival.

Bind when a rank has room (``MSPARK_DP_BIND_WHEN_ROOM=1`` on top of bind at landing): a landed request waits in one
queue at the controller until some rank's KV pool and running cap take its context plus the admission's reserve for
each request there, then ``step_pick`` places it among those ranks. A later request may pass a waiting one until that
one has waited ``MSPARK_DP_BIND_AGE_S``. A request past the waiting timeout, one no empty rank could take, and an
aborted one go out at once as without the queue.
"""

import logging
import os
import time
from collections import deque

from sglang.srt.disaggregation.base.conn import KVPoll

logger = logging.getLogger(__name__)

ENABLE_ENV = "SGLANG_DP_DECODE_PLACEMENT"
REQ_COST_ENV = "SGLANG_DP_DECODE_REQ_COST_TOKENS"
MARGIN_ENV = "SGLANG_DP_DECODE_INFLIGHT_MARGIN_S"
# Bind at landing: the controller is the decode request's bootstrap endpoint and places it when its prefill completes.
BIND_AT_LANDING_ENV = "SGLANG_DP_DECODE_BIND_AT_LANDING"
# On top of bind at landing: place a request once every prefill stage reported it complete, not the first.
# (No SGLANG_ prefix: the launcher hashes those into the compile-cache key.)
LAND_AFTER_ALL_STAGES_ENV = "MSPARK_DP_LAND_AFTER_ALL_STAGES"
# On top of bind at landing: a landed request waits at the controller until a rank has room for it.
BIND_WHEN_ROOM_ENV = "MSPARK_DP_BIND_WHEN_ROOM"
BIND_AGE_ENV = "MSPARK_DP_BIND_AGE_S"
DEFAULT_BIND_AGE_S = 5.0
# --num-reserved-decode-tokens: the decode admission's reserve per running request.
DEFAULT_RESERVED_DECODE_TOKENS = 512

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


def land_after_all_stages_enabled() -> bool:
    return os.environ.get(LAND_AFTER_ALL_STAGES_ENV, "0") == "1"


def bind_when_room_enabled() -> bool:
    return os.environ.get(BIND_WHEN_ROOM_ENV, "0") == "1"


def rank_input_enabled() -> bool:
    """Whether decode ranks push to the controller's port_base + 2 input (prefill endpoints)."""
    return bind_at_landing_enabled()


def rebind_endpoint(tokenizer_ipc_name: str) -> str:
    """The DP controller's re-bind input: DP-attention port_base + 2 (a slot native SGLang leaves unused) on the
    host of the tokenizer's port_base."""
    host, port = tokenizer_ipc_name.rsplit(":", 1)
    return f"{host}:{int(port) + 2}"


def connect_rebind_send(tokenizer_ipc_name: str):
    """A decode io rank's sender of hand-overs to the DP controller's re-bind input."""
    import zmq

    from sglang.srt.managers.io_struct import sock_send
    from sglang.srt.utils.network import get_zmq_socket

    socket = get_zmq_socket(zmq.Context.instance(), zmq.PUSH, rebind_endpoint(tokenizer_ipc_name), False)
    return lambda recv_req: sock_send(socket, recv_req)


class DecodeLanding:
    """A decode rank's side of bind at landing: it tells the controller each prefill's stage endpoints once, from the
    first receiver it bootstraps itself to that prefill (the requests the controller placed at arrival)."""

    def __init__(self, send):
        # Sends a DecodeBootstrapEndpointsReq to the controller; None on ranks that do not talk to it.
        self.send = send
        self.published = set()

    def publish(self, receiver, prefill_dp_rank) -> None:
        key = (receiver.bootstrap_addr, prefill_dp_rank)
        if self.send is None or key in self.published or receiver.bootstrapped_by is not None or receiver.landed:
            return
        infos = getattr(receiver, "bootstrap_infos", None)
        info = getattr(receiver, "prefill_info", None)
        if not infos or info is None or receiver.conclude_state is not None:
            return
        from sglang.srt.environ import envs
        from sglang.srt.managers.io_struct import DecodeBootstrapEndpointsReq

        self.published.add(key)
        self.send(DecodeBootstrapEndpointsReq(
            bootstrap_addr=receiver.bootstrap_addr,
            prefill_dp_rank=prefill_dp_rank,
            endpoints=[(i["rank_ip"], int(i["rank_port"])) for i in infos],
            fan_in=receiver.required_dst_info_num,
            dp_size=info.dp_size,
            follow_bootstrap_room=info.follow_bootstrap_room
            and not envs.SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK.get(),
        ))


def decode_landing_from_env(send=None):
    """The decode rank's side of bind at landing, or None when off."""
    if land_after_all_stages_enabled() and not bind_at_landing_enabled():
        raise ValueError(f"{LAND_AFTER_ALL_STAGES_ENV}=1 needs {BIND_AT_LANDING_ENV}=1")
    if bind_when_room_enabled() and not bind_at_landing_enabled():
        raise ValueError(f"{BIND_WHEN_ROOM_ENV}=1 needs {BIND_AT_LANDING_ENV}=1")
    return DecodeLanding(send) if bind_at_landing_enabled() else None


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


def landing_placement_from_env(allocation_policy, pp_size, attn_tp_size, transfer_backend):
    """Whether the controller binds decode requests at landing; raises on a server it cannot serve."""
    if not bind_at_landing_enabled():
        return False
    if (allocation_policy != "prefill_complete" or pp_size != 1 or attn_tp_size != 1 or not placement_enabled()
            or transfer_backend != "mooncake"):
        # One endpoint per room: decode attention TP1 and PP1 (one receiver per request); only prefill_complete
        # leaves the KV without a rank until it lands; the eager-recompute endpoint rewrite is Mooncake's.
        raise ValueError(f"{BIND_AT_LANDING_ENV}=1 needs prefill_complete, decode PP1 and attention TP1, Mooncake, "
                         f"{ENABLE_ENV}=1 (got {allocation_policy}, pp {pp_size}, attention TP "
                         f"{attn_tp_size}, {transfer_backend})")
    return True


def _plain_ready_rank(frames, status_tag):
    """The sender's prefill rank of a status message (common/conn.py ``_encode_kv_status_message``) that only says
    WaitingForInput; None for any other message."""
    body = frames[1:] if status_tag is not None and frames[0] == status_tag else frames
    if len(body) < 3 or not body[0].isdigit() or not body[1].isdigit():
        return None
    return body[2] if int(body[1]) == KVPoll.WaitingForInput and all(not f for f in body[3:]) else None


def _room_of(frames) -> int:
    """The room of a message a prefill sends a bootstrap endpoint: status messages lead with it, tagged ones (ABORT,
    ABORT_ACK, a backend's status tag) carry it next."""
    return int(frames[0] if frames[0].isdigit() else frames[1])


class LandingBinder:
    """The controller's side of bind at landing: rooms it holds as their bootstrap endpoint until their prefill
    completes. A dispatched room's rank takes the endpoint over at the prefill (REBIND), so the controller never
    forwards a prefill message. Pure bookkeeping; the controller does the I/O. Every call is O(1) amortized."""

    def __init__(self, endpoint, waiting_timeout_s, status_tag=None, clock=time.time,
                 reserve=DEFAULT_RESERVED_DECODE_TOKENS):
        # (host, port) of the controller's input for prefill messages; the BOOTSTRAP names it.
        self.endpoint = endpoint
        self.waiting_timeout_s = waiting_timeout_s
        self.status_tag = status_tag
        self.clock = clock
        # Bind when a rank has room: (landing time, BOOTSTRAP time, request, not yet drained) in landing order.
        self.when_room = bind_when_room_enabled()
        self.bind_age_s = _env_float(BIND_AGE_ENV, DEFAULT_BIND_AGE_S)
        self.reserve = reserve
        self.landed = deque()
        self.prefills = {}  # bootstrap_addr -> (dp_size, follow_bootstrap_room)
        self.targets = {}  # (bootstrap_addr, prefill_dp_rank) -> ([(ip, port), ...], fan_in)
        self.held = {}  # room -> (request, time of its BOOTSTRAP, number of prefill ranks it went to)
        self.held_rid = {}  # rid -> room
        self.order = deque()  # (time, room) in BOOTSTRAP order, for the waiting timeout
        self.after_all = land_after_all_stages_enabled()
        self.reported = {}  # room -> (prefill ranks that reported it ready, time of the first report)
        # Totals logged once a minute: how each request was placed and what was dropped; ready reports that wait for
        # other stages and the ms from the first report to the release.
        self.counts = dict.fromkeys(
            ("land", "bootstrapped", "dropped", "expired", "arrival", "moved", "waiting", "wait_ms"), 0)
        if self.when_room:
            # Bound from the queue, kept past their first drain, ms queued until bound, the queue's peak length.
            self.counts.update(dict.fromkeys(("bound", "bind_waited", "bind_wait_ms", "bind_peak"), 0))
        self.next_report = clock() + 60.0

    def learn(self, msg) -> None:
        """A decode rank resolved a prefill's stage endpoints (DecodeBootstrapEndpointsReq)."""
        self.prefills[msg.bootstrap_addr] = (msg.dp_size, msg.follow_bootstrap_room)
        self.targets[(msg.bootstrap_addr, msg.prefill_dp_rank)] = (
            [(ip, int(port)) for ip, port in msg.endpoints], msg.fan_in)

    def hold(self, req):
        """Hold ``req`` until its prefill completes: returns (BOOTSTRAP targets, fan_in) to send, or None when the
        controller cannot be its endpoint yet (no rank resolved its prefill), so it is placed at arrival."""
        if req.bootstrap_room is None or req.bootstrap_host is None or req.bootstrap_room in self.held:
            return None
        addr = f"{req.bootstrap_host}:{req.bootstrap_port}"
        prefill = self.prefills.get(addr)
        if prefill is None:
            return None
        dp_size, follow = prefill
        prefill_dp_rank = req.disagg_prefill_dp_rank
        if prefill_dp_rank is None:
            if dp_size == 1:
                prefill_dp_rank = 0
            elif follow:
                prefill_dp_rank = req.bootstrap_room % dp_size
        target = self.targets.get((addr, prefill_dp_rank))
        if target is None:
            return None
        req.disagg_prefill_dp_rank = prefill_dp_rank
        now = self.clock()
        self.held[req.bootstrap_room] = (req, now, len(target[0]))
        if req.rid is not None:
            self.held_rid[req.rid] = req.bootstrap_room
        self.order.append((now, req.bootstrap_room))
        return target

    def _release(self, room, landed):
        req, t0, _ = self.held.pop(room)
        self.held_rid.pop(req.rid, None)
        now = self.clock()
        reported = self.reported.pop(room, None)
        if reported is not None:
            self.counts["wait_ms"] += round(1000 * (now - reported[1]))
        req.disagg_bootstrap_by = f"{self.endpoint[0]}:{self.endpoint[1]}"
        req.disagg_bootstrap_age_s = max(0.0, now - t0)
        req.disagg_landed = landed
        return req

    def on_message(self, frames):
        """A prefill message to the controller's endpoint: the held request it releases, or None for a ready report
        that waits for the room's other stages, for a landed request queued for ``drain``, and to drop a later PP
        stage's message for a dispatched room, sent before its rank's REBIND (the prefill sends the rank what that
        room still needs at the REBIND)."""
        try:
            room = _room_of(frames)
        except (IndexError, ValueError):
            logger.warning("bind at landing: dropping a malformed prefill message (%d frames)", len(frames))
            return None
        rank = _plain_ready_rank(frames, self.status_tag)
        ready = rank is not None
        kind = "dropped" if room not in self.held else "land" if ready else "bootstrapped"
        if kind == "land" and self.after_all:
            # Each prefill rank the BOOTSTRAP went to (every PP stage, every TP rank) reports its own completion.
            ranks = self.reported.setdefault(room, (set(), self.clock()))[0]
            ranks.add(rank)
            if len(ranks) < self.held[room][2]:
                kind = "waiting"
        self.counts[kind] += 1
        if kind in ("dropped", "waiting"):
            return None
        if self.when_room and kind == "land":
            t0 = self.held[room][1]
            self.landed.append((self.clock(), t0, self._release(room, True), True))
            self.counts["bind_peak"] = max(self.counts["bind_peak"], len(self.landed))
            return None
        return self._release(room, ready)

    def drain(self, budget, candidates):
        """The queued landed requests to send now, as (request, rank) in landing order, each recorded in ``budget``.
        A request goes to a candidate with room for its context plus ``reserve`` per request there; a later one passes
        a waiting one until that one has waited ``bind_age_s``. Rank None: no candidate; dispatch as without the
        queue."""
        b, now, out, keep, closed = budget, self.clock(), [], deque(), False
        horizon = now - self.waiting_timeout_s
        for t, t0, req, new in self.landed:
            n = len(req.input_ids)
            room = [] if closed else [r for r in candidates if fits(
                r, b.tokens, b.reqs, b.cap_tokens, b.cap_reqs, n + self.reserve * (b.reqs[r] + 1))]
            if room:
                self.counts["bound"] += 1
                self.counts["bind_wait_ms"] += round(1000 * (now - t))
                out.append((req, b.place_at_landing(room, n)))
            elif t0 <= horizon or all(0 < b.cap_tokens[r] < n + self.reserve for r in candidates):
                # Past the waiting timeout, or no empty rank would take it: never held.
                out.append((req, b.place_at_landing(candidates, n) if candidates else None))
            else:
                self.counts["bind_waited"] += new
                keep.append((t, t0, req, False))
                closed = closed or now - t >= self.bind_age_s
        self.landed = keep
        return out

    def take(self, abort):
        """Held requests an AbortReq names, released as bootstrapped so their rank aborts them natively, and queued
        landed ones (their rank takes the KV, then the abort)."""
        if abort.abort_all:
            rooms = list(self.held)
        else:
            rooms = [room for rid, room in self.held_rid.items() if abort.matches(rid)]
        taken = [self._release(room, False) for room in rooms]
        if self.landed:
            hits = [abort.abort_all or e[2].rid is not None and abort.matches(e[2].rid) for e in self.landed]
            taken += [e[2] for e, hit in zip(self.landed, hits) if hit]
            self.landed = deque(e for e, hit in zip(self.landed, hits) if not hit)
        return taken

    def expired(self):
        """Held requests whose prefill has not completed within the waiting timeout, released as bootstrapped
        (their rank's own timeout then fires)."""
        now = self.clock()
        horizon, out = now - self.waiting_timeout_s, []
        while self.order and self.order[0][0] <= horizon:
            t0, room = self.order.popleft()
            held = self.held.get(room)
            if held is not None and held[1] == t0:
                out.append(self._release(room, False))
        self.counts["expired"] += len(out)
        if now >= self.next_report:
            self.next_report = now + 60.0
            logger.info("[DPC] bind at landing: %s held=%d",
                        " ".join(f"{k}={v}" for k, v in self.counts.items()), len(self.held))
        return out
