# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Host side of the sm_107 multi-instance paged context FMHA (``fmk_context_fmha_kernel``).

SGLang port (2026-12-09): vendored from TRT-LLM xiaow/tekit 7c8f4ad272 (context_fmha_fmk.py).
Changes: the kernel module import, the ``nhd_pool`` build (SGLang token-major KV buffer, see the
kernel module) with explicit ``num_kv_heads`` / ``num_blocks``.

``plan_context_fmha`` turns the step's per-request query and key lengths into the kernel's work
units and per-CTA unit ranges; ``paged_context_fmha_fmk`` runs the kernel on a plan and, when the
plan cut a unit's key range, merges the partial results.

Planning. An item is 128 query rows of one request times ``num_inst`` heads of one KV group over
the request's key tiles up to the item's last row. Its cost is its tile count plus a per-item
overhead (``ITEM_OVERHEAD``; a piece of a cut item ``PIECE_OVERHEAD``). With ``split=True`` (the
default) the items, longest first, are laid end to end and cut
into ``num_ctas`` equal shares of the total cost (stream-K): a CTA's share is a list of whole
items plus at most a head and a tail piece of items it shares with its neighbours; a cut is
placed only before an item's first masked tile, so the masked tiles of an item are always in its
last piece. Pieces write ``O / l`` and ``(m, l)`` to a workspace; ``merge`` combines the pieces
of every cut item. A share is at least two minimum pieces plus the overhead (a small call uses
fewer CTAs), and the split is kept only when its busiest CTA has less work than with whole items
assigned longest first to the CTA with the least work (LPT), which ``split=False`` always uses.

Dynamic fetch (``dynamic=True``, K1 12-16): the kernel's CTAs take units from a global counter in
list order instead of fixed per-CTA ranges, so CTAs that start late (their SMs held by another
kernel at launch) take fewer units instead of delaying the call. The list is the items longest
first, whole while more than one wave of work (``num_ctas`` times the item) remains behind them,
then cut into pieces of about the remaining work / ``num_ctas`` tiles (guided self-scheduling;
at least ``min_tail``, a cut only before an item's first masked tile and at least ``min_piece``
tiles apart), so the last units of the call are short. Pieces merge as in the split plan.

Numerics are the kernel's (see ``context_fmha_fmk_kernel``); the merge weights every piece by
``l * 2^(m - max m)`` in fp32 and rounds the merged row to BF16 once.

Early QK. With ``MUSESPARK_OPEN_FMK_EARLY_QK=1`` in the environment (read once, at import)
every call runs the kernel's ``p_smem`` build: P in shared memory, so the next key tile's QK is
issued as soon as the softmax has read the current S instead of after its P.V. Same MMAs on the
same operand values in the same order, so the output is the same bitwise; the per-tile chain
from P to the next S leaves the softmax warps' critical path.

fp16 exponent. With ``MUSESPARK_OPEN_FMK_EXP_F16X2=1`` (read once, at import) every call runs the
kernel's ``exp_f16x2`` build: the softmax exponent two at a time in fp16
(``ex2.approx.f16x2``), half the exp-unit work per key tile. Numerics differ from the fp32 build
(fp16 arguments and results before the E4M3 rounding of P, fp16 tile sums), so it is a numeric
variant of its own.
"""

from __future__ import annotations

import functools
import heapq
import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

def maybe_pin_memory(t):
    return t.pin_memory()

#: Head width, tokens per page and query rows per instance the kernel is built for.
HEAD_DIM = 64
PAGE = 32
M_TILE = 128
UNIT_FIELDS = 8
#: Planner cost of a unit beyond its key tiles, in key tiles: a whole item (BF16 epilogue,
#: diagonal steps, the next unit's Q wait) and a piece of a cut item (fp32 partial epilogue).
#: Fitted to per-unit timestamps of the kernel's diagnostic build on Rubin (the overheads matter
#: for short units; deep units amortise either).
ITEM_OVERHEAD = 8.0
PIECE_OVERHEAD = 13.0
#: The environment variable that selects the kernel's ``p_smem`` build for every call.
EARLY_QK_ENV = "MUSESPARK_OPEN_FMK_EARLY_QK"
#: Whether calls run the ``p_smem`` build unless a call says otherwise (see the module docstring).
EARLY_QK = os.environ.get(EARLY_QK_ENV, "").strip() == "1"
#: The environment variable that selects the kernel's ``exp_f16x2`` build for every call.
EXP_F16X2_ENV = "MUSESPARK_OPEN_FMK_EXP_F16X2"
#: Whether calls run the ``exp_f16x2`` build unless a call says otherwise.
EXP_F16X2 = os.environ.get(EXP_F16X2_ENV, "").strip() == "1"


def build_note() -> str:
    """The builds the knobs select, for install log lines."""
    return f"early QK {'on' if EARLY_QK else 'off'}, fp16 exponent {'on' if EXP_F16X2 else 'off'}"


@dataclass
class FmkPlan:
    """Work units on the device plus what the merge needs."""

    units: torch.Tensor  # int32 [num_units, 8]
    cta_off: torch.Tensor  # int32 [num_ctas + 1]
    num_units: int
    num_ctas: int
    num_slots: int  # workspace slots (pieces of cut items)
    merge_meta: Optional[torch.Tensor]  # int32 [num_merges, 4]: b, m, hg, num_pieces
    merge_slots: Optional[torch.Tensor]  # int32 [num_merges, max_pieces]
    max_pieces: int
    num_inst: int
    tile_n: int
    makespan: float  # planned cost of the busiest CTA
    ideal: float  # total cost / num_ctas
    dynamic: bool = False  # units fetched at run time in list order (cta_off unused)
    counter: Optional[torch.Tensor] = None  # int32 [1] fetch counter (dynamic), zero at upload
    calls: int = 0  # kernel launches on this plan (dynamic: the next call's fetch base)


def _items(q_lens, kv_lens, num_heads, num_kv_heads, num_inst, tile_n):
    groups = num_heads // num_inst
    items = []
    for b, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        if ql <= 0 or kl <= 0:
            continue
        off = kl - ql
        last_tile_req = (kl - 1) // tile_n
        for m in range(-(-ql // M_TILE)):
            t_end = min(last_tile_req, (off + m * M_TILE + M_TILE - 1) // tile_n) + 1
            first_masked = (off + m * M_TILE + 1) // tile_n
            for hg in range(groups):
                items.append((b, m, hg, t_end, min(first_masked, t_end)))
    return items


def _lpt(items, num_ctas, item_overhead):
    """Whole items, longest first, each to the CTA with the least work."""
    per_cta = [[] for _ in range(num_ctas)]
    loads = [0.0] * num_ctas
    heap = [(0.0, k) for k in range(num_ctas)]
    for it in items:
        load, k = heapq.heappop(heap)
        per_cta[k].append((it[0], it[1], it[2], 0, it[3], 0, 0))
        load += it[3] + item_overhead
        loads[k] = load
        heapq.heappush(heap, (load, k))
    return per_cta, loads, {}, 0


def _stream_k(items, num_ctas, share, item_overhead, piece_overhead, min_piece):
    """Items laid end to end and cut into CTA shares of ``share`` (see the module docstring).

    A whole item costs its tiles plus ``item_overhead``, a piece of a cut item its tiles plus
    ``piece_overhead`` (its partial epilogue writes fp32 rows and statistics).
    """
    per_cta = [[] for _ in range(num_ctas)]
    loads = [0.0] * num_ctas
    pieces = {}  # item index -> list of slots
    num_slots = 0
    k = 0
    filled = 0.0
    for idx, (b, m, hg, t_end, fm) in enumerate(items):
        a = 0
        while a < t_end:
            cap = share * (k + 1) - filled
            need = (t_end - a) + (item_overhead if a == 0 else piece_overhead)
            if need <= cap + 0.5 or k == num_ctas - 1:
                if a == 0:
                    per_cta[k].append((b, m, hg, 0, t_end, 0, 0))
                else:
                    per_cta[k].append((b, m, hg, a, t_end, 1, num_slots))
                    pieces[idx].append(num_slots)
                    num_slots += 1
                filled += need
                loads[k] += need
                break
            x = int(math.floor(cap - piece_overhead))
            x = min(x, fm - a)
            if x < min_piece or t_end - (a + x) < min_piece:
                if cap < (t_end - a) / 2 + piece_overhead and k < num_ctas - 1:
                    # Too little room left here for a useful piece: close this CTA.
                    filled = share * (k + 1)
                    k += 1
                    continue
                # The piece cannot be cut usefully: the CTA takes the rest whole.
                if a == 0:
                    per_cta[k].append((b, m, hg, 0, t_end, 0, 0))
                else:
                    per_cta[k].append((b, m, hg, a, t_end, 1, num_slots))
                    pieces[idx].append(num_slots)
                    num_slots += 1
                filled += need
                loads[k] += need
                break
            pieces.setdefault(idx, []).append(num_slots)
            per_cta[k].append((b, m, hg, a, a + x, 1, num_slots))
            num_slots += 1
            filled += x + piece_overhead
            loads[k] += x + piece_overhead
            a += x
            k += 1
    return per_cta, loads, pieces, num_slots


def _guided(items, num_ctas, item_overhead, min_piece, min_tail):
    """Dynamic-fetch unit list from items longest first (see the module docstring)."""
    rem = sum(it[3] + item_overhead for it in items)
    units = []
    pieces = {}
    num_slots = 0
    for idx, (b, m, hg, t_end, fm) in enumerate(items):
        w = t_end + item_overhead
        size = max(rem / num_ctas, min_tail)
        k = 1
        if rem <= num_ctas * w and t_end > size:
            k = min(int(math.ceil(t_end / size)), fm // min_piece)
        if k <= 1:
            units.append((b, m, hg, 0, t_end, 0, 0))
        else:
            # k <= fm // min_piece and t_end - fm <= 3 keep every cut before fm, min_piece apart.
            cuts = [0] + [int(round(j * t_end / k)) for j in range(1, k)] + [t_end]
            slots = list(range(num_slots, num_slots + k))
            num_slots += k
            pieces[idx] = slots
            for a, e, sl in zip(cuts[:-1], cuts[1:], slots):
                units.append((b, m, hg, a, e, 1, sl))
        rem -= w
    return units, pieces, num_slots


def plan_context_fmha(
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    *,
    num_ctas: int,
    num_heads: int = 32,
    num_kv_heads: int = 4,
    num_inst: int = 4,
    tile_n: int = 64,
    split: bool = True,
    item_overhead: float = ITEM_OVERHEAD,
    piece_overhead: float = PIECE_OVERHEAD,
    min_piece: int = 16,
    device: Optional[torch.device] = None,
    dynamic: bool = False,
) -> FmkPlan:
    """The work units of one context call; see the module docstring.

    The plan's int32 arrays reach ``device`` in one copy: from pinned host memory without a
    host wait when ``device`` is a CUDA device (the copy is ordered on the current stream, so a
    kernel launched after this call on that stream reads it), synchronously otherwise.
    """
    items = _items(q_lens, kv_lens, num_heads, num_kv_heads, num_inst, tile_n)
    items.sort(key=lambda it: -it[3])
    total = sum(it[3] + item_overhead for it in items)
    ideal = total / max(num_ctas, 1)
    if dynamic:
        return _plan_dynamic(items, num_ctas, item_overhead, min_piece, ideal, num_inst, tile_n, device)
    per_cta, loads, pieces, num_slots = _lpt(items, num_ctas, item_overhead)
    if split and items:
        # A cut turns one whole item into two pieces; a stream-K split makes at most
        # num_ctas - 1 cuts. A share below two minimum pieces would close every CTA without a
        # cut (the last CTA would take the rest), so small calls use fewer CTAs.
        per_cut = max(2.0 * piece_overhead - item_overhead, 0.0)
        share = (total + per_cut * (num_ctas - 1)) / max(num_ctas, 1)
        share = max(share, 2.0 * min_piece + piece_overhead)
        sk = _stream_k(items, num_ctas, share, item_overhead, piece_overhead, min_piece)
        if max(sk[1]) < max(loads):
            per_cta, loads, pieces, num_slots = sk
    units = []
    cta_off = [0]
    for k in range(num_ctas):
        units.extend(per_cta[k])
        cta_off.append(len(units))
    num_units = max(len(units), 1)
    merges = [(items[i][0], items[i][1], items[i][2], s) for i, s in pieces.items()]
    max_pieces = max((len(s) for *_, s in merges), default=0)
    # One int32 buffer: units [num_units, 8], cta_off [num_ctas + 1], then (when items were
    # cut) merge_meta [merges, 4] and merge_slots [merges, max_pieces]; every section starts at
    # a 16-byte boundary.
    lengths = [num_units * UNIT_FIELDS, num_ctas + 1, 4 * len(merges), max_pieces * len(merges)]
    sizes = [-(-n // 4) * 4 for n in lengths]
    starts = np.cumsum([0] + sizes[:-1]).tolist()
    host = np.zeros(sum(sizes), dtype=np.int32)

    def section(i):
        return host[starts[i] : starts[i] + lengths[i]]

    if units:
        section(0)[: len(units) * UNIT_FIELDS].reshape(len(units), UNIT_FIELDS)[:, :7] = np.asarray(
            units, dtype=np.int32
        )
    section(1)[:] = cta_off
    if merges:
        mm = section(2).reshape(len(merges), 4)
        ms = section(3).reshape(len(merges), max_pieces)
        ms.fill(-1)
        for i, (b, m, hg, s) in enumerate(merges):
            mm[i] = (b, m, hg, len(s))
            ms[i, : len(s)] = s
    dev = device if device is not None else torch.device("cuda")
    buf = torch.from_numpy(host)
    if dev.type == "cuda":
        buf = maybe_pin_memory(buf).to(dev, non_blocking=True)
    else:
        buf = buf.to(dev)
    views = [buf[s : s + n] for s, n in zip(starts, lengths)]
    return FmkPlan(
        units=views[0].view(num_units, UNIT_FIELDS),
        cta_off=views[1],
        num_units=len(units),
        num_ctas=num_ctas,
        num_slots=num_slots,
        merge_meta=views[2].view(len(merges), 4) if merges else None,
        merge_slots=views[3].view(len(merges), max_pieces) if merges else None,
        max_pieces=max_pieces,
        num_inst=num_inst,
        tile_n=tile_n,
        makespan=max(loads) if loads else 0.0,
        ideal=ideal,
    )


def _upload(arrays, device):
    """int32 host arrays -> views of one device buffer (16-byte aligned sections), one copy."""
    lengths = [len(a) for a in arrays]
    sizes = [-(-n // 4) * 4 for n in lengths]
    starts = np.cumsum([0] + sizes[:-1]).tolist()
    host = np.zeros(sum(sizes), dtype=np.int32)
    for a, st, n in zip(arrays, starts, lengths):
        host[st : st + n] = a
    dev = device if device is not None else torch.device("cuda")
    buf = torch.from_numpy(host)
    if dev.type == "cuda":
        buf = maybe_pin_memory(buf).to(dev, non_blocking=True)
    else:
        buf = buf.to(dev)
    return [buf[st : st + n] for st, n in zip(starts, lengths)]


def _plan_dynamic(items, num_ctas, item_overhead, min_piece, ideal, num_inst, tile_n, device):
    # The last units are at most ~1/256 of a CTA's share; the piece count (workspace slots) is
    # capped at max_slots(num_ctas, True) by doubling that floor.
    min_tail = max(64.0, ideal / 256.0)
    cap = max_slots(num_ctas, True)
    while True:
        units, pieces, num_slots = _guided(items, num_ctas, item_overhead, min_piece, min_tail)
        if num_slots <= cap:
            break
        min_tail *= 2.0
    num_units = len(units)
    grid = max(min(num_ctas, num_units), 1)
    merges = [(items[i][0], items[i][1], items[i][2], s) for i, s in pieces.items()]
    max_pieces = max((len(s) for *_, s in merges), default=0)
    u = np.zeros((max(num_units, 1), UNIT_FIELDS), dtype=np.int32)
    if units:
        u[:num_units, :7] = np.asarray(units, dtype=np.int32)
    mm = np.zeros((len(merges), 4), dtype=np.int32)
    ms = np.full((len(merges), max_pieces), -1, dtype=np.int32)
    for i, (b, m, hg, s) in enumerate(merges):
        mm[i] = (b, m, hg, len(s))
        ms[i, : len(s)] = s
    v_units, v_cta, v_mm, v_ms, v_cnt = _upload(
        [u.reshape(-1), np.zeros(grid + 1, np.int32), mm.reshape(-1), ms.reshape(-1), np.zeros(1, np.int32)],
        device,
    )
    cost = sum((e - a) + item_overhead for (_, _, _, a, e, mode, _) in units if mode == 0) + sum(
        (e - a) + PIECE_OVERHEAD for (_, _, _, a, e, mode, _) in units if mode == 1
    )
    return FmkPlan(
        units=v_units.view(-1, UNIT_FIELDS),
        cta_off=v_cta,
        num_units=num_units,
        num_ctas=grid,
        num_slots=num_slots,
        merge_meta=v_mm.view(len(merges), 4) if merges else None,
        merge_slots=v_ms.view(len(merges), max_pieces) if merges else None,
        max_pieces=max_pieces,
        num_inst=num_inst,
        tile_n=tile_n,
        makespan=cost / grid,
        ideal=ideal,
        dynamic=True,
        counter=v_cnt,
    )


def _window_items(q_lens, kv_lens, num_heads, num_inst, tile_n, window_left):
    """PSWA: items ``(b, m, hg, t_start, t_end)`` of a sliding-window call, int64 ``[n, 5]``, longest
    first (stable). Item (b, m, hg) covers key tiles from the tile of its first row's lowest key
    (``off + 128 m - window_left``) to the tile of its last row."""
    groups = num_heads // num_inst
    ql = np.asarray(q_lens, dtype=np.int64)
    kl = np.asarray(kv_lens, dtype=np.int64)
    keep = (ql > 0) & (kl > 0)
    ql, kl = ql[keep], kl[keep]
    nm = -(-ql // M_TILE)
    b = np.repeat(np.nonzero(keep)[0], nm)
    m = np.arange(int(nm.sum()), dtype=np.int64) - np.repeat(np.cumsum(nm) - nm, nm)
    row0 = np.repeat(kl - ql, nm) + m * M_TILE
    t_end = np.minimum(np.repeat((kl - 1) // tile_n, nm), (row0 + M_TILE - 1) // tile_n) + 1
    t_start = np.maximum(row0 - window_left, 0) // tile_n
    rows = np.repeat(np.stack([b, m, t_start, t_end], axis=1), groups, axis=0)
    hg = np.tile(np.arange(groups, dtype=np.int64), len(m))
    items = np.stack([rows[:, 0], rows[:, 1], hg, rows[:, 2], rows[:, 3]], axis=1)
    return items[np.argsort(items[:, 3] - items[:, 4], kind="stable")]


def plan_window_fmha(
    q_lens: Sequence[int],
    kv_lens: Sequence[int],
    *,
    window_left: int,
    num_ctas: int,
    num_heads: int = 32,
    num_inst: int = 4,
    tile_n: int = 64,
    dynamic: bool = True,
    item_overhead: float = ITEM_OVERHEAD,
    device: Optional[torch.device] = None,
    tail_split: bool = False,
) -> FmkPlan:
    """PSWA: whole-item units of a sliding-window call (no cuts, no merge). Every item spans at
    most ``(window_left + M_TILE) / tile_n + 2`` tiles, so the items are nearly equal; ``dynamic``
    fetches them in list order (longest first), else LPT per-CTA ranges."""
    arr = _window_items(q_lens, kv_lens, num_heads, num_inst, tile_n, window_left)
    total = float((arr[:, 4] - arr[:, 3]).sum()) + item_overhead * len(arr)
    if dynamic and not tail_split:
        # Whole items in list order: one vectorised upload, no per-item host loop (the served path).
        n = len(arr)
        grid = max(min(num_ctas, n), 1)
        u = np.zeros((max(n, 1), UNIT_FIELDS), dtype=np.int32)
        u[:n, :5] = arr
        v_units, v_cta, v_cnt = _upload([u.reshape(-1), np.zeros(grid + 1, np.int32), np.zeros(1, np.int32)], device)
        return FmkPlan(
            units=v_units.view(-1, UNIT_FIELDS),
            cta_off=v_cta,
            num_units=n,
            num_ctas=grid,
            num_slots=0,
            merge_meta=None,
            merge_slots=None,
            max_pieces=0,
            num_inst=num_inst,
            tile_n=tile_n,
            makespan=total / grid,
            ideal=total / grid,
            dynamic=True,
            counter=v_cnt,
        )
    items = [tuple(r) for r in arr.tolist()]
    costs = [it[4] - it[3] + item_overhead for it in items]
    merges = []
    num_slots = 0
    if dynamic:
        units = [(b, m, hg, a, e, 0, 0) for (b, m, hg, a, e) in items]
        grid = max(min(num_ctas, len(units)), 1)
        rest = len(items) % grid
        if tail_split and len(items) > grid and rest:
            # The last partial wave: its items cut into k key pieces (merged after the call), so
            # the CTAs that finish their whole items share the tail.
            k = max(1, min(4, round(grid / rest)))
            if k > 1:
                units = units[: len(items) - rest]
                for (b, m, hg, a, e) in items[len(items) - rest :]:
                    cuts = [a + int(round(j * (e - a) / k)) for j in range(k)] + [e]
                    slots = list(range(num_slots, num_slots + k))
                    num_slots += k
                    merges.append((b, m, hg, slots))
                    for x, y, sl in zip(cuts[:-1], cuts[1:], slots):
                        units.append((b, m, hg, x, y, 1, sl))
        cta_off = np.zeros(grid + 1, np.int32)
        loads = None
    else:
        grid = max(min(num_ctas, len(items)), 1)
        per_cta = [[] for _ in range(grid)]
        heap = [(0.0, k) for k in range(grid)]
        loads = [0.0] * grid
        for it, c in zip(items, costs):
            load, k = heapq.heappop(heap)
            per_cta[k].append((it[0], it[1], it[2], it[3], it[4], 0, 0))
            loads[k] = load + c
            heapq.heappush(heap, (load + c, k))
        units = [x for lst in per_cta for x in lst]
        cta_off = np.cumsum([0] + [len(l) for l in per_cta]).astype(np.int32)
    u = np.zeros((max(len(units), 1), UNIT_FIELDS), dtype=np.int32)
    if units:
        u[: len(units), :7] = np.asarray(units, dtype=np.int32)
    max_pieces = max((len(sl) for *_, sl in merges), default=0)
    mm = np.zeros((len(merges), 4), dtype=np.int32)
    ms = np.full((len(merges), max(max_pieces, 1)), -1, dtype=np.int32)
    for i, (b, m, hg, sl) in enumerate(merges):
        mm[i] = (b, m, hg, len(sl))
        ms[i, : len(sl)] = sl
    v_units, v_cta, v_cnt, v_mm, v_ms = _upload(
        [u.reshape(-1), cta_off, np.zeros(1, np.int32), mm.reshape(-1), ms.reshape(-1)], device
    )
    return FmkPlan(
        units=v_units.view(-1, UNIT_FIELDS),
        cta_off=v_cta,
        num_units=len(units),
        num_ctas=grid,
        num_slots=num_slots,
        merge_meta=v_mm.view(len(merges), 4) if merges else None,
        merge_slots=v_ms.view(len(merges), max_pieces) if merges else None,
        max_pieces=max_pieces,
        num_inst=num_inst,
        tile_n=tile_n,
        makespan=(max(loads) if loads else total / grid),
        ideal=total / grid,
        dynamic=dynamic,
        counter=v_cnt if dynamic else None,
    )


@functools.lru_cache(maxsize=32)
def _compiled_kernel(
    device_index: int,
    num_heads: int,
    num_kv_heads: int,
    num_inst: int,
    tile_n: int,
    write_stats: bool,
    ablate_mufu: bool,
    kv_stage: int,
    trace: bool = False,
    s_stages: int = 1,
    p_smem: bool = False,
    exp_f16x2: bool = False,
    nhd_pool: bool = False,
    dynamic: bool = False,
    window_left: int = -1,
    lazy_tau: float = 0.0,
    p_prescale: float = 8.0,
    ablate_rescale: bool = False,
    ablate_mask: bool = False,
    mask_or: bool = False,
    mask_fast: bool = False,
    one_sided: bool = False,
    sum_quant: int = 0,
    reverse: bool = False,
    skip_zero: bool = False,
):
    """The compiled kernel of one build on one device (every size is a runtime argument)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    from . import fmk_context_fmha_kernel as fk

    kernel = fk.PagedContextFmhaFmk(
        num_heads,
        num_kv_heads,
        num_inst=num_inst,
        tile_n=tile_n,
        kv_stage=kv_stage,
        s_stages=s_stages,
        write_stats=write_stats,
        ablate_mufu=ablate_mufu,
        trace=trace,
        p_smem=p_smem,
        exp_f16x2=exp_f16x2,
        nhd_pool=nhd_pool,
        dynamic=dynamic,
        window_left=window_left,
        lazy_tau=lazy_tau,
        p_prescale=p_prescale,
        ablate_rescale=ablate_rescale,
        ablate_mask=ablate_mask,
        mask_or=mask_or,
        mask_fast=mask_fast,
        one_sided=one_sided,
        sum_quant=sum_quant,
        reverse=reverse,
        skip_zero=skip_zero,
    )
    gmem = cute.AddressSpace.gmem
    ptrs = [
        make_ptr(cutlass.Float8E4M3FN, 16, gmem, assumed_align=16),  # q
        make_ptr(cutlass.Float8E4M3FN, 16, gmem, assumed_align=16),  # pool
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # table
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # cu_q
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # kv_lens
        make_ptr(cutlass.BFloat16, 16, gmem, assumed_align=16),  # out
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=16),  # units
        make_ptr(cutlass.Int32, 16, gmem, assumed_align=4),  # cta_off
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=16),  # part_o
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=8),  # part_ml
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=8),  # stats
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=4),  # scale_log2
        make_ptr(cutlass.Float32, 16, gmem, assumed_align=4),  # scale_out
    ]
    with torch.cuda.device(device_index):
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        return cute.compile(
            kernel,
            *ptrs,
            *[cutlass.Int32(1)] * 7,
            cutlass.Int64(0),
            cutlass.Int32(0),
            stream,
            # Opt-level 1: level 3 (the DSL default) measured slower on this kernel.
            options="--enable-tvm-ffi --opt-level=1",
        )


_MERGE_KERNEL = None


def _merge_kernel():
    global _MERGE_KERNEL
    if _MERGE_KERNEL is not None:
        return _MERGE_KERNEL
    import triton
    import triton.language as tl

    # ``maxp`` (the row stride of the slot table) is a runtime value, unspecialised, so one
    # compiled kernel serves every plan.
    @triton.jit(do_not_specialize=["maxp"])
    def _merge(
        out_ptr,
        stats_ptr,
        part_o_ptr,
        part_ml_ptr,
        meta_ptr,
        slots_ptr,
        cu_q_ptr,
        maxp,
        H: tl.constexpr,
        NI: tl.constexpr,
        DH: tl.constexpr,
        MT: tl.constexpr,
        WRITE_STATS: tl.constexpr,
    ):
        e = tl.program_id(0)
        j = tl.program_id(1)
        b = tl.load(meta_ptr + e * 4 + 0)
        m = tl.load(meta_ptr + e * 4 + 1)
        hg = tl.load(meta_ptr + e * 4 + 2)
        npc = tl.load(meta_ptr + e * 4 + 3)
        q0 = tl.load(cu_q_ptr + b)
        q_len = tl.load(cu_q_ptr + b + 1) - q0
        rows = tl.arange(0, MT)
        d = tl.arange(0, DH)
        mx = tl.full([MT], float("-inf"), tl.float32)
        for p in range(0, npc):
            s = tl.load(slots_ptr + e * maxp + p).to(tl.int64)
            base = (s * NI + j) * MT + rows
            ml = tl.load(part_ml_ptr + base * 2)
            lp = tl.load(part_ml_ptr + base * 2 + 1)
            mx = tl.where(lp > 0, tl.maximum(mx, ml), mx)
        acc = tl.zeros([MT, DH], tl.float32)
        den = tl.zeros([MT], tl.float32)
        for p in range(0, npc):
            s = tl.load(slots_ptr + e * maxp + p).to(tl.int64)
            base = (s * NI + j) * MT + rows
            ml = tl.load(part_ml_ptr + base * 2)
            lp = tl.load(part_ml_ptr + base * 2 + 1)
            w = tl.where(lp > 0, lp * tl.exp2(ml - mx), 0.0)
            o = tl.load(part_o_ptr + base[:, None] * DH + d[None, :])
            acc += w[:, None] * o
            den += w
        res = acc / tl.where(den > 0, den, 1.0)[:, None]
        r = m * MT + rows
        ok = r < q_len
        head = hg * NI + j
        dst = (q0 + r).to(tl.int64) * H + head
        tl.store(out_ptr + dst[:, None] * DH + d[None, :], res.to(tl.bfloat16), mask=ok[:, None])
        if WRITE_STATS:
            # natural-log max of the scaled scores and the row sum without the 2^8 pre-scale
            tl.store(stats_ptr + dst * 2, mx * 0.6931471805599453, mask=ok)
            tl.store(stats_ptr + dst * 2 + 1, den * 0.00390625, mask=ok)

    _MERGE_KERNEL = _merge
    return _MERGE_KERNEL


def max_slots(num_ctas: int, dynamic: bool = False) -> int:
    """The most workspace slots a plan over ``num_ctas`` CTAs uses: a split plan's at most
    ``num_ctas - 1`` cuts add at most two pieces each; a dynamic plan is capped at 4 per CTA."""
    if dynamic:
        return 4 * max(num_ctas, 1)
    return 2 * max(num_ctas - 1, 1)


class FmkWorkspace:
    """Partial-result buffers. ``reserve`` sizes them up front; ``get`` grows them on demand
    otherwise (never inside a CUDA-graph capture, which a reserved workspace never needs)."""

    def __init__(self):
        self.part_o = None
        self.part_ml = None

    def reserve(self, slots: int, num_inst: int, device) -> None:
        self.get(slots, num_inst, device)

    def get(self, slots: int, num_inst: int, device):
        need = max(slots, 1) * num_inst * M_TILE
        if self.part_o is None or self.part_o.numel() < need * HEAD_DIM:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("FmkWorkspace: the workspace must be reserved before capture")
            self.part_o = torch.empty(need * HEAD_DIM, dtype=torch.float32, device=device)
            self.part_ml = torch.empty(need * 2, dtype=torch.float32, device=device)
        return self.part_o, self.part_ml

    @property
    def nbytes(self) -> int:
        if self.part_o is None:
            return 0
        return (self.part_o.numel() + self.part_ml.numel()) * 4


_WORKSPACE = FmkWorkspace()


def paged_context_fmha_fmk(
    q: torch.Tensor,
    kv_pool: torch.Tensor,
    table: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    plan: FmkPlan,
    scale_log2: torch.Tensor,
    scale_out: torch.Tensor,
    out: torch.Tensor,
    *,
    stats: Optional[torch.Tensor] = None,
    ablate_mufu: bool = False,
    kv_stage: int = 12,
    workspace: Optional[FmkWorkspace] = None,
    trace: Optional[torch.Tensor] = None,
    s_stages: int = 1,
    p_smem: Optional[bool] = None,
    exp_f16x2: Optional[bool] = None,
    nhd_pool: bool = False,
    num_kv_heads: Optional[int] = None,
    num_blocks: Optional[int] = None,
    window_left: int = -1,
    lazy_tau: float = 0.0,
    p_prescale: float = 8.0,
    ablate_rescale: bool = False,
    ablate_mask: bool = False,
    mask_or: bool = False,
    mask_fast: bool = False,
    one_sided: bool = False,
    sum_quant: int = 0,
    reverse: bool = False,
    skip_zero: bool = False,
) -> torch.Tensor:
    """Causal (bottom-right) attention of the packed new rows ``q`` over their paged contexts.

    ``q`` E4M3 ``[total_q, heads, 64]``; ``kv_pool`` E4M3 ``[blocks, kv_heads, 32, 64]``;
    ``table`` int32 ``[batch, 2, width]`` (K and V block of each page); ``cu_q`` int32
    ``[batch + 1]``; ``kv_lens`` int32 ``[batch]``; ``scale_log2`` and ``scale_out`` fp32 device
    scalars (any tensor whose first element is the value) = the softmax scale times log2(e) and
    the output scale; ``out`` BF16 ``[total_q, heads, 64]``; ``stats`` optional fp32
    ``[total_q, heads, 2]`` (natural-log row max, row sum). ``plan`` from ``plan_context_fmha`` on
    the same lengths. ``trace`` (diagnostic): an int64 buffer of ``plan.num_units *
    TRACE_FIELDS + TRACE_STEP_WORDS`` words (``context_fmha_fmk_kernel``) selects the trace build.
    ``s_stages`` 2 (with ``plan.tile_n`` 32) double-buffers S per instance. ``p_smem`` selects the
    kernel's build with P in shared memory (``EARLY_QK`` when None; one S stage only), ``exp_f16x2``
    the build with the fp16 exponent (``EXP_F16X2`` when None; not with ``ablate_mufu``). No host
    synchronisation: every input is read on the device, in stream order.
    ``nhd_pool`` (SGLang port): ``kv_pool`` is any tensor at the pool base of a token-major buffer
    of rows ``num_kv_heads x 64`` E4M3; ``num_blocks`` 32-token blocks are addressable from it and
    ``table`` holds block indices from that base (K and V may be two halves of one allocation).
    """
    import cuda.bindings.driver as cuda

    heads = q.shape[1]
    kv_heads = kv_pool.shape[1] if num_kv_heads is None else int(num_kv_heads)
    n_blocks = kv_pool.shape[0] if num_blocks is None else int(num_blocks)
    dev = q.device
    assert stats is None or trace is None
    if p_smem is None:
        p_smem = EARLY_QK and int(s_stages) == 1
    if exp_f16x2 is None:
        exp_f16x2 = EXP_F16X2 and not ablate_mufu
    if plan.dynamic and plan.num_units == 0:
        return out
    compiled = _compiled_kernel(
        dev.index if dev.index is not None else torch.cuda.current_device(),
        heads,
        kv_heads,
        plan.num_inst,
        plan.tile_n,
        stats is not None,
        bool(ablate_mufu),
        int(kv_stage),
        trace is not None,
        int(s_stages),
        bool(p_smem),
        bool(exp_f16x2),
        bool(nhd_pool),
        bool(plan.dynamic),
        int(window_left),
        float(lazy_tau),
        float(p_prescale),
        bool(ablate_rescale),
        bool(ablate_mask),
        bool(mask_or),
        bool(mask_fast),
        bool(one_sided),
        int(sum_quant),
        bool(reverse),
        bool(skip_zero),
    )
    ws = workspace if workspace is not None else _WORKSPACE
    part_o, part_ml = ws.get(plan.num_slots, plan.num_inst, dev)
    batch = kv_lens.shape[0]
    stats_ptr = stats.data_ptr() if stats is not None else part_ml.data_ptr()
    if trace is not None:
        stats_ptr = trace.data_ptr()
    compiled(
        q.data_ptr(),
        kv_pool.data_ptr(),
        table.data_ptr(),
        cu_q.data_ptr(),
        kv_lens.data_ptr(),
        out.data_ptr(),
        plan.units.data_ptr(),
        plan.cta_off.data_ptr(),
        part_o.data_ptr(),
        part_ml.data_ptr(),
        stats_ptr,
        scale_log2.data_ptr(),
        scale_out.data_ptr(),
        q.shape[0],
        batch,
        n_blocks,
        table.stride(0),
        table.stride(1),
        max(plan.num_units, 1),
        plan.num_ctas,
        plan.counter.data_ptr() if plan.dynamic else 0,
        plan.calls * (plan.num_units + plan.num_ctas) if plan.dynamic else 0,
        cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream),
    )
    plan.calls += 1
    if plan.merge_meta is not None:
        kern = _merge_kernel()
        kern[(plan.merge_meta.shape[0], plan.num_inst)](
            out,
            stats if stats is not None else part_ml,
            part_o,
            part_ml,
            plan.merge_meta,
            plan.merge_slots,
            cu_q,
            plan.max_pieces,
            H=heads,
            NI=plan.num_inst,
            DH=HEAD_DIM,
            MT=M_TILE,
            WRITE_STATS=stats is not None,
            num_warps=4,
        )
    return out
