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
#
# Portions of this file are derived from the CUTLASS CuTe DSL Blackwell FMHA example
# (examples/python/CuTeDSL/cute/blackwell/kernel/attention/fmha/fmha.py, CUTLASS v4.8.0):
#
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Paged FP8 context FMHA for sm_107 with several independent softmax streams per SMSP.

SGLang port (2026-12-09, SGLANG_PREFILL_FMK): vendored from TRT-LLM xiaow/tekit 7c8f4ad272
(muse_spark_open_816b_a42b_nvfp4__sm_107__tep/ops/attention/context_fmha_fmk_kernel.py). The only
change is the ``nhd_pool`` build: the pool is SGLang's token-major (NHD) KV buffer, rows of
``kv_heads x 64`` E4M3 per token, read as 32-token blocks ``(token 32, dim 64, (kv_head, block))``
with token stride ``kv_heads * 64``, head stride 64 and block stride ``32 * kv_heads * 64``. A box
index is still ``block * kv_heads + kv_head`` (colexicographic in the nested mode), so the load
warp, the table format and every other role are unchanged; block ``4 p + j`` of SGLang page-128
page ``p`` holds its keys ``32 j .. 32 j + 31``.


One rank's full-attention context call: ``total_q`` new query rows of ``batch`` requests packed
back to back (``cu_q``), ``num_heads`` query heads and ``num_kv_heads`` KV heads of width 64, E4M3
Q ``[total_q, heads, 64]``, E4M3 K / V in the paged pool ``[blocks, kv_heads, 32, 64]`` addressed
through a ``[batch, 2, width]`` block-index table (``table[b, 0, p]`` is the block holding keys
``32 p .. 32 p + 31`` of request ``b``, ``table[b, 1, p]`` the block of their values), BF16 O
``[total_q, heads, 64]``. Request ``b`` has ``kv_lens[b]`` keys; its query rows are its last
``q_len(b)`` positions, so row ``r`` sees keys ``0 .. kv_lens[b] - q_len(b) + r``.

Organisation. One CTA per SM runs ``num_inst`` query instances at once. Instance ``j`` is 128
query rows of one head with its own S (``tile_n`` columns) and O (64 columns) in TMEM and its own
softmax warpgroup; the instances of a CTA are the heads ``num_inst * hg + j`` of one KV group, so
every K / V tile in shared memory feeds all of them. With four instances, every SMSP holds four
independent softmax warps (one per instance), which keeps the MUFU pipe fed while any one of them
waits for its next S tile or for a TMEM load.

Work. The kernel executes an explicit list of work units, eight int32 each, ``(b, m, hg, t0, t1,
mode, slot, 0)``: request ``b``, query rows ``128 m .. 128 m + 127`` of the request, heads
``num_inst * hg + j``, key tiles ``[t0, t1)`` of ``tile_n`` keys. CTA ``k`` runs units
``cta_off[k] .. cta_off[k + 1] - 1`` in order (a host planner balances them and may cut a unit's
key range into several units). ``mode`` 0 writes BF16 O (and, if built with ``write_stats``, the
natural-log row max and the row sum, as the served kernel's softmax statistics); ``mode`` 1 writes
``scale_output * O / l`` in fp32 and ``(m * scale_log2, l)`` of every row to workspace slot ``slot`` for a merge
kernel. A cut never falls inside a unit's masked (diagonal) tiles, so every partial but the last
is mask-free.

Roles (warp ids): warps ``4 j .. 4 j + 3`` softmax of instance ``j`` (thread ``t`` of the
warpgroup owns TMEM lane / query row ``t``); warp ``4 num_inst`` MMA issue and TMEM allocation;
warp ``4 num_inst + 1`` TMA load; the last two warps idle (they complete the warpgroup that
lowers its register budget).

Ownership and progress (cuFlow record, per CTA; all waits are on this CTA's own barriers, every
role walks the same unit list in the same order with the same per-unit counts):

* Q ring (``3 num_inst`` slots of 128 x 64 B, ``q_full`` / ``q_empty``): the load warp fills the
  ``num_inst`` slots of a unit after ``q_empty``, the first unit's before its loop and unit
  ``u + 1``'s at the start of unit ``u``; the MMA warp reads them in every QK of the unit and
  releases them with a ``tcgen05.commit`` after the unit's last QK. Unit ``u + 1`` reuses the
  slots of unit ``u - 2``, which the MMA warp released before it took unit ``u - 1``'s K / V
  (the load warp's earlier copies), so the wait cannot block on the MMA warp's current unit.
* K / V ring (``kv_stage`` slots of ``tile_n`` x 64 B, ``kv_full`` / ``kv_empty``): per unit the
  load warp fills K(t0), then per tile t: V(t), K(t + 1) with one S stage, or K(t + 1), V(t) with
  two; each tile is ``tile_n / 32`` page boxes of 32 tokens (2 KiB) under one ``expect_tx``; a
  page past the request's last page gets a box index past the pool and is zero-filled by the TMA
  unit. The MMA warp consumes in the same order (K(t0) at the unit prologue). K(t) is released
  after the QK of every instance, V(t) after the P.V of every instance (commits).
* V rows past ``kv_lens[b]`` in a request's last tile may hold any bytes (an E4M3 NaN times P = 0
  is NaN in O): the MMA warp zeroes them in shared memory after that slot's ``kv_full`` and
  before its first P.V, then ``fence.proxy.async.shared::cta`` and a warp sync; the slot cannot be
  refilled before its ``kv_empty`` commit, which follows those P.Vs.
* TMEM: instance ``j`` owns ``s_stages * tile_n + 64`` columns from ``j * inst_cols``: S buffers
  ``0 .. s_stages - 1`` of ``tile_n`` columns, then O_j (64). Every S tile of a CTA has a running
  index n (the MMA warp and the softmax warps count the same tiles of the same units); tile n goes
  to buffer ``n % s_stages`` and its P_j (E4M3, ``tile_n / 4`` columns) is stored over the start
  of that buffer. The tcgen05 MMAs of one issuing thread execute in issue order (the in-place P of
  the CUTLASS example relies on the same). QK_j(n + s_stages) overwrites the buffer of P_j(n); it
  is issued after P.V_j(n) (one stage: right after it; two stages: in the next step, which the MMA
  warp reaches only after P.V_j(n)), so no S write overlaps a pending P read; P.V_j(n) is issued
  only after ``p_full[j]`` for P_j(n), which softmax ``j`` arrives after ``tcgen05.wait::st``.
  With two stages QK_j(n + 1) is issued before P.V_j(n) and computes while softmax ``j`` works
  on S_j(n).
* ``s_full[j, b]`` (MMA -> softmax ``j``, by ``tcgen05.commit``) / ``s_empty[j, b]`` (128
  arrivals): once per S tile of buffer b on both sides, parities from the running index. Softmax
  ``j`` arrives on ``s_empty`` once its TMEM loads of the tile completed; the MMA warp waits for it
  before the next QK into that buffer.
* ``p_full[j]`` (128 arrivals) / ``p_empty[j]`` (commit after P.V_j): ``t1 - t0`` uses per unit
  on both sides. Softmax ``j`` waits ``p_empty[j]`` at every step but a unit's first, for
  P.V_j of the previous step, before it may rescale O_j (P.V_j of this step is not issued before
  this step's ``p_full``), and once after a unit's last step (the drain) before its epilogue reads
  O_j. The next unit's first P.V_j (accumulate off) overwrites O_j only after ``p_full[j]`` of that
  unit's first P, which follows the epilogue's ``tcgen05.wait::ld``.
* TMEM (512 columns) is allocated by the MMA warp and freed by it after a named barrier that every
  softmax warp reaches after its last epilogue read; the last MMAs are P.Vs whose completion the
  softmax warps observed in their drains.
* Progress. The load warp waits only on empties released by the MMA warp; the MMA warp waits on
  ``q_full`` / ``kv_full`` (load warp), ``p_full[j]`` and ``s_empty[j, b]`` (softmax ``j``);
  softmax ``j`` waits on ``s_full[j, b]`` and ``p_empty[j]`` (MMA warp). The MMA warp's wait for
  P_j(n) is satisfiable: S_j(n) was committed before it (prologue or an earlier QK), and the
  softmax's ``p_empty`` waits are for P.Vs issued before (n - 1, or the unit's last). The MMA
  warp's ``s_empty`` wait before QK_j(n + s_stages) is for the load of S_j(n), which softmax ``j``
  performs before it arrives P_j(n). No cross-CTA wait exists (partials are merged by a separate
  launch).
* P in shared memory (``p_smem`` build, one S stage). P_j(t) goes to instance ``j``'s E4M3 buffer
  in shared memory (``M_TILE x tile_n``, 128-bit stores of its row by each softmax thread, then
  ``fence.proxy.async.shared::cta``) instead of over S_j, and P.V_j reads it as the A operand
  from shared memory. S_j is then free once softmax ``j`` has loaded it, so per key tile the MMA
  warp waits for V(t) and K(t + 1), issues QK_j(t + 1) for every instance after its
  ``s_empty_j`` (the load of S_j(t)), and then P.V_j(t) for every instance after its
  ``p_full[j]``. Softmax ``j`` writes P_j(t) only after ``p_empty[j]`` for P.V_j(t - 1) (the
  wait it already makes before rescaling O_j), and a unit's first P_j only after the previous
  unit's drain, so no P.V reads a buffer being rewritten. Same MMAs on the same operand values
  in the same order as the TMEM build.
* Programmatic dependent launch. Every warp executes ``griddepcontrol.wait`` before it reads any
  input; the MMA warp issues ``griddepcontrol.launch_dependents`` after its unit loop (a dependent
  grid's own wait returns only after this grid completed and its memory is visible).

Numerics (the ``exp_f16x2`` build differs as its parameter says): S = Q K^T in fp32 on the tensor
core; online softmax in log2 units with the running maximum raised on every increase; P = 2^(s *
scale_log2 - max * scale_log2 + 8) rounded to E4M3; the row sum of the fp32 P in registers; O
accumulated in fp32 on the tensor core and multiplied by ``scale_output / row_sum``. The scales are
read at run time from two device scalars, ``scale_log2`` and ``scale_output`` (the context
preprocess writes them: its BMM1 scale's second entry and its BMM2 scale), so a CUDA-graph replay
sees their current values."""

import math

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import OperandMajorMode
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

F8 = cutlass.Float8E4M3FN
BF16 = cutlass.BFloat16

#: Tokens per KV page, head width, query rows per instance.
PAGE = 32
D = 64
M_TILE = 128
#: int32 fields per work unit.
UNIT_FIELDS = 8
#: Page ids one load-warp lane holds per batch (one per lane).
IDS_PER_BATCH = 32
#: P = 2^(s - max + P_PRESCALE_LOG2) uses E4M3's range (max 448) with the maximum raised on every
#: increase: floor(log2(448)).
P_PRESCALE_LOG2 = 8.0
#: Diagnostic trace (``trace=True`` builds): int64 timestamps per work unit, then per-step cycle
#: counts of the first unit of CTA 0 (see ``PagedContextFmhaFmk``).
TRACE_FIELDS = 24
TRACE_STEPS = 64
TRACE_STEP_WORDS = 16 * TRACE_STEPS
#: Shared-memory slots of the fetched-unit ring (``dynamic``). The load warp runs at most four
#: units ahead of the MMA and softmax warps (three Q stages), so a slot is never overwritten
#: before both have read it.
SCHED_STAGES = 8


@dsl_user_op
def _cvt_f32x4_to_e4m3x4(a, b, c, d, *, loc=None, ip=None) -> Int32:
    """Four fp32 values rounded (satfinite) to E4M3 and packed into one 32-bit word, a lowest."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
            "{\n\t.reg .b16 lo, hi;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\t"
            "mov.b32 $0, {lo, hi};\n\t}\n",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _asm_i32(asm, constraints, args, loc, ip):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [x.ir_value(loc=loc, ip=ip) for x in args],
            asm,
            constraints,
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ex2_f16x2(a, b, *, loc=None, ip=None) -> Int32:
    """2^a and 2^b in fp16, packed into one word (a in the low half); a and b are rounded to fp16
    first (round to nearest)."""
    return _asm_i32(
        "{\n\t.reg .b32 h;\n\tcvt.rn.f16x2.f32 h, $2, $1;\n\tex2.approx.f16x2 $0, h;\n\t}\n",
        "=r,f,f",
        [Float32(a), Float32(b)],
        loc,
        ip,
    )


@dsl_user_op
def _cvt_f16x2x2_to_e4m3x4(lo, hi, *, loc=None, ip=None) -> Int32:
    """Two fp16x2 words rounded (satfinite) to E4M3 and packed into one word, lo's low half
    lowest."""
    return _asm_i32(
        "{\n\t.reg .b16 a, b;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 a, $1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f16x2 b, $2;\n\t"
        "mov.b32 $0, {a, b};\n\t}\n",
        "=r,r,r",
        [Int32(lo), Int32(hi)],
        loc,
        ip,
    )


@dsl_user_op
def _e4m3x2_lo_to_f16x2(w, *, loc=None, ip=None) -> Int32:
    """The two E4M3 bytes in the low half of ``w`` as fp16x2 (exact)."""
    return _asm_i32(
        "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $1;\n\tcvt.rn.f16x2.e4m3x2 $0, l;\n\t}\n",
        "=r,r",
        [Int32(w)],
        loc,
        ip,
    )


@dsl_user_op
def _e4m3x2_hi_to_f16x2(w, *, loc=None, ip=None) -> Int32:
    """The two E4M3 bytes in the high half of ``w`` as fp16x2 (exact)."""
    return _asm_i32(
        "{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, $1;\n\tcvt.rn.f16x2.e4m3x2 $0, h;\n\t}\n",
        "=r,r",
        [Int32(w)],
        loc,
        ip,
    )


@dsl_user_op
def _f16x2_round_e4m3(w, *, loc=None, ip=None) -> Int32:
    """Both fp16 halves of ``w`` rounded (nearest even) to 3 mantissa bits in integer ops: the E4M3
    value for normal E4M3 magnitudes (>= 2^-6), positive inputs only."""
    return _asm_i32(
        "{\n\t.reg .b32 t;\n\tshr.b32 t, $1, 7;\n\tand.b32 t, t, 0x00010001;\n\t"
        "add.u32 t, t, $1;\n\tadd.u32 t, t, 0x003F003F;\n\tand.b32 $0, t, 0xFF80FF80;\n\t}\n",
        "=r,r",
        [Int32(w)],
        loc,
        ip,
    )


@dsl_user_op
def _hadd2(a, b, *, loc=None, ip=None) -> Int32:
    """fp16x2 a + b (round to nearest)."""
    return _asm_i32("add.rn.f16x2 $0, $1, $2;", "=r,r,r", [Int32(a), Int32(b)], loc, ip)


@dsl_user_op
def _f16x2_sum_f32(a, *, loc=None, ip=None) -> Float32:
    """The two fp16 halves of a, converted to fp32 and added."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(a).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 l, h;\n\t.reg .f32 x, y;\n\tmov.b32 {l, h}, $1;\n\t"
            "cvt.f32.f16 x, l;\n\tcvt.f32.f16 y, h;\n\tadd.f32 $0, x, y;\n\t}\n",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _atom_add_u32(addr, val, *, loc=None, ip=None) -> Int32:
    """Atomic add of ``val`` to the global u32 at byte address ``addr``; returns the old value."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _hadd2_tree(words):
    """The fp16x2 sum of ``words`` (a power-of-two count) as a pairwise tree of ``_hadd2``.

    Plain Python at trace time (a static unroll), outside the DSL's control-flow rewrite."""
    while len(words) > 1:
        words = [_hadd2(words[k], words[k + 1]) for k in range(0, len(words), 2)]
    return words[0]


class PagedContextFmhaFmk:
    """Compiled per (heads, KV heads, instances, key tile, options); sizes and pointers are runtime
    arguments.

    :param num_heads: query heads of the rank.
    :param num_kv_heads: KV heads of the rank.
    :param num_inst: query instances per CTA (heads of one KV group run together); 2 or 4.
    :param tile_n: keys per tile (32, 64 or 128); ``num_inst * (s_stages * tile_n + 64) <= 512``
        TMEM columns.
    :param s_stages: S buffers per instance (1 or 2). With 2, QK_j(t + 1) is issued before P.V_j(t)
        and computes while softmax ``j`` works on S_j(t).
    :param kv_stage: K / V ring slots (one key tile of K or V each).
    :param p_smem: P_j in shared memory (one ``M_TILE x tile_n`` E4M3 buffer per instance)
        instead of over S_j in TMEM, with one S stage: the MMA warp then issues QK_j(t + 1) as
        soon as softmax ``j`` has read S_j(t) (``s_empty``), before P.V_j(t), so S_j(t + 1)
        computes while softmax ``j`` works on S_j(t). The same MMAs on the same operand values
        in the same order as the TMEM build, so the output is the same bitwise.
    :param exp_f16x2: the softmax exponent in fp16 pairs (``ex2.approx.f16x2``, two results per
        MUFU instruction, half the exp-unit work of the fp32 build): the fp32 ``s * scale - max``
        is rounded to fp16, 2^x is rounded from fp16 to E4M3 for P, and the row sum adds each
        tile's fp16 values in a pairwise fp16 tree, converted to fp32 per tile. Not bitwise
        equal to the fp32 build (fp16 arguments and results, fp16 tile sums).
    :param write_stats: mode-0 units also write the natural-log row max and the row sum.
    :param ablate_mufu: diagnostic build, wrong values: exp2 becomes a multiply (no MUFU), to time
        everything else.
    :param trace: diagnostic build: ``stats_ptr`` is an int64 buffer of ``num_units *
        TRACE_FIELDS + TRACE_STEP_WORDS`` words. Unit ``u`` gets ``%globaltimer`` values at
        ``u * TRACE_FIELDS + f``: f 0-3 MMA warp (unit start, Q ready, prologue QKs issued, unit
        loop done), f 4-7 load warp (unit start, Q copies issued, page ids read, last K / V copy
        issued), f 8 + j / 12 + j / 16 + j / 20 + j softmax ``j`` row 0 (unit start, unmasked
        steps done, masked steps done, epilogue done). The first unit of CTA 0 also gets
        ``%clock64`` per step ``s < TRACE_STEPS`` at ``num_units * TRACE_FIELDS + (4 g + j) *
        TRACE_STEPS + s``: g 0 softmax ``j`` S ready, g 1 softmax ``j`` P arrived, g 2 MMA saw
        P_j, g 3 MMA committed S_j.
    :param dynamic: units are fetched at run time from a global counter (one atomic per unit,
        by the load warp, published to the MMA and softmax warps through a shared-memory ring of
        ``SCHED_STAGES`` slots) instead of per-CTA ranges: a CTA that starts late (its SM held by
        another kernel at launch) takes fewer units instead of delaying the call. Units are taken
        in list order; ``cta_off`` is unused. The counter (``counter_addr``) counts across calls:
        a call takes exactly ``num_units + num_ctas`` values (each CTA's last fetch is past the
        end) starting at ``fetch_base``. Not with ``trace``.
    """

    arch_str = "sm_107"

    def __init__(
        self,
        num_heads: int = 32,
        num_kv_heads: int = 4,
        *,
        num_inst: int = 4,
        tile_n: int = 64,
        kv_stage: int = 12,
        s_stages: int = 1,
        write_stats: bool = False,
        ablate_mufu: bool = False,
        trace: bool = False,
        p_smem: bool = False,
        exp_f16x2: bool = False,
        nhd_pool: bool = False,
        dynamic: bool = False,
        window_left: int = -1,
        lazy_tau: float = 0.0,
        p_prescale: float = P_PRESCALE_LOG2,
        ablate_rescale: bool = False,
        ablate_mask: bool = False,
        mask_or: bool = False,
        mask_fast: bool = False,
        one_sided: bool = False,
        sum_quant: int = 0,
        reverse: bool = False,
        skip_zero: bool = False,
    ):
        assert num_heads % num_kv_heads == 0
        # PSWA2: row sum from the P the MMA reads (1: E4M3 decoded back to fp16; 2: fp16 exps rounded
        # to E4M3's 3 mantissa bits in integer ops), so O / row_sum uses one set of weights.
        # 3: as 1, but the decode and the sum run after P is handed to the MMA (bitwise-equal to 1).
        assert sum_quant in (0, 1, 2, 3) and (sum_quant == 0 or exp_f16x2)
        self.sum_quant = sum_quant
        # PSWA2: key tiles of a unit newest first (diagonal tile first), so the row maximum is usually met
        # early and later tiles need no rescale; same arithmetic per tile, another summation order.
        assert not (reverse and (trace or p_smem or s_stages != 1))
        self.reverse = reverse
        # PSWA2: a warp whose every row has (tile max - stabiliser) * scale + prescale < -10.5 (log2) gets
        # P = 0 from E4M3 anyway (2^-10.5 rounds to 0); it skips the exponentials and the sum (bitwise-equal).
        assert not skip_zero or (sum_quant == 3 and exp_f16x2)
        self.skip_zero = skip_zero
        assert not mask_fast or (window_left >= 0 and mask_or), "mask_fast is a window build path"
        self.mask_fast = mask_fast
        # Left-edge tiles (below first_masked) hold no key past any row's diagonal, and with a
        # window >= M_TILE + tile_n diagonal tiles hold no key below any row's lower bound.
        self.one_sided = mask_fast and one_sided and window_left >= M_TILE + tile_n
        self.ablate_mask = ablate_mask
        self.mask_or = mask_or
        assert lazy_tau >= 0 and p_prescale + lazy_tau <= 8.8, "P must stay below E4M3's 448"
        self.lazy_tau = lazy_tau
        self.p_prescale = p_prescale
        self.ablate_rescale = ablate_rescale
        assert (num_heads // num_kv_heads) % num_inst == 0, "instances must share one KV head"
        assert num_inst in (1, 2, 4) and tile_n in (32, 64, 128) and s_stages in (1, 2)
        assert num_inst * (s_stages * tile_n + D) <= 512, "TMEM columns"
        assert not (trace and write_stats), "the trace build uses the stats buffer"
        assert not (p_smem and s_stages != 1), "P in shared memory frees S after its load"
        assert not (exp_f16x2 and ablate_mufu), "the ablation replaces the fp32 exponent"
        assert not (dynamic and trace), "the trace indexes units by CTA range"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.h_r = num_heads // num_kv_heads
        self.ni = num_inst
        self.tile_n = tile_n
        self.pages_per_tile = tile_n // PAGE
        self.tiles_per_batch = IDS_PER_BATCH // self.pages_per_tile
        self.slot_words = tile_n * D // 4
        self.row_words = D // 4
        self.kv_stage = kv_stage
        self.s_stages = s_stages
        self.q_stage = 3 * num_inst
        self.write_stats = write_stats
        self.ablate_mufu = ablate_mufu
        self.trace = trace
        self.p_smem = p_smem
        self.exp_f16x2 = exp_f16x2
        self.nhd_pool = nhd_pool
        self.dynamic = dynamic
        # PSWA: sliding window (compile-time). Row at position p keeps keys
        # p - window_left .. p; -1 = plain causal (this build is then unchanged).
        self.window_left = window_left
        self.qk_mma_tiler = (M_TILE, tile_n, D)
        self.pv_mma_tiler = (M_TILE, D, tile_n)
        self.inst_cols = s_stages * tile_n + D

        self.mma_warp_id = 4 * num_inst
        self.load_warp_id = 4 * num_inst + 1
        self.num_warps = 4 * num_inst + 4
        self.threads_per_cta = 32 * self.num_warps
        launch_regs = min(256, (65536 // self.threads_per_cta) // 8 * 8)
        self.num_regs_other = 32
        softmax_regs = (launch_regs * self.threads_per_cta - 128 * self.num_regs_other) // (
            128 * num_inst
        )
        self.num_regs_softmax = min(248, softmax_regs // 8 * 8)
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=32 * (4 * num_inst + 1)
        )
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * (4 * num_inst + 1)
        )
        self.buffer_align_bytes = 1024

    # ------------------------------------------------------------------ host side
    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        pool_ptr: cute.Pointer,
        table_ptr: cute.Pointer,
        cu_q_ptr: cute.Pointer,
        kv_lens_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        units_ptr: cute.Pointer,
        cta_off_ptr: cute.Pointer,
        part_o_ptr: cute.Pointer,
        part_ml_ptr: cute.Pointer,
        stats_ptr: cute.Pointer,
        scale_qk_ptr: cute.Pointer,
        scale_o_ptr: cute.Pointer,
        total_q: Int32,
        batch: Int32,
        num_blocks: Int32,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        num_units: Int32,
        num_ctas: Int32,
        counter_addr: Int64,
        fetch_base: Int32,
        stream,
    ):
        h_q, h_k = self.num_heads, self.num_kv_heads
        q = cute.make_tensor(q_ptr, cute.make_layout((total_q, D, h_q), stride=(h_q * D, 1, D)))
        o = cute.make_tensor(o_ptr, cute.make_layout((total_q, D, h_q), stride=(h_q * D, 1, D)))
        # The pool as boxes of one page of one KV head: (token 32, dim 64, box).
        if cutlass.const_expr(self.nhd_pool):
            # SGLang token-major pool: box (kv_head, block) is 32 rows of 64 B, row stride
            # h_k * 64; ``num_blocks`` counts 32-token blocks.
            kv_boxes = cute.make_tensor(
                pool_ptr,
                cute.make_layout(
                    (PAGE, D, (h_k, num_blocks)), stride=(h_k * D, 1, (D, PAGE * h_k * D))
                ),
            )
        else:
            kv_boxes = cute.make_tensor(
                pool_ptr, cute.make_layout((PAGE, D, h_k * num_blocks), stride=(D, 1, PAGE * D))
            )
        table = cute.make_tensor(table_ptr, cute.make_layout(batch * table_stride_b))
        cu_q = cute.make_tensor(cu_q_ptr, cute.make_layout(batch + 1))
        kv_lens = cute.make_tensor(kv_lens_ptr, cute.make_layout(batch))
        units = cute.make_tensor(units_ptr, cute.make_layout(num_units * UNIT_FIELDS))
        cta_off = cute.make_tensor(cta_off_ptr, cute.make_layout(num_ctas + 1))
        scale_qk = cute.make_tensor(scale_qk_ptr, cute.make_layout(1))
        scale_o = cute.make_tensor(scale_o_ptr, cute.make_layout(1))

        cta_group = tcgen05.CtaGroup.ONE
        K = OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, K, Float32, cta_group, self.qk_mma_tiler[:2]
        )
        pv_tiled_mma = self.fresh_pv_mma()
        # The K operand of one page (N = 32): the shape of one TMA box in shared memory.
        qk_box_mma = sm100_utils.make_trivial_tiled_mma(
            F8, F8, K, K, Float32, cta_group, (M_TILE, PAGE)
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (qk_tiled_mma.thr_id.shape,)
        )

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.qk_mma_tiler, F8, self.q_stage
        )
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, F8, self.kv_stage
        )
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, F8, 1
        )
        # P_j buffers in shared memory (``p_smem``): one stage per instance.
        p_smem_layout_staged = p_tmem_layout_staged
        if cutlass.const_expr(self.p_smem):
            p_smem_layout_staged = sm100_utils.make_smem_layout_a(
                pv_tiled_mma, self.pv_mma_tiler, F8, self.ni
            )
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, F8, self.kv_stage
        )
        box_shape = cute.dice((M_TILE, PAGE, D), (None, 1, 1))
        box_shape = qk_box_mma.partition_shape_B(box_shape)
        box_atom = sm100_utils.make_smem_layout_atom(sm100_utils.SmemLayoutAtomKind.K_SW64, F8)
        box_smem_layout_staged = tcgen05.tile_to_mma_shape(
            box_atom, cute.append(box_shape, self.pages_per_tile * self.kv_stage), order=(1, 2, 3)
        )

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, q, q_smem_layout, self.qk_mma_tiler, qk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )  # fmt: skip
        box_smem_layout = cute.select(box_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_kv, tma_tensor_kv = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, kv_boxes, box_smem_layout, (M_TILE, PAGE, D), qk_box_mma,
            self.cluster_layout_vmnk.shape,
        )  # fmt: skip
        self.q_bytes = cute.size_in_bytes(F8, q_smem_layout)
        self.kv_bytes = self.pages_per_tile * cute.size_in_bytes(F8, box_smem_layout)

        ni = self.ni

        if cutlass.const_expr(self.p_smem):

            @cute.struct
            class SharedStorageP:
                q_full: cute.struct.MemRange[Int64, self.q_stage]
                q_empty: cute.struct.MemRange[Int64, self.q_stage]
                kv_full: cute.struct.MemRange[Int64, self.kv_stage]
                kv_empty: cute.struct.MemRange[Int64, self.kv_stage]
                s_full: cute.struct.MemRange[Int64, ni * self.s_stages]
                s_empty: cute.struct.MemRange[Int64, ni * self.s_stages]
                p_full: cute.struct.MemRange[Int64, ni]
                p_empty: cute.struct.MemRange[Int64, ni]
                sched_full: cute.struct.MemRange[Int64, SCHED_STAGES]
                sched: cute.struct.MemRange[Int32, SCHED_STAGES]
                tmem_holding_buf: Int32
                sQ: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(q_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(k_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sP: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(p_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorageP
        else:

            @cute.struct
            class SharedStorage:
                q_full: cute.struct.MemRange[Int64, self.q_stage]
                q_empty: cute.struct.MemRange[Int64, self.q_stage]
                kv_full: cute.struct.MemRange[Int64, self.kv_stage]
                kv_empty: cute.struct.MemRange[Int64, self.kv_stage]
                s_full: cute.struct.MemRange[Int64, ni * self.s_stages]
                s_empty: cute.struct.MemRange[Int64, ni * self.s_stages]
                p_full: cute.struct.MemRange[Int64, ni]
                p_empty: cute.struct.MemRange[Int64, ni]
                sched_full: cute.struct.MemRange[Int64, SCHED_STAGES]
                sched: cute.struct.MemRange[Int32, SCHED_STAGES]
                tmem_holding_buf: Int32
                sQ: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(q_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]
                sK: cute.struct.Align[
                    cute.struct.MemRange[F8, cute.cosize(k_smem_layout_staged)],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorage

        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            qk_box_mma,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_kv,
            tma_tensor_kv,
            o,
            table,
            cu_q,
            kv_lens,
            units,
            cta_off,
            part_o_ptr,
            part_ml_ptr,
            stats_ptr,
            scale_qk,
            scale_o,
            table_stride_b,
            table_stride_kv,
            counter_addr,
            fetch_base,
            q_smem_layout_staged,
            k_smem_layout_staged,
            p_tmem_layout_staged,
            v_smem_layout_staged,
            box_smem_layout_staged,
            p_smem_layout_staged,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    # ------------------------------------------------------------------ device side
    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        qk_box_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        tma_atom_kv: cute.CopyAtom,
        mKV: cute.Tensor,
        mO: cute.Tensor,
        table: cute.Tensor,
        cu_q: cute.Tensor,
        kv_lens: cute.Tensor,
        units: cute.Tensor,
        cta_off: cute.Tensor,
        part_o_ptr: cute.Pointer,
        part_ml_ptr: cute.Pointer,
        stats_ptr: cute.Pointer,
        scale_qk: cute.Tensor,
        scale_o: cute.Tensor,
        table_stride_b: Int32,
        table_stride_kv: Int32,
        counter_addr: Int64,
        fetch_base: Int32,
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        p_tmem_layout_staged: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
        box_smem_layout_staged: cute.ComposedLayout,
        p_smem_layout_staged: cute.ComposedLayout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        ni = self.ni

        if warp_idx == self.load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_kv)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        q_full = storage.q_full.data_ptr()
        q_empty = storage.q_empty.data_ptr()
        kv_full = storage.kv_full.data_ptr()
        kv_empty = storage.kv_empty.data_ptr()
        s_full = storage.s_full.data_ptr()
        s_empty = storage.s_empty.data_ptr()
        p_full = storage.p_full.data_ptr()
        p_empty = storage.p_empty.data_ptr()
        sched_full = storage.sched_full.data_ptr()
        sched = cute.make_tensor(storage.sched.data_ptr(), cute.make_layout(SCHED_STAGES))
        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.q_stage):
                    cute.arch.mbarrier_init(q_full + i, 1)
                    cute.arch.mbarrier_init(q_empty + i, 1)
                for i in cutlass.range_constexpr(self.kv_stage):
                    cute.arch.mbarrier_init(kv_full + i, 1)
                    cute.arch.mbarrier_init(kv_empty + i, 1)
                for i in cutlass.range_constexpr(ni * self.s_stages):
                    cute.arch.mbarrier_init(s_full + i, 1)
                    cute.arch.mbarrier_init(s_empty + i, 128)
                for i in cutlass.range_constexpr(ni):
                    cute.arch.mbarrier_init(p_full + i, 128)
                    cute.arch.mbarrier_init(p_empty + i, 1)
                if cutlass.const_expr(self.dynamic):
                    for i in cutlass.range_constexpr(SCHED_STAGES):
                        cute.arch.mbarrier_init(sched_full + i, 1)
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            arch=self.arch_str,
        )
        pipeline_init_arrive(is_relaxed=True)

        sQ = storage.sQ.get_tensor(q_smem_layout_staged.outer, swizzle=q_smem_layout_staged.inner)
        sK = storage.sK.get_tensor(k_smem_layout_staged.outer, swizzle=k_smem_layout_staged.inner)
        # V and the page boxes are views of the same ring bytes (see the module docstring).
        sV = storage.sK.get_tensor(v_smem_layout_staged.outer, swizzle=v_smem_layout_staged.inner)
        sBox = storage.sK.get_tensor(
            box_smem_layout_staged.outer, swizzle=box_smem_layout_staged.inner
        )
        sP = None
        if cutlass.const_expr(self.p_smem):
            sP = storage.sP.get_tensor(
                p_smem_layout_staged.outer, swizzle=p_smem_layout_staged.inner
            )
        ring_words = cute.make_tensor(
            cute.recast_ptr(storage.sK.data_ptr(), dtype=Int32),
            cute.make_layout(self.kv_stage * self.slot_words),
        )

        qk_thr_mma = qk_tiled_mma.get_slice(0)
        pv_thr_mma = pv_tiled_mma.get_slice(0)
        tSrQ = qk_thr_mma.make_fragment_A(sQ)
        tSrK = qk_thr_mma.make_fragment_B(sK)
        tOrV = pv_thr_mma.make_fragment_B(sV)
        gBox = cute.flat_divide(mKV, (PAGE, D))
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_kv,
            0,
            cute.make_layout(1),
            cute.group_modes(sBox, 0, 3),
            cute.group_modes(qk_box_mma.get_slice(0).partition_B(gBox), 0, 3),
        )

        # Every role reads the unit list, cu_q / kv_lens (and the load warp Q, the table and the
        # pool) from here on, so every warp waits for the grids this launch depends on.
        cute.arch.griddepcontrol_wait()
        pipeline_init_wait()

        # Units u_begin, then the next ones while u < u_stop: this CTA's range, or (dynamic) the
        # unit indices the load warp fetches, in fetch order, until one is past the list.
        u_begin = Int32(0)
        u_stop = cute.size(units) // UNIT_FIELDS
        if cutlass.const_expr(not self.dynamic):
            u_begin = cta_off[bidx]
            u_stop = cta_off[bidx + 1]
        sched_ring = (sched, sched_full, counter_addr, fetch_base)
        trace = None
        step_base = Int32(0)
        if cutlass.const_expr(self.trace):
            step_base = cute.size(units) // UNIT_FIELDS * TRACE_FIELDS
            trace = cute.make_tensor(
                cute.recast_ptr(stats_ptr, dtype=Int64),
                cute.make_layout(step_base + TRACE_STEP_WORDS),
            )

        # //////////////////////////////////////////////////////////////// IDLE
        if warp_idx >= self.load_warp_id + 1:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

        # //////////////////////////////////////////////////////////////// LOAD
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            lane = cute.arch.lane_idx()
            oob_box = cute.size(mKV, mode=[2])
            tpb = self.tiles_per_batch
            q_base = Int32(0)
            q_ph = Int32(1)
            kv_idx = Int32(0)
            kv_ph = Int32(1)
            q_ring = (tma_atom_q, mQ, sQ, qk_thr_mma, units, cu_q, q_full, q_empty)
            fetch_i = Int32(0)
            u = u_begin
            if cutlass.const_expr(self.dynamic):
                u = self.fetch_unit(sched_ring, lane, fetch_i)
            if u < u_stop:
                q_base, q_ph = self.load_q(q_ring, u, q_base, q_ph)
            while u < u_stop:
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 4] = cute.arch.globaltimer()
                b = units[u * UNIT_FIELDS + 0]
                hg = units[u * UNIT_FIELDS + 2]
                t0 = units[u * UNIT_FIELDS + 3]
                t1 = units[u * UNIT_FIELDS + 4]
                kv_len = kv_lens[b]
                num_pages = (kv_len + PAGE - 1) // PAGE
                kvh = (hg * ni) // self.h_r
                # Q of the next unit (this unit's was issued one unit earlier).
                u_next = u + 1
                fetch_i += 1
                if cutlass.const_expr(self.dynamic):
                    u_next = self.fetch_unit(sched_ring, lane, fetch_i)
                if u_next < u_stop:
                    q_base, q_ph = self.load_q(q_ring, u_next, q_base, q_ph)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 5] = cute.arch.globaltimer()
                # Page ids of key tiles [tpb * bj, tpb * (bj + 1)): one K id and one V id per lane;
                # the next batch is read one batch ahead of its use.
                bj = t0 // tpb
                kid, vid = self.load_page_ids(
                    table, b, bj, num_pages, lane, table_stride_b, table_stride_kv
                )
                kid_n, vid_n = self.load_page_ids(
                    table, b, bj + 1, num_pages, lane, table_stride_b, table_stride_kv
                )
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        # (the ids enter the value so the stamp follows the loads)
                        trace[u * TRACE_FIELDS + 6] = (
                            Int64(kid + kid_n) * Int64(0) + cute.arch.globaltimer()
                        )
                kv_ring = (tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty)
                if cutlass.const_expr(self.reverse):
                    # Tiles t1 - 1 down to t0: K(t1 - 1), then per tile x: V(x), K(x - 1).
                    bj = (t1 - 1) // tpb
                    kid, vid = self.load_page_ids(
                        table, b, bj, num_pages, lane, table_stride_b, table_stride_kv
                    )
                    kid_n, vid_n = self.load_page_ids(
                        table, b, cutlass.max(bj - 1, 0), num_pages, lane, table_stride_b,
                        table_stride_kv,
                    )
                    kv_idx, kv_ph = self.load_tile(kv_ring, kid, t1 - 1, kv_idx, kv_ph)
                    for k in cutlass.range(0, t1 - t0, 1, unroll=1):
                        x = t1 - 1 - k
                        if x // tpb != bj:
                            bj = x // tpb
                            kid = kid_n
                            vid = vid_n
                            kid_n, vid_n = self.load_page_ids(
                                table, b, cutlass.max(bj - 1, 0), num_pages, lane,
                                table_stride_b, table_stride_kv,
                            )
                        kv_idx, kv_ph = self.load_tile(kv_ring, vid, x, kv_idx, kv_ph)
                        if k + 1 < t1 - t0:
                            kid_next = cutlass.select_((x - 1) // tpb == bj, kid, kid_n)
                            kv_idx, kv_ph = self.load_tile(kv_ring, kid_next, x - 1, kv_idx, kv_ph)
                else:
                    # K(t0), then per tile t: V(t), K(t + 1) (one S stage) or K(t + 1), V(t) (two).
                    kv_idx, kv_ph = self.load_tile(kv_ring, kid, t0, kv_idx, kv_ph)
                for t in cutlass.range(t0, t1 if not self.reverse else t0, 1, unroll=1):
                    if t // tpb != bj:
                        bj = t // tpb
                        kid = kid_n
                        vid = vid_n
                        kid_n, vid_n = self.load_page_ids(
                            table, b, bj + 1, num_pages, lane, table_stride_b, table_stride_kv
                        )
                    kid_next = cutlass.select_((t + 1) // tpb == bj, kid, kid_n)
                    if cutlass.const_expr(self.s_stages == 2):
                        if t + 1 < t1:
                            kv_idx, kv_ph = self.load_tile(kv_ring, kid_next, t + 1, kv_idx, kv_ph)
                        kv_idx, kv_ph = self.load_tile(kv_ring, vid, t, kv_idx, kv_ph)
                    else:
                        kv_idx, kv_ph = self.load_tile(kv_ring, vid, t, kv_idx, kv_ph)
                        if t + 1 < t1:
                            kv_idx, kv_ph = self.load_tile(kv_ring, kid_next, t + 1, kv_idx, kv_ph)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 7] = cute.arch.globaltimer()
                u = u_next

        # //////////////////////////////////////////////////////////////// MMA
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tmem.allocate(512)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tStS, tOtO, tOrP = self.make_tmem_tensors(
                qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr
            )
            tOrPs = None
            if cutlass.const_expr(self.p_smem):
                tOrPs = pv_thr_mma.make_fragment_A(sP)
            lane = cute.arch.lane_idx()
            q_base = Int32(0)
            q_ph = Int32(0)
            kv_idx = Int32(0)
            kv_ph = Int32(0)
            p_ph = Int32(0)
            # S tiles of this CTA's earlier units (the softmax warps count the same).
            n0 = Int32(0)
            fetch_i = Int32(0)
            u = u_begin
            if cutlass.const_expr(self.dynamic):
                u = self.sched_read(sched_ring, fetch_i)
            while u < u_stop:
                rec = (bidx == 0) & (fetch_i == 0)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 0] = cute.arch.globaltimer()
                b = units[u * UNIT_FIELDS + 0]
                t0 = units[u * UNIT_FIELDS + 3]
                t1 = units[u * UNIT_FIELDS + 4]
                kv_len = kv_lens[b]
                last_tile = (kv_len - 1) // self.tile_n
                for j in cutlass.range_constexpr(ni):
                    cute.arch.mbarrier_wait(q_full + q_base + j, q_ph)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 1] = cute.arch.globaltimer()
                # Prologue: S_j(t0) for every instance.
                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                k_slot = kv_idx
                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                for j in cutlass.range_constexpr(ni):
                    self.issue_qk(qk_tiled_mma, tStS[j], tSrQ[None, None, None, q_base + j],
                                  tSrK[None, None, None, k_slot], s_full, s_empty, j, n0)  # fmt: skip
                self.commit(kv_empty + k_slot)
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 2] = cute.arch.globaltimer()
                for t in cutlass.range(t0, t1, 1, unroll=1):
                    n = n0 + t - t0
                    has_next = t + 1 < t1
                    k_slot = kv_idx
                    v_slot = kv_idx
                    if cutlass.const_expr(self.p_smem):
                        self.mma_step_p_smem(
                            (qk_tiled_mma, pv_tiled_mma, tStS, tOtO, tSrQ, tSrK, tOrV, tOrPs),
                            (kv_full, kv_empty, s_full, s_empty, p_full, p_empty),
                            (t, t0, n, has_next, last_tile, kv_len, q_base, kv_idx, kv_ph, p_ph),
                            ring_words, lane, (trace, step_base, rec),
                        )  # fmt: skip
                        kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        if has_next:
                            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        p_ph ^= 1
                    else:
                        if cutlass.const_expr(self.s_stages == 2):
                            if has_next:
                                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                            v_slot = kv_idx
                            cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        else:
                            cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                            kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                            k_slot = kv_idx
                            if has_next:
                                cute.arch.mbarrier_wait(kv_full + kv_idx, kv_ph)
                                kv_idx, kv_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
                        x = t
                        if cutlass.const_expr(self.reverse):
                            x = t1 - 1 - (t - t0)
                        if x == last_tile:
                            # Zero the V rows past the request's last key (any bytes, see the record).
                            rows_valid = kv_len - x * self.tile_n
                            if rows_valid < self.tile_n:
                                n_words = (self.tile_n - rows_valid) * self.row_words
                                base = v_slot * self.slot_words + rows_valid * self.row_words
                                for w in cutlass.range(lane, n_words, 32, unroll=1):
                                    ring_words[base + w] = Int32(0)
                                cute.arch.fence_proxy("async.shared", space="cta")
                                cute.arch.sync_warp()
                        for j in cutlass.range_constexpr(ni):
                            if cutlass.const_expr(self.s_stages == 2):
                                if has_next:
                                    self.issue_qk(qk_tiled_mma, tStS[j],
                                                  tSrQ[None, None, None, q_base + j],
                                                  tSrK[None, None, None, k_slot],
                                                  s_full, s_empty, j, n + 1)  # fmt: skip
                            cute.arch.mbarrier_wait(p_full + j, p_ph)
                            if cutlass.const_expr(self.trace):
                                if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                                    trace[step_base + (8 + j) * TRACE_STEPS + t - t0] = (
                                        cute.arch.clock64()
                                    )
                            self.issue_pv(pv_tiled_mma, tOtO[j], tOrP[j],
                                          tOrV[None, None, None, v_slot], t > t0, n)  # fmt: skip
                            self.commit(p_empty + j)
                            if cutlass.const_expr(self.s_stages == 1):
                                if has_next:
                                    self.issue_qk(qk_tiled_mma, tStS[j],
                                                  tSrQ[None, None, None, q_base + j],
                                                  tSrK[None, None, None, k_slot],
                                                  s_full, s_empty, j, n + 1)  # fmt: skip
                            if cutlass.const_expr(self.trace):
                                if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                                    trace[step_base + (12 + j) * TRACE_STEPS + t - t0] = (
                                        cute.arch.clock64()
                                    )
                        p_ph ^= 1
                        self.commit(kv_empty + v_slot)
                        if has_next:
                            self.commit(kv_empty + k_slot)
                n0 += t1 - t0
                if cutlass.const_expr(self.trace):
                    if lane == 0:
                        trace[u * TRACE_FIELDS + 3] = cute.arch.globaltimer()
                for j in cutlass.range_constexpr(ni):
                    self.commit(q_empty + q_base + j)
                q_base += ni
                if q_base == self.q_stage:
                    q_base = Int32(0)
                    q_ph ^= 1
                fetch_i += 1
                if cutlass.const_expr(self.dynamic):
                    u = self.sched_read(sched_ring, fetch_i)
                else:
                    u = u + 1
            cute.arch.griddepcontrol_launch_dependents()
            tmem.relinquish_alloc_permit()
            self.tmem_dealloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        # //////////////////////////////////////////////////////////////// SOFTMAX
        if warp_idx < self.mma_warp_id:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            self.softmax(
                warp_idx // 4,
                tidx % 128,
                tmem_ptr,
                qk_thr_mma,
                pv_thr_mma,
                (s_full, s_empty, p_full, p_empty, sP),
                (units, u_begin, u_stop, sched_ring, cu_q, kv_lens, mO, part_o_ptr, part_ml_ptr,
                 stats_ptr),
                (scale_qk, scale_o),
                (trace, step_base, bidx),
            )
            self.tmem_dealloc_barrier.arrive()
        return

    # ------------------------------------------------------------------ helpers
    @cute.jit
    def fetch_unit(self, sched_ring, lane, i):
        """Load warp (``dynamic``): take the next unit index from the global counter and publish
        it as fetch ``i`` in the ring; returns it (past the list: this CTA's units are done)."""
        sched, sched_full, counter_addr, fetch_base = sched_ring
        u = Int32(0)
        if lane == 0:
            u = _atom_add_u32(counter_addr, Int32(1)) - fetch_base
        u = cute.arch.shuffle_sync(u, 0)
        if lane == 0:
            sched[i % SCHED_STAGES] = u
            cute.arch.mbarrier_arrive(sched_full + i % SCHED_STAGES)
        return u

    @cute.jit
    def sched_read(self, sched_ring, i):
        """MMA / softmax warps (``dynamic``): the unit index of fetch ``i``."""
        sched, sched_full, counter_addr, fetch_base = sched_ring
        cute.arch.mbarrier_wait(sched_full + i % SCHED_STAGES, (i // SCHED_STAGES) % 2)
        return sched[i % SCHED_STAGES]

    @cute.jit
    def ring_advance(self, idx, ph, stages: int):
        idx += 1
        if idx == stages:
            idx = Int32(0)
            ph ^= 1
        return idx, ph

    @cute.jit
    def commit(self, mbar_ptr):
        with cute.arch.elect_one():
            tcgen05.commit(mbar_ptr)

    @cute.jit
    def load_q(self, q_ring, u, q_base, q_ph):
        """Copy the Q tiles of unit ``u`` (one per instance) into Q slots ``q_base ..``."""
        tma_atom_q, mQ, sQ, qk_thr_mma, units, cu_q, q_full, q_empty = q_ring
        ni = self.ni
        b = units[u * UNIT_FIELDS + 0]
        m = units[u * UNIT_FIELDS + 1]
        hg = units[u * UNIT_FIELDS + 2]
        q0 = cu_q[b]
        mQ_ = cute.domain_offset((q0 + m * M_TILE, 0, 0), mQ)
        gQ = cute.flat_divide(mQ_, (M_TILE, D))
        tSgQ = qk_thr_mma.partition_A(gQ)
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_atom_q,
            0,
            cute.make_layout(1),
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(tSgQ, 0, 3),
        )
        for j in cutlass.range_constexpr(ni):
            cute.arch.mbarrier_wait(q_empty + q_base + j, q_ph)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(q_full + q_base + j, self.q_bytes)
            cute.copy(
                tma_atom_q,
                tQgQ[None, 0, 0, hg * ni + j],
                tQsQ[None, q_base + j],
                tma_bar_ptr=q_full + q_base + j,
            )
        q_base += ni
        if q_base == self.q_stage:
            q_base = Int32(0)
            q_ph ^= 1
        return q_base, q_ph

    @cute.jit
    def load_tile(self, kv_ring, ids, x, kv_idx, kv_ph):
        """Copy key tile ``x`` (K or V, by ``ids``) of the unit into ring slot ``kv_idx``."""
        tma_atom_kv, tBgB, tBsB, kvh, oob_box, kv_full, kv_empty = kv_ring
        cute.arch.mbarrier_wait(kv_empty + kv_idx, kv_ph)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(kv_full + kv_idx, self.kv_bytes)
        for p in cutlass.range_constexpr(self.pages_per_tile):
            pid = cute.arch.shuffle_sync(ids, (x % self.tiles_per_batch) * self.pages_per_tile + p)
            box = cutlass.select_(pid >= 0, pid * self.num_kv_heads + kvh, oob_box)
            cute.copy(
                tma_atom_kv,
                tBgB[None, 0, 0, box],
                tBsB[None, kv_idx * self.pages_per_tile + p],
                tma_bar_ptr=kv_full + kv_idx,
            )
        return self.ring_advance(kv_idx, kv_ph, self.kv_stage)

    @cute.jit
    def issue_qk(self, tiled_mma, tStS_j, tSrQ, tSrK, s_full, s_empty, j: cutlass.Constexpr, n):
        """S tile ``n`` of instance ``j`` into its S buffer ``n % s_stages``, once softmax ``j``
        has read that buffer's previous tile; commits ``s_full``."""
        sb = n % self.s_stages
        idx = j * self.s_stages + sb
        cute.arch.mbarrier_wait(s_empty + idx, ((n // self.s_stages) & 1) ^ 1)
        tS = cute.make_tensor(tStS_j.iterator + sb * self.tile_n, tStS_j.layout)
        self.gemm_qk(tiled_mma, tS, tSrQ, tSrK)
        self.commit(s_full + idx)

    @cute.jit
    def issue_pv(self, tiled_mma, tOtO_j, tOrP_j, tOrV, accumulate, n):
        """O_j (+)= P_j(n) V, P_j(n) in S buffer ``n % s_stages``."""
        if cutlass.const_expr(self.s_stages == 2):
            if n % 2 == 0:
                self.gemm_pv(tiled_mma, tOtO_j, tOrP_j[0], tOrV, accumulate)
            else:
                self.gemm_pv(tiled_mma, tOtO_j, tOrP_j[1], tOrV, accumulate)
        else:
            self.gemm_pv(tiled_mma, tOtO_j, tOrP_j[0], tOrV, accumulate)

    @cute.jit
    def mma_step_p_smem(self, mmas, bars, step, ring_words, lane, tr):
        """One key tile ``t`` of the MMA warp in the ``p_smem`` build: wait V(t) and K(t + 1),
        issue QK_j(t + 1) for every instance once softmax ``j`` has read S_j(t), then P.V_j(t)
        once P_j(t) is in shared memory; release the K / V slots. The caller advances the ring
        (V(t), then K(t + 1) when there is one) and the P parity."""
        qk_tiled_mma, pv_tiled_mma, tStS, tOtO, tSrQ, tSrK, tOrV, tOrPs = mmas
        kv_full, kv_empty, s_full, s_empty, p_full, p_empty = bars
        t, t0, n, has_next, last_tile, kv_len, q_base, kv_idx, kv_ph, p_ph = step
        trace, step_base, rec = tr
        v_slot = kv_idx
        cute.arch.mbarrier_wait(kv_full + v_slot, kv_ph)
        k_slot, k_ph = self.ring_advance(kv_idx, kv_ph, self.kv_stage)
        if has_next:
            cute.arch.mbarrier_wait(kv_full + k_slot, k_ph)
        if t == last_tile:
            # Zero the V rows past the request's last key (any bytes, see the record).
            rows_valid = kv_len - t * self.tile_n
            if rows_valid < self.tile_n:
                n_words = (self.tile_n - rows_valid) * self.row_words
                base = v_slot * self.slot_words + rows_valid * self.row_words
                for w in cutlass.range(lane, n_words, 32, unroll=1):
                    ring_words[base + w] = Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
        if has_next:
            for j in cutlass.range_constexpr(self.ni):
                self.issue_qk(qk_tiled_mma, tStS[j], tSrQ[None, None, None, q_base + j],
                              tSrK[None, None, None, k_slot], s_full, s_empty, j, n + 1)  # fmt: skip
                if cutlass.const_expr(self.trace):
                    if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                        trace[step_base + (12 + j) * TRACE_STEPS + t - t0] = cute.arch.clock64()
        for j in cutlass.range_constexpr(self.ni):
            cute.arch.mbarrier_wait(p_full + j, p_ph)
            if cutlass.const_expr(self.trace):
                if rec & (lane == 0) & (t - t0 < TRACE_STEPS):
                    trace[step_base + (8 + j) * TRACE_STEPS + t - t0] = cute.arch.clock64()
            self.gemm_pv(pv_tiled_mma, tOtO[j], tOrPs[None, None, None, j],
                         tOrV[None, None, None, v_slot], t > t0)  # fmt: skip
            self.commit(p_empty + j)
        self.commit(kv_empty + v_slot)
        if has_next:
            self.commit(kv_empty + k_slot)

    @cute.jit
    def store_p_smem(self, sP, rP, inst, row):
        """Row ``row`` of P_inst (``tile_n`` E4M3 in key order, packed four to a word in ``rP``)
        into its shared-memory buffer, then make it visible to the tensor core."""
        dst = sP[((row, None), 0, None, inst)]
        src = cute.make_tensor(
            cute.recast_ptr(rP.iterator, dtype=F8),
            cute.make_layout(dst.shape, stride=(1, cute.size(dst, mode=[0]))),
        )
        cute.autovec_copy(src, dst)
        cute.arch.fence_proxy("async.shared", space="cta")

    @cute.jit
    def load_page_ids(self, table, b, bj, num_pages, lane, stride_b, stride_kv):
        """Lane ``l``: the K and V blocks of page ``32 bj + l`` of request ``b``, -1 past its last
        page."""
        page = bj * IDS_PER_BATCH + lane
        kid = Int32(-1)
        vid = Int32(-1)
        if page < num_pages:
            kid = table[b * stride_b + page]
            vid = table[b * stride_b + stride_kv + page]
        return kid, vid

    def make_tmem_tensors(self, qk_thr_mma, pv_thr_mma, p_tmem_layout_staged, tmem_ptr):
        """Per instance: S buffer 0 (fp32, tile_n columns; buffer 1 follows it), O (fp32, 64
        columns, after the S buffers), P per S buffer (E4M3 over its start; none in the
        ``p_smem`` build, whose P is in shared memory)."""
        tStS_fake = qk_thr_mma.make_fragment_C(
            qk_thr_mma.partition_shape_C((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        )
        tOtO_fake = pv_thr_mma.make_fragment_C(
            pv_thr_mma.partition_shape_C((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        )
        tOrP_fake = None
        if not self.p_smem:
            tP = cute.make_tensor(tmem_ptr, p_tmem_layout_staged.outer)
            tOrP_fake = pv_thr_mma.make_fragment_A(tP)[None, None, None, 0]
        tStS, tOtO, tOrP = [], [], []
        for j in range(self.ni):
            base = j * self.inst_cols
            tStS.append(cute.make_tensor(tmem_ptr + base, tStS_fake.layout))
            tOtO.append(
                cute.make_tensor(tmem_ptr + base + self.s_stages * self.tile_n, tOtO_fake.layout)
            )
            if self.p_smem:
                continue
            tOrP.append(
                [
                    cute.make_tensor(
                        cute.recast_ptr(tmem_ptr + base + sb * self.tile_n, dtype=tOrP_fake.dtype),
                        tOrP_fake.layout,
                    )
                    for sb in range(self.s_stages)
                ]
            )
        return tStS, tOtO, tOrP

    def fresh_qk_mma(self):
        """A new QK tiled MMA: its runtime fields (accumulate) start from the atom's value in the
        region where it is built, so no update from another region is used."""
        return sm100_utils.make_trivial_tiled_mma(
            F8, F8, OperandMajorMode.K, OperandMajorMode.K, Float32, tcgen05.CtaGroup.ONE,
            self.qk_mma_tiler[:2],
        )  # fmt: skip

    def fresh_pv_mma(self):
        """A new P.V tiled MMA: P from TMEM, or from shared memory in the ``p_smem`` build."""
        source = tcgen05.OperandSource.SMEM if self.p_smem else tcgen05.OperandSource.TMEM
        return sm100_utils.make_trivial_tiled_mma(
            F8, F8, OperandMajorMode.K, OperandMajorMode.MN, Float32, tcgen05.CtaGroup.ONE,
            self.pv_mma_tiler[:2], source,
        )  # fmt: skip

    @cute.jit
    def gemm_qk(self, tiled_mma, tStS, tSrQ, tSrK):
        tiled_mma = self.fresh_qk_mma()
        for k in cutlass.range_constexpr(cute.size(tSrQ, mode=[2])):
            tiled_mma.set(tcgen05.Field.ACCUMULATE, k != 0)
            cute.gemm(tiled_mma, tStS, tSrQ[None, None, k], tSrK[None, None, k], tStS)

    @cute.jit
    def gemm_pv(self, tiled_mma, tOtO, tOrP, tOrV, accumulate):
        tiled_mma = self.fresh_pv_mma()
        for k in cutlass.range_constexpr(cute.size(tOrP, mode=[2])):
            tiled_mma.set(tcgen05.Field.ACCUMULATE, accumulate if k == 0 else True)
            cute.gemm(tiled_mma, tOtO, tOrP[None, None, k], tOrV[None, None, k], tOtO)

    @cute.jit
    def ex2(self, x):
        if cutlass.const_expr(self.ablate_mufu):
            return x * Float32(0.5)
        return cute.math.exp2(x, fastmath=True)

    # ------------------------------------------------------------------ softmax
    @cute.jit
    def softmax(self, inst, row, tmem_ptr, qk_thr_mma, pv_thr_mma, bars, work, scales, tr):
        """Softmax warpgroup of instance ``inst``; thread ``row`` owns TMEM lane / query row
        ``row`` of every unit."""
        s_full, s_empty, p_full, p_empty, sP = bars
        units, u_begin, u_stop, sched_ring, cu_q, kv_lens, mO, part_o_ptr, part_ml_ptr, stats_ptr = (
            work
        )
        s_full_j = s_full + inst * self.s_stages
        s_empty_j = s_empty + inst * self.s_stages
        p_full_j = p_full + inst
        p_empty_j = p_empty + inst
        n = self.tile_n
        base_col = inst * self.inst_cols
        tStS_fake = qk_thr_mma.make_fragment_C(
            qk_thr_mma.partition_shape_C((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        )
        tStS = cute.make_tensor(tmem_ptr + base_col, tStS_fake.layout)
        tOtO_fake = pv_thr_mma.make_fragment_C(
            pv_thr_mma.partition_shape_C((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        )
        tOtO = cute.make_tensor(tmem_ptr + base_col + self.s_stages * n, tOtO_fake.layout)
        # S loads with the per-32-column max (tcgen05.ld.red.max).
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.LdRed32x32bOp(
                tcgen05.copy.Repetition(32), redOp=tcgen05.TmemLoadRedOp.MAX
            ),
            Float32,
        )
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS)
        thr_tmem_load = tiled_tmem_load.get_slice(row)
        tTMEM_LOADtS = thr_tmem_load.partition_S(tStS)
        cS = cute.make_identity_tensor((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
        tScS = qk_thr_mma.partition_C(cS)
        tTMEM_LOADcS = thr_tmem_load.partition_D(tScS)
        # P (E4M3, tile_n / 4 columns) over the start of S.
        p_cols = n // 4
        tStS_P = cute.make_tensor(
            tStS.iterator, cute.composition(tStS.layout, cute.make_layout((M_TILE, p_cols)))
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(p_cols)), Float32
        )
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_tmem_store = tiled_tmem_store.get_slice(row)
        tTMEM_STOREtP = thr_tmem_store.partition_D(tStS_P)
        tScS_P = cute.make_tensor(
            tScS.iterator, cute.composition(tScS.layout, cute.make_layout((M_TILE, p_cols)))
        )
        tTMEM_STOREcP = thr_tmem_store.partition_S(tScS_P)
        n_chunks = cute.size(tTMEM_LOADtS, mode=[1])

        scale = scales[0][0]
        scale_out = scales[1][0]
        trace, step_base, bidx = tr
        # S tiles of this CTA's earlier units (the MMA warp counts the same); P.V completions
        # waited so far (parity).
        n0 = Int32(0)
        pe_ph = Int32(0)
        fetch_i = Int32(0)
        u = u_begin
        if cutlass.const_expr(self.dynamic):
            u = self.sched_read(sched_ring, fetch_i)
        while u < u_stop:
            rec = (bidx == 0) & (fetch_i == 0) & (row == 0)
            if cutlass.const_expr(self.trace):
                if row == 0:
                    trace[u * TRACE_FIELDS + 8 + inst] = cute.arch.globaltimer()
            b = units[u * UNIT_FIELDS + 0]
            m = units[u * UNIT_FIELDS + 1]
            hg = units[u * UNIT_FIELDS + 2]
            t0 = units[u * UNIT_FIELDS + 3]
            t1 = units[u * UNIT_FIELDS + 4]
            mode = units[u * UNIT_FIELDS + 5]
            slot = units[u * UNIT_FIELDS + 6]
            q0 = cu_q[b]
            q_len = cu_q[b + 1] - q0
            kv_len = kv_lens[b]
            off = kv_len - q_len
            r_req = m * M_TILE + row
            # Row r keeps keys k <= min(off + r, kv_len - 1); tiles from first_masked on need it.
            key_limit = cutlass.min(off + r_req, kv_len - 1)
            first_masked = (off + m * M_TILE + 1) // n
            t_mid = cutlass.max(t0, cutlass.min(t1, first_masked))
            row_max = -Float32.inf
            row_sum = Float32(0.0)
            key_lo = Int32(0)
            t_lo = t0
            if cutlass.const_expr(self.window_left >= 0):
                # Row keeps keys >= off + r - W; tiles [t0, t_lo) hold keys below some row's bound.
                key_lo = off + r_req - self.window_left
                lo_last = off + m * M_TILE + (M_TILE - 1) - self.window_left
                t_lo = cutlass.max(t0, cutlass.min(t_mid, (lo_last + n - 1) // n))
            t_end = t1
            if cutlass.const_expr(self.reverse):
                # Processed step k is tile t1 - 1 - k: diagonal tiles, unmasked tiles, left-edge tiles.
                for k in cutlass.range(0, t1 - t_mid, 1, unroll=1):
                    row_max, row_sum, pe_ph = self.softmax_step(
                        True, k == 0, t1 - 1 - k, key_limit, row_max, row_sum, n0 + k, pe_ph, scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                         tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP),
                        (trace, step_base, rec, k, inst), key_lo, 2 if self.one_sided else 0,
                    )  # fmt: skip
                for k in cutlass.range(t1 - t_mid, t1 - t_lo, 1, unroll=1):
                    row_max, row_sum, pe_ph = self.softmax_step(
                        False, k == 0, t1 - 1 - k, key_limit, row_max, row_sum, n0 + k, pe_ph, scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                         tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP),
                        (trace, step_base, rec, k, inst),
                    )  # fmt: skip
                for k in cutlass.range(t1 - t_lo, t1 - t0, 1, unroll=1):
                    row_max, row_sum, pe_ph = self.softmax_step(
                        True, k == 0, t1 - 1 - k, key_limit, row_max, row_sum, n0 + k, pe_ph, scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                         tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP),
                        (trace, step_base, rec, k, inst), key_lo, 1 if self.one_sided else 0,
                    )  # fmt: skip
                t_lo = t0
                t_mid = t0
                t_end = t0
            if cutlass.const_expr(self.window_left >= 0):
                for t in cutlass.range(t0, t_lo, 1, unroll=1):
                    row_max, row_sum, pe_ph = self.softmax_step(
                        True, t == t0, t, key_limit, row_max, row_sum, n0 + t - t0, pe_ph, scale,
                        (s_full_j, s_empty_j, p_full_j, p_empty_j),
                        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                         tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP),
                        (trace, step_base, rec, t - t0, inst), key_lo, 1 if self.one_sided else 0,
                    )  # fmt: skip
            for t in cutlass.range(t_lo, t_mid, 1, unroll=1):
                row_max, row_sum, pe_ph = self.softmax_step(
                    False, t == t0, t, key_limit, row_max, row_sum, n0 + t - t0, pe_ph, scale,
                    (s_full_j, s_empty_j, p_full_j, p_empty_j),
                    (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                     tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP),
                    (trace, step_base, rec, t - t0, inst),
                )  # fmt: skip
            if cutlass.const_expr(self.trace):
                if row == 0:
                    trace[u * TRACE_FIELDS + 12 + inst] = cute.arch.globaltimer()
            for t in cutlass.range(t_mid, t_end, 1, unroll=1):
                row_max, row_sum, pe_ph = self.softmax_step(
                    True, t == t0, t, key_limit, row_max, row_sum, n0 + t - t0, pe_ph, scale,
                    (s_full_j, s_empty_j, p_full_j, p_empty_j),
                    (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store,
                     tTMEM_STOREtP, tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP),
                    (trace, step_base, rec, t - t0, inst), key_lo, 2 if self.one_sided else 0,
                )  # fmt: skip
            if cutlass.const_expr(self.trace):
                if row == 0:
                    trace[u * TRACE_FIELDS + 16 + inst] = cute.arch.globaltimer()
            # Drain: the unit's last P.V of this instance has completed.
            cute.arch.mbarrier_wait(p_empty_j, pe_ph)
            pe_ph ^= 1
            n0 += t1 - t0
            head = hg * self.ni + inst
            r_local = row
            row_ok = m * M_TILE + r_local < q_len
            inv = Float32(0.0)
            if row_sum > Float32(0.0):
                inv = Float32(1.0) / row_sum
            if mode == 0:
                o_row = mO.iterator + ((q0 + m * M_TILE + r_local) * self.num_heads + head) * D
                self.store_o(pv_thr_mma, tOtO, o_row, scale_out * inv, row_ok, row)
                if cutlass.const_expr(self.write_stats):
                    if row_ok:
                        st = cute.make_tensor(
                            stats_ptr + ((q0 + m * M_TILE + r_local) * self.num_heads + head) * 2,
                            cute.make_layout(2),
                        )
                        st[0] = row_max * scale * Float32(math.log(2.0))
                        st[1] = row_sum * Float32(2.0**-self.p_prescale)
            else:
                prow = (slot * self.ni + inst) * M_TILE + r_local
                self.store_partial(pv_thr_mma, tOtO, part_o_ptr + prow * D, scale_out * inv, row)
                ml = cute.make_tensor(part_ml_ptr + prow * 2, cute.make_layout(2))
                ml[0] = row_max * scale
                ml[1] = row_sum
            if cutlass.const_expr(self.trace):
                if row == 0:
                    trace[u * TRACE_FIELDS + 20 + inst] = cute.arch.globaltimer()
            fetch_i += 1
            if cutlass.const_expr(self.dynamic):
                u = self.sched_read(sched_ring, fetch_i)
            else:
                u = u + 1

    @cute.jit
    def softmax_step(
        self,
        masked: cutlass.Constexpr,
        is_first,
        t,
        key_limit,
        row_max,
        row_sum,
        n_step,
        pe_ph,
        scale,
        bars,
        atoms,
        tr,
        key_lo=None,
        side: cutlass.Constexpr = 0,
    ):
        s_full_j, s_empty_j, p_full_j, p_empty_j = bars
        trace, step_base, rec, step, inst = tr
        (tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADcS, tiled_tmem_store, tTMEM_STOREtP,
         tTMEM_STOREcP, n_chunks, tOtO, pv_thr_mma, row, sP) = atoms  # fmt: skip
        n = self.tile_n
        sb = n_step % self.s_stages
        cute.arch.mbarrier_wait(s_full_j + sb, (n_step // self.s_stages) & 1)
        if cutlass.const_expr(self.trace):
            if rec & (step < TRACE_STEPS):
                trace[step_base + inst * TRACE_STEPS + step] = cute.arch.clock64()
        rS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, Float32)
        rMax = cute.make_rmem_tensor(cute.make_layout((1, n_chunks)), Float32)
        tS = cute.make_tensor(tTMEM_LOADtS.iterator + sb * n, tTMEM_LOADtS.layout)
        for c in cutlass.range_constexpr(n_chunks):
            cute.copy_atom_call(
                tiled_tmem_load, tS[None, c, 0, 0], (rS[None, c, 0, 0], rMax[None, c])
            )
        cute.arch.fence_view_async_tmem_load()
        cute.arch.mbarrier_arrive(s_empty_j + sb)
        tile_max = -Float32.inf
        zero_tile = Int32(0)
        if cutlass.const_expr(masked and not self.ablate_mask and self.mask_fast):
            # PSWA warp-uniform classes of a masked tile (same values as the plain masked path):
            # every row of the warp unmasked -> TMEM max; every row empty -> P = 0; else the
            # range test, and the exact masked max only when the hardware max could raise it.
            lim = key_limit - t * n
            lo = key_lo - t * n
            tile_max = rMax.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
            if cutlass.const_expr(side == 1):
                some_masked = cute.arch.vote_ballot_sync(lo > 0) != 0
                some_valid = cute.arch.vote_ballot_sync(lo < n) != 0
            elif cutlass.const_expr(side == 2):
                some_masked = cute.arch.vote_ballot_sync(lim < n - 1) != 0
                some_valid = cute.arch.vote_ballot_sync(lim >= 0) != 0
            else:
                some_masked = cute.arch.vote_ballot_sync((lo > 0) | (lim < n - 1)) != 0
                some_valid = cute.arch.vote_ballot_sync((lo < n) & (lim >= 0) & (lo <= lim)) != 0
            if not some_valid:
                tile_max = -Float32.inf
                zero_tile = Int32(1)
            elif some_masked:
                if cutlass.const_expr(side == 1):
                    for i in cutlass.range_constexpr(cute.size(rS)):
                        rS[i] = cutlass.select_(lo > i, -Float32.inf, rS[i])
                elif cutlass.const_expr(side == 2):
                    for i in cutlass.range_constexpr(cute.size(rS)):
                        rS[i] = cutlass.select_(lim < i, -Float32.inf, rS[i])
                else:
                    span = cutlass.Uint32(lim - lo)
                    for i in cutlass.range_constexpr(cute.size(rS)):
                        rS[i] = cutlass.select_(cutlass.Uint32(Int32(i) - lo) > span, -Float32.inf, rS[i])
                if cutlass.const_expr(self.lazy_tau > 0):
                    if cute.arch.vote_ballot_sync((tile_max - row_max) * scale > Float32(self.lazy_tau)) != 0:
                        tile_max = rS.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
                else:
                    tile_max = rS.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        elif cutlass.const_expr(masked and not self.ablate_mask):
            # Register i of a 32x32b TMEM load holds column i of this thread's row.
            lim = key_limit - t * n
            if cutlass.const_expr(self.window_left >= 0 and self.mask_or):
                # One unsigned range test per column: i in [lo, lim] <=> (i - lo) <=u (lim - lo).
                lo = key_lo - t * n
                span = cutlass.Uint32(lim - lo)
                for i in cutlass.range_constexpr(cute.size(rS)):
                    rS[i] = cutlass.select_(cutlass.Uint32(Int32(i) - lo) > span, -Float32.inf, rS[i])
            elif cutlass.const_expr(self.window_left >= 0):
                lo = key_lo - t * n
                for i in cutlass.range_constexpr(cute.size(rS)):
                    rS[i] = cutlass.select_(lim < i, -Float32.inf, rS[i])
                    rS[i] = cutlass.select_(lo > i, -Float32.inf, rS[i])
            else:
                for i in cutlass.range_constexpr(cute.size(rS)):
                    rS[i] = cutlass.select_(lim < i, -Float32.inf, rS[i])
            tile_max = rS.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        else:
            tile_max = rMax.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
        old_max = row_max
        new_max = cute.arch.fmax(tile_max, row_max)
        if cutlass.const_expr(self.lazy_tau > 0):
            # PSWA lazy rescale: keep the stale stabiliser while the tile max is within tau
            # (log2 units) of it; P then stays <= 2^(p_prescale + tau) <= 448.
            if (new_max - old_max) * scale <= Float32(self.lazy_tau):
                new_max = old_max
        m_use = new_max
        if cutlass.const_expr(self.window_left >= 0):
            # A row's first tiles may be fully left-masked: keep the true max (-inf) so the
            # stabiliser is the row's real maximum once its keys start; m_use avoids inf - inf.
            if m_use == -Float32.inf:
                m_use = Float32(0.0)
        else:
            if new_max == -Float32.inf:
                new_max = Float32(0.0)
            m_use = new_max
        acc_log2 = scale * (old_max - m_use)
        neg = (Float32(0.0) - m_use) * scale + Float32(self.p_prescale)
        if cutlass.const_expr(masked and self.mask_fast):
            if zero_tile != 0:
                neg = -Float32.inf
        rP = cute.make_rmem_tensor(tTMEM_STOREcP.shape, Float32)
        rP_i32 = cute.recast_tensor(rP, Int32)
        new_sum = Float32(0.0)
        live = Int32(1)
        if cutlass.const_expr(self.skip_zero):
            if cute.arch.vote_ballot_sync(
                (tile_max - m_use) * scale + Float32(self.p_prescale) >= Float32(-10.5)
            ) == 0:
                live = Int32(0)
        if cutlass.const_expr(self.skip_zero):
            if live != 0:
                for i in cutlass.range_constexpr(0, cute.size(rS), 4):
                    a0, a1 = cute.arch.fma_packed_f32x2((rS[i], rS[i + 1]), (scale, scale), (neg, neg))
                    a2, a3 = cute.arch.fma_packed_f32x2(
                        (rS[i + 2], rS[i + 3]), (scale, scale), (neg, neg)
                    )
                    rP_i32[i // 4] = _cvt_f16x2x2_to_e4m3x4(_ex2_f16x2(a0, a1), _ex2_f16x2(a2, a3))
            else:
                for i in cutlass.range_constexpr(cute.size(rP_i32)):
                    rP_i32[i] = Int32(0)
        elif cutlass.const_expr(self.exp_f16x2):
            words = []
            for i in cutlass.range_constexpr(0, cute.size(rS), 4):
                a0, a1 = cute.arch.fma_packed_f32x2((rS[i], rS[i + 1]), (scale, scale), (neg, neg))
                a2, a3 = cute.arch.fma_packed_f32x2(
                    (rS[i + 2], rS[i + 3]), (scale, scale), (neg, neg)
                )
                e01 = _ex2_f16x2(a0, a1)
                e23 = _ex2_f16x2(a2, a3)
                w = _cvt_f16x2x2_to_e4m3x4(e01, e23)
                rP_i32[i // 4] = w
                if cutlass.const_expr(self.sum_quant == 1):
                    words.append(_e4m3x2_lo_to_f16x2(w))
                    words.append(_e4m3x2_hi_to_f16x2(w))
                elif cutlass.const_expr(self.sum_quant == 3):
                    pass
                elif cutlass.const_expr(self.sum_quant == 2):
                    words.append(_f16x2_round_e4m3(e01))
                    words.append(_f16x2_round_e4m3(e23))
                else:
                    words.append(e01)
                    words.append(e23)
            # The tile's sum: a pairwise fp16x2 tree, then the two halves in fp32.
            if cutlass.const_expr(self.sum_quant != 3):
                new_sum = row_sum * cute.math.exp2(acc_log2, fastmath=True) + _f16x2_sum_f32(
                    _hadd2_tree(words)
                )
        else:
            half = cute.math.exp2(acc_log2, fastmath=True) * Float32(0.5)
            sum2 = (row_sum * half, row_sum * half)
            for i in cutlass.range_constexpr(0, cute.size(rS), 4):
                a0, a1 = cute.arch.fma_packed_f32x2((rS[i], rS[i + 1]), (scale, scale), (neg, neg))
                a2, a3 = cute.arch.fma_packed_f32x2(
                    (rS[i + 2], rS[i + 3]), (scale, scale), (neg, neg)
                )
                e0 = self.ex2(a0)
                e1 = self.ex2(a1)
                e2 = self.ex2(a2)
                e3 = self.ex2(a3)
                sum2 = cute.arch.add_packed_f32x2(sum2, (e0, e1))
                sum2 = cute.arch.add_packed_f32x2(sum2, (e2, e3))
                rP_i32[i // 4] = _cvt_f32x4_to_e4m3x4(e0, e1, e2, e3)
            new_sum = sum2[0] + sum2[1]
        if not is_first:
            # P.V of the previous step has completed: O is stable until this step's P arrives.
            cute.arch.mbarrier_wait(p_empty_j, pe_ph)
            pe_ph ^= 1
            if cutlass.const_expr(not self.ablate_rescale):
                if cute.arch.vote_ballot_sync(old_max != new_max) != 0:
                    self.rescale_o(pv_thr_mma, tOtO, cute.math.exp2(acc_log2, fastmath=True), row)
        if cutlass.const_expr(self.p_smem):
            self.store_p_smem(sP, rP, inst, row)
        else:
            tP = cute.make_tensor(tTMEM_STOREtP.iterator + sb * n, tTMEM_STOREtP.layout)
            cute.copy(tiled_tmem_store, rP, tP)
            cute.arch.fence_view_async_tmem_store()
        cute.arch.mbarrier_arrive(p_full_j)
        if cutlass.const_expr(self.exp_f16x2 and self.sum_quant == 3):
            # Off the P -> MMA path: the sum of the E4M3 P just handed over, while P.V runs.
            ts = Float32(0.0)
            if live != 0:
                dwords = []
                for i in cutlass.range_constexpr(cute.size(rP_i32)):
                    dwords.append(_e4m3x2_lo_to_f16x2(rP_i32[i]))
                    dwords.append(_e4m3x2_hi_to_f16x2(rP_i32[i]))
                ts = _f16x2_sum_f32(_hadd2_tree(dwords))
            new_sum = row_sum * cute.math.exp2(acc_log2, fastmath=True) + ts
        if cutlass.const_expr(self.trace):
            if rec & (step < TRACE_STEPS):
                trace[step_base + (4 + inst) * TRACE_STEPS + step] = cute.arch.clock64()
        return new_max, new_sum, pe_ph

    @cute.jit
    def rescale_o(self, thr_mma, tOtO, scale, row):
        """O *= scale for this thread's row (16 columns at a time through registers)."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        st_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        tiled_st = tcgen05.make_tmem_copy(st_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        thr_st = tiled_st.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        tSTtO = thr_st.partition_D(tOtO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            cute.copy(tiled_st, r, cute.make_tensor(tSTtO.iterator + i * corr, tSTtO.layout))

    @cute.jit
    def store_o(self, thr_mma, tOtO, dst_ptr, scale, row_ok, row):
        """O * scale to BF16 into this thread's 64-element output row at ``dst_ptr`` (16 columns
        per TMEM load, 32-byte row pieces)."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            rb = cute.make_rmem_tensor(cute.make_layout(corr), BF16)
            rb.store(r.load().to(BF16))
            if row_ok:
                # A row starts at a multiple of 64 elements (128 B), a piece at 32 B.
                dst = cute.make_tensor((dst_ptr + i * corr).align(32), cute.make_layout(corr))
                cute.autovec_copy(rb, dst)
        # Every O read of this unit is complete before this thread's next P commit.
        cute.arch.fence_view_async_tmem_load()

    @cute.jit
    def store_partial(self, thr_mma, tOtO, dst_ptr, scale, row):
        """O * scale in fp32 to this thread's 64-float workspace row at ``dst_ptr``."""
        corr = 16
        ld_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr)), Float32
        )
        cO = cute.make_identity_tensor((self.pv_mma_tiler[0], self.pv_mma_tiler[1]))
        tOcO = thr_mma.partition_C(cO)
        tOtO_i = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((M_TILE, corr)))
        )
        tOcO_i = cute.make_tensor(
            tOcO.iterator, cute.composition(tOcO.layout, cute.make_layout((M_TILE, corr)))
        )
        tiled_ld = tcgen05.make_tmem_copy(ld_atom, tOtO_i)
        thr_ld = tiled_ld.get_slice(row)
        tLDtO = thr_ld.partition_S(tOtO_i)
        tLDcO = thr_ld.partition_D(tOcO_i)
        for i in cutlass.range_constexpr(0, D // corr):
            r = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(tiled_ld, cute.make_tensor(tLDtO.iterator + i * corr, tLDtO.layout), r)
            for k in cutlass.range_constexpr(0, cute.size(r), 2):
                r[k], r[k + 1] = cute.arch.mul_packed_f32x2((r[k], r[k + 1]), (scale, scale))
            dst = cute.make_tensor(dst_ptr + i * corr, cute.make_layout(r.shape))
            cute.autovec_copy(r, dst)
        cute.arch.fence_view_async_tmem_load()
