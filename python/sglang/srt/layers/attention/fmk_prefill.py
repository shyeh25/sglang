"""SGLANG_PREFILL_FMK=1: TRT-LLM 74957's FMK context FMHA for full-attention FP8 prefill (sm_107, sm_103).

K1 (atrium-mspark-v3 12-15, pack ab19uplzw1g1ra3pmp64fmk): GB300 (sm_103) accepted; the CuTe TMEM allocator
key follows the device (sm_103 has 512 TMEM columns, all FMK allocates); the bf16 MoE tile pin stays sm_107
only (not ported: GB300 keeps the tuner's MoE tactics); the plan is built in init_forward_metadata (plan_ahead) before layer 0.

K1 12-16 (dynamic fetch): with SGLANG_PREFILL_FMK_DYNAMIC=1 the persistent grid takes its units from
a global counter (fmk_context_fmha ``dynamic``) instead of fixed per-CTA ranges. A static FMK CTA needs
a whole SM at launch (640 threads x 96 registers), so any block resident at launch (PP NCCL SendRecv,
atrium_consume_stage: 26-39 % of calls on GB300 P) pushed its CTA into a second wave (2x the call);
a late CTA now takes fewer units instead.

Overlay file (2026-12-09, campaign solis-muse-pp4, W6 follow-up). The kernel is TRT-LLM's CuTe DSL
``context_fmha_fmk`` (xiaow/tekit 7c8f4ad272) vendored as ``fmk_context_fmha{,_kernel}.py`` with one
change: a build that reads SGLang's token-major (NHD) page-128 KV buffer directly. Each 128-token page
is four 32-token FMK blocks (block ``4 p + j``); the block-index table is built once per forward
from the backend's page table. K and V are the two halves of one allocation (MHATokenToKVPool's
fused buffer), so one pool base serves both, V blocks offset by the K half.

Scope (everything else returns None and the caller runs the existing trtllm-gen kernel):
extend/prefill only, causal decoder self-attention, full-attention layers (no sliding window, no
sinks), FP8 E4M3 Q/K/V, BF16 output, head dim 64, q heads per KV head a multiple of 4, NHD pool,
no CP, eager only (never inside a CUDA-graph capture).

Knobs (read once at import):
- ``SGLANG_PREFILL_FMK`` (default 0): enable.
- ``SGLANG_PREFILL_FMK_EARLY_QK`` (default 1): P in shared memory (bitwise = off).
- ``SGLANG_PREFILL_FMK_EXP_F16X2`` (default 1): softmax exponent as ex2.approx.f16x2 (lossy-small;
  precedent TRT-LLM 74957 ``MUSESPARK_OPEN_FMK_EXP_F16X2=1``).
- ``SGLANG_PREFILL_FMK_DYNAMIC`` (default 0): dynamic unit fetch (see above).
- ``SGLANG_PREFILL_FMK_SWA`` (default 0): sliding-window layers too, on a non-decode server, for
  calls of at least ``SWA_MIN_TOKENS`` new tokens (PSWA3, below).
Defaults reproduce the 74957 prefill config.

PSWA3 (atrium-mspark-v5 12-19): the sliding-window layers' prefill runs the FMK window build PSWA2
tuned on Muse Spark's P shape (chunk 8192 after a prefix, window 2047, 128 / 16 heads): newest key
tile first, lazy rescale tau 4 (prescale 4.8), row sum from the E4M3 P, warp-uniform one-sided
masks, dynamic fetch (``SWA_BUILD``; 1.24-1.27x trtllm-gen per call on real activations at
0.55-0.96x its fp32 error). Same KV pool and SWA page table as trtllm-gen; one window plan per
forward, built with the full-attention plan in plan_ahead and shared by every window layer.
"""

from __future__ import annotations

import json
import logging
import time
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)
PLAN_LOG = os.environ.get("SGLANG_FMK_PLAN_LOG", "")

BLOCK = 32
HEAD_DIM = 64
LOG2E = 1.4426950408889634


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


ENABLED = _env_bool("SGLANG_PREFILL_FMK", False)
EARLY_QK = _env_bool("SGLANG_PREFILL_FMK_EARLY_QK", True)
EXP_F16X2 = _env_bool("SGLANG_PREFILL_FMK_EXP_F16X2", True)
DYNAMIC = _env_bool("SGLANG_PREFILL_FMK_DYNAMIC", False)
SWA = _env_bool("SGLANG_PREFILL_FMK_SWA", False)
SWA_MIN_TOKENS = 4096
SWA_BUILD = dict(
    p_smem=False, exp_f16x2=True, lazy_tau=4.0, p_prescale=4.8, mask_or=True, mask_fast=True,
    one_sided=True, sum_quant=3, reverse=True,
)


def fmk_prefill_enabled() -> bool:
    if not ENABLED or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in ((10, 7), (10, 3)):
        logger.warning("SGLANG_PREFILL_FMK=1 ignored: the FMK kernel is built for sm_107 and sm_103 only")
        return False
    return True



class FmkPrefill:
    """Per-backend state: compiled builds are cached in the kernel module, plans and block tables
    per forward on the backend's forward metadata."""

    def __init__(
        self,
        device,
        page_size: int,
        early_qk: bool = EARLY_QK,
        exp_f16x2: bool = EXP_F16X2,
        dynamic: bool = DYNAMIC,
        swa: bool = SWA,
    ):
        from sglang.srt.layers.attention import fmk_context_fmha as F
        from sglang.srt.layers.attention import fmk_context_fmha_kernel as fk

        self.F = F
        self.device = torch.device(device)
        cap = torch.cuda.get_device_capability(self.device)
        # CuTe TmemAllocator table key (sm_100/103/107/120); "sm_103a" is not a key.
        fk.PagedContextFmhaFmk.arch_str = "sm_%d%d" % cap
        self.page_size = int(page_size)
        self.early_qk = bool(early_qk)
        self.exp_f16x2 = bool(exp_f16x2)
        self.dynamic = bool(dynamic)
        if swa:
            from sglang.srt.runtime_context import get_disagg

            swa = get_disagg().disaggregation_mode != "decode"
        self.swa = bool(swa)
        # w12: SGLANG_PREFILL_FMK_SM_RESERVE=N plans the persistent stream-K grid over (SMs - N) CTAs, leaving N SMs
        # free for concurrent PP NCCL SendRecv kernels (grid 1-16). With every SM holding one FMK CTA, a concurrent
        # NCCL kernel pushes FMK CTAs into a second wave (measured 1.8-1.9x per call, EA 8928). Default 0 = unchanged.
        # w19: SGLANG_PREFILL_FMK_SM_RESERVE_PP=r0,r1,... overrides it per PP stage (EA 8959 kineto: the long-waiting
        # NCCL kernels are stage-specific: pp0 one 1-block recv of the pp3 output posted early, pp1/pp2 16-block sends
        # waiting on the next stage, pp3 none), so the bottleneck stage pays no reserve.
        reserve = int(os.environ.get("SGLANG_PREFILL_FMK_SM_RESERVE", "0") or 0)
        per_pp = os.environ.get("SGLANG_PREFILL_FMK_SM_RESERVE_PP", "")
        if per_pp:
            vals = [int(x) for x in per_pp.split(",")]
            pp_rank = None
            try:
                from sglang.srt.runtime_context import get_parallel

                pp_rank = int(get_parallel().pp_rank)
            except Exception as e:  # noqa: BLE001
                logger.warning("SGLANG_PREFILL_FMK_SM_RESERVE_PP: runtime_context pp_rank unavailable (%r)", e)
                try:
                    from sglang.srt.distributed.parallel_state import get_pp_group

                    pp_rank = get_pp_group().rank_in_group
                except Exception as e2:  # noqa: BLE001
                    logger.warning("SGLANG_PREFILL_FMK_SM_RESERVE_PP: get_pp_group unavailable (%r)", e2)
            if pp_rank is not None and pp_rank < len(vals):
                reserve = vals[pp_rank]
            logger.info("SGLANG_PREFILL_FMK_SM_RESERVE_PP=%s pp_rank=%s -> reserve %d", per_pp, pp_rank, reserve)
        self.num_ctas = torch.cuda.get_device_properties(self.device).multi_processor_count - max(0, reserve)
        self.workspace = F.FmkWorkspace()
        self.workspace.reserve(F.max_slots(self.num_ctas, self.dynamic), 4, self.device)
        self._scales = {}
        self._disabled = False
        self._logged = False
        self.calls = 0
        self._plan_fh = None
        self._plan_heads = None  # (q heads, kv heads) of the first FMK call: plan_ahead's key
        self._plan_window = None  # window_left of the first window FMK call: plan_ahead's window key
        self._swa_logged = False
        self._ahead_logged = False
        self._fallback_logged = False
        self.plans = 0
        logger.info(
            "SGLANG_PREFILL_FMK on: FMK context FMHA for full-attention FP8 prefill "
            "(%s, early QK %s, fp16 exponent %s, dynamic fetch %s, %d CTAs, sliding window %s)",
            fk.PagedContextFmhaFmk.arch_str,
            "on" if self.early_qk else "off",
            "on" if self.exp_f16x2 else "off",
            "on" if self.dynamic else "off",
            self.num_ctas,
            "on (>= %d tokens)" % SWA_MIN_TOKENS if self.swa else "off",
        )

    # ------------------------------------------------------------------ helpers
    def _log_plan(self, q_lens, kv_lens, plan):
        # w19e: SGLANG_FMK_PLAN_LOG=<dir> appends one JSON line per planned forward (wall time, lens, planner balance)
        # so in-server FMK kernel durations (kineto) can be matched to shapes and replayed in fmkbench.py --shapes.
        if self._plan_fh is None:
            os.makedirs(PLAN_LOG, exist_ok=True)
            self._plan_fh = open(os.path.join(PLAN_LOG, "fmkplan-%d.jsonl" % os.getpid()), "a", buffering=1)
        self._plan_fh.write(json.dumps({"t": time.time(), "ncta": self.num_ctas, "q": q_lens, "kv": kv_lens,
                                        "makespan": plan.makespan, "ideal": plan.ideal}) + "\n")

    def _scale(self, value: float) -> torch.Tensor:
        t = self._scales.get(value)
        if t is None:
            t = torch.tensor([value], dtype=torch.float32, device=self.device)
            self._scales[value] = t
        return t

    @staticmethod
    def _host_lens(forward_batch, bs: int):
        q_lens = forward_batch.extend_seq_lens_cpu
        if q_lens is None:
            return None
        q_lens = [int(x) for x in q_lens]
        kv = getattr(forward_batch, "seq_lens_cpu", None)
        if kv is not None:
            kv_lens = [int(x) for x in (kv.tolist() if torch.is_tensor(kv) else kv)]
        else:
            pre = forward_batch.extend_prefix_lens_cpu
            if pre is None:
                pre = [0] * len(q_lens)
            kv_lens = [int(p) + q for p, q in zip(pre, q_lens)]
        if len(q_lens) != bs or len(kv_lens) != bs:
            return None
        if any(q > k for q, k in zip(q_lens, kv_lens)):
            return None
        return q_lens, kv_lens

    def _pool(self, k: torch.Tensor, v: torch.Tensor, kv_heads: int):
        """(base tensor, K block offset, V block offset, blocks) of a token-major K/V pair."""
        if k.dim() != 3 or v.dim() != 3 or k.shape[1:] != (kv_heads, HEAD_DIM):
            return None
        if v.shape != k.shape or k.element_size() != 1 or v.element_size() != 1:
            return None
        row = kv_heads * HEAD_DIM
        if k.stride() != (row, HEAD_DIM, 1) or v.stride() != (row, HEAD_DIM, 1):
            return None
        blk = BLOCK * row
        kp, vp = k.data_ptr(), v.data_ptr()
        base_t = k if kp <= vp else v
        base = base_t.data_ptr()
        if (kp - base) % blk or (vp - base) % blk:
            return None
        rows_pad = -(-k.shape[0] // self.page_size) * self.page_size
        koff, voff = (kp - base) // blk, (vp - base) // blk
        nblk = max(koff, voff) + rows_pad // BLOCK
        if nblk * kv_heads >= 2**31 - 1:
            return None
        return base_t, koff, voff, nblk

    def _forward_state(self, metadata, forward_batch, num_heads, kv_heads):
        st = getattr(metadata, "_fmk_state", None)
        if st is None or (st and st["heads"] != (num_heads, kv_heads)):
            bs = forward_batch.batch_size
            lens = self._host_lens(forward_batch, bs)
            if lens is None:
                st = False
            else:
                q_lens, kv_lens = lens
                plan = self.F.plan_context_fmha(
                    q_lens,
                    kv_lens,
                    num_ctas=self.num_ctas,
                    num_heads=num_heads,
                    num_kv_heads=kv_heads,
                    device=self.device,
                    dynamic=self.dynamic,
                )
                st = {
                    "plan": plan,
                    "total_q": sum(q_lens),
                    "bs": bs,
                    "tables": {},
                    "heads": (num_heads, kv_heads),
                    "lens": (q_lens, kv_lens),
                    "wplans": {},
                }
                self.plans += 1
                if PLAN_LOG:
                    self._log_plan(q_lens, kv_lens, plan)
            metadata._fmk_state = st
        return st

    def _window_plan(self, st, window_left: int):
        plan = st["wplans"].get(window_left)
        if plan is None:
            plan = self.F.plan_window_fmha(
                *st["lens"],
                window_left=window_left,
                num_ctas=self.num_ctas,
                num_heads=st["heads"][0],
                dynamic=True,
                device=self.device,
            )
            st["wplans"][window_left] = plan
        return plan

    def _table(self, st, page_table: torch.Tensor, koff: int, voff: int) -> torch.Tensor:
        key = (koff, voff, page_table.data_ptr())
        t = st["tables"].get(key)
        if t is None:
            r = self.page_size // BLOCK
            pt = page_table[: st["bs"]].to(torch.int32)
            sub = torch.arange(r, dtype=torch.int32, device=pt.device)
            ids = (pt.unsqueeze(-1) * r + sub).reshape(pt.shape[0], -1)
            t = torch.stack((ids + koff, ids + voff), dim=1).contiguous()
            st["tables"][key] = t
        return t

    def plan_ahead(self, metadata, forward_batch) -> None:
        """Build this forward's plan from init_forward_metadata (before layer 0), so its host time
        (~2.9 ms at 8192 tokens) is not spent between the layers. Keyed by the first FMK call's heads."""
        if self._plan_heads is None or self._disabled:
            return
        t0 = time.perf_counter()
        st = self._forward_state(metadata, forward_batch, *self._plan_heads)
        if st and self._plan_window is not None and st["total_q"] >= SWA_MIN_TOKENS:
            self._window_plan(st, self._plan_window)
        if st and not self._ahead_logged:
            self._ahead_logged = True
            logger.info(
                "SGLANG_PREFILL_FMK: plan ahead in init_forward_metadata (%.2f ms host, %d tokens, %d reqs)",
                (time.perf_counter() - t0) * 1e3,
                st["total_q"],
                st["bs"],
            )

    def _fallback(self, why: str):
        if not self._fallback_logged:
            self._fallback_logged = True
            logger.warning("SGLANG_PREFILL_FMK: a full-attention FP8 prefill call fell back to trtllm-gen (%s)", why)
        return None

    # ------------------------------------------------------------------ entry
    def maybe_run(
        self,
        *,
        q: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        page_table: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        bmm1_scale,
        bmm2_scale,
        out: Optional[torch.Tensor],
        out_dtype,
        is_window_layer: bool,
        sinks=None,
    ) -> Optional[torch.Tensor]:
        """FMK output ``[tokens, heads, 64]`` or None (caller falls back)."""
        if self._disabled:
            return None
        from sglang.srt.layers.radix_attention import AttentionType

        window_left = getattr(layer, "sliding_window_size", -1)
        window_left = -1 if window_left is None else int(window_left)
        if is_window_layer or window_left >= 0:
            if not self.swa or window_left < 0:
                return None
        if (
            sinks is not None
            or getattr(layer, "attn_type", AttentionType.DECODER) != AttentionType.DECODER
            or getattr(layer, "logit_cap", 0.0) not in (None, 0, 0.0)
            or q.dtype != torch.float8_e4m3fn
            or out_dtype != torch.bfloat16
            or q.dim() != 3
            or q.shape[2] != HEAD_DIM
            or not q.is_contiguous()
            or self.page_size % BLOCK
            or isinstance(bmm1_scale, torch.Tensor)
            or isinstance(bmm2_scale, torch.Tensor)
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        from sglang.srt.model_executor.forward_mode import ForwardMode

        if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
            return None
        heads = q.shape[1]
        kv_heads = layer.tp_k_head_num
        if heads % kv_heads or (heads // kv_heads) % 4:
            return None
        pool = self._pool(k_cache, v_cache, kv_heads)
        if pool is None:
            return self._fallback("KV pool layout")
        if self._plan_heads is None:
            self._plan_heads = (heads, kv_heads)
        st = self._forward_state(metadata, forward_batch, heads, kv_heads)
        if not st or st["total_q"] != q.shape[0]:
            return self._fallback("host lengths")
        if window_left >= 0:
            if st["total_q"] < SWA_MIN_TOKENS:
                return None
            if self._plan_window is None:
                self._plan_window = window_left
            plan, build = self._window_plan(st, window_left), SWA_BUILD
        else:
            plan, build = st["plan"], dict(p_smem=self.early_qk, exp_f16x2=self.exp_f16x2)
        base_t, koff, voff, nblk = pool
        table = self._table(st, page_table, koff, voff)
        if out is None:
            out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
        elif out.dtype != torch.bfloat16 or not out.is_contiguous() or out.shape != q.shape:
            return None
        try:
            self.F.paged_context_fmha_fmk(
                q,
                base_t,
                table,
                metadata.cu_seqlens_q,
                metadata.cache_seqlens_int32,
                plan,
                self._scale(float(bmm1_scale) * LOG2E),
                self._scale(float(bmm2_scale)),
                out,
                workspace=self.workspace,
                nhd_pool=True,
                num_kv_heads=kv_heads,
                num_blocks=nblk,
                window_left=window_left,
                **build,
            )
        except Exception:  # compile/launch setup failure: keep serving on trtllm-gen
            logger.exception("SGLANG_PREFILL_FMK: FMK call failed; falling back to trtllm-gen")
            if window_left >= 0:
                self.swa = False
            else:
                self._disabled = True
            return None
        self.calls += 1
        if window_left >= 0 and not self._swa_logged:
            self._swa_logged = True
            logger.info(
                "SGLANG_PREFILL_FMK_SWA: first sliding-window FMK prefill call (layer %d, window %d, %d tokens, %d reqs)",
                layer.layer_id,
                window_left,
                q.shape[0],
                st["bs"],
            )
        elif not self._logged:
            self._logged = True
            logger.info(
                "SGLANG_PREFILL_FMK: first FMK prefill call (layer %d, %d tokens, %d reqs)",
                layer.layer_id,
                q.shape[0],
                st["bs"],
            )
        return out
