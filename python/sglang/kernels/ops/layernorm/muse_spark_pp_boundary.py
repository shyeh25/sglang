"""Muse Spark pipeline-stage boundaries, one row pass each.

The fp32 residual stream crosses a PP boundary as a bf16 (head, tail) pair:
``head = stream.to(bf16)``, ``tail = (stream - head.float()).to(bf16)``.

- ``pp_exit_split``: the last local layer's FFN boundary (input-scaled post-norm,
  gated residual add) and the split of the new stream.
- ``pp_entry_norm``: the merge ``head.float() + tail.float()`` and the first local
  layer's input RMSNorm.

The arithmetic and bf16 round-trips follow ``_fused_norm_residual_triton_kernel``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _pp_exit_split_kernel(
    BRANCH,
    STREAM,
    HEAD,
    TAIL,
    POST_WEIGHT,
    ALPHA,
    BETA,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    branch = tl.load(BRANCH + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    post_weight = tl.load(POST_WEIGHT + offs, mask=mask, other=0.0).to(tl.float32)
    post_input = (branch * post_weight).to(tl.bfloat16).to(tl.float32)
    post_rstd = tl.rsqrt(tl.sum(post_input * post_input) / H + eps)
    normed_branch = (post_input * post_rstd).to(tl.bfloat16).to(tl.float32)

    stream = tl.load(STREAM + row * H + offs, mask=mask, other=0.0)
    alpha = tl.load(ALPHA + offs, mask=mask, other=0.0)
    beta = tl.load(BETA + offs, mask=mask, other=0.0)
    new_stream = alpha * stream + beta * normed_branch

    head = new_stream.to(tl.bfloat16)
    tl.store(HEAD + row * H + offs, head, mask=mask)
    tl.store(
        TAIL + row * H + offs,
        (new_stream - head.to(tl.float32)).to(tl.bfloat16),
        mask=mask,
    )


@triton.jit
def _pp_entry_norm_kernel(
    HEAD,
    TAIL,
    STREAM,
    OUTPUT,
    WEIGHT,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    stream = tl.load(HEAD + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_TAIL:
        stream += tl.load(TAIL + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(STREAM + row * H + offs, stream, mask=mask)

    rstd = tl.rsqrt(tl.sum(stream * stream) / H + eps)
    weight = tl.load(WEIGHT + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUTPUT + row * H + offs, stream * rstd * weight, mask=mask)


def _num_warps(hidden_size: int) -> int:
    return 16 if hidden_size >= 8192 else 8


def pp_exit_split(
    branch: torch.Tensor,
    stream: torch.Tensor,
    post_weight: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(head, tail)`` of ``alpha * stream + beta * rms_norm(branch * post_weight)``.

    ``branch`` bf16 and ``stream`` fp32 are contiguous ``[M, H]``; ``post_weight``
    is the bf16 effective weight, ``alpha`` / ``beta`` the fp32 channel-wise gate.
    """
    assert branch.dtype == torch.bfloat16 and stream.dtype == torch.float32
    assert branch.is_contiguous() and stream.is_contiguous()
    assert branch.shape == stream.shape and branch.dim() == 2
    m, h = branch.shape
    assert alpha.numel() == h and beta.numel() == h and post_weight.numel() == h
    head = torch.empty_like(branch)
    tail = torch.empty_like(branch)
    if m:
        _pp_exit_split_kernel[(m,)](
            branch,
            stream,
            head,
            tail,
            post_weight,
            alpha,
            beta,
            eps,
            H=h,
            BLOCK_H=triton.next_power_of_2(h),
            num_warps=_num_warps(h),
            # No FMA: the gated add rounds each product, as the eager modules do.
            enable_fp_fusion=False,
        )
    return head, tail


def pp_entry_norm(
    head: torch.Tensor,
    tail: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(stream, rms_norm(stream) * weight)`` for ``stream = head + tail`` in fp32.

    ``head`` / ``tail`` are bf16 ``[M, H]`` (``tail=None``: ``stream = head``); the
    normed output is bf16.
    """
    assert head.dtype == torch.bfloat16 and head.dim() == 2
    assert tail is None or tail.shape == head.shape
    head = head.contiguous()
    tail = None if tail is None else tail.contiguous()
    m, h = head.shape
    assert weight.numel() == h
    stream = torch.empty(head.shape, dtype=torch.float32, device=head.device)
    output = torch.empty_like(head)
    if m:
        _pp_entry_norm_kernel[(m,)](
            head,
            head if tail is None else tail,
            stream,
            output,
            weight,
            eps,
            H=h,
            BLOCK_H=triton.next_power_of_2(h),
            HAS_TAIL=tail is not None,
            num_warps=_num_warps(h),
        )
    return stream, output
