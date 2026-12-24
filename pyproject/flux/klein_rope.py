"""Fused pairwise rotary embeddings for the resident Klein CUDA worker."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(X, COS, SIN, OUT, HEADS: tl.constexpr, DIM: tl.constexpr, GROUP: tl.constexpr):
    # Each program rotates GROUP heads of a single token. Keep the even
    # and odd components in registers instead of building a rotated tensor.
    group = tl.program_id(0)
    token = group // (HEADS // GROUP)
    cols = tl.arange(0, DIM)
    offset = group * GROUP * DIM + tl.arange(0, GROUP)[:, None] * DIM + cols[None, :]
    x = tl.load(X + offset).to(tl.float32)
    even, odd = tl.split(tl.reshape(x, (GROUP, DIM // 2, 2)))
    rotated = tl.reshape(tl.join(-odd, even), (GROUP, DIM))
    c = tl.load(COS + token * DIM + cols)
    s = tl.load(SIN + token * DIM + cols)
    tl.store(OUT + offset, x * c[None, :] + rotated * s[None, :])


def rotate(x, cos, sin):
    # Called only for [1, tokens, 24, 128] BF16 queries and keys.
    out = torch.empty_like(x)
    # Preserve the two FP32 products and then the addition used by Diffusers.
    _rotate[(x.shape[1] * 3,)](x, cos, sin, out, HEADS=24, DIM=128, GROUP=8, enable_fp_fusion=False)
    return out
