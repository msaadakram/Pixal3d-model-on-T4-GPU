"""Unit & numerical equivalence tests for Turing sm_75 Triton & cuBLAS lossless kernels."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (str(REPO_ROOT), "/content/Pixal3D"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import pixal3d_t4_kernels as k

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


def test_all_builtin_kernel_verifications():
    results = k.verify_kernels(verbose=False)
    assert results["qk_norm_rope"]["q_cos"] > 0.99999
    assert results["qk_norm_rope"]["k_cos"] > 0.99999
    assert results["qk_norm_rope"]["v_max_diff"] == 0.0
    assert results["q_norm_transpose"]["cos"] > 0.99999
    assert results["adaln_fp32_to_fp16"]["cos"] > 0.99999
    assert results["layernorm_affine"]["cos"] > 0.99999
    assert results["residual_gate_add"]["max_diff"] < 1e-4


@pytest.mark.parametrize("N", [128, 1025, 4096])
def test_fused_qk_norm_rope_various_lengths(N: int):
    H, D = 12, 128
    torch.manual_seed(7)
    qkv = torch.randn(N, 3, H, D, device="cuda", dtype=torch.float16)
    qg = torch.randn(H, D, device="cuda", dtype=torch.float16)
    kg = torch.randn(H, D, device="cuda", dtype=torch.float16)
    ang = torch.randn(N, D // 2, device="cuda", dtype=torch.float32)
    phases = torch.polar(torch.ones_like(ang), ang)
    cos, sin = phases.real.contiguous(), phases.imag.contiguous()

    q_f, k_f, v_f = k.fused_qk_norm_rope_bnhd_to_bhnd(qkv, qg, kg, cos, sin)
    assert q_f.shape == (1, H, N, D) and q_f.is_contiguous()
    assert k_f.shape == (1, H, N, D) and k_f.is_contiguous()
    assert v_f.shape == (1, H, N, D) and v_f.is_contiguous()

    # Compare SDPA outputs end-to-end
    q_r, k_r, v_r = qkv.unbind(dim=1)
    q_r = (F.normalize(q_r.float(), dim=-1) * qg.float() * math.sqrt(D)).to(torch.float16)
    k_r = (F.normalize(k_r.float(), dim=-1) * kg.float() * math.sqrt(D)).to(torch.float16)
    q_r = torch.view_as_real(torch.view_as_complex(q_r.float().reshape(N, H, -1, 2)) * phases.unsqueeze(-2)).reshape(N, H, D).to(torch.float16)
    k_r = torch.view_as_real(torch.view_as_complex(k_r.float().reshape(N, H, -1, 2)) * phases.unsqueeze(-2)).reshape(N, H, D).to(torch.float16)

    out_ref = F.scaled_dot_product_attention(
        q_r.unsqueeze(0).transpose(1, 2),
        k_r.unsqueeze(0).transpose(1, 2),
        v_r.unsqueeze(0).transpose(1, 2),
    )
    out_opt = F.scaled_dot_product_attention(q_f, k_f, v_f)
    cos_sim = F.cosine_similarity(out_opt.float().flatten(), out_ref.float().flatten(), dim=0).item()
    assert cos_sim > 0.99999, f"SDPA cosine sim too low: {cos_sim}"


def test_chunked_explicit_subm_conv3d_exact_match():
    flex_gemm = pytest.importorskip("flex_gemm")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    g = torch.arange(32, device="cuda")
    gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
    r = ((gx - 15.5) ** 2 + (gy - 15.5) ** 2 + (gz - 15.5) ** 2).sqrt()
    mask = (r >= 10.0) & (r <= 12.0)
    coords = torch.cat([torch.zeros(mask.sum(), 1, device="cuda", dtype=torch.int32), torch.nonzero(mask).int()], dim=1)
    N, C = coords.shape[0], 128

    torch.manual_seed(123)
    feats = torch.randn(N, C, device="cuda", dtype=torch.float16) * 0.5
    weight = torch.randn(C, 3, 3, 3, C, device="cuda", dtype=torch.float16) * 0.05
    bias = torch.randn(C, device="cuda", dtype=torch.float16) * 0.1
    shape = torch.Size([1, C, 32, 32, 32])

    flex_gemm.ops.spconv.set_algorithm(flex_gemm.ops.spconv.Algorithm.EXPLICIT_GEMM)
    ref_out, ncache = flex_gemm.ops.spconv.sparse_submanifold_conv3d(feats, coords, shape, weight, bias, None, (1, 1, 1))
    # Force multi-chunk execution via tiny max_buf_mb=4
    opt_out = k.chunked_explicit_subm_conv3d(feats, ncache, weight, bias, max_buf_mb=4)

    max_diff = (ref_out.float() - opt_out.float()).abs().max().item()
    cos_sim = F.cosine_similarity(ref_out.float().flatten(), opt_out.float().flatten(), dim=0).item()
    # Allow <= 2 FP16 ULPs (~0.008 at mag ~4) from chunked vs unchunked cuBLAS split-K tile order
    assert max_diff < 1e-2, f"Chunked SpConv3D max_diff={max_diff}"
    assert cos_sim > 0.99999, f"Chunked SpConv3D cos={cos_sim}"


def test_neg_cond_analytical_collapse_exact():
    from pixal3d_t4_engine import _precompute_zero_neg_cross_out

    # Minimal mock matching ProjectAttention + MultiHeadAttention structure
    class MockCross(torch.nn.Module):
        def __init__(self, c=256, ctx_c=128, heads=4):
            super().__init__()
            self.num_heads = heads
            self.head_dim = c // heads
            self.ctx_channels = ctx_c
            self.to_q = torch.nn.Linear(c, c, bias=True)
            self.to_kv = torch.nn.Linear(ctx_c, c * 2, bias=True)
            self.to_out = torch.nn.Linear(c, c, bias=True)

        def forward(self, x, g):
            B, L, C = x.shape
            Lkv = g.shape[1]
            q = self.to_q(x).reshape(B, L, self.num_heads, self.head_dim).transpose(1, 2)
            k, v = self.to_kv(g).reshape(B, Lkv, 2, self.num_heads, self.head_dim).unbind(dim=2)
            k, v = k.transpose(1, 2), v.transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, C)
            return self.to_out(out)

    class MockProjAttn(torch.nn.Module):
        def __init__(self, c=256, ctx_c=128, proj_c=256):
            super().__init__()
            self.cross_attn_block = MockCross(c, ctx_c)
            self.proj_linear = torch.nn.Linear(proj_c, c, bias=True)

        def forward(self, x, g, p):
            return self.cross_attn_block(x, g) + self.proj_linear(p)

    torch.manual_seed(0)
    mod = MockProjAttn().cuda().half().eval()
    x = torch.randn(1, 64, 256, device="cuda", dtype=torch.float16)
    g0 = torch.zeros(1, 5, 128, device="cuda", dtype=torch.float16)
    p0 = torch.zeros(1, 64, 256, device="cuda", dtype=torch.float16)

    with torch.inference_mode():
        ref = mod(x, g0, p0)
        collapsed = _precompute_zero_neg_cross_out(mod, torch.float16).unsqueeze(1).expand_as(ref)
    assert (ref.float() - collapsed.float()).abs().max().item() < 1e-2
    assert F.cosine_similarity(ref.float().flatten(), collapsed.float().flatten(), dim=0).item() > 0.99999
