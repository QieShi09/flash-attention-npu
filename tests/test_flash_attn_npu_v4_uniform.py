# Copyright (c) 2026, Minghua Shen.
"""Dense BF16 scheduling, LSE layout, and split-reduction regression tests."""

import pytest
import torch
import torch_npu

from flash_attn_npu_4 import flash_attn_func, flash_attn_varlen_func


pytestmark = pytest.mark.skipif(
    "Ascend950" not in torch_npu.npu.get_device_name(), reason="Ascend 950 FA4"
)


def _reference(q, k, v, scale):
    q, k, v = (x.float().transpose(1, 2) for x in (q, k, v))
    group = q.size(1) // k.size(1)
    scores = (q @ k.repeat_interleave(group, 1).transpose(2, 3)) * scale
    out = scores.softmax(-1) @ v.repeat_interleave(group, 1)
    return out.transpose(1, 2), scores.logsumexp(-1)


def _check(out, lse, ref, ref_lse):
    torch.testing.assert_close(out.cpu().float(), ref, atol=0.012, rtol=0.01)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=2e-4, rtol=2e-5)


@pytest.mark.parametrize("dim", [64, 128, 192, 256, 512])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "batch,sq,sk,hq,hk",
    [
        (3, 1, 113, 15, 3),  # One KV tile
        (1, 1, 16519, 9, 1),  # Multiple UB reduction widths, odd group
        (2, 1, 2057, 34, 2),  # Spans both DN subblocks, uneven split
        (1, 1, 8257, 65, 1),  # Full-device split with partial last row tile
        (9, 1, 263, 12, 4),  # Uneven work per core
        (3, 256, 384, 12, 3),  # Reuse three KV slots across Q tiles
        (2, 512, 512, 12, 3),  # Four KV slots, head and batch transitions
        (2, 256, 256, 12, 3),  # Reuse when only two tile pairs fit
        (2, 128, 128, 24, 6),  # Pipeline drains across tasks
        # Three Q tiles per head, including a one-row tail. Round-robin
        # assignment crosses heads and batches with one or two PVs pending.
        (3, 257, 103, 12, 3),
        (3, 257, 193, 12, 3),
        (2, 131, 399, 6, 2),  # Tails on both axes
        (1, 256, 768, 6, 6),  # Streamed MHA
        (1, 256, 4096, 4, 2),  # Long online reduction with scale updates
    ],
)
def test_uniform_forward(dim, packed, batch, sq, sk, hq, hk):
    generator = torch.Generator().manual_seed(2026)
    q, k, v = [
        torch.randn(batch, length, heads, dim, dtype=torch.bfloat16, generator=generator)
        for length, heads in ((sq, hq), (sk, hk), (sk, hk))
    ]
    scale = 0.075
    ref, ref_lse = _reference(q, k, v, scale)
    if packed:
        cu = torch.arange(batch + 1, dtype=torch.int32)
        out, lse = flash_attn_varlen_func(
            *(x.flatten(0, 1).npu() for x in (q, k, v)),
            cu_seqlens_q=(cu * sq).npu(),
            cu_seqlens_k=(cu * sk).npu(),
            max_seqlen_q=sq,
            max_seqlen_k=sk,
            softmax_scale=scale,
            return_lse=True,
        )
        _check(out, lse, ref.flatten(0, 1), ref_lse.transpose(0, 1).reshape(hq, batch * sq))
    else:
        out, lse = flash_attn_func(q.npu(), k.npu(), v.npu(), softmax_scale=scale, return_lse=True)
        _check(out, lse, ref, ref_lse)


def test_uniform_ragged_fallback():
    dim = 128
    generator = torch.Generator().manual_seed(100)
    cuq = torch.tensor([0, 1, 19, 22], dtype=torch.int32)
    cuk = torch.tensor([0, 37, 210, 355], dtype=torch.int32)
    q, k, v = [
        torch.randn(length, heads, dim, dtype=torch.bfloat16, generator=generator)
        for length, heads in ((22, 6), (355, 2), (355, 2))
    ]
    out, lse = flash_attn_varlen_func(
        q.npu(),
        k.npu(),
        v.npu(),
        cu_seqlens_q=cuq.npu(),
        cu_seqlens_k=cuk.npu(),
        max_seqlen_q=18,
        max_seqlen_k=173,
        return_lse=True,
    )
    for i in range(3):
        qs = slice(cuq[i], cuq[i + 1])
        ks = slice(cuk[i], cuk[i + 1])
        ref, ref_lse = _reference(q[None, qs], k[None, ks], v[None, ks], dim**-0.5)
        _check(out[qs], lse[:, qs], ref[0], ref_lse[0])


@pytest.mark.parametrize("dim", [64, 128, 192, 256, 512])
@pytest.mark.parametrize("packed", [False, True])
def test_uniform_prefill_gradients(dim, packed):
    generator = torch.Generator().manual_seed(179)
    batch, length, hq, hk = 2, 256, 6, 2
    cpu = [
        torch.randn(batch, length, heads, dim, dtype=torch.bfloat16, generator=generator)
        for heads in (hq, hk, hk)
    ]
    fp32 = [x.float().requires_grad_() for x in cpu]
    qkv = [(x.flatten(0, 1) if packed else x).npu().requires_grad_() for x in cpu]
    ref, _ = _reference(*fp32, dim**-0.5)
    if packed:
        cu = (torch.arange(batch + 1, dtype=torch.int32) * length).npu()
        out = flash_attn_varlen_func(
            *qkv, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=length, max_seqlen_k=length
        )
    else:
        out = flash_attn_func(*qkv)
    dout = torch.randn(cpu[0].shape, dtype=torch.bfloat16, generator=generator)
    grads = torch.autograd.grad(out, qkv, dout.reshape(out.shape).npu())
    gold = torch.autograd.grad(ref, fp32, dout.float())
    for result, expected in zip(grads, gold):
        torch.testing.assert_close(
            result.cpu().float().view_as(expected), expected, atol=0.015, rtol=0.025
        )


@pytest.mark.parametrize("dim", [64, 128, 192, 256, 512])
def test_uniform_split_override(dim):
    generator = torch.Generator().manual_seed(207)
    q, k, v = [
        torch.randn(2, length, heads, dim, dtype=torch.bfloat16, generator=generator)
        for length, heads in ((1, 8), (2051, 2), (2051, 2))
    ]
    out, lse = flash_attn_func(q.npu(), k.npu(), v.npu(), num_splits=1, return_lse=True)
    _check(out, lse, *_reference(q, k, v, dim**-0.5))


@pytest.mark.parametrize("dim", [80, 160, 224])
def test_uniform_non_vector_width_fallback(dim):
    generator = torch.Generator().manual_seed(2026)
    q, k, v = [
        torch.randn(2, n, h, dim, dtype=torch.bfloat16, generator=generator)
        for n, h in [(17, 4), (237, 2), (237, 2)]
    ]
    out, lse = flash_attn_func(q.npu(), k.npu(), v.npu(), return_lse=True)
    _check(out, lse, *_reference(q, k, v, dim**-0.5))


@pytest.mark.parametrize("dim", [64, 80, 128, 160, 192, 224, 256, 512])
@pytest.mark.parametrize(
    "qlens,klens",
    [
        ([218, 221, 223, 227], [1, 129, 127, 257]),  # Equal task counts, different tails
        ([257, 0, 131, 1, 0, 192], [97, 3, 193, 31, 1, 259]),  # Empty Q and skipped batches
    ],
)
def test_packed_task_offsets(dim, qlens, klens):
    # Physical regions include padding. Used lengths alone cannot locate later batches.
    generator = torch.Generator().manual_seed(471)
    q_used, k_used = (torch.tensor(x, dtype=torch.int32) for x in (qlens, klens))
    padding = torch.arange(1, len(qlens) + 1, dtype=torch.int32)
    cuq, cuk = [
        torch.cat([torch.zeros(1, dtype=torch.int32), x.cumsum(0, dtype=torch.int32)])
        for x in (q_used + padding, k_used + padding.flip(0))
    ]
    q, k, v = [
        torch.randn(int(n), heads, dim, dtype=torch.bfloat16, generator=generator)
        for n, heads in ((cuq[-1], 12), (cuk[-1], 4), (cuk[-1], 4))
    ]
    out, lse = flash_attn_varlen_func(
        q.npu(),
        k.npu(),
        v.npu(),
        cu_seqlens_q=cuq.npu(),
        cu_seqlens_k=cuk.npu(),
        seqused_q=q_used.npu(),
        seqused_k=k_used.npu(),
        max_seqlen_q=max(qlens),
        max_seqlen_k=max(klens),
        return_lse=True,
    )
    for i, (nq, nk) in enumerate(zip(qlens, klens)):
        if not nq:
            continue
        qs = slice(cuq[i], cuq[i] + nq)
        ks = slice(cuk[i], cuk[i] + nk)
        ref, ref_lse = _reference(q[None, qs], k[None, ks], v[None, ks], dim**-0.5)
        _check(out[qs], lse[:, qs], ref[0], ref_lse[0])
