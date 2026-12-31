"""910 FP16/BF16 forward regressions for fused KV packing and ND fallback."""

import importlib

import pytest


@pytest.fixture(scope="module")
def npu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "Ascend950" in torch.npu.get_device_name():
        pytest.skip("requires an Ascend 910 NPU")
    return torch


def _check_rows(torch, q, k, v, out, lse, causal):
    """Sample boundaries without materializing the full long-context attention matrix."""
    sq, heads, dim = q.shape
    sk, kv_heads, _ = k.shape
    rows = sorted(
        {i for i in (0, 1, 63, 64, 127, 128, 511, 512, sq - sk - 1, sq - sk, sq - 1) if 0 <= i < sq}
    )
    group = heads // kv_heads
    query = q[rows].transpose(0, 1).reshape(kv_heads, group * len(rows), dim).float()
    scores = (query @ k.permute(1, 2, 0).float()) * (dim**-0.5)
    if causal:
        keep = torch.arange(sk)[None, :] <= torch.tensor(rows)[:, None] + sk - sq
        scores.view(heads, len(rows), sk).masked_fill_(~keep, float("-inf"))
    expected = scores.softmax(-1).nan_to_num() @ v.transpose(0, 1).float()
    expected = expected.reshape(heads, len(rows), dim).transpose(0, 1)
    expected_lse = scores.logsumexp(-1).reshape(heads, len(rows))
    expected_lse.masked_fill_(expected_lse.isneginf(), float("inf"))
    torch.testing.assert_close(out[rows].float(), expected, atol=0.005, rtol=0.02)
    torch.testing.assert_close(lse[:, rows], expected_lse, atol=4e-5, rtol=4e-5)


@pytest.mark.parametrize(
    "version,causal,sq,sk,h,hk,d",
    [
        (2, False, 1024, 2048, 8, 2, 72),
        (3, False, 1024, 2048, 8, 2, 128),
        (4, False, 1024, 2048, 8, 2, 192),
        (2, False, 1027, 2049, 8, 2, 72),  # partial Q and one valid KV row in the last strip
        (3, True, 1024, 2111, 8, 2, 72),  # 63 valid rows in the last strip
        (4, False, 1024, 2112, 2, 2, 72),  # complete strips but a partial V tile
        # S-major full MHA tiles followed by a partial Q tile in each batch.
        (2, False, 259, 513, 5, 5, 128),  # ND
        (3, False, 2049, 2055, 3, 3, 128),  # NZ at 16 full scans
        (4, False, 513, 1025, 4, 4, 72),  # NZ with padding at four full scans
        (2, False, 1025, 2049, 2, 2, 192),  # NZ at eight full scans
        (2, True, 4096, 8192, 1, 1, 192),  # packed KV with partial causal V tiles
        (3, True, 1024, 2048, 8, 2, 128),  # packed causal GQA
        (4, True, 4608, 4096, 2, 2, 72),  # packed KV with fully masked leading tiles
        (4, False, 2048, 2048, 1, 1, 192),  # high reuse with one KV head
        (4, False, 512, 65536, 1, 1, 192),  # no expansion beyond 192
        (4, False, 512, 131072, 1, 1, 72),  # physical width 80
        (2, True, 512, 131072, 1, 1, 72),  # causal NZ, width 80
        (3, True, 1024, 65536, 1, 1, 192),  # causal NZ, width 192
        (2, True, 1024, 65536, 2, 2, 72),  # interleaved heads, NZ width 80
        (3, False, 512, 131072, 4, 2, 56),  # GQA, NZ width 64
        (4, True, 128, 2048, 32, 1, 72),  # 128 tiles across Q heads
        (4, True, 2048, 32768, 8, 1, 72),  # MQA, NZ width 80
        (4, True, 2048, 131072, 2, 2, 72),  # rounded causal reuse selects NZ
        (4, True, 8193, 8192, 1, 1, 72),  # fully masked first row and a partial Q tile
    ],
)
def test_dense_output_and_lse(npu, version, causal, sq, sk, h, hk, d):
    torch = npu
    api = importlib.import_module("flash_attn_npu" if version == 2 else f"flash_attn_npu_{version}")
    rng = torch.Generator().manual_seed(917)
    batch = 1 if hk == 1 else 2
    q = torch.randn(batch, sq, h, d, dtype=torch.bfloat16, generator=rng)
    k, v = torch.randn(2, batch, sk, hk, d, dtype=torch.bfloat16, generator=rng)
    kwargs = {"return_lse": True} if version == 4 else {"return_attn_probs": True}
    with torch.inference_mode():
        result = api.flash_attn_func(q.npu(), k.npu(), v.npu(), causal=causal, **kwargs)
        out, lse = result[0].cpu(), result[1].cpu()
    for i in range(batch):
        _check_rows(torch, q[i], k[i], v[i], out[i], lse[i], causal)


@pytest.mark.parametrize(
    "version,causal,ql,kl,used_q,used_k",
    [
        (2, False, (1024, 1024), (2048, 2048), None, None),  # direct strip indexing
        (3, True, (1152, 896), (1536, 2560), None, None),  # full strips, unequal lengths
        (4, True, (1021, 1027), (2049, 2111), None, None),  # two partial strips
        (3, True, (1024, 1024), (4096, 4096), None, (2049, 1535)),  # storage exceeds max used
        (4, False, (1024, 1024), (4096, 4096), (887, 1024), (1535, 2049)),
        (4, True, (1024, 1024), (2048, 2048), (64, 128), None),  # insufficient effective reuse
    ],
)
def test_tnd_output_and_lse(npu, version, causal, ql, kl, used_q, used_k):
    torch = npu
    api = importlib.import_module("flash_attn_npu" if version == 2 else f"flash_attn_npu_{version}")
    rng = torch.Generator().manual_seed(917)
    q = torch.randn(sum(ql), 8, 72, dtype=torch.bfloat16, generator=rng)
    k, v = torch.randn(2, sum(kl), 2, 72, dtype=torch.bfloat16, generator=rng)
    cq, ck = (0, ql[0], sum(ql)), (0, kl[0], sum(kl))
    kwargs = {"return_lse": True} if version == 4 else {"return_attn_probs": True}
    if used_q:
        kwargs["seqused_q"] = torch.tensor(used_q, dtype=torch.int32).npu()
    if used_k:
        kwargs["seqused_k"] = torch.tensor(used_k, dtype=torch.int32).npu()
        for b, length in enumerate(used_k):
            k[ck[b] + length : ck[b + 1]] = float("nan")
            v[ck[b] + length : ck[b + 1]] = float("nan")
    with torch.inference_mode():
        result = api.flash_attn_varlen_func(
            q.npu(),
            k.npu(),
            v.npu(),
            cu_seqlens_q=torch.tensor(cq, dtype=torch.int32).npu(),
            cu_seqlens_k=torch.tensor(ck, dtype=torch.int32).npu(),
            max_seqlen_q=max(ql),
            max_seqlen_k=max(used_k or kl),
            causal=causal,
            **kwargs,
        )
        out, lse = result[0].cpu(), result[1].cpu()
    for b in range(len(ql)):
        qs = slice(cq[b], cq[b] + (used_q or ql)[b])
        ks = slice(ck[b], ck[b] + (used_k or kl)[b])
        _check_rows(torch, q[qs], k[ks], v[ks], out[qs], lse[:, qs], causal)


@pytest.mark.parametrize("version", [2, 3, 4])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_fused_cache_permuted_pages(npu, version, causal, dtype):
    """Use the same logical KV in dense and reversed physical page order."""
    torch = npu
    dtype = getattr(torch, dtype)
    api = importlib.import_module("flash_attn_npu" if version == 2 else f"flash_attn_npu_{version}")
    sk, dim, page = 2048, 72, 128
    # An odd row count leaves both O and LSE with a partial 32-byte write on invalid pages.
    if dtype == torch.float16 and not causal:
        batch, sq, heads, kv_heads = 1, 2049, 1, 1
    else:
        batch, sq, heads, kv_heads = 2, 1024, 8, 2
    rng = torch.Generator().manual_seed(211)
    q_cpu = torch.randn(batch, sq, heads, dim, dtype=dtype, generator=rng)
    q = q_cpu.npu()
    k, v = torch.randn(2, batch, sk, kv_heads, dim, dtype=dtype, generator=rng)
    lengths = torch.full((batch,), sk, dtype=torch.int32).npu()
    pages = batch * sk // page
    # The final column is outside cache_seqlens and may contain a sentinel.
    table = torch.full((batch, sk // page + 1), -1, dtype=torch.int32)
    table[:, :-1] = torch.arange(pages - 1, -1, -1, dtype=torch.int32).view(batch, -1)

    def run(key, value, mapping):
        if version == 4:
            return api.flash_attn_varlen_func(
                q, key, value, seqused_k=lengths, page_table=mapping, causal=causal, return_lse=True
            )
        kwargs = {"page_table" if version == 3 else "block_table": mapping}
        return api.flash_attn_with_kvcache(
            q, key, value, cache_seqlens=lengths, causal=causal, return_softmax_lse=True, **kwargs
        )

    def reorder(tensor):
        return tensor.view(pages, page, kv_heads, dim).flip(0).npu()

    with torch.inference_mode():
        dense = run(k.npu(), v.npu(), None)
        if causal:
            # Dense and paged caches share the packed path. Check it against independent rows.
            _check_rows(torch, q_cpu[0], k[0], v[0], dense[0][0].cpu(), dense[1][0].cpu(), causal)
        key, value = reorder(k), reorder(v)
        paged = run(key, value, table.npu())
        torch.testing.assert_close(paged, dense, rtol=0, atol=0)
        for invalid in (-1, pages):
            table[-1, -2] = invalid
            out, lse = run(key, value, table.npu())
            assert torch.isnan(out).all() and torch.isnan(lse).all()
