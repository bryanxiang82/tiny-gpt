"""The Llama-style options: RMSNorm, RoPE, SwiGLU, grouped-query attention."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tinygpt.model import GPT, GPTConfig, KVCache, RMSNorm, apply_rope, rope_cos_sin

LLAMA = dict(norm="rmsnorm", pos="rope", mlp="swiglu", n_kv_head=2, bias=False)


def tiny(**overrides) -> GPT:
    config = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=4, n_embd=32,
                       dropout=0.0, attention="manual")
    for key, value in overrides.items():
        setattr(config, key, value)
    torch.manual_seed(0)
    return GPT(config).eval()


def test_rmsnorm_matches_pytorch():
    x = torch.randn(3, 5, 32)
    norm = RMSNorm(32)
    nn_weight = torch.randn(32)
    norm.weight.data = nn_weight.clone()
    assert torch.allclose(norm(x), F.rms_norm(x, (32,), nn_weight, eps=1e-6), atol=1e-6)


def test_rope_scores_depend_only_on_relative_position():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def score(m: int, n: int) -> float:
        cos_m, sin_m = rope_cos_sin(torch.tensor([m]), 16, 10000.0)
        cos_n, sin_n = rope_cos_sin(torch.tensor([n]), 16, 10000.0)
        return (apply_rope(q, cos_m, sin_m) * apply_rope(k, cos_n, sin_n)).sum().item()

    assert score(7, 3) == pytest.approx(score(107, 103), rel=1e-4)  # same distance, far away
    assert score(7, 3) != pytest.approx(score(7, 5), rel=1e-3)      # different distance


def test_rope_is_a_rotation():
    x = torch.randn(2, 4, 6, 16)
    cos, sin = rope_cos_sin(torch.arange(6), 16, 10000.0)
    assert torch.allclose(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_llama_config_has_no_position_table_or_biases():
    model = tiny(**LLAMA)
    names = [n for n, _ in model.named_parameters()]
    assert not any("wpe" in n for n in names)
    assert not any(n.endswith(".bias") for n in names)


def test_swiglu_keeps_the_parameter_count_close():
    gelu, swiglu = tiny(), tiny(mlp="swiglu")
    mlp_params = lambda m: sum(p.numel() for n, p in m.named_parameters() if ".mlp." in n)  # noqa: E731
    assert abs(mlp_params(swiglu) / mlp_params(gelu) - 1) < 0.1


@pytest.mark.parametrize("attention", ["manual", "sdpa"])
def test_llama_style_is_causal(attention):
    model = tiny(attention=attention, **LLAMA)
    a = torch.randint(0, 50, (1, 12))
    b = a.clone()
    b[0, 7:] = (b[0, 7:] + 1) % 50
    la, lb = model(a)[0], model(b)[0]
    assert torch.allclose(la[0, :7], lb[0, :7], atol=1e-5)
    assert not torch.allclose(la[0, 7:], lb[0, 7:], atol=1e-5)


@pytest.mark.parametrize("attention", ["manual", "sdpa"])
def test_llama_style_cache_matches_full_forward(attention):
    model = tiny(attention=attention, **LLAMA)
    idx = torch.randint(0, 50, (2, 12))
    full = model(idx)[0]
    cache = KVCache(model.config.n_layer, max_len=16)
    pieces = [model(idx[:, :5], cache=cache)[0], model(idx[:, 5:8], cache=cache)[0]]
    pieces += [model(idx[:, t:t + 1], cache=cache)[0] for t in range(8, 12)]
    assert torch.allclose(full, torch.cat(pieces, dim=1), atol=1e-5)


def test_gqa_shrinks_the_kv_cache():
    def cache_bytes(**overrides) -> int:
        model = tiny(**overrides)
        cache = KVCache(model.config.n_layer)
        model(torch.randint(0, 50, (1, 10)), cache=cache)
        return cache.nbytes()

    assert cache_bytes(n_kv_head=2) * 2 == cache_bytes()      # 4 query heads share 2 KV heads
    assert cache_bytes(n_kv_head=1) * 4 == cache_bytes()      # multi-query attention


def test_generation_matches_without_cache_inside_the_window():
    model = tiny(**LLAMA)
    start = torch.randint(0, 50, (2, 3))
    assert torch.equal(model.generate(start, 12, temperature=0, use_cache=True),
                       model.generate(start, 12, temperature=0, use_cache=False))


def test_rope_cache_slides_past_the_window():
    """With RoPE the cache drops its oldest token instead of re-running the window."""
    model = tiny(**LLAMA)
    out = model.generate(torch.randint(0, 50, (1, 3)), 40, temperature=0)  # window is 16
    assert out.shape == (1, 43)

    cache = KVCache(model.config.n_layer, max_len=16)
    model(torch.randint(0, 50, (1, 16)), cache=cache)
    cache.drop_front(4)
    assert (cache.length, cache.start) == (12, 4)
    model(torch.randint(0, 50, (1, 1)), cache=cache)  # position 16, fits after sliding
    assert cache.length == 13
