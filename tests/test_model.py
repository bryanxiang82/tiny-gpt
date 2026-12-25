"""Properties a correct GPT must have, checked on a tiny model on the CPU."""

from __future__ import annotations

import math

import pytest
import torch

from tinygpt.model import GPT, GPTConfig, KVCache


def tiny(**overrides) -> GPT:
    config = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=4, n_embd=32,
                       dropout=0.0, attention="manual")
    for key, value in overrides.items():
        setattr(config, key, value)
    torch.manual_seed(0)
    return GPT(config).eval()


def test_output_shapes_and_initial_loss_near_random_guessing():
    model = tiny()
    idx = torch.randint(0, 50, (3, 10))
    targets = torch.randint(0, 50, (3, 10))
    logits, loss = model(idx, targets)

    assert logits.shape == (3, 10, 50)
    # Small initial weights give nearly uniform predictions: loss ~ ln(vocab).
    # (Not with targets = idx: through the tied embeddings, an untrained model
    # already leans towards repeating its input token.)
    assert abs(loss.item() - math.log(50)) < 0.2


def test_parameter_count_matches_the_formula():
    model = tiny()
    C, V, L, T = 32, 50, 2, 16
    per_block = (
        2 * 2 * C                    # two LayerNorms (weight + bias)
        + C * 3 * C + 3 * C          # c_attn
        + C * C + C                  # attention c_proj
        + C * 4 * C + 4 * C          # mlp c_fc
        + 4 * C * C + C              # mlp c_proj
    )
    expected = V * C + L * per_block + 2 * C  # tied embeddings, blocks, final LayerNorm
    assert model.num_params() == expected
    assert model.num_params(non_embedding=False) == expected + T * C


def test_weights_are_tied():
    model = tiny()
    assert model.lm_head.weight is model.transformer.wte.weight


@pytest.mark.parametrize("attention", ["manual", "sdpa"])
def test_future_tokens_do_not_change_earlier_predictions(attention):
    """Causality: the prediction at position t may only depend on tokens 0..t."""
    model = tiny(attention=attention)
    a = torch.randint(0, 50, (1, 12))
    b = a.clone()
    b[0, 7:] = (b[0, 7:] + 1) % 50  # change only the tokens from position 7 on

    logits_a, _ = model(a)
    logits_b, _ = model(b)

    assert torch.allclose(logits_a[0, :7], logits_b[0, :7], atol=1e-5)
    assert not torch.allclose(logits_a[0, 7:], logits_b[0, 7:], atol=1e-5)


def test_gradient_flows_only_from_the_past():
    """The loss at position 5 has zero gradient with respect to embeddings at positions > 5."""
    model = tiny()
    idx = torch.randint(0, 50, (1, 10))
    x = model.transformer.wte(idx).detach().requires_grad_(True)
    h = x + model.transformer.wpe(torch.arange(10))
    for block in model.transformer.h:
        h = block(h)
    model.lm_head(model.transformer.ln_f(h))[0, 5].sum().backward()

    per_position = x.grad[0].abs().sum(dim=-1)
    assert (per_position[:6] > 0).all()
    assert (per_position[6:] == 0).all()


def test_manual_attention_equals_pytorch_fused_attention():
    manual = tiny(attention="manual")
    fused = tiny(attention="sdpa")
    fused.load_state_dict(manual.state_dict())
    idx = torch.randint(0, 50, (2, 16))

    assert torch.allclose(manual(idx)[0], fused(idx)[0], atol=1e-5)


def test_rejects_sequences_longer_than_block_size():
    with pytest.raises(ValueError, match="block_size"):
        tiny()(torch.zeros(1, 17, dtype=torch.long))


def test_generate_appends_tokens_and_crops_context():
    model = tiny()
    out = model.generate(torch.zeros(1, 3, dtype=torch.long), max_new_tokens=20, temperature=1.0, top_k=5)
    assert out.shape == (1, 23)  # 20 new tokens; the context window (16) is cropped internally


def test_greedy_generation_is_deterministic_and_stops_at_stop_token():
    model = tiny()
    start = torch.zeros(1, 2, dtype=torch.long)
    a = model.generate(start, 10, temperature=0)
    b = model.generate(start, 10, temperature=0)
    assert torch.equal(a, b)

    first = a[0, 2].item()
    stopped = model.generate(start, 10, temperature=0, stop_token=first)
    assert stopped.shape == (1, 3)


# ---- KV cache ------------------------------------------------------------------

@pytest.mark.parametrize("attention", ["manual", "sdpa"])
@pytest.mark.parametrize("max_len", [None, 16])  # concatenating, preallocated
def test_cached_forward_matches_full_forward(attention, max_len):
    """Feeding a sequence in pieces through the cache gives the same logits as all at once."""
    model = tiny(attention=attention)
    idx = torch.randint(0, 50, (2, 12))
    full, _ = model(idx)

    cache = KVCache(model.config.n_layer, max_len=max_len)
    first, _ = model(idx[:, :5], cache=cache)        # prefill 5 tokens
    middle, _ = model(idx[:, 5:8], cache=cache)      # 3 at once, with a past
    singles = [model(idx[:, t:t + 1], cache=cache)[0] for t in range(8, 12)]  # one at a time
    pieces = torch.cat([first, middle, *singles], dim=1)

    assert cache.length == 12
    assert torch.allclose(full, pieces, atol=1e-5)


def test_cache_size_is_layers_x_keys_and_values():
    model = tiny()
    cache = KVCache(model.config.n_layer)
    model(torch.randint(0, 50, (3, 10)), cache=cache)
    # 2 layers x (k and v) x batch 3 x 10 tokens x 32 channels x 4 bytes
    assert cache.nbytes() == 2 * 2 * 3 * 10 * 32 * 4

    preallocated = KVCache(model.config.n_layer, max_len=16)
    model(torch.randint(0, 50, (3, 10)), cache=preallocated)
    assert preallocated.length == 10
    assert preallocated.nbytes() == 2 * 2 * 3 * 16 * 32 * 4  # room for the whole window


def test_cache_cannot_grow_past_block_size():
    model = tiny()
    cache = KVCache(model.config.n_layer)
    model(torch.zeros(1, 16, dtype=torch.long), cache=cache)
    with pytest.raises(ValueError, match="block_size"):
        model(torch.zeros(1, 1, dtype=torch.long), cache=cache)


@pytest.mark.parametrize("attention", ["manual", "sdpa"])
def test_generation_with_and_without_cache_is_identical(attention):
    """Greedy decoding, past the 16-token window so the full-window fallback runs too."""
    model = tiny(attention=attention)
    start = torch.randint(0, 50, (2, 5))
    with_cache = model.generate(start, 30, temperature=0, use_cache=True)
    without = model.generate(start, 30, temperature=0, use_cache=False)
    assert torch.equal(with_cache, without)


def test_model_can_memorize_one_batch():
    """If a model can't overfit a single batch, something in it is broken."""
    model = tiny().train()
    optimizer = model.configure_optimizer(lr=3e-3, weight_decay=0.0)
    torch.manual_seed(1)
    x = torch.randint(0, 50, (4, 16))
    y = torch.roll(x, -1, dims=1)
    for _ in range(300):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1


def test_weight_decay_only_on_matrices():
    groups = tiny().configure_optimizer(lr=1e-3, weight_decay=0.1).param_groups
    assert all(p.dim() >= 2 for p in groups[0]["params"]) and groups[0]["weight_decay"] == 0.1
    assert all(p.dim() < 2 for p in groups[1]["params"]) and groups[1]["weight_decay"] == 0.0
