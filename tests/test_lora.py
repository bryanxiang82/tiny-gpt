from __future__ import annotations

import torch
import torch.nn as nn

from tinygpt.lora import (
    LoRALinear, apply_lora, lora_layers, lora_state_dict, merge_lora, trainable_parameters,
)
from tinygpt.model import GPT, GPTConfig


def tiny() -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=4, n_embd=32,
                         dropout=0.0, attention="manual")).eval()


def test_starts_identical_to_the_base_model():
    model = tiny()
    idx = torch.randint(0, 50, (2, 10))
    before = model(idx)[0]
    apply_lora(model, r=4)
    assert torch.equal(model(idx)[0], before)  # B = 0


def test_only_adapters_train_and_count_is_small():
    model = apply_lora(tiny(), targets=("c_attn",), r=4)
    trainable, total = trainable_parameters(model)
    # Per layer: A (4 x 32) + B (96 x 4) = 512; two layers.
    assert trainable == 2 * (4 * 32 + 96 * 4)
    assert trainable / total < 0.05  # 3.6% in this tiny model; far less in real ones
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    assert len(lora_layers(model)) == 2


def test_targets_select_layers():
    model = apply_lora(tiny(), targets=("c_attn", "c_fc"))
    wrapped = {n for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    assert wrapped == {f"transformer.h.{i}.{name}" for i in range(2) for name in ("attn.c_attn", "mlp.c_fc")}


def test_merge_gives_the_same_outputs():
    model = apply_lora(tiny(), r=4)
    for layer in lora_layers(model):
        nn.init.normal_(layer.lora_B, std=0.5)  # pretend it was trained
    idx = torch.randint(0, 50, (2, 10))
    adapted = model(idx)[0]

    merge_lora(model)
    assert torch.allclose(model(idx)[0], adapted, atol=1e-5)

    layer = lora_layers(model)[0]
    layer.unmerge()
    assert torch.allclose(model(idx)[0], adapted, atol=1e-5)


def test_training_moves_only_the_adapters():
    model = apply_lora(tiny(), r=4).train()
    frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randint(0, 50, (4, 16))
    y = torch.roll(x, -1, dims=1)
    first = None
    for _ in range(50):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < first
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)


def test_state_dict_has_only_adapter_weights():
    sd = lora_state_dict(apply_lora(tiny(), r=4))
    assert sd and all("lora_A" in k or "lora_B" in k for k in sd)
