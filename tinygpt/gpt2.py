"""Load OpenAI's GPT-2 (124M) weights into our GPT class.

If our model is implemented exactly like GPT-2, its outputs match Hugging Face's
GPT2LMHeadModel to rounding error. Weights and config come from
https://huggingface.co/openai-community/gpt2 (model.safetensors, config.json).

Differences between the checkpoint and our model:
  - GPT-2 stores its Linear layers as "Conv1D", with the weight matrix
    transposed relative to nn.Linear: (in, out) instead of (out, in).
  - The checkpoint includes the causal mask ("attn.bias") as a tensor;
    ours is built in the constructor.
  - lm_head is tied to the token embedding, so it isn't stored separately.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .data import DATA_DIR
from .model import GPT, GPTConfig

GPT2_DIR = DATA_DIR / "gpt2"
GPT2_URL = "https://huggingface.co/openai-community/gpt2/resolve/main/{file}"
TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


def gpt2_config(**overrides) -> GPTConfig:
    """GPT-2 small: 12 layers, 12 heads, 768 channels, 1024-token context, 50257 tokens."""
    settings = dict(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768,
                    dropout=0.0, bias=True)
    return GPTConfig(**{**settings, **overrides})


def convert_state_dict(hf: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Hugging Face GPT-2 tensor names and layouts -> ours."""
    ours = {}
    for name, tensor in hf.items():
        name = name.removeprefix("transformer.")
        # ".attn.bias" is the stored mask; "attn.c_attn.bias" is a real weight.
        if name.endswith((".attn.bias", ".attn.masked_bias")) or name == "lm_head.weight":
            continue
        if name.endswith(TRANSPOSED):
            tensor = tensor.t()
        ours["transformer." + name] = tensor.contiguous()
    ours["lm_head.weight"] = ours["transformer.wte.weight"]
    return ours


def load_gpt2(weights: str | Path = GPT2_DIR / "model.safetensors", device: str = "cpu",
              **config_overrides) -> GPT:
    from safetensors.torch import load_file

    model = GPT(gpt2_config(**config_overrides))
    model.load_state_dict(convert_state_dict(load_file(str(weights))), strict=True)
    return model.to(device).eval()
