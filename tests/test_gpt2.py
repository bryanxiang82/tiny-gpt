"""Our GPT matches Hugging Face's GPT-2 when given the same weights.

Uses a small randomly initialized GPT-2, so no download is needed.
"""

from __future__ import annotations

import pytest
import torch

from tinygpt.gpt2 import convert_state_dict, gpt2_config
from tinygpt.model import GPT

transformers = pytest.importorskip("transformers")


def small_pair():
    torch.manual_seed(0)
    hf_config = transformers.GPT2Config(
        vocab_size=100, n_positions=32, n_embd=48, n_layer=2, n_head=4,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
    )
    hf = transformers.GPT2LMHeadModel(hf_config).eval()
    ours = GPT(gpt2_config(vocab_size=100, block_size=32, n_embd=48, n_layer=2, n_head=4)).eval()
    ours.load_state_dict(convert_state_dict(hf.state_dict()), strict=True)
    return hf, ours


def test_conversion_transposes_conv1d_weights():
    hf, ours = small_pair()
    theirs = hf.state_dict()["transformer.h.0.attn.c_attn.weight"]  # (in, out)
    assert theirs.shape == (48, 144)
    assert torch.equal(ours.transformer.h[0].attn.c_attn.weight, theirs.t())  # (out, in)
    assert torch.equal(ours.transformer.h[0].attn.c_attn.bias, hf.state_dict()["transformer.h.0.attn.c_attn.bias"])


@pytest.mark.parametrize("attention", ["manual", "sdpa"])
def test_same_logits_as_hugging_face(attention):
    hf, ours = small_pair()
    for block in ours.transformer.h:
        block.attn.attention = attention
    idx = torch.randint(0, 100, (2, 20))
    with torch.no_grad():
        assert torch.allclose(ours(idx)[0], hf(idx).logits, atol=1e-5)
