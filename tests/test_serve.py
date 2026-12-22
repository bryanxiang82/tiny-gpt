from __future__ import annotations

import torch
from fastapi.testclient import TestClient

from serve import create_app
from tinygpt.checkpoint import save_checkpoint
from tinygpt.model import GPT, GPTConfig
from tinygpt.tokenizer import CharTokenizer


def make_app(tmp_path):
    tok = CharTokenizer.train("abcdefgh \n")
    tok.save(tmp_path / "tokenizer.json")
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=16, n_layer=1, n_head=2, n_embd=16))
    save_checkpoint(tmp_path, model, tmp_path / "tokenizer.json", {"preset": "test", "iter": 0, "val_loss": 2.3})
    return TestClient(create_app(str(tmp_path), device="cpu"))


def test_generate_info_and_tokenize(tmp_path):
    client = make_app(tmp_path)

    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/info").json()
    assert info["tokenizer"] == "char" and info["val_loss"] == 2.3

    body = {"prompt": "abc", "max_new_tokens": 12, "seed": 7}
    first = client.post("/generate", json=body).json()
    assert len(first["text"]) == 12 and set(first["text"]) <= set("abcdefgh \n")
    assert client.post("/generate", json=body).json() == first  # same seed, same text

    assert client.post("/tokenize", json={"text": "bad"}).json()["tokens"] == ["b", "a", "d"]


def test_bad_requests(tmp_path):
    client = make_app(tmp_path)
    assert client.post("/generate", json={"prompt": "xyz"}).status_code == 400  # unknown characters
    assert client.post("/generate", json={"max_new_tokens": 5000}).status_code == 422
