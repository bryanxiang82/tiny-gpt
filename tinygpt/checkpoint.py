"""Saving and loading a trained model together with its tokenizer."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer, CharTokenizer, load_tokenizer


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_checkpoint(out_dir: Path, model: GPT, tokenizer_path: Path, info: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config.to_dict(), "model": model.state_dict(), "info": info},
               out_dir / "ckpt.pt")
    if tokenizer_path.resolve() != (out_dir / "tokenizer.json").resolve():
        shutil.copy(tokenizer_path, out_dir / "tokenizer.json")


def load_model(out_dir: str | Path, device: str | None = None
               ) -> tuple[GPT, CharTokenizer | BPETokenizer, dict]:
    """Returns (model in eval mode, tokenizer, training info)."""
    out_dir = Path(out_dir)
    device = device or default_device()
    ckpt = torch.load(out_dir / "ckpt.pt", map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, load_tokenizer(out_dir / "tokenizer.json"), ckpt.get("info", {})
