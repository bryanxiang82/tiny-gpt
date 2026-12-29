"""Compare the GPT-2 -> Llama-style architecture steps.

    python compare_arch.py                 # speed, size and KV cache of each step
    python compare_arch.py --runs out/ablation   # plus validation loss of trained runs

The steps are cumulative: each adds one Llama-style component to the previous.
Speed is one training step (forward + backward, bf16) at the TinyStories size,
best of several, on random data.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from tinygpt.model import GPT, GPTConfig

STEPS = {
    "1-gpt2": {},
    "2-rmsnorm": {"norm": "rmsnorm"},
    "3-rope": {"norm": "rmsnorm", "pos": "rope"},
    "4-swiglu": {"norm": "rmsnorm", "pos": "rope", "mlp": "swiglu"},
    "5-llama": {"norm": "rmsnorm", "pos": "rope", "mlp": "swiglu", "n_kv_head": 2, "bias": False},
}


def step_ms(model: GPT, batch: int, block: int, repeats: int = 10) -> float:
    x = torch.randint(0, model.config.vocab_size, (batch, block), device="cuda")
    times = []
    for i in range(repeats + 3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, x)
        loss.backward()
        torch.cuda.synchronize()
        if i >= 3:  # warm-up
            times.append(time.perf_counter() - start)
        model.zero_grad(set_to_none=True)
    return min(times) * 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", help="folder with trained runs named like the steps")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    base = dict(vocab_size=4096, block_size=256, n_layer=8, n_head=8, n_embd=512, dropout=0.0)
    print(f"{'step':10} | {'params':>7} | {'KV cache/token':>14} | {'train step':>10} | {'val loss':>8}")
    for name, options in STEPS.items():
        torch.manual_seed(0)
        config = GPTConfig(**base, **options)
        model = GPT(config).cuda().train()
        kv_bytes = config.n_layer * 2 * config.kv_heads * (config.n_embd // config.n_head) * 2  # bf16
        ms = step_ms(model, args.batch, config.block_size)
        val = ""
        ckpt = Path(args.runs or "", name, "ckpt.pt")
        if args.runs and ckpt.exists():
            val = f"{torch.load(ckpt, map_location='cpu', weights_only=True)['info']['val_loss']:.4f}"
        print(f"{name:10} | {model.num_params() / 1e6:6.2f}M | {kv_bytes / 1024:11.0f} KB | {ms:7.1f} ms | {val:>8}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
