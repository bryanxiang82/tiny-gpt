"""Measure generation speed: with and without the KV cache, at several batch sizes.

    python bench.py out/tinystories
    python bench.py out/tinystories --new-tokens 200 --batch-sizes 1 8 32 --bf16
    python bench.py gpt2 --new-tokens 500 --batch-sizes 1 8       # OpenAI's GPT-2, see gpt2_demo.py

Each configuration generates the same number of new tokens for every sequence
in the batch (no early stop), after one warm-up run, and keeps the fastest of
--repeat runs.
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext

import torch

from tinygpt.checkpoint import default_device, load_model


def timed_generate(model, prompt: torch.Tensor, new_tokens: int, use_cache: bool, autocast) -> float:
    if prompt.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    with autocast:
        model.generate(prompt, new_tokens, temperature=1.0, top_k=50, use_cache=use_cache)
    if prompt.is_cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--new-tokens", type=int, default=200)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--device")
    parser.add_argument("--bf16", action="store_true", help="bfloat16 autocast (GPU)")
    parser.add_argument("--repeat", type=int, default=3,
                        help="runs per configuration; the fastest counts (laptop clocks vary)")
    args = parser.parse_args()

    if args.model_dir == "gpt2":
        import tiktoken

        from tinygpt.gpt2 import load_gpt2

        model = load_gpt2(device=args.device or default_device())
        tokenizer, info = tiktoken.get_encoding("gpt2"), {"preset": "gpt2"}
    else:
        model, tokenizer, info = load_model(args.model_dir, args.device)
    device = next(model.parameters()).device
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if args.bf16 and device.type == "cuda" else nullcontext()
    ids = tokenizer.encode(args.prompt)
    new_tokens = min(args.new_tokens, model.config.block_size - len(ids))
    cfg = model.config
    print(f"{info.get('preset')}: {model.num_params() / 1e6:.1f}M parameters, {device}, "
          f"{'bf16' if args.bf16 else 'fp32'}, prompt {len(ids)} tokens, {new_tokens} new tokens per sequence\n")

    print(f"{'batch':>5} | {'no cache tok/s':>14} | {'cache tok/s':>11} | {'speed-up':>8} | "
          f"{'ms/step (cache)':>15} | {'cache memory':>12}")
    torch.manual_seed(0)
    for batch in args.batch_sizes:
        prompt = torch.tensor([ids] * batch, dtype=torch.long, device=device)
        results = {}
        for use_cache in (False, True):
            timed_generate(model, prompt, 8, use_cache, autocast)  # warm-up
            seconds = min(timed_generate(model, prompt, new_tokens, use_cache, autocast)
                          for _ in range(args.repeat))
            results[use_cache] = (batch * new_tokens / seconds, seconds / new_tokens * 1000)
        # Size of a full cache for this batch: layers x (k, v) x batch x tokens x channels.
        dtype_bytes = 2 if args.bf16 else 4
        cache_mb = cfg.n_layer * 2 * batch * (len(ids) + new_tokens) * cfg.n_embd * dtype_bytes / 1e6
        print(f"{batch:>5} | {results[False][0]:>14,.0f} | {results[True][0]:>11,.0f} | "
              f"{results[True][0] / results[False][0]:>7.1f}x | {results[True][1]:>15.1f} | {cache_mb:>9.1f} MB")


if __name__ == "__main__":
    main()
