"""Fine-tune the TinyStories model on Shakespeare: LoRA vs full fine-tuning.

    python finetune_lora.py --mode lora --targets c_attn
    python finetune_lora.py --mode lora --targets c_attn c_fc mlp.c_proj attn.c_proj
    python finetune_lora.py --mode full

Reports, before and after: loss on Shakespeare (the new task) and on
TinyStories (the old one: how much the model forgot), trainable parameters,
time, and samples. Shakespeare is encoded with the TinyStories tokenizer, so
the vocabulary stays the same.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from tinygpt.batches import Batches
from tinygpt.checkpoint import load_model
from tinygpt.data import DATA_DIR, write_ids
from tinygpt.lora import apply_lora, lora_state_dict, merge_lora, trainable_parameters

ROOT = Path(__file__).resolve().parent


def shakespeare_bins(tokenizer) -> tuple[Path, Path]:
    """Shakespeare in the TinyStories tokenizer's ids (made once)."""
    folder = DATA_DIR / "shakespeare"
    train, val = folder / "tinystories_bpe_train.bin", folder / "tinystories_bpe_val.bin"
    if not train.exists():
        text = (folder / "input.txt").read_text(encoding="utf-8")
        ids = np.asarray(tokenizer.encode(text), dtype=np.uint16)
        split = int(len(ids) * 0.9)
        write_ids(ids[:split], train)
        write_ids(ids[split:], val)
    return train, val


@torch.no_grad()
def loss_on(model, batches: Batches, iters: int, autocast) -> float:
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = batches.get()
        with autocast:
            total += model(x, y)[1].item()
    model.train()
    return total / iters


def sample(model, tokenizer, prompt: str, device: str, autocast, tokens: int = 80) -> str:
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt)], device=device)
    with autocast:
        out = model.generate(ids, tokens, temperature=0.8, top_k=50)
    model.train()
    return tokenizer.decode(out[0].tolist()).split("<|endoftext|>")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="out/tinystories")
    parser.add_argument("--mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--targets", nargs="+", default=["c_attn"])
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, help="default 2e-3 for LoRA, 1e-4 for full")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, tokenizer, _ = load_model(args.base)
    device = str(next(model.parameters()).device)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()
    block = model.config.block_size

    train_bin, val_bin = shakespeare_bins(tokenizer)
    shakespeare = Batches(train_bin, block, args.batch_size, device)
    shakespeare_val = Batches(val_bin, block, args.batch_size, device)
    stories_val = Batches(DATA_DIR / "tinystories" / "val.bin", block, args.batch_size, device)

    def evaluate() -> dict:
        return {"shakespeare": loss_on(model, shakespeare_val, 30, autocast),
                "tinystories": loss_on(model, stories_val, 30, autocast)}

    before = evaluate()
    if args.mode == "lora":
        apply_lora(model, targets=tuple(args.targets), r=args.r, alpha=args.alpha)
        lr = args.lr or 2e-3
        label = f"lora r={args.r} on {'+'.join(args.targets)}"
    else:
        lr = args.lr or 1e-4
        label = "full fine-tuning"
    model.train()
    trainable, total = trainable_parameters(model)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    print(f"{label}: training {trainable:,} of {total:,} parameters ({trainable / total:.2%}), lr {lr}")
    print(f"before: Shakespeare loss {before['shakespeare']:.3f}, TinyStories loss {before['tinystories']:.3f}")

    started = time.time()
    for step in range(args.steps):
        for group in optimizer.param_groups:  # short warmup, then cosine decay
            warm = min(1.0, (step + 1) / 50)
            group["lr"] = lr * warm * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        x, y = shakespeare.get()
        with autocast:
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if (step + 1) % 200 == 0:
            print(f"  step {step + 1}: train loss {loss.item():.3f}")
    minutes = (time.time() - started) / 60

    after = evaluate()
    print(f"after:  Shakespeare loss {after['shakespeare']:.3f}, TinyStories loss {after['tinystories']:.3f} "
          f"({minutes:.1f} min)")
    print(f"\n[Once upon a time] {sample(model, tokenizer, 'Once upon a time', device, autocast)}")
    print(f"\n[ROMEO:] {sample(model, tokenizer, 'ROMEO:', device, autocast)}")

    out = ROOT / "out" / f"shakespeare-{args.mode}{'-' + '-'.join(args.targets) if args.mode == 'lora' else ''}"
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "lora":
        adapter = lora_state_dict(model)
        torch.save(adapter, out / "adapter.pt")
        size = sum(t.numel() * t.element_size() for t in adapter.values())
        merge_lora(model)
        print(f"\nadapter saved: {size / 1e6:.2f} MB (the full model is {total * 4 / 1e6:.0f} MB)")
    result = {"label": label, "trainable": trainable, "total": total, "minutes": minutes,
              "before": before, "after": after, "steps": args.steps, "lr": lr}
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
