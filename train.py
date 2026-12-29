"""Train a GPT on a prepared dataset.

    python train.py shakespeare-char            # ~10M parameters, a few minutes
    python train.py tinystories                 # ~25M parameters, about an hour
    python train.py shakespeare-char --max-iters 200 --eval-interval 50   # quick try

Any preset value can be overridden, e.g. --n-layer 4 --batch-size 32.
The best checkpoint (lowest validation loss) is saved to out/<preset>/.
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
from tinygpt.checkpoint import default_device, save_checkpoint
from tinygpt.data import DATA_DIR
from tinygpt.model import GPT, GPTConfig
from tinygpt.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parent

PRESETS = {
    # Karpathy's nanoGPT "shakespeare-char" settings. Small data (1M characters),
    # so dropout matters: without it the model memorizes and validation loss rises.
    "shakespeare-char": dict(
        dataset="shakespeare", n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2,
        batch_size=64, grad_accum=1, lr=1e-3, min_lr=1e-4, warmup_iters=100, max_iters=5000,
        weight_decay=0.1, eval_interval=250, eval_iters=100, sample_tokens=300,
    ),
    # Plenty of data, so no dropout. 8 layers x 512 channels: ~25M parameters
    # plus 2M for the 4096-token embedding table.
    "tinystories": dict(
        dataset="tinystories", n_layer=8, n_head=8, n_embd=512, block_size=256, dropout=0.0,
        batch_size=32, grad_accum=2, lr=6e-4, min_lr=6e-5, warmup_iters=500, max_iters=15000,
        weight_decay=0.1, eval_interval=500, eval_iters=50, sample_tokens=200,
    ),
}


def learning_rate(it: int, cfg: dict) -> float:
    """Linear warmup, then cosine decay from lr to min_lr.

    Warmup: at the start the gradients are large and the Adam statistics are
    still noisy, so big steps can wreck the fresh weights. The decay lets the
    model settle into a minimum at the end.
    """
    if it < cfg["warmup_iters"]:
        return cfg["lr"] * (it + 1) / cfg["warmup_iters"]
    progress = min(1.0, (it - cfg["warmup_iters"]) / max(1, cfg["max_iters"] - cfg["warmup_iters"]))
    return cfg["min_lr"] + 0.5 * (1 + math.cos(math.pi * progress)) * (cfg["lr"] - cfg["min_lr"])


@torch.no_grad()
def estimate_loss(model: GPT, splits: dict[str, Batches], iters: int, autocast) -> dict[str, float]:
    """Average loss over several batches; a single batch is too noisy to compare."""
    model.eval()
    out = {}
    for name, batches in splits.items():
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = batches.get()
            with autocast:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def parse_args() -> tuple[str, dict, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("preset", choices=list(PRESETS))
    parser.add_argument("--out", help="output folder (default out/<preset>)")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--attention", choices=["sdpa", "manual"], default="sdpa")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true",
                        help="continue from the checkpoint in the output folder")
    # Architecture: GPT-2 by default; --llama sets all four Llama-style options.
    parser.add_argument("--norm", choices=["layernorm", "rmsnorm"], default="layernorm")
    parser.add_argument("--pos", choices=["learned", "rope"], default="learned")
    parser.add_argument("--mlp", choices=["gelu", "swiglu"], default="gelu")
    parser.add_argument("--n-kv-head", type=int, help="fewer than n_head = grouped-query attention")
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--llama", action="store_true",
                        help="rmsnorm + rope + swiglu + no bias, and n_kv_head = n_head / 4 unless given")
    for key, value in PRESETS["shakespeare-char"].items():
        if key != "dataset":
            parser.add_argument(f"--{key.replace('_', '-')}", type=type(value))
    args = parser.parse_args()
    cfg = dict(PRESETS[args.preset])
    cfg.update({k: v for k, v in vars(args).items() if k in cfg and v is not None})
    return args.preset, cfg, args


def main() -> None:
    preset, cfg, args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device
    out_dir = Path(args.out) if args.out else ROOT / "out" / preset
    data_dir = DATA_DIR / cfg["dataset"]
    if not (data_dir / "train.bin").exists():
        raise SystemExit(f"No data in {data_dir}; run: python prepare.py {cfg['dataset']}")

    tokenizer = load_tokenizer(data_dir / "tokenizer.json")
    if args.llama:
        args.norm, args.pos, args.mlp, args.no_bias = "rmsnorm", "rope", "swiglu", True
        args.n_kv_head = args.n_kv_head or max(1, cfg["n_head"] // 4)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=cfg["block_size"], n_layer=cfg["n_layer"],
        n_head=cfg["n_head"], n_embd=cfg["n_embd"], dropout=cfg["dropout"], attention=args.attention,
        norm=args.norm, pos=args.pos, mlp=args.mlp, n_kv_head=args.n_kv_head, bias=not args.no_bias,
    )
    model = GPT(config).to(device)
    optimizer = model.configure_optimizer(cfg["lr"], cfg["weight_decay"])

    start_iter, best_val, history, rewarm = 0, float("inf"), [], 0
    if args.resume:
        ckpt = torch.load(out_dir / "ckpt.pt", map_location=device, weights_only=True)
        if GPTConfig(**ckpt["config"]).to_dict() | {"attention": args.attention} != config.to_dict():
            raise SystemExit("The checkpoint was trained with different model settings.")
        model.load_state_dict(ckpt["model"])
        start_iter, best_val = ckpt["info"]["iter"], ckpt["info"]["val_loss"]
        state_path = out_dir / "train_state.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=True)
            optimizer.load_state_dict(state["optimizer"])
            history = state["history"]
        else:
            # Adam's running averages are lost; ramp the learning rate up again
            # while they rebuild, or the first steps are far too large.
            rewarm = 200
        print(f"Resuming from step {start_iter} (val loss {best_val:.4f})"
              + (", re-warming the optimizer" if rewarm else ""))
    np.random.seed(args.seed + start_iter)  # which batches are drawn

    train = Batches(data_dir / "train.bin", cfg["block_size"], cfg["batch_size"], device)
    val = Batches(data_dir / "val.bin", cfg["block_size"], cfg["batch_size"], device)
    tokens_per_iter = cfg["batch_size"] * cfg["grad_accum"] * cfg["block_size"]

    # bfloat16 autocast: matrix multiplies run in 16-bit on the GPU's tensor cores
    # (about 2x faster); weights and the optimizer stay in 32-bit.
    use_cuda = device.startswith("cuda")
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True

    print(f"{model.num_params() / 1e6:.2f}M parameters | vocabulary {tokenizer.vocab_size} | "
          f"{len(train):,} training tokens | {tokens_per_iter:,} tokens per step | {device}")
    print(f"architecture: norm={config.norm} pos={config.pos} mlp={config.mlp} "
          f"kv_heads={config.kv_heads}/{config.n_head} bias={config.bias}")
    print(f"Random guessing would give loss ln({tokenizer.vocab_size}) = {math.log(tokenizer.vocab_size):.2f}")

    started = time.time()
    t0, steps = time.time(), 0
    for it in range(start_iter, cfg["max_iters"] + 1):
        lr = learning_rate(it, cfg)
        if rewarm:
            lr *= min(1.0, (it - start_iter + 1) / rewarm)
        for group in optimizer.param_groups:
            group["lr"] = lr

        resumed_here = args.resume and it == start_iter
        if (it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]) and not resumed_here:
            losses = estimate_loss(model, {"train": train, "val": val}, cfg["eval_iters"], autocast)
            history.append({"iter": it, **losses, "minutes": (time.time() - started) / 60})
            marker = ""
            if losses["val"] < best_val:
                best_val = losses["val"]
                save_checkpoint(out_dir, model, data_dir / "tokenizer.json",
                                {"preset": preset, "iter": it, "val_loss": best_val, "train_config": cfg})
                # Kept apart from ckpt.pt: only needed to resume, and twice the model's size.
                torch.save({"optimizer": optimizer.state_dict(), "history": history},
                           out_dir / "train_state.pt")
                marker = "  (saved)"
            (out_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
            print(f"step {it:>6}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}{marker}")
            if cfg["sample_tokens"] and it > 0:
                model.eval()
                start = torch.tensor([[tokenizer.encode("\n")[0]]], device=device) if tokenizer.kind == "char" \
                    else torch.tensor([[tokenizer.eot_id]], device=device)
                with autocast:
                    sample = model.generate(start, cfg["sample_tokens"], temperature=0.8, top_k=50)
                text = tokenizer.decode(sample[0, 1:].tolist()).split("<|endoftext|>")[0]
                print("  sample: " + text.strip().replace("\n", "\n          ")[:600])
                model.train()
            if it == cfg["max_iters"]:
                break
            t0, steps = time.time(), 0  # keep evaluation out of the speed measurement

        # One optimizer step, accumulating gradients over grad_accum batches
        # (a bigger effective batch than fits in GPU memory at once).
        for _ in range(cfg["grad_accum"]):
            x, y = train.get()
            with autocast:
                _, loss = model(x, y)
            (loss / cfg["grad_accum"]).backward()
        # Clip the gradient norm: one unlucky batch can't throw the weights far off.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps += 1

        if it % 50 == 0 and steps >= 10:
            if use_cuda:
                torch.cuda.synchronize()
            dt = (time.time() - t0) / steps
            t0, steps = time.time(), 0
            print(f"  iter {it}: loss {loss.item():.4f}, lr {lr:.2e}, "
                  f"{dt * 1000:.0f} ms/step, {tokens_per_iter / dt:,.0f} tokens/s")

    print(f"Done in {(time.time() - started) / 60:.1f} min; best val loss {best_val:.4f}; saved in {out_dir}")


if __name__ == "__main__":
    main()
