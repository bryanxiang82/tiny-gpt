"""Generate text with a trained model.

    python generate.py out/shakespeare-char --prompt "ROMEO:"
    python generate.py out/tinystories --prompt "Once upon a time" --num-samples 3
    python generate.py out/tinystories --show-tokens --prompt "The little dog"
"""

from __future__ import annotations

import argparse

import torch

from tinygpt.checkpoint import load_model
from tinygpt.tokenizer import END_OF_TEXT


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 200,
                  temperature: float = 0.8, top_k: int | None = 50) -> str:
    """The prompt's continuation (without the prompt); stops at <|endoftext|>."""
    device = next(model.parameters()).device
    eot = getattr(tokenizer, "eot_id", None)
    ids = tokenizer.encode(prompt) if prompt else []
    if not ids:
        # Start from a "beginning of document" token.
        ids = [eot] if eot is not None else tokenizer.encode("\n")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k, stop_token=eot)
    new = out[0, len(ids):].tolist()
    return tokenizer.decode(new).split(END_OF_TEXT)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--show-tokens", action="store_true", help="show how the prompt is tokenized")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tokenizer, info = load_model(args.model_dir)
    print(f"[{info.get('preset')}: {model.num_params() / 1e6:.1f}M parameters, "
          f"step {info.get('iter')}, val loss {info.get('val_loss', float('nan')):.3f}]")
    if args.show_tokens and args.prompt:
        ids = tokenizer.encode(args.prompt)
        pieces = [tokenizer.decode([i]) for i in ids]
        print("tokens:", " | ".join(f"{p!r}={i}" for p, i in zip(pieces, ids)))
    for n in range(args.num_samples):
        text = generate_text(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_k)
        print(f"\n--- sample {n + 1} ---\n{args.prompt}{text}")


if __name__ == "__main__":
    main()
