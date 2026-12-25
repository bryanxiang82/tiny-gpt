"""Run OpenAI's GPT-2 (124M) on our own GPT implementation.

    python gpt2_demo.py --prompt "The meaning of life is"
    python gpt2_demo.py --compare        # check against Hugging Face transformers

Needs data/gpt2/model.safetensors and config.json from
https://huggingface.co/openai-community/gpt2, and the tiktoken package for
GPT-2's tokenizer.
"""

from __future__ import annotations

import argparse
import time

import torch

from tinygpt.checkpoint import default_device
from tinygpt.gpt2 import GPT2_DIR, load_gpt2


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, time.perf_counter() - start


def compare(model, ids: list[int], enc, device: str) -> None:
    """Same weights in Hugging Face's GPT2LMHeadModel: logits and greedy text must match."""
    from transformers import GPT2LMHeadModel

    hf = GPT2LMHeadModel.from_pretrained(str(GPT2_DIR)).to(device).eval()
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        ours = model(x)[0]
        theirs = hf(x).logits
    diff = (ours - theirs).abs().max().item()
    print(f"\nlogits: max difference {diff:.2e} over {ours.numel():,} values "
          f"(logits range {theirs.min().item():.1f} to {theirs.max().item():.1f})")

    ours_ids = model.generate(x, 40, temperature=0)[0].tolist()
    with torch.no_grad():
        theirs_ids = hf.generate(x, max_new_tokens=40, do_sample=False,
                                 pad_token_id=enc.eot_token)[0].tolist()
    print(f"greedy 40 tokens identical: {ours_ids == theirs_ids}")
    if ours_ids != theirs_ids:
        print("  ours:  ", enc.decode(ours_ids))
        print("  theirs:", enc.decode(theirs_ids))


def main() -> None:
    import tiktoken

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default="The meaning of life is")
    parser.add_argument("--max-new-tokens", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--compare", action="store_true", help="compare with Hugging Face transformers")
    args = parser.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    model = load_gpt2(device=args.device)
    ids = enc.encode(args.prompt)
    print(f"GPT-2: {model.num_params() / 1e6:.1f}M parameters on {args.device}; "
          f"prompt is {len(ids)} tokens: {[enc.decode([i]) for i in ids]}")

    torch.manual_seed(args.seed)
    x = torch.tensor([ids], device=args.device)
    out, seconds = timed(lambda: model.generate(x, args.max_new_tokens, temperature=args.temperature, top_k=50))
    print(f"\n{enc.decode(out[0].tolist())}\n\n[{args.max_new_tokens} tokens in {seconds:.2f}s]")

    if args.compare:
        compare(model, ids, enc, args.device)


if __name__ == "__main__":
    main()
