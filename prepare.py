"""Download a dataset, train its tokenizer and write token files.

    python prepare.py shakespeare               # ~1 MB, character tokenizer
    python prepare.py tinystories               # BPE tokenizer, 4096 tokens
    python prepare.py tinystories --train-mb 200 --vocab-size 2048

Behind a proxy, set HTTPS_PROXY first.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
import numpy as np

from tinygpt.data import DATA_DIR, download, write_ids
from tinygpt.tokenizer import END_OF_TEXT, BPETokenizer, CharTokenizer, load_tokenizer

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
TINYSTORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-{split}.txt"


def prepare_shakespeare() -> None:
    out = DATA_DIR / "shakespeare"
    text = download(SHAKESPEARE_URL, out / "input.txt").read_text(encoding="utf-8")
    tok = CharTokenizer.train(text)
    tok.save(out / "tokenizer.json")
    ids = tok.encode(text)
    split = int(len(ids) * 0.9)
    write_ids(ids[:split], out / "train.bin")
    write_ids(ids[split:], out / "val.bin")
    print(f"{len(text):,} characters, vocabulary {tok.vocab_size}: "
          f"{split:,} train / {len(ids) - split:,} val tokens -> {out}")


# Worker processes each load the tokenizer once.
_worker_tok: BPETokenizer | None = None


def _init_worker(path: str) -> None:
    global _worker_tok
    _worker_tok = load_tokenizer(path)


def _encode(text: str) -> np.ndarray:
    # uint16 arrays: a Python list of 100M+ ints would need several GB.
    return np.asarray(_worker_tok.encode(text), dtype=np.uint16)


def _pieces(text: str, size: int = 2_000_000) -> list[str]:
    """Split at story boundaries into pieces of about size characters."""
    pieces, start = [], 0
    while start < len(text):
        end = text.find(END_OF_TEXT, start + size)
        end = len(text) if end < 0 else end + len(END_OF_TEXT)
        pieces.append(text[start:end])
        start = end
    return pieces


def _clean(text: str) -> str:
    # Stories are separated by <|endoftext|> lines; drop the newlines around them.
    stories = [s.strip() for s in text.split(END_OF_TEXT)]
    return END_OF_TEXT.join(s for s in stories if s) + END_OF_TEXT


def prepare_tinystories(train_mb: int, vocab_size: int, bpe_mb: int) -> None:
    out = DATA_DIR / "tinystories"
    val_path = download(TINYSTORIES_URL.format(split="valid"), out / "valid.txt")
    # The full training file is 2.2 GB; a few hundred MB is plenty for a small model.
    train_path = download(TINYSTORIES_URL.format(split="train"), out / f"train_{train_mb}mb.txt",
                          max_bytes=train_mb * 1_000_000)
    train_text = train_path.read_text(encoding="utf-8", errors="ignore")
    # Cut the possibly truncated last story.
    train_text = _clean(train_text[: train_text.rfind(END_OF_TEXT)])
    val_text = _clean(val_path.read_text(encoding="utf-8", errors="ignore"))

    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        print(f"Using existing tokenizer {tok_path}")
    else:
        sample = train_text[: bpe_mb * 1_000_000]
        print(f"Training BPE ({vocab_size} tokens) on {len(sample) / 1e6:.0f} MB ...")
        t = time.perf_counter()
        BPETokenizer.train(sample, vocab_size, verbose=True).save(tok_path)
        print(f"  done in {time.perf_counter() - t:.0f}s")
    tok = load_tokenizer(tok_path)
    example = "Once upon a time, there was a little girl named Lily."
    print("Example:", " | ".join(tok.token_strings(tok.encode(example))))

    with Pool(initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        for name, text in (("val", val_text), ("train", train_text)):
            t = time.perf_counter()
            parts: list[np.ndarray] = []
            pieces = _pieces(text)
            for n, part in enumerate(pool.imap(_encode, pieces), 1):
                parts.append(part)
                print(f"\r  encoding {name}: {n}/{len(pieces)}", end="", flush=True)
            ids = np.concatenate(parts)
            write_ids(ids, out / f"{name}.bin")
            print(f"\r  {name}: {len(text) / 1e6:.0f} MB -> {len(ids):,} tokens "
                  f"({len(text) / len(ids):.1f} chars/token) in {time.perf_counter() - t:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["shakespeare", "tinystories"])
    parser.add_argument("--train-mb", type=int, default=500, help="TinyStories training text to use")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--bpe-mb", type=int, default=20, help="text used to train the BPE tokenizer")
    args = parser.parse_args()
    if args.dataset == "shakespeare":
        prepare_shakespeare()
    else:
        prepare_tinystories(args.train_mb, args.vocab_size, args.bpe_mb)


if __name__ == "__main__":
    main()
