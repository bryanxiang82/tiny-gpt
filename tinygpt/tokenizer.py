"""Tokenizers: text <-> list of integer ids.

CharTokenizer: one id per distinct character. Tiny vocabulary, long sequences.

BPETokenizer: byte-level Byte Pair Encoding, the scheme GPT-2 uses.
  - Start from the 256 possible bytes, so any text can be encoded.
  - Training repeatedly finds the most frequent pair of adjacent tokens and
    gives it a new id ("merge"), until the vocabulary has the requested size.
    Frequent words end up as one token, rare words as several pieces.
  - Text is first split into chunks (words, numbers, punctuation, each with
    its leading space) and merges never cross chunk borders, so " the" and
    " the." share tokens instead of the merge table filling with "e." pairs.
  - Encoding applies the learned merges in the order they were learned.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import regex

# GPT-2's split pattern: contractions, letters, numbers, other symbols, spaces.
SPLIT_PATTERN = regex.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
END_OF_TEXT = "<|endoftext|>"


class CharTokenizer:
    kind = "char"

    def __init__(self, chars: Iterable[str]):
        self.itos = sorted(set(chars))
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def train(cls, text: str) -> CharTokenizer:
        return cls(text)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(f"characters not in the vocabulary: {''.join(unknown)!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"kind": self.kind, "chars": self.itos}), encoding="utf-8")


class BPETokenizer:
    kind = "bpe"

    def __init__(self, merges: list[tuple[int, int]], special_tokens: Iterable[str] = (END_OF_TEXT,)):
        # merges[i] = (a, b) means: the pair a, b becomes token 256 + i.
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        # Special tokens get ids after the merges and are never split.
        self.special = {tok: len(self.vocab) + i for i, tok in enumerate(special_tokens)}
        self.special_by_id = {i: tok for tok, i in self.special.items()}
        self._special_split = (
            regex.compile("(" + "|".join(regex.escape(t) for t in self.special) + ")")
            if self.special else None
        )
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special)

    @property
    def eot_id(self) -> int | None:
        return self.special.get(END_OF_TEXT)

    # ---- training ----------------------------------------------------------------

    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = False) -> BPETokenizer:
        """Learn vocab_size - 256 - 1 merges (one id is kept for <|endoftext|>).

        Instead of rescanning the text for every merge, count each distinct
        chunk once with its frequency, and keep a running count of every
        adjacent pair; a merge only updates the chunks that contain the pair.
        """
        n_merges = vocab_size - 256 - 1
        if n_merges < 0:
            raise ValueError("vocab_size must be at least 257")

        chunk_counts: Counter[str] = Counter()
        for part in text.split(END_OF_TEXT):
            chunk_counts.update(SPLIT_PATTERN.findall(part))
        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        freqs = list(chunk_counts.values())

        pair_counts: Counter[tuple[int, int]] = Counter()
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)  # pair -> word indices
        for w, (word, freq) in enumerate(zip(words, freqs)):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freq
                where[pair].add(w)

        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            if not pair_counts:
                break  # every chunk is a single token already
            # Most frequent pair; ties broken by the pair itself so training is repeatable.
            best = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
            new_id = 256 + len(merges)
            merges.append(best)
            for w in where.pop(best):
                word, freq = words[w], freqs[w]
                # Forget this word's old pairs, merge, then count its new pairs.
                for pair in zip(word, word[1:]):
                    pair_counts[pair] -= freq
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                word = _merge(word, best, new_id)
                words[w] = word
                for pair in zip(word, word[1:]):
                    pair_counts[pair] += freq
                    where[pair].add(w)
            if verbose and (step + 1) % 500 == 0:
                print(f"  merge {step + 1}/{n_merges}")
        return cls(merges)

    # ---- encoding ----------------------------------------------------------------

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge present in the chunk, as in training.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair, 256 + self.ranks[pair])
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        parts = self._special_split.split(text) if self._special_split else [text]
        ids: list[int] = []
        for part in parts:
            if part in self.special:
                ids.append(self.special[part])
                continue
            for chunk in SPLIT_PATTERN.findall(part):
                ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        out = bytearray()
        for i in ids:
            if i in self.special_by_id:
                out.extend(self.special_by_id[i].encode("utf-8"))
            else:
                out.extend(self.vocab[i])
        # A sampled sequence can end in the middle of a multi-byte character.
        return out.decode("utf-8", errors="replace")

    def token_strings(self, ids: Iterable[int]) -> list[str]:
        """Each token as text, to see how a sentence was split."""
        return [self.decode([i]) for i in ids]

    # ---- files -------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        data = {"kind": self.kind, "merges": self.merges, "special_tokens": list(self.special)}
        Path(path).write_text(json.dumps(data), encoding="utf-8")


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of pair in ids with new_id."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def load_tokenizer(path: str | Path) -> CharTokenizer | BPETokenizer:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["kind"] == "char":
        return CharTokenizer(data["chars"])
    if data["kind"] == "bpe":
        return BPETokenizer(data["merges"], data["special_tokens"])
    raise ValueError(f"unknown tokenizer kind {data['kind']!r}")
