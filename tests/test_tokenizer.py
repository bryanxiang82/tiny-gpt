from __future__ import annotations

import pytest

from tinygpt.tokenizer import (
    END_OF_TEXT, SPLIT_PATTERN, BPETokenizer, CharTokenizer, _merge, load_tokenizer,
)

TEXT = (
    "The cat sat on the mat. The cat ate the rat.<|endoftext|>"
    "A dog sat on the log. The dog ate the frog!<|endoftext|>"
) * 20


def test_char_round_trip_and_unknown_characters(tmp_path):
    tok = CharTokenizer.train("hello world")
    assert tok.vocab_size == len(set("hello world"))
    assert tok.decode(tok.encode("hold")) == "hold"
    with pytest.raises(ValueError, match="'z'"):
        tok.encode("zero")

    tok.save(tmp_path / "t.json")
    assert load_tokenizer(tmp_path / "t.json").encode("hello") == tok.encode("hello")


def test_merge_replaces_every_occurrence():
    assert _merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert _merge([1, 1, 1], (1, 1), 9) == [9, 1]  # left to right, no overlaps


def test_split_keeps_leading_space_with_the_word():
    assert SPLIT_PATTERN.findall("Hello, world! It's 42.") == [
        "Hello", ",", " world", "!", " It", "'s", " 42", ".",
    ]


def test_bpe_learns_frequent_words_as_single_tokens():
    tok = BPETokenizer.train(TEXT, vocab_size=300)

    # The tiny text runs out of pairs before 300: every chunk is one token by then.
    assert tok.vocab_size == 256 + len(tok.merges) + 1 < 300
    assert BPETokenizer.train(TEXT, vocab_size=270).vocab_size == 270
    assert len(tok.encode(" the")) == 1
    assert len(tok.encode(" cat")) == 1
    # Fewer tokens than bytes: that's the point of BPE.
    sample = "The cat sat on the mat."
    assert len(tok.encode(sample)) < len(sample.encode("utf-8")) / 2


def test_bpe_round_trips_any_text_including_unseen_and_unicode():
    tok = BPETokenizer.train(TEXT, vocab_size=300)
    for text in ["The cat sat.", "zebra quokka", "naïve café 你好 🙂", "  spaces\n\nnewlines\t"]:
        assert tok.decode(tok.encode(text)) == text


def test_special_token_is_one_id_and_never_learned_from():
    tok = BPETokenizer.train(TEXT, vocab_size=300)
    ids = tok.encode(f"The cat.{END_OF_TEXT}A dog.")

    assert ids.count(tok.eot_id) == 1
    assert tok.eot_id == tok.vocab_size - 1
    assert tok.decode(ids) == f"The cat.{END_OF_TEXT}A dog."
    # The special token's text was cut out before training.
    assert not any(b"<|" in tok.vocab[i] for i in range(256, len(tok.vocab)))


def test_encoding_matches_training_merges_and_save_load(tmp_path):
    tok = BPETokenizer.train(TEXT, vocab_size=280)
    tok.save(tmp_path / "bpe.json")
    loaded = load_tokenizer(tmp_path / "bpe.json")

    assert loaded.merges == tok.merges
    assert loaded.encode(TEXT[:200]) == tok.encode(TEXT[:200])
    # Training is deterministic.
    assert BPETokenizer.train(TEXT, vocab_size=280).merges == tok.merges
