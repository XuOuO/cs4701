#!/usr/bin/env python3
"""Build a simple text tokenizer vocabulary from the training split.

Writes:
  - models/logistic/tokenizer/vocab.json
  - models/logistic/tokenizer/tokenizer_config.json

The tokenizer is "emoji-safe": it keeps punctuation/symbols/emoji as tokens.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, List

import pandas as pd

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\s]", re.UNICODE)
NGRAM_SEPARATOR = "__"


def tokenize_words(text: str, lowercase: bool = True) -> List[str]:
    if lowercase:
        text = text.lower()
    return [match.group(0) for match in TOKEN_PATTERN.finditer(text)]


def iter_word_ngrams(tokens: List[str], max_ngram: int) -> Iterable[str]:
    for n in range(1, max_ngram + 1):
        if n == 1:
            yield from tokens
            continue
        if len(tokens) < n:
            break
        for i in range(len(tokens) - n + 1):
            yield NGRAM_SEPARATOR.join(tokens[i : i + n])


def build_vocab(
    texts: Iterable[str],
    *,
    vocab_size: int,
    min_freq: int,
    lowercase: bool,
    max_ngram: int,
) -> List[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        tokens = tokenize_words(str(text), lowercase=lowercase)
        counter.update(iter_word_ngrams(tokens, max_ngram=max_ngram))

    kept = [tok for tok, freq in counter.items() if freq >= min_freq]
    kept.sort(key=lambda tok: (-counter[tok], tok))
    trimmed = kept[: max(0, vocab_size - len(SPECIAL_TOKENS))]
    return SPECIAL_TOKENS + trimmed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/train_reviews.csv", type=Path)
    parser.add_argument("--output-dir", default="models/logistic/tokenizer", type=Path)
    parser.add_argument("--vocab-size", type=int, default=20000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--no-lowercase", action="store_true")
    parser.add_argument("--max-ngram", type=int, default=2)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input CSV not found: {args.input}")

    df = pd.read_csv(args.input)
    if "text" not in df.columns:
        raise SystemExit("Input CSV must contain a 'text' column")

    lowercase = not args.no_lowercase
    max_ngram = max(1, args.max_ngram)

    vocab = build_vocab(
        df["text"].fillna(""),
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
        lowercase=lowercase,
        max_ngram=max_ngram,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = args.output_dir / "vocab.json"
    token_to_id = {tok: i for i, tok in enumerate(vocab)}
    vocab_path.write_text(json.dumps({"tokens": vocab, "token_to_id": token_to_id}, indent=2, ensure_ascii=False), encoding="utf-8")

    config_path = args.output_dir / "tokenizer_config.json"
    config = {
        "feature_type": "word",
        "lowercase": lowercase,
        "vocab_size": len(vocab),
        "min_frequency": args.min_freq,
        "special_tokens": SPECIAL_TOKENS,
        "max_ngram": max_ngram,
        "ngram_separator": NGRAM_SEPARATOR,
        "source": str(args.input),
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Saved vocabulary with {len(vocab)} tokens to {vocab_path}")
    print(f"Tokenizer config written to {config_path}")


if __name__ == "__main__":
    main()
