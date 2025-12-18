#!/usr/bin/env python3
"""Train the baseline sentiment classifier (TF-IDF + class-weighted Logistic Regression).

This script trains a multinomial logistic regression model on a sparse bag-of-words
representation derived from a pre-built tokenizer vocabulary (emoji-safe splitting),
then applies TF-IDF weighting. The classifier always uses class balancing.

Tokenizer artifacts are built separately via:
  python models/logistic/tokenizer/build_tokenizer.py
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[^\s]", re.UNICODE)


def tokenize(text: str, lowercase: bool) -> List[str]:
    if lowercase:
        text = text.lower()
    return [match.group(0) for match in TOKEN_PATTERN.finditer(text)]


def iter_ngrams(tokens: List[str], max_ngram: int, sep: str) -> Iterable[str]:
    for n in range(1, max_ngram + 1):
        if n == 1:
            for tok in tokens:
                yield tok
            continue
        if len(tokens) < n:
            break
        for i in range(len(tokens) - n + 1):
            yield sep.join(tokens[i : i + n])


def iter_char_ngrams(text: str, min_n: int, max_n: int, lowercase: bool) -> Iterable[str]:
    if lowercase:
        text = text.lower()
    length = len(text)
    for n in range(min_n, max_n + 1):
        if length < n:
            break
        for i in range(length - n + 1):
            yield text[i : i + n]


def texts_to_bow(
    texts: Iterable[str],
    token_to_id: Dict[str, int],
    lowercase: bool,
    max_ngram: int,
    ngram_separator: str,
    feature_type: str,
    char_min_ngram: int = 3,
    char_max_ngram: int = 5,
) -> csr_matrix:
    texts_list = list(texts)
    unk_id = token_to_id.get("[UNK]")
    n_vocab = len(token_to_id)
    rows: List[int] = []
    cols: List[int] = []
    data: List[int] = []

    for row_idx, text in enumerate(texts_list):
        text = str(text)
        if feature_type == "word":
            tokens = tokenize(text, lowercase=lowercase)
            features = Counter(iter_ngrams(tokens, max_ngram=max_ngram, sep=ngram_separator))
        elif feature_type == "char":
            features = Counter(iter_char_ngrams(text, min_n=char_min_ngram, max_n=char_max_ngram, lowercase=lowercase))
        else:
            raise SystemExit(f"Unsupported feature_type: {feature_type}")

        for tok, freq in features.items():
            col_idx = token_to_id.get(tok, unk_id)
            if col_idx is None:
                continue
            rows.append(row_idx)
            cols.append(col_idx)
            data.append(freq)

    return csr_matrix((data, (rows, cols)), shape=(len(texts_list), n_vocab))


def load_vocab(vocab_path: Path) -> Tuple[Dict[str, int], Dict[str, object]]:
    with vocab_path.open(encoding="utf-8") as f:
        vocab_data = json.load(f)
    tokens = vocab_data.get("tokens")
    mapping = vocab_data.get("token_to_id")
    if tokens is None or mapping is None:
        raise SystemExit("vocab.json must contain 'tokens' and 'token_to_id'")
    if isinstance(mapping, dict):
        mapping = {token: int(idx) for token, idx in mapping.items()}
    return mapping, vocab_data


def load_config(config_path: Path) -> Dict[str, object]:
    with config_path.open(encoding="utf-8") as f:
        return json.load(f)


def read_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Missing data split: {path}")
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise SystemExit(f"Split {path} must contain 'text' and 'label' columns")
    return df


def train(args: argparse.Namespace) -> None:
    token_to_id, vocab_meta = load_vocab(args.vocab)
    config = load_config(args.tokenizer_config)
    lowercase = bool(config.get("lowercase", True))
    max_ngram = int(config.get("max_ngram", 1))
    ngram_separator = str(config.get("ngram_separator", "__"))
    feature_type = str(config.get("feature_type", "word"))
    char_min_ngram = int(config.get("char_min_ngram", 3))
    char_max_ngram = int(config.get("char_max_ngram", 5))

    train_df = read_split(args.train)
    val_df = read_split(args.val)
    test_df = read_split(args.test)

    x_train = texts_to_bow(
        train_df["text"],
        token_to_id,
        lowercase,
        max_ngram,
        ngram_separator,
        feature_type=feature_type,
        char_min_ngram=char_min_ngram,
        char_max_ngram=char_max_ngram,
    )
    x_val = texts_to_bow(
        val_df["text"],
        token_to_id,
        lowercase,
        max_ngram,
        ngram_separator,
        feature_type=feature_type,
        char_min_ngram=char_min_ngram,
        char_max_ngram=char_max_ngram,
    )
    x_test = texts_to_bow(
        test_df["text"],
        token_to_id,
        lowercase,
        max_ngram,
        ngram_separator,
        feature_type=feature_type,
        char_min_ngram=char_min_ngram,
        char_max_ngram=char_max_ngram,
    )

    tfidf_transformer = TfidfTransformer()
    x_train = tfidf_transformer.fit_transform(x_train)
    x_val = tfidf_transformer.transform(x_val)
    x_test = tfidf_transformer.transform(x_test)

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    clf = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced",
        C=args.C,
    )
    clf.fit(x_train, y_train)

    def summarize(split_name: str, features, labels) -> Dict[str, float]:
        preds = clf.predict(features)
        macro_f1 = f1_score(labels, preds, average="macro")
        print(f"\n=== {split_name.upper()} REPORT ===")
        print(classification_report(labels, preds, digits=4, zero_division=0))
        return {"macro_f1": float(macro_f1)}

    metrics = {
        "val": summarize("val", x_val, y_val),
        "test": summarize("test", x_test, y_test),
    }

    output_dir = args.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "token_to_id": token_to_id,
            "tokenizer_config": config,
            "vocab_meta": vocab_meta,
            "tfidf": True,
            "tfidf_transformer": tfidf_transformer,
            "class_weight": "balanced",
            "feature_type": feature_type,
            "char_min_ngram": char_min_ngram,
            "char_max_ngram": char_max_ngram,
        },
        args.output,
    )

    metrics_path = args.metrics_path or args.output.with_name("metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSaved model checkpoint to {args.output}")
    print(f"Metrics written to {metrics_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/processed/train_reviews.csv", type=Path)
    parser.add_argument("--val", default="data/processed/val_reviews.csv", type=Path)
    parser.add_argument("--test", default="data/processed/test_reviews.csv", type=Path)
    parser.add_argument("--vocab", default="models/logistic/tokenizer/vocab.json", type=Path)
    parser.add_argument("--tokenizer-config", default="models/logistic/tokenizer/tokenizer_config.json", type=Path)
    parser.add_argument(
        "--output",
        default="models/logistic/v1/model.joblib",
        type=Path,
        help="Where to save the trained model joblib (default: models/logistic/v1/model.joblib).",
    )
    parser.add_argument(
        "--metrics-path",
        default=None,
        type=Path,
        help="Where to write metrics JSON (default: alongside --output as metrics.json).",
    )
    parser.add_argument("--C", type=float, default=1.0, help="Inverse of regularization strength for logistic regression.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
