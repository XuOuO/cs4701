#!/usr/bin/env python3
"""Evaluate the Logistic Regression baseline and print per-class metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report

from train_baseline import texts_to_bow  # reuse training vectorization


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/logistic/v1/model.joblib"))
    parser.add_argument("--csv", type=Path, default=Path("data/processed/test_reviews.csv"))
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save metrics JSON.")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    if not args.csv.exists():
        raise SystemExit(f"CSV not found: {args.csv}")

    df = pd.read_csv(args.csv)
    if args.text_column not in df.columns or args.label_column not in df.columns:
        raise SystemExit(f"{args.csv} must contain '{args.text_column}' and '{args.label_column}' columns")

    artifact = joblib.load(args.checkpoint)
    model = artifact["model"]
    token_to_id = artifact["token_to_id"]
    cfg = artifact.get("tokenizer_config", {})
    tfidf = artifact.get("tfidf_transformer")
    if tfidf is None:
        raise SystemExit("Checkpoint missing TF-IDF transformer. Retrain with scripts/train_baseline.py.")

    lowercase = bool(cfg.get("lowercase", True))
    max_ngram = int(cfg.get("max_ngram", 2))
    ngram_separator = str(cfg.get("ngram_separator", "__"))
    feature_type = str(artifact.get("feature_type") or cfg.get("feature_type", "word"))
    char_min_ngram = int(artifact.get("char_min_ngram") or cfg.get("char_min_ngram", 3))
    char_max_ngram = int(artifact.get("char_max_ngram") or cfg.get("char_max_ngram", 5))

    texts = df[args.text_column].fillna("").astype(str).tolist()
    y_true = df[args.label_column].astype(str).tolist()

    x = texts_to_bow(
        texts,
        token_to_id,
        lowercase,
        max_ngram,
        ngram_separator,
        feature_type=feature_type,
        char_min_ngram=char_min_ngram,
        char_max_ngram=char_max_ngram,
    )
    x = tfidf.transform(x)
    y_pred = model.predict(x)

    report_str = classification_report(y_true, y_pred, digits=4, zero_division=0)
    print(report_str)

    if args.output_json:
        report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
        print(f"\nSaved metrics JSON to {args.output_json}")


if __name__ == "__main__":
    main()
