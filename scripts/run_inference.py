#!/usr/bin/env python3
"""Run inference with the baseline Logistic Regression model (single text or CSV)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import joblib
import pandas as pd

from train_baseline import texts_to_bow


def collect_texts(args: argparse.Namespace) -> List[str]:
    if args.text:
        return [args.text]
    if args.csv:
        csv_path = Path(args.csv)
        if not csv_path.exists():
            raise SystemExit(f"CSV not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if args.text_column not in df.columns:
            raise SystemExit(f"Column '{args.text_column}' not found in {csv_path}")
        return df[args.text_column].dropna().astype(str).tolist()
    raise SystemExit("Provide either --text or --csv.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/logistic/v1/model.joblib"))
    parser.add_argument("--text", help="Single text string to classify.")
    parser.add_argument("--csv", help="Path to a CSV with a text column to classify.")
    parser.add_argument("--text-column", default="text", help="Column name inside the CSV (default: text).")
    parser.add_argument("--output", help="Optional path to save predictions as CSV.")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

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

    texts = collect_texts(args)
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

    preds = model.predict(x)
    probs = model.predict_proba(x)
    classes = list(getattr(model, "classes_", []))
    prob_df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in classes])

    df = pd.DataFrame({"text": texts, "prediction": preds})
    for label in ["negative", "neutral", "positive"]:
        col = f"prob_{label}"
        if col not in prob_df.columns:
            prob_df[col] = float("nan")
    prob_df = prob_df[[f"prob_{label}" for label in ["negative", "neutral", "positive"]]]
    df = pd.concat([df, prob_df], axis=1)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"Saved predictions to {out_path}")
    else:
        print(df)


if __name__ == "__main__":
    main()
