#!/usr/bin/env python3
"""Evaluate a fine-tuned transformer model and print per-class metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from sklearn.metrics import classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABEL2ID: Dict[str, int] = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL: Dict[int, str] = {v: k for k, v in LABEL2ID.items()}


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(csv_path: Path, limit: int | None) -> Tuple[List[str], List[int]]:
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise SystemExit(f"{csv_path} must contain 'text' and 'label' columns")

    texts = df["text"].fillna("").astype(str).tolist()
    labels_raw = df["label"].astype(str).tolist()
    if limit is not None:
        texts = texts[:limit]
        labels_raw = labels_raw[:limit]

    try:
        labels = [LABEL2ID[x] for x in labels_raw]
    except KeyError as e:
        raise SystemExit(f"Unknown label in {csv_path}: {e}. Expected one of {sorted(LABEL2ID)}") from e

    return texts, labels


def label_names_from_model(model) -> List[str]:
    id2label = getattr(model.config, "id2label", None)
    if isinstance(id2label, dict) and id2label:
        names: List[str] = []
        for i in range(model.config.num_labels):
            names.append(id2label.get(i) or id2label.get(str(i)) or ID2LABEL.get(i, str(i)))
        return [str(x) for x in names]
    return [ID2LABEL[i] for i in range(model.config.num_labels)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/transformer/v1"))
    parser.add_argument("--csv", type=Path, default=Path("data/processed/test_reviews.csv"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save metrics JSON.")
    args = parser.parse_args()

    if not args.model_dir.exists():
        raise SystemExit(f"Model dir not found: {args.model_dir}")

    texts, y_true = load_split(args.csv, args.limit)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, local_files_only=True)

    device = pick_device()
    model.to(device)
    model.eval()

    y_pred: List[int] = []
    with torch.no_grad():
        for i in range(0, len(texts), args.batch_size):
            batch_texts = texts[i : i + args.batch_size]
            enc = tokenizer(batch_texts, truncation=True, padding=True, max_length=args.max_len, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            y_pred.extend(logits.argmax(dim=-1).detach().cpu().tolist())

    names = label_names_from_model(model)
    report_str = classification_report(
        y_true,
        y_pred,
        labels=list(range(model.config.num_labels)),
        target_names=names,
        digits=4,
        zero_division=0,
    )
    print(report_str)

    if args.output_json:
        report_dict = classification_report(
            y_true,
            y_pred,
            labels=list(range(model.config.num_labels)),
            target_names=names,
            output_dict=True,
            zero_division=0,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")
        print(f"\nSaved metrics JSON to {args.output_json}")


if __name__ == "__main__":
    main()

