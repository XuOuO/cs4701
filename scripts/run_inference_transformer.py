#!/usr/bin/env python3
"""Run inference with a fine-tuned transformer sentiment model (3-class).

Prints a table with predicted label and per-class probabilities.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_texts(args: argparse.Namespace) -> List[str]:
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
    parser.add_argument("--model-dir", type=Path, default=Path("models/transformer/v1"))
    parser.add_argument("--text", help="Single text string to classify.")
    parser.add_argument("--csv", help="Path to a CSV with a text column to classify.")
    parser.add_argument("--text-column", default="text", help="Column name inside the CSV (default: text).")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", help="Optional path to save predictions as CSV.")
    args = parser.parse_args()

    if not args.model_dir.exists():
        raise SystemExit(f"Model dir not found: {args.model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, local_files_only=True)

    device = pick_device()
    model.to(device)
    model.eval()

    texts = load_texts(args)
    id2label = getattr(model.config, "id2label", None) or {}

    predictions: List[str] = []
    prob_neg: List[float] = []
    prob_neu: List[float] = []
    prob_pos: List[float] = []

    with torch.no_grad():
        for i in range(0, len(texts), args.batch_size):
            batch_texts = texts[i : i + args.batch_size]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=args.max_len,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).detach().cpu()
            pred_ids = probs.argmax(dim=-1).tolist()

            for row_probs, pred_id in zip(probs.tolist(), pred_ids):
                label = id2label.get(str(pred_id)) or id2label.get(pred_id) or str(pred_id)
                predictions.append(str(label))
                prob_neg.append(float(row_probs[0]) if len(row_probs) > 0 else float("nan"))
                prob_neu.append(float(row_probs[1]) if len(row_probs) > 1 else float("nan"))
                prob_pos.append(float(row_probs[2]) if len(row_probs) > 2 else float("nan"))

    df = pd.DataFrame(
        {
            "text": texts,
            "prediction": predictions,
            "prob_negative": prob_neg,
            "prob_neutral": prob_neu,
            "prob_positive": prob_pos,
        }
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"Saved predictions to {out_path}")
    else:
        print(df)


if __name__ == "__main__":
    main()

