#!/usr/bin/env python3
"""Fine-tune a pretrained DistilBERT sentiment model (3-class).

Uses a pretrained tokenizer/model that should exist locally under:
  models/transformer/pretrained/distilbert-base-uncased

Trains on:
  data/processed/train_reviews.csv
Validates on:
  data/processed/val_reviews.csv
Evaluates on:
  data/processed/test_reviews.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

LABEL2ID: Dict[str, int] = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL: Dict[int, str] = {v: k for k, v in LABEL2ID.items()}


class ReviewsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_len: int) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_metrics(pred: EvalPrediction) -> Dict[str, float]:
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
    }


def load_split(path: Path, limit: int | None) -> Tuple[List[str], List[int]]:
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise SystemExit(f"{path} must contain 'text' and 'label' columns")

    texts = df["text"].fillna("").astype(str).tolist()
    labels_raw = df["label"].astype(str).tolist()

    if limit is not None:
        texts = texts[:limit]
        labels_raw = labels_raw[:limit]

    try:
        labels = [LABEL2ID[label] for label in labels_raw]
    except KeyError as e:
        raise SystemExit(f"Unknown label found in {path}: {e}. Expected one of {sorted(LABEL2ID)}") from e

    return texts, labels


def compute_class_weights(train_labels: List[int], n_classes: int = 3) -> torch.Tensor:
    counts = [0] * n_classes
    for label in train_labels:
        counts[label] += 1
    total = sum(counts)
    if total == 0 or any(c == 0 for c in counts):
        raise SystemExit(f"Invalid label counts for class weighting: {counts}")

    # w_c = N / (K * count_c)
    weights = [total / (n_classes * c) for c in counts]
    print("Class counts:", {"negative": counts[0], "neutral": counts[1], "positive": counts[2]})
    print("Class weights:", {"negative": weights[0], "neutral": weights[1], "positive": weights[2]})
    return torch.tensor(weights, dtype=torch.float)


class WeightedLossTrainer(Trainer):
    def __init__(self, *args, class_weights: torch.Tensor, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.logits
        weights = self.class_weights.to(logits.device)
        loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights)
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train_reviews.csv"))
    parser.add_argument("--val", type=Path, default=Path("data/processed/val_reviews.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/processed/test_reviews.csv"))
    parser.add_argument(
        "--pretrained-dir",
        type=Path,
        default=Path("models/transformer/pretrained/distilbert-base-uncased"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: models/transformer/v1, or models/transformer/v1_weighted_loss when --weighted-loss).",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Limit samples per split (quick debugging).")
    parser.add_argument(
        "--weighted-loss",
        action="store_true",
        help="Use inverse-frequency class weights in CrossEntropyLoss (often changes class trade-offs).",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = Path("models/transformer/v1_weighted_loss" if args.weighted_loss else "models/transformer/v1")

    if not args.pretrained_dir.exists():
        raise SystemExit(f"Missing pretrained model dir: {args.pretrained_dir}")

    train_texts, train_labels = load_split(args.train, args.limit)
    val_texts, val_labels = load_split(args.val, args.limit)
    test_texts, test_labels = load_split(args.test, args.limit)

    class_weights: Optional[torch.Tensor] = None
    if args.weighted_loss:
        class_weights = compute_class_weights(train_labels, n_classes=3)

    tokenizer = AutoTokenizer.from_pretrained(args.pretrained_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.pretrained_dir,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        local_files_only=True,
    )

    train_ds = ReviewsDataset(train_texts, train_labels, tokenizer, max_len=args.max_len)
    val_ds = ReviewsDataset(val_texts, val_labels, tokenizer, max_len=args.max_len)
    test_ds = ReviewsDataset(test_texts, test_labels, tokenizer, max_len=args.max_len)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=2,
        seed=args.seed,
        logging_steps=50,
        report_to=[],
    )

    if class_weights is None:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
        )
    else:
        trainer = WeightedLossTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            class_weights=class_weights,
        )

    trainer.train()

    test_metrics = trainer.evaluate(test_ds)
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Saved fine-tuned model to {args.output_dir}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()

