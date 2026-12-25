"""Fine-tune ModernBERT on SST-2 using the full train set or a random subset."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "answerdotai/ModernBERT-base"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["full_100", "random", "shortest", "longest", "easy_loss", "hard_loss", "uncertainty_entropy", "uncertainty_margin", "el2n", "diversity_kmeans", "diversity_kcenter", "hybrid", "random90_hard10", "random75_hard25", "random50_hard50", "medium_difficulty"], default="full_100")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--indices-path", help="JSON file with original train indices")
    return parser.parse_args()


def prepare_data(method, seed, max_length, indices_path=None):
    dataset = load_from_disk(str(ROOT / "cache" / "sst2"))
    train, validation = dataset["train"], dataset["validation"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if indices_path:
        indices = json.loads(Path(indices_path).read_text(encoding="utf-8"))
        expected = round(0.1 * len(train))
        if len(indices) != expected or len(set(indices)) != expected or any(not isinstance(i, int) or i < 0 or i >= len(train) for i in indices):
            raise ValueError("Invalid selection: expected unique original train indices")
        indices = sorted(indices)
    elif method == "full_100":
        indices = list(range(len(train)))
    elif method == "random":
        indices, _ = train_test_split(
            np.arange(len(train)), train_size=round(0.1 * len(train)),
            stratify=train["label"], random_state=seed,
        )
        indices = sorted(map(int, indices))
    else:
        lengths = []
        for start in range(0, len(train), 512):
            texts = train[start:start + 512]["sentence"]
            lengths.extend(len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"])
        labels = np.asarray(train["label"])
        count = round(0.1 * len(train))
        quota_zero = round(count * int((labels == 0).sum()) / len(train))
        indices = []
        for label, quota in ((0, quota_zero), (1, count - quota_zero)):
            candidates = np.flatnonzero(labels == label).tolist()
            candidates.sort(key=lambda i: (lengths[i] if method == "shortest" else -lengths[i], i))
            indices.extend(candidates[:quota])
        indices.sort()

    def tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True, max_length=max_length)

    def convert(split):
        return split.map(tokenize, batched=True, remove_columns=["sentence", "idx"]).rename_column("label", "labels")

    return convert(train.select(indices)), convert(validation), tokenizer, indices, train["label"]


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    labels, predictions = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            total_loss += output.loss.item() * len(batch["labels"])
            labels.extend(batch["labels"].cpu().tolist())
            predictions.extend(output.logits.argmax(dim=-1).cpu().tolist())
    return total_loss / len(labels), accuracy_score(labels, predictions), f1_score(labels, predictions)


def save_curves(rows, output_dir):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ["val_accuracy", "val_loss"]):
        axis.plot([row["epoch"] for row in rows], [row[metric] for row in rows], marker="o")
        axis.set_title(metric)
        axis.set_xlabel("epoch")
    figure.tight_layout()
    figure.savefig(output_dir / "curves.png")
    plt.close(figure)


def main():
    args = parse_args()
    if args.method in {"random90_hard10", "random75_hard25", "random50_hard50", "medium_difficulty"} and not args.indices_path:
        raise ValueError("This method requires --indices-path")
    output_dir = ROOT / "results" / f"epochs_{args.epochs}" / args.method / str(args.seed)
    if (output_dir / "summary.json").exists():
        raise SystemExit("Completed run exists; refusing to overwrite it.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    train, validation, tokenizer, indices, labels = prepare_data(args.method, args.seed, args.max_length, args.indices_path)
    (output_dir / "indices.json").write_text(json.dumps(indices), encoding="utf-8")
    config = {**vars(args), "model": MODEL_NAME, "n_train": len(indices), "device": torch.cuda.get_device_name(0)}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    collator = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=collator)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, use_kernels=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, len(train_loader) * args.epochs)
    rows = []
    best_accuracy = -1.0
    steps = processed_examples = processed_tokens = 0
    train_seconds = 0.0

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            scheduler.step()
            size = len(batch["labels"])
            total_loss += output.loss.item() * size
            processed_examples += size
            processed_tokens += int(batch["attention_mask"].sum().item())
            steps += 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        train_seconds += elapsed
        val_loss, val_accuracy, val_f1 = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": total_loss / len(train), "val_loss": val_loss,
               "val_accuracy": val_accuracy, "val_f1": val_f1, "train_seconds": elapsed}
        rows.append(row)
        print(json.dumps(row), flush=True)
        with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(rows)
        if val_accuracy > best_accuracy:
            best_accuracy, best_row = val_accuracy, row.copy()
            if args.save_model:
                model.save_pretrained(output_dir / "best_model")
                tokenizer.save_pretrained(output_dir / "best_model")

    save_curves(rows, output_dir)
    summary = {
        "method": args.method, "fraction": len(indices) / len(labels), "n_train": len(indices),
        "seed": args.seed, "best_epoch": best_row["epoch"], "best_val_accuracy": best_row["val_accuracy"],
        "best_val_f1": best_row["val_f1"], "final_val_accuracy": rows[-1]["val_accuracy"],
        "final_val_f1": rows[-1]["val_f1"], "final_val_loss": rows[-1]["val_loss"],
        "train_seconds": train_seconds, "optimizer_steps": steps, "processed_examples": processed_examples,
        "processed_tokens": processed_tokens,
        "class_counts": {str(label): sum(labels[index] == label for index in indices) for label in (0, 1)},
        "status": "completed",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
