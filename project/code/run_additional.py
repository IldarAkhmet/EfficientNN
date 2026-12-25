"""Run stratified random-hard mixtures and medium-difficulty experiments."""

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk

from run_remaining import write_report
from selection import ROOT, quotas

RESULTS = ROOT / "results" / "epochs_10"
SEED = 42
EXPERIMENTS = [
    ("random90_hard10", 0.10),
    ("random75_hard25", 0.25),
    ("random50_hard50", 0.50),
    ("medium_difficulty", None),
]


def mixture(labels, losses, hard_indices, hard_fraction):
    """Use top-loss hard examples, and sample random examples outside the hard pool."""
    counts = quotas(labels)
    size = sum(counts.values())
    hard_total = round(size * hard_fraction)
    hard_zero = round(hard_total * counts[0] / size)
    hard_counts = {0: hard_zero, 1: hard_total - hard_zero}
    hard_pool = np.zeros(len(labels), dtype=bool)
    hard_pool[hard_indices] = True
    components = {"hard": [], "random": []}
    for label, count in counts.items():
        candidates = np.flatnonzero((labels == label) & hard_pool)
        order = np.lexsort((candidates, -losses[candidates]))
        hard = candidates[order[:hard_counts[label]]]
        random_pool = np.flatnonzero((labels == label) & ~hard_pool)
        random_count = count - len(hard)
        rng = np.random.default_rng(SEED + label)
        random_indices = rng.permutation(random_pool)[:random_count]
        components["hard"].extend(map(int, hard))
        components["random"].extend(map(int, random_indices))
    return sorted(components["hard"] + components["random"]), components


def medium(labels, losses):
    selected = []
    windows = {}
    for label, count in quotas(labels).items():
        candidates = np.flatnonzero(labels == label)
        order = np.lexsort((candidates, losses[candidates]))
        ordered = candidates[order]
        start = int(0.4 * len(ordered))
        stop = int(0.6 * len(ordered))
        pool = ordered[start:stop]
        if len(pool) < count:
            raise ValueError("Middle percentile interval is too small")
        rng = np.random.default_rng(SEED + label)
        selected.extend(map(int, rng.choice(pool, size=count, replace=False)))
        windows[str(label)] = {"rank_start_inclusive": start, "rank_stop_exclusive": stop,
                               "candidates": len(pool), "min_loss": float(losses[pool].min()),
                               "max_loss": float(losses[pool].max())}
    return sorted(selected), windows


def validate(indices, labels, components=None):
    expected = quotas(labels)
    if len(indices) != sum(expected.values()) or len(set(indices)) != len(indices):
        raise ValueError("Selection must contain exactly K unique examples")
    if min(indices) < 0 or max(indices) >= len(labels):
        raise ValueError("Selection contains out-of-range indices")
    if any(int((labels[indices] == label).sum()) != count for label, count in expected.items()):
        raise ValueError("Selection has incorrect class balance")
    if components is not None:
        hard = set(components["hard"])
        random = set(components["random"])
        if hard & random or hard | random != set(indices):
            raise ValueError("Mixture components overlap or do not cover selection")


def refresh_comparison():
    rows = []
    for path in sorted(RESULTS.glob("*/42/summary.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    fields = sorted({key for row in rows for key in row if key != "class_counts"})
    for destination in (RESULTS / "comparison.csv", RESULTS / "additional_comparison.csv"):
        chosen = rows if destination.name == "comparison.csv" else [row for row in rows if row["method"] in {"full_100", "random", "hard_loss", *(name for name, _ in EXPERIMENTS)}]
        with destination.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(chosen)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    train = load_from_disk(str(ROOT / "cache" / "sst2"))["train"]
    labels = np.asarray(train["label"])
    scores = dict(np.load(ROOT / "cache" / "proxy_scores.npz"))
    meta = json.loads((ROOT / "cache" / "proxy_metadata.json").read_text(encoding="utf-8"))
    if meta["train_fingerprint"] != train._fingerprint or len(scores["loss"]) != len(train):
        raise ValueError("Cached proxy scores do not match the train dataset")
    lengths = np.load(ROOT / "cache" / "train_token_lengths.npy")
    vectors = np.load(ROOT / "cache" / "train_embeddings.npy", mmap_mode="r")
    hard_path = RESULTS / "hard_loss" / "42" / "indices.json"
    hard_indices = json.loads(hard_path.read_text(encoding="utf-8"))
    validate(hard_indices, labels)
    refresh_comparison()

    for name, fraction in EXPERIMENTS:
        output = RESULTS / name / "42"
        summary_path = output / "summary.json"
        if summary_path.exists():
            print(f"{name}: already complete", flush=True)
            continue
        output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        if fraction is None:
            indices, windows = medium(labels, scores["loss"])
            components = None
            details = {"method": name, "seed": SEED, "rule": "Uniform sample from loss ranks [40%, 60%) within each class; ties broken by train index", "percentile_windows": windows}
        else:
            indices, components = mixture(labels, scores["loss"], hard_indices, fraction)
            details = {"method": name, "seed": SEED, "rule": "Top proxy-loss examples from the existing hard pool; random component sampled from train excluding the complete hard pool, separately per class", "hard_fraction_requested": fraction, "hard_count": len(components["hard"]), "random_count": len(components["random"]), "hard_indices": sorted(components["hard"]), "random_indices": sorted(components["random"])}
        validate(indices, labels, components)
        elapsed = time.perf_counter() - started
        indices_path = output / "indices.json"
        indices_path.write_text(json.dumps(indices), encoding="utf-8")
        (output / "selection.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(name, indices, train, lengths, scores, vectors)
        with (output / "data_report.md").open("a", encoding="utf-8") as file:
            file.write("\nSelection: " + details["rule"] + "\n")
            if fraction is not None:
                file.write(f"Hard: {details['hard_count']}; random: {details['random_count']}; exact hard fraction: {details['hard_count'] / len(indices):.6f}.\n")
        print(f"Starting {name}: {len(indices)} examples", flush=True)
        with (output / "train.log").open("a", encoding="utf-8") as log:
            process = subprocess.run([sys.executable, "-u", str(ROOT / "train.py"), "--method", name, "--epochs", "10", "--indices-path", str(indices_path)], stdout=log, stderr=subprocess.STDOUT)
        if process.returncode != 0 or not summary_path.exists():
            raise RuntimeError(f"{name} failed with code {process.returncode}; see {output / 'train.log'}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.update({"selection_seconds": elapsed, "proxy_seconds": meta["seconds"], "proxy_model": meta["model"], "hard_fraction_requested": fraction, "selection_rule": details["rule"], "notes": "Proxy scores reused; proxy time is a shared one-time cost."})
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        refresh_comparison()
        print(f"Completed {name}: accuracy={summary['best_val_accuracy']:.6f}", flush=True)
    print("All additional experiments completed", flush=True)


if __name__ == "__main__":
    main()
