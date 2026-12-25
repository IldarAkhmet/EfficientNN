"""Run the remaining train-only selection experiments, one at a time."""

import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk

from selection import ROOT, proxy_scores, embeddings, ranked, diversity_selection

RESULTS = ROOT / "results" / "epochs_10"
METHODS = ["easy_loss", "hard_loss", "uncertainty_entropy", "uncertainty_margin", "el2n", "diversity_kmeans", "diversity_kcenter", "hybrid"]
RULES = {
    "easy_loss": ("loss", False), "hard_loss": ("loss", True),
    "uncertainty_entropy": ("entropy", True), "uncertainty_margin": ("margin", False),
    "el2n": ("el2n", True),
}


def wait_for_previous():
    previous = RESULTS / "longest" / "42" / "summary.json"
    for _ in range(7200):
        if previous.exists():
            return
        errors = ROOT / "queue_errors.log"
        if errors.exists() and errors.read_text(encoding="utf-8").strip():
            raise RuntimeError("The preceding queue failed; see queue_errors.log")
        time.sleep(5)
    raise TimeoutError("Previous longest experiment did not complete within 10 hours")


def write_report(method, indices, train, lengths, scores, vectors=None):
    output = RESULTS / method / "42"
    selected = np.asarray(indices, dtype=int)
    labels = np.asarray(train["label"])[selected]
    values = lengths[selected]
    ordered = sorted(indices, key=lambda i: (int(lengths[i]), i))
    examples = [{"index": int(i), "label": int(train[int(i)]["label"]), "tokens": int(lengths[i]), "sentence": train[int(i)]["sentence"]} for i in [ordered[0], ordered[len(ordered) // 2], ordered[-1]]]
    report = {"method": method, "n": len(indices), "class_counts": {str(i): int((labels == i).sum()) for i in (0, 1)},
              "length_min": int(values.min()), "length_median": float(np.median(values)), "length_mean": float(values.mean()),
              "length_p90": float(np.percentile(values, 90)), "length_max": int(values.max()),
              "mean_proxy_loss": float(scores["loss"][selected].mean()), "examples": examples}
    if vectors is not None:
        v = np.asarray(vectors[selected], dtype=np.float64)
        n = len(v)
        report["embedding_diversity"] = float(1 - ((v.sum(axis=0) ** 2).sum() - n) / (n * (n - 1)))
    (output / "data_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Данные: {method}", "", f"Размер: {len(indices)}. Классы 0/1: {report['class_counts']['0']}/{report['class_counts']['1']}.",
             f"Длина токенов до усечения: min {report['length_min']}, медиана {report['length_median']:.1f}, среднее {report['length_mean']:.2f}, p90 {report['length_p90']:.1f}, max {report['length_max']}.",
             f"Средний proxy loss: {report['mean_proxy_loss']:.4f}."]
    if "embedding_diversity" in report:
        lines.append(f"Средняя попарная cosine-дистанция: {report['embedding_diversity']:.4f}.")
    lines += ["", "Примеры: короткий, медианный и длинный внутри выборки:", ""]
    for example in examples:
        lines.append(f"- index={example['index']}, label={example['label']}, tokens={example['tokens']}: {example['sentence']}")
    lines += ["", "Метка 0 — отрицательная тональность, 1 — положительная. Использован только train."]
    (output / "data_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_comparison():
    methods = ["full_100", "random", "shortest", "longest", *METHODS]
    rows = []
    for name in methods:
        path = RESULTS / name / "42" / "summary.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    if rows:
        fields = sorted({key for row in rows for key in row if key != "class_counts"})
        with (RESULTS / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


def main():
    wait_for_previous()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    train = load_from_disk(str(ROOT / "cache" / "sst2"))["train"]
    labels = np.asarray(train["label"])
    lengths = np.load(ROOT / "cache" / "train_token_lengths.npy")
    scores, proxy_info = proxy_scores(train, "cuda")
    if proxy_info["train_fingerprint"] != train._fingerprint or len(scores["loss"]) != len(train):
        raise ValueError("Cached proxy scores do not match train data")
    vectors = None
    embedding_info = None
    status_path = RESULTS / "method_status.csv"
    statuses = []
    update_comparison()
    completed_indices = {}
    for method in METHODS:
        output = RESULTS / method / "42"
        output.mkdir(parents=True, exist_ok=True)
        summary_path = output / "summary.json"
        indices_path = output / "indices.json"
        if summary_path.exists() and indices_path.exists():
            indices = json.loads(indices_path.read_text(encoding="utf-8"))
            completed_indices[tuple(indices)] = method
            statuses.append({"method": method, "status": "completed", "notes": "already completed"})
            continue
        start = time.perf_counter()
        if method in RULES:
            score_name, descending = RULES[method]
            indices = ranked(labels, scores[score_name], descending)
        else:
            if vectors is None:
                vectors, embedding_info = embeddings(train, "cuda")
                if embedding_info["train_fingerprint"] != train._fingerprint or len(vectors) != len(train):
                    raise ValueError("Cached embeddings do not match train data")
                for existing in ["full_100", "random", "shortest", "longest", *METHODS]:
                    existing_path = RESULTS / existing / "42" / "indices.json"
                    if existing_path.exists():
                        existing_indices = json.loads(existing_path.read_text(encoding="utf-8"))
                        write_report(existing, existing_indices, train, lengths, scores, vectors)
            indices = diversity_selection(method, labels, vectors, scores["loss"])
        selection_seconds = time.perf_counter() - start
        indices_path.write_text(json.dumps(indices), encoding="utf-8")
        write_report(method, indices, train, lengths, scores, vectors)
        equivalent = completed_indices.get(tuple(indices))
        if equivalent:
            source = RESULTS / equivalent / "42"
            summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
            summary.update({"method": method, "status": "equivalent", "equivalent_to": equivalent, "selection_seconds": selection_seconds})
            for filename in ("metrics.csv", "curves.png"):
                if (source / filename).exists():
                    shutil.copy2(source / filename, output / filename)
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"{method}: equivalent to {equivalent}", flush=True)
        else:
            print(f"Starting {method}", flush=True)
            with (output / "train.log").open("a", encoding="utf-8") as log:
                result = subprocess.run([sys.executable, "-u", str(ROOT / "train.py"), "--method", method, "--epochs", "10", "--indices-path", str(indices_path)], stdout=log, stderr=subprocess.STDOUT)
            if result.returncode or not summary_path.exists():
                statuses.append({"method": method, "status": "failed", "notes": f"training exited {result.returncode}"})
                with status_path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=["method", "status", "notes"]); writer.writeheader(); writer.writerows(statuses)
                raise RuntimeError(f"{method} failed; see {output / 'train.log'}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary.update({"selection_seconds": selection_seconds, "proxy_seconds": proxy_info["seconds"], "proxy_model": proxy_info["model"], "embedding_seconds": embedding_info["seconds"] if embedding_info else 0, "embedding_model": embedding_info["model"] if embedding_info else None, "notes": "Proxy and embedding times are shared one-time costs; do not sum across methods."})
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"Completed {method}", flush=True)
        completed_indices[tuple(indices)] = method
        update_comparison()
        statuses.append({"method": method, "status": "equivalent" if equivalent else "completed", "notes": f"equivalent_to={equivalent}" if equivalent else ""})
        with status_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["method", "status", "notes"]); writer.writeheader(); writer.writerows(statuses)
    print("All remaining methods completed", flush=True)


if __name__ == "__main__":
    main()
