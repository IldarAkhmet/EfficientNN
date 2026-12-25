"""Prepare train-only scores, embeddings and reproducible subset selections."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
PROXY = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42


def batches(texts, tokenizer, batch_size=64):
    for start in range(0, len(texts), batch_size):
        yield tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt")


def proxy_scores(train, device):
    cache = CACHE / "proxy_scores.npz"
    metadata = CACHE / "proxy_metadata.json"
    if cache.exists() and metadata.exists():
        return dict(np.load(cache)), json.loads(metadata.read_text(encoding="utf-8"))
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(PROXY)
    model = AutoModelForSequenceClassification.from_pretrained(PROXY, use_kernels=False).to(device).eval()
    label_map = {str(name).upper(): int(i) for i, name in model.config.id2label.items()}
    if "NEGATIVE" not in label_map or "POSITIVE" not in label_map:
        raise ValueError(f"Unexpected proxy label mapping: {label_map}")
    probs = []
    texts = train["sentence"]
    with torch.inference_mode():
        for batch in batches(texts, tokenizer):
            outputs = model(**{key: value.to(device) for key, value in batch.items()})
            probabilities = outputs.logits.softmax(-1)[:, [label_map["NEGATIVE"], label_map["POSITIVE"]]]
            probs.append(probabilities.cpu().numpy())
    probs = np.concatenate(probs).astype(np.float64)
    y = np.asarray(train["label"], dtype=np.int64)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    loss = -np.log(p_true)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)
    margin = np.abs(probs[:, 0] - probs[:, 1])
    el2n = np.sqrt(((probs - np.eye(2)[y]) ** 2).sum(axis=1))
    result = {"prob_negative": probs[:, 0], "prob_positive": probs[:, 1], "loss": loss, "entropy": entropy, "margin": margin, "el2n": el2n}
    np.savez_compressed(cache, **result)
    meta = {"model": PROXY, "revision": getattr(model.config, "_commit_hash", None), "train_fingerprint": train._fingerprint, "seconds": time.perf_counter() - start, "n": len(train)}
    metadata.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    import csv
    with (CACHE / "proxy_scores.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "label", *result.keys()])
        for i in range(len(train)):
            writer.writerow([i, int(y[i]), *(result[key][i] for key in result)])
    return result, meta


def embeddings(train, device):
    cache = CACHE / "train_embeddings.npy"
    metadata = CACHE / "embedding_metadata.json"
    if cache.exists() and metadata.exists():
        return np.load(cache, mmap_mode="r"), json.loads(metadata.read_text(encoding="utf-8"))
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDER)
    model = AutoModel.from_pretrained(EMBEDDER, use_kernels=False).to(device).eval()
    vectors = []
    with torch.inference_mode():
        for batch in batches(train["sentence"], tokenizer):
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.cpu().numpy().astype(np.float32))
    result = np.concatenate(vectors)
    np.save(cache, result)
    meta = {"model": EMBEDDER, "revision": getattr(model.config, "_commit_hash", None), "train_fingerprint": train._fingerprint, "seconds": time.perf_counter() - start, "n": len(train)}
    metadata.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return result, meta


def quotas(labels):
    count = round(0.1 * len(labels))
    zero = round(count * int((labels == 0).sum()) / len(labels))
    return {0: zero, 1: count - zero}


def ranked(labels, scores, descending):
    selected = []
    for label, amount in quotas(labels).items():
        indices = np.flatnonzero(labels == label)
        ordering = np.lexsort((indices, -scores[indices] if descending else scores[indices]))
        selected.extend(indices[ordering[:amount]].tolist())
    return sorted(selected)


def representative(vectors, indices, amount, seed):
    n_clusters = min(256, amount, len(indices))
    points = np.asarray(vectors[indices], dtype=np.float32)
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, batch_size=2048, n_init=3, max_iter=50, random_state=seed)
    assignment = kmeans.fit_predict(points)
    centers = kmeans.cluster_centers_
    distances = ((points - centers[assignment]) ** 2).sum(axis=1)
    groups = []
    for group in range(n_clusters):
        members = np.flatnonzero(assignment == group)
        order = np.lexsort((indices[members], distances[members]))
        groups.append(indices[members[order]].tolist())
    selected = []
    while len(selected) < amount:
        progressed = False
        for group in groups:
            if group:
                selected.append(group.pop(0))
                progressed = True
                if len(selected) == amount:
                    break
        if not progressed:
            raise RuntimeError("Not enough cluster representatives")
    return selected


def kcenter(vectors, candidates, amount, seed):
    rng = np.random.default_rng(seed)
    # Restrict the candidate set, then pick 32 farthest points per update.
    pool_size = min(len(candidates), max(amount * 2, 8192))
    pool = np.sort(rng.choice(candidates, size=pool_size, replace=False))
    points = np.asarray(vectors[pool], dtype=np.float32)
    minimum_distance = np.full(pool_size, np.inf, dtype=np.float32)
    chosen_mask = np.zeros(pool_size, dtype=bool)
    chosen = []
    batch = np.array([int(rng.integers(pool_size))])
    while len(chosen) < amount:
        chosen_mask[batch] = True
        chosen.extend(pool[batch].tolist())
        for start in range(0, pool_size, 4096):
            similarities = points[start:start + 4096] @ points[batch].T
            distances = 1.0 - similarities.max(axis=1)
            minimum_distance[start:start + len(distances)] = np.minimum(minimum_distance[start:start + len(distances)], distances)
        minimum_distance[chosen_mask] = -np.inf
        count = min(32, amount - len(chosen))
        if count:
            batch = np.argpartition(minimum_distance, -count)[-count:]
            batch = batch[np.lexsort((pool[batch], -minimum_distance[batch]))]
    return chosen


def diversity_selection(method, labels, vectors, scores=None):
    selected = []
    for label, amount in quotas(labels).items():
        candidates = np.flatnonzero(labels == label)
        if method == "hybrid":
            order = np.lexsort((candidates, -scores[candidates]))
            candidates = candidates[order[:max(amount, math.ceil(len(candidates) * 0.5))]]
        if method == "diversity_kmeans":
            chosen = representative(vectors, candidates, amount, SEED + label)
        else:
            chosen = kcenter(vectors, candidates, amount, SEED + label)
        selected.extend(chosen)
    return sorted(selected)
