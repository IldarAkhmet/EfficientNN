"""Describe SST-2 training subsets without using the validation set."""

import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "answerdotai/ModernBERT-base"


def length_selection(labels, lengths, method):
    count = round(0.1 * len(labels))
    zero_count = round(count * int((labels == 0).sum()) / len(labels))
    selected = []
    for label, quota in ((0, zero_count), (1, count - zero_count)):
        candidates = np.flatnonzero(labels == label).tolist()
        candidates.sort(key=lambda i: (int(lengths[i]) if method == "shortest" else -int(lengths[i]), i))
        selected.extend(candidates[:quota])
    return sorted(selected)


def main():
    train = load_from_disk(str(ROOT / "cache" / "sst2"))["train"]
    labels = np.asarray(train["label"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    lengths = []
    for start in range(0, len(train), 512):
        texts = train[start:start + 512]["sentence"]
        lengths.extend(map(len, tokenizer(texts, truncation=False)["input_ids"]))
    lengths = np.asarray(lengths)
    cache = ROOT / "cache" / "train_token_lengths.npy"
    np.save(cache, lengths)

    count = round(0.1 * len(train))
    random_indices, _ = train_test_split(np.arange(len(train)), train_size=count, stratify=labels, random_state=42)
    selections = {
        "full_100": list(range(len(train))),
        "random": sorted(map(int, random_indices)),
        "shortest": length_selection(labels, lengths, "shortest"),
        "longest": length_selection(labels, lengths, "longest"),
    }
    comparison = []
    for method, expected in selections.items():
        output = ROOT / "results" / "epochs_10" / method / "42"
        output.mkdir(parents=True, exist_ok=True)
        index_path = output / "indices.json"
        if index_path.exists():
            selected = json.loads(index_path.read_text(encoding="utf-8"))
            if selected != expected:
                raise ValueError(f"Saved indices for {method} do not match the selection rule")
        else:
            selected = expected
        values = lengths[selected]
        ordered = sorted(selected, key=lambda i: (lengths[i], i))
        example_indices = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
        examples = [{"index": int(i), "label": int(labels[i]), "tokens": int(lengths[i]), "sentence": train[int(i)]["sentence"]} for i in example_indices]
        stats = {
            "method": method, "n": len(selected), "class_counts": {str(i): int((labels[selected] == i).sum()) for i in (0, 1)},
            "token_length_min": int(values.min()), "token_length_median": float(np.median(values)),
            "token_length_mean": float(np.mean(values)), "token_length_p90": float(np.percentile(values, 90)),
            "token_length_max": int(values.max()), "over_128_tokens": int((values > 128).sum()),
            "examples": examples,
            "note": "Lengths include tokenizer special tokens and are measured before truncation; training truncates at 128."
        }
        (output / "data_report.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = [f"# Данные: {method}", "", f"Размер: {stats['n']}. Классы 0/1: {stats['class_counts']['0']}/{stats['class_counts']['1']}.",
                 f"Длина в токенах: min {stats['token_length_min']}, медиана {stats['token_length_median']:.1f}, среднее {stats['token_length_mean']:.2f}, p90 {stats['token_length_p90']:.1f}, max {stats['token_length_max']}.",
                 f"Длиннее 128 токенов: {stats['over_128_tokens']}. Длины включают специальные токены и измерены до усечения.", "", "Примеры: самый короткий, медианный и самый длинный внутри выборки:", ""]
        for example in examples:
            lines.append(f"- index={example['index']}, label={example['label']}, tokens={example['tokens']}: {example['sentence']}")
        lines.extend(["", "Метка 0 — отрицательная тональность, 1 — положительная. Отбор и статистика используют только train."])
        (output / "data_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        comparison.append({key: value for key, value in stats.items() if key not in ("examples", "note")})
    (ROOT / "results" / "epochs_10" / "data_comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({method: {"examples": json.loads((ROOT / 'results' / 'epochs_10' / method / '42' / 'data_report.json').read_text(encoding='utf-8'))['examples']} for method in ('shortest', 'longest')}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
