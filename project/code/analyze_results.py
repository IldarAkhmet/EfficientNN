"""Regenerate a consolidated comparison CSV from saved summary.json files.
Run: python analyze_results.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "epochs_10"

def main():
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*/42/summary.json"))]
    if not rows:
        raise SystemExit("No summary.json files found")
    fields = sorted(set().union(*(row.keys() for row in rows)) - {"class_counts"})
    output = RESULTS / "comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {output}")

if __name__ == "__main__":
    main()
