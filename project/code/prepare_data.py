"""Download and cache GLUE/SST-2 (requires network on first run)."""
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "cache" / "sst2"

def main():
    if (DEST / "dataset_dict.json").exists():
        print(f"Dataset already cached: {DEST}")
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("glue", "sst2")
    dataset.save_to_disk(str(DEST))
    print(f"Saved {len(dataset['train'])} train / {len(dataset['validation'])} validation examples to {DEST}")

if __name__ == "__main__":
    main()
