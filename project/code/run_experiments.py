"""Run available experiments sequentially and retain their logs."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ["shortest", "longest"]


def main():
    for method in METHODS:
        output = ROOT / "results" / "epochs_10" / method / "42"
        if (output / "summary.json").exists():
            print(f"{method}: already completed", flush=True)
            continue
        output.mkdir(parents=True, exist_ok=True)
        print(f"Starting {method}", flush=True)
        with (output / "train.log").open("a", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-u", str(ROOT / "train.py"), "--method", method, "--epochs", "10"],
                stdout=log, stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise SystemExit(f"{method} failed with code {result.returncode}; see {output / 'train.log'}")
        if not (output / "summary.json").exists():
            raise SystemExit(f"{method} exited without a summary")
        print(f"Completed {method}", flush=True)


if __name__ == "__main__":
    main()
