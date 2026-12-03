#!/usr/bin/env python
from pathlib import Path
import argparse
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", nargs="?", default="outputs/baseline_pilot")
    args = p.parse_args()
    path = Path(args.run_dir) / "summary.csv"
    if not path.exists():
        raise SystemExit(f"Missing summary: {path}")
    df = pd.read_csv(path)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
