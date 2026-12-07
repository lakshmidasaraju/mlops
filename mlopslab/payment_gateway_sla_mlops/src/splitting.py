"""Reproducible per-version 60/20/20 data splitting."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
TARGET = "sla_breach"

def split_one_version(version: str, seed: int = 21):
    source = ROOT / "data" / "raw" / f"{version}.csv"
    df = pd.read_csv(source)
    train, remainder = train_test_split(
        df, test_size=0.40, random_state=seed, stratify=df[TARGET]
    )
    validation, test = train_test_split(
        remainder, test_size=0.50, random_state=seed, stratify=remainder[TARGET]
    )
    out_dir = ROOT / "data" / "processed" / version
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    validation.to_csv(out_dir / "validation.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    return train, validation, test

def main():
    for version in ("V1", "V2"):
        parts = split_one_version(version)
        print(version, [len(x) for x in parts])

if __name__ == "__main__":
    main()
