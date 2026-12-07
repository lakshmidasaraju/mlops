"""Batch prediction CLI: python src/predict.py --input input.csv --output output.csv"""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from .features import create_features, RAW_FEATURES, ALL_FEATURES

ROOT = Path(__file__).resolve().parents[1]

def run(input_path: str, output_path: str):
    frame = pd.read_csv(input_path)
    if "record_id" not in frame.columns:
        raise ValueError("Input CSV must contain record_id.")
    metadata_path = ROOT / "models" / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    feature_columns = metadata["feature_columns"]
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    featured = create_features(frame)
    X = featured[feature_columns]
    predictions = model.predict(X).astype(int)
    output = pd.DataFrame({
        "record_id": frame["record_id"],
        "prediction": predictions,
    })
    output.to_csv(output_path, index=False)
    print(f"Wrote {len(output)} predictions to {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()
    run(args.input, args.output)

if __name__ == "__main__":
    main()
