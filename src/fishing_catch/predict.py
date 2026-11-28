
import argparse
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from .config import load_config
from .data import clean_data, model_columns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    cfg = load_config(args.params)

    # Load the registered champion model.
    model_name = cfg["mlflow"]["registered_model_name"]

    mlflow.set_tracking_uri(
        cfg["mlflow"]["tracking_uri"]
    )

    model = mlflow.sklearn.load_model(
        f"models:/{model_name}@champion"
    )

    # Load holdout features.
    holdout_path = cfg["paths"]["holdout"]
    holdout = pd.read_csv(holdout_path)

    if "record_id" not in holdout.columns:
        raise ValueError("record_id column is missing")

    if holdout["record_id"].isna().any():
        raise ValueError("Some record IDs are missing")

    # Clean without applying training-only target corrections.
    cleaned = clean_data(
        holdout,
        is_training=False
    )

    features = model_columns(cfg)

    missing = set(features) - set(cleaned.columns)

    if missing:
        raise ValueError(f"Missing model features: {missing}")

    X = cleaned[features]

    # Generate predictions.
    predictions = model.predict(X)

    # Create exactly two required output columns.
    result = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": predictions
    })

    # Save predictions.
    output_path = Path(cfg["paths"]["predictions"])
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(output_path, index=False)

    # Validate output.
    saved = pd.read_csv(output_path)

    assert len(saved) == len(holdout)
    assert list(saved.columns) == [
        "record_id",
        "prediction"
    ]
    assert saved["record_id"].notna().all()
    assert saved["prediction"].notna().all()

    print("Champion model:", model_name)
    print("Holdout rows:", len(holdout))
    print("Predictions generated:", len(saved))
    print("Output columns:", list(saved.columns))
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
