
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib

from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from sklearn.base import clone

from .config import load_config
from .data import clean_data, model_columns, sha256_file


NUMERIC = [
    "trip_hours",
    "distance_from_shore_km",
    "crew",
    "wave_height_m",
    "water_temp_c",
    "net_length_m",
]


def psi(expected, actual, bins=10):
    """Calculate Population Stability Index using expected-data bins."""

    expected = pd.to_numeric(expected, errors="coerce").dropna()
    actual = pd.to_numeric(actual, errors="coerce").dropna()

    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    edges = np.unique(
        np.quantile(expected, np.linspace(0, 1, bins + 1))
    )

    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    expected_counts = np.histogram(expected, bins=edges)[0]
    actual_counts = np.histogram(actual, bins=edges)[0]

    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.clip(expected_pct, 1e-6, None)
    actual_pct = np.clip(actual_pct, 1e-6, None)

    return float(
        np.sum(
            (actual_pct - expected_pct)
            * np.log(actual_pct / expected_pct)
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    cfg = load_config(args.params)

    # 1. Load and clean both datasets.
    train_raw = pd.read_csv(cfg["paths"]["train"])
    later_raw = pd.read_csv(cfg["paths"]["later"])

    train = clean_data(train_raw, is_training=True)
    later = clean_data(later_raw, is_training=False)

    later = later.sort_values("date").reset_index(drop=True)

    cols = model_columns(cfg)
    target = cfg["target"]

    # 2. Split later data chronologically: first 70%, final 30%.
    split = int(len(later) * 0.70)

    v2_training_data = later.iloc[:split].copy()
    check = later.iloc[split:].copy()

    v2_train = pd.concat(
        [train, v2_training_data],
        ignore_index=True
    )

    # Remove rows without target values.
    v2_train = v2_train.dropna(subset=[target])
    check = check.dropna(subset=[target])

    # 3. Load the current champion model (v1).
    tracking_uri = cfg["mlflow"]["tracking_uri"]
    model_name = cfg["mlflow"]["registered_model_name"]

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()

    champion = client.get_model_version_by_alias(
        model_name, "champion"
    )

    v1 = mlflow.sklearn.load_model(
        f"models:/{model_name}@champion"
    )

    # 4. Calculate PSI for all six numeric features.
    psi_scores = {
        column: psi(train[column], later[column], bins=10)
        for column in NUMERIC
    }

    most_drifted_feature = max(
        psi_scores, key=psi_scores.get
    )

    # 5. Calculate v1 MAE separately for every harbour.
    by_group = {}

    for group, frame in later.dropna(subset=[target]).groupby("harbour"):
        predictions = v1.predict(frame[cols])

        by_group[str(group)] = float(
            mean_absolute_error(frame[target], predictions)
        )

    worst_served_group = max(
        by_group, key=by_group.get
    )

    # 6. Train v2 using the same pipeline structure as v1.
    v2 = clone(v1)

    v2.fit(
        v2_train[cols],
        v2_train[target]
    )

    # 7. Compare v1 and v2 on exactly the same final 30%.
    mae_v1 = float(
        mean_absolute_error(
            check[target],
            v1.predict(check[cols])
        )
    )

    mae_v2 = float(
        mean_absolute_error(
            check[target],
            v2.predict(check[cols])
        )
    )

    improvement = (
        (mae_v1 - mae_v2) / mae_v1
        if mae_v1 > 0 else 0.0
    )

    decision = (
        "promote" if improvement >= 0.12 else "keep"
    )

    # 8. Log and register v2 in MLflow.
    digest = sha256_file(cfg["paths"]["train"])

    with mlflow.start_run(run_name="retrain_v2") as run:

        mlflow.log_param("data_sha256", digest)
        mlflow.log_param("training_rows", len(v2_train))
        mlflow.log_param("check_rows", len(check))

        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("mae_v2_on_check", mae_v2)
        mlflow.log_metric("improvement_fraction", improvement)

        mlflow.sklearn.log_model(
            v2,
            artifact_path="model",
            serialization_format="cloudpickle"
        )

        registered = mlflow.register_model(
            f"runs:/{run.info.run_id}/model",
            model_name
        )

        # Change champion only when the 12% rule is satisfied.
        if decision == "promote":

            client.set_registered_model_alias(
                model_name,
                "champion",
                registered.version
            )

            model_dir = Path(cfg["paths"]["model_dir"])
            model_dir.mkdir(parents=True, exist_ok=True)

            joblib.dump(
                v2,
                model_dir / "model.joblib"
            )

    # 9. Save monitoring results.
    output = {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "improvement_fraction": improvement,
        "decision": decision,
        "v2_registered_version": registered.version,
        "previous_champion_version": champion.version,
        "data_sha256": digest,
    }

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    (reports_dir / "monitoring.json").write_text(
        json.dumps(output, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(output, indent=2))

    print(
        "\nReview reports/monitoring.json and transfer "
        "the verified values into findings.yaml."
    )


if __name__ == "__main__":
    main()
