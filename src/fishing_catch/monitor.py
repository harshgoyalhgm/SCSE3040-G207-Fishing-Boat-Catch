import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error
from .config import load_config
from .data import clean_data, model_columns
from .pipeline import candidate_pipelines

NUMERIC = ["trip_hours", "distance_from_shore_km", "crew",
           "wave_height_m", "water_temp_c", "net_length_m"]

def psi(expected, actual, bins=10):
    expected = pd.to_numeric(expected, errors="coerce").dropna()
    actual = pd.to_numeric(actual, errors="coerce").dropna()
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, bins=edges)[0] / max(len(expected), 1)
    a = np.histogram(actual, bins=edges)[0] / max(len(actual), 1)
    e = np.clip(e, 1e-6, None); a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))

def main():
    p = argparse.ArgumentParser(); p.add_argument("--params", default="params.yaml")
    args = p.parse_args(); cfg = load_config(args.params)
    train_raw = pd.read_csv(cfg["paths"]["train"])
    later_raw = pd.read_csv(cfg["paths"]["later"])
    train = clean_data(train_raw); later = clean_data(later_raw)
    later = later.sort_values("date").reset_index(drop=True)
    cols = model_columns(cfg); target = cfg["target"]
    split = int(len(later) * .70)
    check = later.iloc[split:].copy()
    v2_train = pd.concat([train, later.iloc[:split]], ignore_index=True)

    tracking = cfg["mlflow"]["tracking_uri"]; name = cfg["mlflow"]["registered_model_name"]
    mlflow.set_tracking_uri(tracking); client = MlflowClient()
    champion = client.get_model_version_by_alias(name, "champion")
    v1 = mlflow.sklearn.load_model(f"models:/{name}/{champion.version}")

    psi_scores = {c: psi(train[c], later[c], 10) for c in NUMERIC}
    by_group = {}
    for group, frame in later.groupby("harbour"):
        by_group[str(group)] = float(mean_absolute_error(frame[target], v1.predict(frame[cols])))

    # Train v2 on cleaned train plus first 70% of later; evaluate on the same final 30%.
    from sklearn.base import clone
    # Use the champion's fitted pipeline structure as the v2 estimator.
    v2 = clone(v1)
    v2.fit(v2_train[cols], v2_train[target])
    mae_v1 = float(mean_absolute_error(check[target], v1.predict(check[cols])))
    mae_v2 = float(mean_absolute_error(check[target], v2.predict(check[cols])))
    improvement = (mae_v1 - mae_v2) / mae_v1 if mae_v1 else 0.0
    decision = "promote" if improvement >= 0.12 else "keep"

    with mlflow.start_run(run_name="retrain_v2") as run:
        mlflow.log_param("data_sha256", __import__("hashlib").sha256(
            open(cfg["paths"]["train"], "rb").read()).hexdigest())
        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("mae_v2_on_check", mae_v2)
        mlflow.log_metric("improvement_fraction", improvement)
        mlflow.sklearn.log_model(v2, artifact_path="model")
        # Register v2 even when it is not promoted; the alias changes only
        # when the client's >=12% improvement rule is satisfied.
        registered = mlflow.register_model(f"runs:/{run.info.run_id}/model", name)
        if decision == "promote":
            client.set_registered_model_alias(name, "champion", registered.version)
            import joblib
            joblib.dump(v2, Path(cfg["paths"]["model_dir"]) / "model.joblib")

    output = {"psi": psi_scores, "most_drifted_feature": max(psi_scores, key=psi_scores.get),
              "mae_by_group": by_group,
              "worst_served_group": max(by_group, key=by_group.get),
              "mae_v1_on_check": mae_v1, "mae_v2_on_check": mae_v2,
              "improvement_fraction": improvement, "decision": decision}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/monitoring.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print("Review reports/monitoring.json and transfer verified values into findings.yaml.")

if __name__ == "__main__":
    main()
