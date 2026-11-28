import argparse
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from .config import load_config, ensure_dirs
from .data import clean_data, sha256_file, model_columns
from .pipeline import candidate_pipelines

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    cfg = load_config(args.params); ensure_dirs(cfg)
    raw_path = cfg["paths"]["train"]
    raw = pd.read_csv(raw_path)
    data = clean_data(raw)
    data.to_csv(cfg["paths"]["cleaned_train"], index=False)

    cols = model_columns(cfg); target = cfg["target"]
    data = data.dropna(subset=[target])
    X, y = data[cols], data[target]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"])

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    digest = sha256_file(raw_path)
    best = None
    for name, pipe in candidate_pipelines(cfg["features"]["numeric"],
                                          cfg["features"]["categorical"],
                                          cfg["random_state"]).items():
        with mlflow.start_run(run_name=name) as run:
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_val)
            mae = float(mean_absolute_error(y_val, pred))
            mlflow.log_param("model_name", name)
            mlflow.log_param("data_sha256", digest)
            mlflow.log_metric("mae_validation", mae)
            mlflow.sklearn.log_model(
                pipe,
                artifact_path="model",
                serialization_format="cloudpickle"
            )
            if best is None or mae < best["mae"]:
                best = {"mae": mae, "run_id": run.info.run_id, "name": name,
                        "pipeline": pipe}

    model_name = cfg["mlflow"]["registered_model_name"]
    model_uri = f"runs:/{best['run_id']}/model"
    registered = mlflow.register_model(model_uri, model_name)
    client = MlflowClient()
    client.set_registered_model_alias(model_name, "champion", registered.version)
    Path(cfg["paths"]["model_dir"]).mkdir(exist_ok=True)
    import joblib
    joblib.dump(best["pipeline"], Path(cfg["paths"]["model_dir"]) / "model.joblib")

    print({"best_model": best["name"], "validation_mae": best["mae"],
           "run_id": best["run_id"], "registered_version": registered.version,
           "data_sha256": digest})
    print("Record experiment_name, best_run_id, registered_model_name and champion_version in findings.yaml.")

if __name__ == "__main__":
    main()
