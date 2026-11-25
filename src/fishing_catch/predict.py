import argparse
from pathlib import Path
import pandas as pd
import mlflow
import mlflow.sklearn
from .config import load_config
from .data import clean_data, model_columns

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--params', default='params.yaml')
    args = parser.parse_args()
    cfg = load_config(args.params)
    name = cfg['mlflow']['registered_model_name']
    mlflow.set_tracking_uri(cfg['mlflow']['tracking_uri'])
    model = mlflow.sklearn.load_model(f'models:/{name}@champion')
    holdout = pd.read_csv(cfg['paths']['holdout'])
    X = clean_data(holdout, is_training=False)[model_columns(cfg)]
    predictions = model.predict(X)
    result = pd.DataFrame({'record_id': holdout['record_id'], 'prediction': predictions})
    out = Path(cfg['paths']['predictions'])
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    assert len(result) == len(holdout)
    assert result['prediction'].notna().all()
    print(f'Wrote {len(result)} predictions to {out}')

if __name__ == '__main__':
    main()
