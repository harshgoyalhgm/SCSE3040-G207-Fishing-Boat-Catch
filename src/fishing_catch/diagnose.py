import argparse, json
from pathlib import Path
from .config import load_config
from .diagnostics import inspect_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()
    cfg = load_config(args.params)
    report = inspect_data(cfg["paths"]["train"], cfg["paths"]["later"],
                          cfg["paths"]["holdout"])
    Path("reports").mkdir(exist_ok=True)
    Path("reports/diagnostics.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("Wrote reports/diagnostics.json. Verify candidates before editing findings.yaml.")

if __name__ == "__main__":
    main()
