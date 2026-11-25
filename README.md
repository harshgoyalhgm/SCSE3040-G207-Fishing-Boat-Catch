# SCSE3040 MLOps Mini Project — G207 / MP273

Fishing Boat Catch (Surat), target: `catch_kg`.

Members:
- S24CSEU1954 ParasGupta
- S24CSEU1936 Harshgoyal
- S24CSEU1949 AravWahi

## Setup
Python 3.12 is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Keep the original CSV files byte-for-byte unchanged. Never open/save them in Excel.

## Data and DVC
Copy the three supplied CSV files into `data/raw/`, then run:
```bash
dvc init
dvc add data/raw/train.csv
dvc add data/raw/later.csv
dvc add data/raw/holdout_features.csv
```
Commit the generated `.dvc` files and `.dvc/config`. Follow your instructor's instructions for DVC remote storage.

## Run
```bash
python -m fishing_catch.diagnose --params params.yaml
python -m fishing_catch.train --params params.yaml
python -m fishing_catch.monitor --params params.yaml
python -m fishing_catch.predict --params params.yaml
uvicorn app.main:app --reload
pytest -q
```

Run commands from the repository root. `findings.yaml` is a marking form: inspect
`reports/diagnostics.json`, verify each detected anomaly against the raw data,
then enter the verified values. Do not submit unverified guesses.

## Important
The diagnostic code is intended to help you investigate the seven issue types.
You must understand and verify each finding. ML model scores and finding values
are generated only after running on your group's original data.
