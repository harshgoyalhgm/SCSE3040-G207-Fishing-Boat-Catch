from pathlib import Path
import hashlib
import pandas as pd

SENTINELS = {-999, -9999, 999, 9999}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def load_csv(path):
    return pd.read_csv(path)

def normalize_text(series):
    return series.astype("string").str.strip()

def clean_data(df, is_training=True):
    """Conservative baseline cleaning; review diagnostics before changing rules."""
    out = df.copy()
    # Remove exact duplicate rows (extra copies).
    out = out.drop_duplicates().copy()

    # Standardize whitespace/case while preserving readable category labels.
    for col in out.select_dtypes(include=["object", "string"]).columns:
        if col not in ("record_id", "date"):
            out[col] = normalize_text(out[col])

    # Convert known sentinel tokens to missing values in numeric columns.
    for col in out.select_dtypes(include="number").columns:
        out[col] = out[col].replace(list(SENTINELS), float("nan"))

    # Parse date but do not use it as a model feature.
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")

    # Do not automatically "repair" unit mixups, stuck sensors or 10x target
    # typos without confirming the exact affected group/rows from diagnostics.
    return out

def model_columns(cfg):
    return cfg["features"]["numeric"] + cfg["features"]["categorical"]
