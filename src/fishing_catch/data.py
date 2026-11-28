from pathlib import Path
import hashlib
import pandas as pd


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
    """Clean only the issues verified for the supplied MP273 data."""
    out = df.copy()
    # Remove exact duplicate rows (extra copies).
    out = out.drop_duplicates().copy()

    # Standardize whitespace/case while preserving readable category labels.
    for col in out.select_dtypes(include=["object", "string"]).columns:
        if col not in ("record_id", "date"):
            out[col] = normalize_text(out[col])

    # Parse date but do not use it as a model feature.
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")

    # Lagoon wave heights were entered in centimetres instead of metres.
    if is_training and {"harbour", "wave_height_m"}.issubset(out.columns):
        lagoon = out["harbour"].eq("Lagoon")
        out.loc[lagoon, "wave_height_m"] = out.loc[lagoon, "wave_height_m"] / 100

    # Confirmed targets are approximately 10x the auction quantity.
    if is_training and {"catch_kg", "kg_sold_at_auction"}.issubset(out.columns):
        ratio = out["catch_kg"] / out["kg_sold_at_auction"].replace(0, float("nan"))
        out.loc[ratio.between(9.0, 11.0), "catch_kg"] /= 10
    return out

def model_columns(cfg):
    return cfg["features"]["numeric"] + cfg["features"]["categorical"]
