import pandas as pd
from .data import SENTINELS

NUMERIC = [
    "trip_hours", "distance_from_shore_km", "crew",
    "wave_height_m", "water_temp_c", "net_length_m"
]

def inspect_data(train_path, later_path, holdout_path):
    train = pd.read_csv(train_path)
    later = pd.read_csv(later_path)
    holdout = pd.read_csv(holdout_path)
    result = {
        "shapes": {"train": list(train.shape), "later": list(later.shape),
                   "holdout": list(holdout.shape)},
        "columns_missing_from_holdout": sorted(set(train.columns) - set(holdout.columns)),
        "duplicates_extra": int(train.duplicated().sum()),
        "numeric_summary_by_harbour": {},
        "sentinel_candidates": {},
        "text_levels": {},
        "target_top_values": {},
        "stuck_sensor_candidates": {},
    }

    # A column absent from prediction-time inputs is a leakage candidate,
    # not automatic proof; check its meaning and association with target.
    result["leakage_candidates"] = result["columns_missing_from_holdout"]

    for col in train.select_dtypes(include="number").columns:
        vals = train[col].value_counts(dropna=False)
        candidates = {str(k): int(v) for k, v in vals.items()
                      if pd.notna(k) and k in SENTINELS and v >= 2}
        if candidates:
            result["sentinel_candidates"][col] = candidates

    if "harbour" in train.columns:
        for col in NUMERIC:
            if col in train.columns:
                result["numeric_summary_by_harbour"][col] = (
                    train.groupby("harbour", dropna=False)[col]
                    .agg(["count", "min", "median", "mean", "max"])
                    .round(4).to_dict(orient="index")
                )

    for col in train.select_dtypes(include=["object", "string"]).columns:
        result["text_levels"][col] = {
            str(k): int(v) for k, v in train[col].value_counts(dropna=False).items()
        }

    if "catch_kg" in train:
        result["target_top_values"]["largest_30"] = (
            train["catch_kg"].nlargest(30).tolist()
        )

    # Longest run of identical sorted-date values for each numeric column.
    if "date" in train:
        ordered = train.assign(_date=pd.to_datetime(train["date"], errors="coerce"))
        ordered = ordered.sort_values("_date")
        for col in NUMERIC:
            if col not in ordered:
                continue
            s = ordered[col]
            groups = s.ne(s.shift()).cumsum()
            runs = ordered.assign(_value=s, _run=groups).groupby("_run").agg(
                value=("_value", "first"), count=("_value", "size"),
                start=("_date", "min"), end=("_date", "max")
            )
            longest = runs.sort_values("count", ascending=False).head(3).copy()
            longest["start"] = longest["start"].astype(str)
            longest["end"] = longest["end"].astype(str)
            result["stuck_sensor_candidates"][col] = longest.to_dict(orient="records")

    return result
