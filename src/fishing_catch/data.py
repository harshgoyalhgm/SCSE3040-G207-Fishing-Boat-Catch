
import hashlib
import pandas as pd


# Record IDs confirmed as 10x target-entry errors.
TARGET_TYPO_IDS = {
    "R00038",
    "R00104",
    "R00107",
    "R00197",
    "R00283",
    "R00515",
    "R00626",
    "R00775",
    "R00889",
    "R00976",
    "R00980",
}


def sha256_file(path):
    """Return SHA256 hash of the original file bytes."""
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def load_csv(path):
    """Load a CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def data_quality_summary(df):
    """Return lightweight, reusable checks for raw or inference data."""
    summary = {
        "rows": int(len(df)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": {
            column: int(count)
            for column, count in df.isna().sum().items()
            if count
        },
        "invalid_distance_rows": 0,
        "negative_wave_rows": 0,
    }
    if "distance_from_shore_km" in df:
        summary["invalid_distance_rows"] = int(
            pd.to_numeric(df["distance_from_shore_km"], errors="coerce").gt(100).sum()
        )
    if "wave_height_m" in df:
        summary["negative_wave_rows"] = int(
            pd.to_numeric(df["wave_height_m"], errors="coerce").lt(0).sum()
        )
    return summary


def clean_data(df, is_training=True):
    """
    Clean a copy of the fishing catch dataset.

    Operations:
    1. Remove exact duplicate rows.
    2. Trim whitespace from categorical columns.
    3. Convert Lagoon wave heights from centimetres to metres.
    4. Correct confirmed target errors in training data only.
    5. Convert date column to datetime.
    """

    # Work on a copy; never modify the original DataFrame.
    out = df.copy()

    # 1. Remove exact duplicate rows.
    out = out.drop_duplicates().copy()

    # 2. Trim whitespace from categorical columns.
    for col in out.select_dtypes(
        include=["object", "string"]
    ).columns:
        if col not in ("record_id", "date"):
            out[col] = out[col].astype("string").str.strip()

    # 3. Convert Lagoon wave heights from centimetres to metres.
    if is_training and {"harbour", "wave_height_m"}.issubset(out.columns):
        lagoon_mask = out["harbour"].eq("Lagoon")

        out.loc[lagoon_mask, "wave_height_m"] = (
            pd.to_numeric(
                out.loc[lagoon_mask, "wave_height_m"],
                errors="coerce"
            ) / 100
        )

    # 4. Correct confirmed target errors in training data only.
    if is_training and "catch_kg" in out.columns:
        out["catch_kg"] = pd.to_numeric(
            out["catch_kg"],
            errors="coerce"
        ).astype(float)

        # Correct specifically identified record IDs.
        if "record_id" in out.columns:
            typo_mask = out["record_id"].isin(TARGET_TYPO_IDS)

            out.loc[typo_mask, "catch_kg"] = (
                out.loc[typo_mask, "catch_kg"] / 10
            )

        # Correct approximately 10x errors using auction values.
        if (
            "kg_sold_at_auction" in out.columns
            and "record_id" in out.columns
        ):
            auction = pd.to_numeric(
                out["kg_sold_at_auction"],
                errors="coerce"
            ).replace(0, float("nan"))

            ratio = out["catch_kg"] / auction

            ratio_mask = (
                ratio.between(9.0, 11.0)
                & ~out["record_id"].isin(TARGET_TYPO_IDS)
            )

            out.loc[ratio_mask, "catch_kg"] = (
                out.loc[ratio_mask, "catch_kg"] / 10
            )

        elif (
            "kg_sold_at_auction" in out.columns
            and "record_id" not in out.columns
        ):
            auction = pd.to_numeric(
                out["kg_sold_at_auction"],
                errors="coerce"
            ).replace(0, float("nan"))

            ratio = out["catch_kg"] / auction
            ratio_mask = ratio.between(9.0, 11.0)

            out.loc[ratio_mask, "catch_kg"] = (
                out.loc[ratio_mask, "catch_kg"] / 10
            )

    # 5. Convert date column to datetime.
    if "date" in out.columns:
        out["date"] = pd.to_datetime(
            out["date"],
            errors="coerce"
        )

    return out


def model_columns(cfg):
    """Return numeric and categorical model feature columns."""
    return (
        cfg["features"]["numeric"]
        + cfg["features"]["categorical"]
    )
