
import pandas as pd

from fishing_catch.data import clean_data, data_quality_summary


def sample_data():
    return pd.DataFrame({
        "record_id": ["R00038", "R00039", "R00040"],
        "harbour": ["Lagoon", "North Jetty", "South Jetty"],
        "wave_height_m": [169, 1.5, 2.0],
        "catch_kg": [6946, 100, 200],
        "boat": ["motorised", "motorised", "trawler"],
        "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
    })


def test_clean_data_drops_exact_duplicates():
    df = sample_data()
    df = pd.concat([df, df.iloc[[1]]], ignore_index=True)

    assert len(clean_data(df)) == 3


def test_data_quality_summary_reports_duplicates_and_client_rule_violations():
    df = pd.DataFrame({
        "distance_from_shore_km": [20, 101, 101],
        "wave_height_m": [1.0, -0.2, -0.2],
    })
    summary = data_quality_summary(df)
    assert summary["duplicate_rows"] == 1
    assert summary["invalid_distance_rows"] == 2
    assert summary["negative_wave_rows"] == 2


def test_clean_data_trims_category_whitespace():
    df = pd.DataFrame({"boat": [" motorised "]})

    assert clean_data(df).loc[0, "boat"] == "motorised"


def test_lagoon_wave_height_is_converted():
    cleaned = clean_data(sample_data())

    assert cleaned.loc[0, "wave_height_m"] == 1.69


def test_target_typo_is_corrected():
    cleaned = clean_data(sample_data())

    assert cleaned.loc[0, "catch_kg"] == 694.6


def test_later_data_target_is_not_modified():
    cleaned = clean_data(sample_data(), is_training=False)

    assert cleaned.loc[0, "catch_kg"] == 6946
    assert cleaned.loc[0, "wave_height_m"] == 169


def test_clean_data_corrects_verified_training_issues():
    df = pd.DataFrame({"harbour": ["Lagoon"], "wave_height_m": [169.0], "catch_kg": [6408.0], "kg_sold_at_auction": [640.8]})
    cleaned = clean_data(df)
    assert cleaned.loc[0, "wave_height_m"] == 1.69
    assert cleaned.loc[0, "catch_kg"] == 640.8
