import pandas as pd
from fishing_catch.data import clean_data

def test_clean_data_drops_exact_duplicates():
    df = pd.DataFrame({"boat": ["motorised", "motorised"], "crew": [5, 5]})
    assert len(clean_data(df)) == 1

def test_clean_data_trims_category_whitespace():
    df = pd.DataFrame({"boat": [" motorised "]})
    assert clean_data(df).loc[0, "boat"] == "motorised"


def test_clean_data_corrects_verified_training_issues():
    df = pd.DataFrame({"harbour": ["Lagoon"], "wave_height_m": [169.0], "catch_kg": [6408.0], "kg_sold_at_auction": [640.8]})
    cleaned = clean_data(df)
    assert cleaned.loc[0, "wave_height_m"] == 1.69
    assert cleaned.loc[0, "catch_kg"] == 640.8
