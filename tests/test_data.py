import pandas as pd
from fishing_catch.data import clean_data

def test_clean_data_drops_exact_duplicates():
    df = pd.DataFrame({"boat": ["motorised", "motorised"], "crew": [5, 5]})
    assert len(clean_data(df)) == 1

def test_clean_data_trims_category_whitespace():
    df = pd.DataFrame({"boat": [" motorised "]})
    assert clean_data(df).loc[0, "boat"] == "motorised"
