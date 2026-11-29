"""Print evidence for all seven required MP273 data-quality checks."""
import pandas as pd
from fishing_catch.data import data_quality_summary

train = pd.read_csv("data/raw/train.csv")
later = pd.read_csv("data/raw/later.csv")
holdout = pd.read_csv("data/raw/holdout_features.csv")

print("data-quality summary:", data_quality_summary(train))
print("leaking columns:", sorted(set(train.columns) - set(holdout.columns)))
print("extra duplicate rows:", int(train.duplicated().sum()))
print("Lagoon wave median / North Jetty median:", round(train.loc[train.harbour.eq("Lagoon"), "wave_height_m"].median() / train.loc[train.harbour.eq("North Jetty"), "wave_height_m"].median(), 2))
ratio = train.catch_kg / train.kg_sold_at_auction
print("target typos near 10x:", int(ratio.between(9, 11).sum()))
print("sentinel candidates:", {column: int((train[column].isin([-999, -99, -1, 9999])).sum()) for column in train.select_dtypes("number")})
ordered = train.assign(date=pd.to_datetime(train.date)).sort_values(["date", "record_id"])
for column in ["trip_hours", "distance_from_shore_km", "crew", "wave_height_m", "water_temp_c", "net_length_m"]:
    run = ordered[column].ne(ordered[column].shift()).cumsum()
    print(f"longest {column} run:", int(ordered.groupby(run).size().max()))
for column in ("boat", "harbour"):
    print(f"{column} train levels:", sorted(train[column].unique()), "later levels:", sorted(later[column].unique()))
