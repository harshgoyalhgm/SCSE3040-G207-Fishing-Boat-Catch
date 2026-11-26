
from pathlib import Path
from fishing_catch.data import load_csv, clean_data

ROOT = Path(__file__).resolve().parents[1]

raw_dir = ROOT / "data" / "raw"
processed_dir = ROOT / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

# Clean training data
train = load_csv(raw_dir / "train.csv")
train_clean = clean_data(train, is_training=True)
train_clean.to_csv(processed_dir / "train_clean.csv", index=False)

# Clean later data without target correction
later = load_csv(raw_dir / "later.csv")
later_clean = clean_data(later, is_training=False)
later_clean.to_csv(processed_dir / "later_clean.csv", index=False)

print("Training rows:", len(train_clean))
print("Later rows:", len(later_clean))
print("Files saved in:", processed_dir)
