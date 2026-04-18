"""
config.py
---------
Central configuration for the Retail Supply Chain & Inventory Optimization project.
All file paths, column schemas, and immutable constants live here so that no
other module ever hard-codes a path or a magic string.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Root & data paths
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent   # d:/stat/
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Raw source files (Kaggle Walmart dataset already placed in repo root;
# we also support the canonical data/raw/ location).
TRAIN_CSV = ROOT_DIR / "train.csv"
FEATURES_CSV = ROOT_DIR / "features.csv"

# Output artefact written by the preprocessor
PROCESSED_CSV = DATA_PROCESSED_DIR / "store_weekly_merged.csv"

# ---------------------------------------------------------------------------
# Column schemas
# ---------------------------------------------------------------------------

# Columns expected in train.csv
TRAIN_COLS = ["Store", "Dept", "Date", "Weekly_Sales", "IsHoliday"]

# Columns expected in features.csv
FEATURES_COLS = [
    "Store", "Date", "Temperature", "Fuel_Price",
    "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
    "CPI", "Unemployment", "IsHoliday",
]

# Macroeconomic / store-level feature columns brought in from features.csv.
# These are the columns attached to the aggregated sales frame.
MACRO_COLS = [
    "Temperature", "Fuel_Price",
    "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
    "CPI", "Unemployment",
]

# Columns that use forward-fill → backward-fill because they are slow-moving
# macroeconomic time-series values; dropping NAs here would be scientifically
# incorrect — a missing CPI reading simply means no revision was published
# that week, not that the value is unknown.
FFILL_COLS = ["CPI", "Unemployment"]

# MarkDown promotions started mid-2011; all earlier rows are structurally
# missing (the promotion category did not exist yet).  We apply the same
# ffill/bfill treatment within each store's timeline so that the first
# observed promotion value propagates backward only within that store,
# avoiding cross-store contamination.
MARKDOWN_COLS = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]

# Merge keys used when joining sales and features
MERGE_KEYS = ["Store", "Date"]

# ---------------------------------------------------------------------------
# Modelling constants
# ---------------------------------------------------------------------------

# Column that identifies the hierarchical grouping variable for the
# Mixed-Effects Model (random intercepts per store)
GROUP_COL = "Store"

# Target variable
TARGET_COL = "Weekly_Sales"

# Fixed-effect predictors used in both OLS and LME
FIXED_EFFECTS = [
    "Temperature", "Fuel_Price", "CPI", "Unemployment",
    "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
    "IsHoliday",
]

# Random-effect predictor (slope) tested in the extended LME specification
RANDOM_SLOPE_COL = "CPI"
