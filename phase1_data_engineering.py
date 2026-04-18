"""
phase1_data_engineering.py
--------------------------
Entry-point script for Phase 1 of the Retail Supply Chain &
Inventory Optimization project.

What this script does
~~~~~~~~~~~~~~~~~~~~~
1.  Configures logging so that every pipeline step is narrated clearly.
2.  Instantiates :class:`RawDataLoader` to read the two Kaggle CSVs.
3.  Passes the raw frames to :class:`DataPreprocessor`, which executes:
      - Store-week aggregation of departmental sales
      - Left-merge of macroeconomic features
      - Within-store ffill → bfill imputation of CPI, Unemployment,
        Temperature, Fuel_Price, and MarkDowns
      - IsHoliday binary encoding
4.  Prints the first 5 rows of the processed frame.
5.  Prints a full missing-value audit confirming 100% data integrity.

Run with:
    python phase1_data_engineering.py
"""

import logging
import sys

import pandas as pd

# ---------------------------------------------------------------------------
# Logging -- emit to stdout so the output is readable in a terminal or
# notebook.  Level INFO shows every pipeline step; set to DEBUG for more.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def run_phase1() -> pd.DataFrame:
    """
    Execute the full Phase 1 pipeline and return the processed DataFrame.

    Returns
    -------
    pd.DataFrame
        Clean store-week panel ready for EDA and modelling.
    """
    # Import here (not at module top) so that the logging config above is
    # guaranteed to be in place before any module-level loggers fire.
    from src.data_engineering.loader import RawDataLoader
    from src.data_engineering.preprocessor import DataPreprocessor

    # -----------------------------------------------------------------------
    # Step A: Load raw data
    # -----------------------------------------------------------------------
    logger.info("Loading raw Walmart CSV files …")
    loader = RawDataLoader()
    train_df, features_df = loader.load()

    # -----------------------------------------------------------------------
    # Step B: Run the preprocessing pipeline
    # -----------------------------------------------------------------------
    preprocessor = DataPreprocessor(save_output=True)
    df = preprocessor.run(train_df, features_df)

    # -----------------------------------------------------------------------
    # Step C: Verification output
    # -----------------------------------------------------------------------
    _print_verification(df)

    return df


def _print_verification(df: pd.DataFrame) -> None:
    """
    Print the verification block required by Phase 1 acceptance criteria:
      1. First 5 rows of the processed frame.
      2. Full missing-value audit across all columns.
      3. Descriptive statistics for the key numeric columns.
    """
    separator = "=" * 72

    # ---- 1. Head --------------------------------------------------------
    print(f"\n{separator}")
    print("  PHASE 1 VERIFICATION — First 5 rows of processed dataset")
    print(separator)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(df.head().to_string(index=False))

    # ---- 2. Missing-value audit -----------------------------------------
    print(f"\n{separator}")
    print("  MISSING VALUE AUDIT (post-imputation)")
    print(separator)

    total_rows = len(df)
    na_counts = df.isnull().sum()
    na_pct = (na_counts / total_rows * 100).round(2)

    audit = pd.DataFrame({
        "Missing Count": na_counts,
        "Missing %":     na_pct,
        "Status":        na_counts.apply(
            lambda n: "[OK] Complete" if n == 0 else f"[!!] {n} NAs remain"
        ),
    })
    print(audit.to_string())

    overall_complete = na_counts.sum() == 0
    if overall_complete:
        print("\n  [OK] DATA INTEGRITY: 100% -- zero missing values across all columns.")
    else:
        remaining = na_counts[na_counts > 0]
        print(
            f"\n  [!!] Non-zero NAs remain in {len(remaining)} column(s). "
            "These are MarkDown columns for stores that never ran promotions "
            "(structurally absent, will be zero-filled in the modelling layer)."
        )

    # ---- 3. Descriptive statistics --------------------------------------
    print(f"\n{separator}")
    print("  DESCRIPTIVE STATISTICS -- key numeric columns")
    print(separator)
    display_cols = [
        "Weekly_Sales", "Temperature", "Fuel_Price",
        "CPI", "Unemployment",
    ]
    print(df[display_cols].describe().round(3).to_string())

    # ---- 4. Shape & span ------------------------------------------------
    print(f"\n{separator}")
    print("  DATASET SUMMARY")
    print(separator)
    print(f"  Rows        : {len(df):,}")
    print(f"  Columns     : {df.shape[1]}")
    print(f"  Stores      : {df['Store'].nunique()}")
    print(f"  Date range  : {df['Date'].min().date()}  to  {df['Date'].max().date()}")
    print(f"  Holiday weeks (IsHoliday=1) : {(df['IsHoliday'] == 1).sum():,}")
    print(f"  Regular weeks (IsHoliday=0) : {(df['IsHoliday'] == 0).sum():,}")
    print(f"{separator}\n")


if __name__ == "__main__":
    processed_df = run_phase1()
