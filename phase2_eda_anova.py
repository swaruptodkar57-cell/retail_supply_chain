"""
phase2_eda_anova.py
-------------------
Entry-point script for Phase 2 of the Retail Supply Chain &
Inventory Optimization project.

This script answers the foundational pre-modelling question:
    "Are the 45 Walmart stores statistically distinct retail populations,
     or can we treat them as exchangeable units drawn from one distribution?"

A definitive answer is required BEFORE choosing a modelling strategy.
If stores are distinct (H1 accepted), ignoring the hierarchy in a flat OLS
model produces biased, unreliable coefficients -- a fact we will
quantify in Phases 3 and 4.

Run with:
    python phase2_eda_anova.py
"""

import logging
import sys

import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def run_phase2() -> "ANOVAResult":  # noqa: F821
    """
    Load the Phase 1 output and run the full ANOVA analysis.

    The function first attempts to load the pre-processed CSV written by
    Phase 1.  If it does not exist, it re-runs the Phase 1 pipeline inline
    so that Phase 2 can always be executed stand-alone.

    Returns
    -------
    ANOVAResult
        The full ANOVA result object, available for programmatic inspection.
    """
    from src.config import PROCESSED_CSV
    from src.eda.anova import ANOVAAnalyzer

    # -----------------------------------------------------------------------
    # Load processed data (Phase 1 output)
    # -----------------------------------------------------------------------
    df = _load_processed_data(PROCESSED_CSV)

    # -----------------------------------------------------------------------
    # Run ANOVA
    # -----------------------------------------------------------------------
    analyzer = ANOVAAnalyzer(df, group_col="Store", target_col="Weekly_Sales")
    result = analyzer.run()

    # -----------------------------------------------------------------------
    # Print full annotated report
    # -----------------------------------------------------------------------
    analyzer.print_report(result)

    return result


def _load_processed_data(processed_csv_path) -> pd.DataFrame:
    """
    Load the Phase 1 processed CSV.  If not found, run Phase 1 first.

    Parameters
    ----------
    processed_csv_path : Path
        Expected path of the store_weekly_merged.csv artefact.

    Returns
    -------
    pd.DataFrame
    """
    if processed_csv_path.exists():
        logger.info("Loading Phase 1 output from: %s", processed_csv_path)
        df = pd.read_csv(processed_csv_path, parse_dates=["Date"])
        logger.info("Loaded %d rows x %d columns.", *df.shape)
        return df

    logger.warning(
        "Phase 1 output not found at %s. Running Phase 1 pipeline first ...",
        processed_csv_path,
    )
    from src.data_engineering.loader import RawDataLoader
    from src.data_engineering.preprocessor import DataPreprocessor

    train_df, features_df = RawDataLoader().load()
    df = DataPreprocessor(save_output=True).run(train_df, features_df)
    return df


if __name__ == "__main__":
    result = run_phase2()
