"""
phase3_ols_baseline.py
----------------------
Entry-point script for Phase 3 of the Retail Supply Chain &
Inventory Optimization project.

This script fits a flat Ordinary Least Squares model that deliberately
ignores store identity, then exposes its systematic per-store residual
bias.  The quantified bias is the empirical justification for the
Mixed-Effects Model in Phase 4.

Key outputs
~~~~~~~~~~~
- Full statsmodels coefficient table with standard errors and p-values
- Fit quality metrics: R^2, Adj-R^2, RMSE, AIC, BIC
- Durbin-Watson statistic for autocorrelation diagnosis
- Per-store mean residual ranking (top 5 positive, top 5 negative)
- Business interpretation of the structural bias

Run with:
    python phase3_ols_baseline.py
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


def run_phase3() -> "OLSResult":  # noqa: F821
    """
    Load Phase 1 output, fit the OLS baseline, and print the full diagnostic
    report.

    Returns
    -------
    OLSResult
        The result object, available for programmatic inspection or for
        passing into Phase 5 (model comparison).
    """
    from src.config import PROCESSED_CSV
    from src.modeling.ols import OLSBaseline

    df = _load_processed_data(PROCESSED_CSV)

    model = OLSBaseline()
    result = model.fit(df)
    model.print_report(result)

    # Persist residual-augmented dataframe for Phase 5 consumption
    _save_residuals(result.df_with_residuals)

    return result


def _load_processed_data(processed_csv_path) -> pd.DataFrame:
    """Load Phase 1 output, re-running Phase 1 if necessary."""
    if processed_csv_path.exists():
        logger.info("Loading Phase 1 output: %s", processed_csv_path)
        return pd.read_csv(processed_csv_path, parse_dates=["Date"])

    logger.warning("Phase 1 output not found -- running pipeline first ...")
    from src.data_engineering.loader import RawDataLoader
    from src.data_engineering.preprocessor import DataPreprocessor
    train_df, features_df = RawDataLoader().load()
    return DataPreprocessor(save_output=True).run(train_df, features_df)


def _save_residuals(df: pd.DataFrame) -> None:
    """Persist the OLS residual-augmented frame for downstream phases."""
    from src.config import DATA_PROCESSED_DIR
    out_path = DATA_PROCESSED_DIR / "ols_residuals.csv"
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("OLS residuals saved to: %s", out_path)


if __name__ == "__main__":
    result = run_phase3()
