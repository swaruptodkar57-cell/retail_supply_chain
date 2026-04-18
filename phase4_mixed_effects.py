"""
phase4_mixed_effects.py
-----------------------
Entry-point script for Phase 4 of the Retail Supply Chain &
Inventory Optimization project.

This script fits the Frequentist Linear Mixed-Effects Model that resolves
the structural bias exposed in Phase 3.  It introduces store-level random
intercepts via statsmodels.formula.api.mixedlm, isolating the variance
caused by physical store location (tau^2) from the macro-economic fixed
effects (beta coefficients).

Key questions answered
~~~~~~~~~~~~~~~~~~~~~~
1. What is the exact variance attributable to physical store location
   after controlling for all macro-economic factors?  (Group Var / tau^2)
2. By how much do the macro-economic slope estimates change once the
   store-level confounding is removed?
3. How much does the per-store residual bias collapse compared to OLS?
4. What does the ICC tell us about the dominance of location effects?

Run with:
    python phase4_mixed_effects.py
"""

import logging
import sys

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def run_phase4() -> "LMEResult":  # noqa: F821
    """
    Load Phase 1 output, fit the Mixed-Effects Model, and print the full
    diagnostic report.

    Returns
    -------
    LMEResult
        The result object, available for programmatic inspection or
        passing into Phase 5 (model comparison / LRT).
    """
    from src.config import DATA_PROCESSED_DIR, PROCESSED_CSV
    from src.modeling.mixed_effects import MixedEffectsModel

    df = _load_processed_data(PROCESSED_CSV)

    model = MixedEffectsModel()
    result = model.fit(df, reml=True)
    model.print_report(result)

    _save_outputs(result, DATA_PROCESSED_DIR)
    return result


def _load_processed_data(processed_csv_path) -> pd.DataFrame:
    """Load Phase 1 output, re-running the pipeline if necessary."""
    if processed_csv_path.exists():
        logger.info("Loading Phase 1 output: %s", processed_csv_path)
        return pd.read_csv(processed_csv_path, parse_dates=["Date"])

    logger.warning("Phase 1 output not found -- running pipeline first ...")
    from src.data_engineering.loader import RawDataLoader
    from src.data_engineering.preprocessor import DataPreprocessor
    train_df, features_df = RawDataLoader().load()
    return DataPreprocessor(save_output=True).run(train_df, features_df)


def _save_outputs(result, processed_dir) -> None:
    """Persist LME residuals and random effects for Phase 5 and dashboard."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Full frame with LME residuals
    resid_path = processed_dir / "lme_residuals.csv"
    result.df_with_residuals.to_csv(resid_path, index=False)
    logger.info("LME residuals saved to: %s", resid_path)

    # Random intercepts table
    re_path = processed_dir / "lme_random_effects.csv"
    result.store_random_effects.to_csv(re_path)
    logger.info("Random effects saved to: %s", re_path)


if __name__ == "__main__":
    result = run_phase4()
