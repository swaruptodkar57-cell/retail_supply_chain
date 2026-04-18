"""
phase5_validation.py
--------------------
Entry-point for Phase 5 of the Retail Supply Chain & Inventory
Optimization project.

This script performs the formal statistical validation that the Mixed-Effects
Model (Phase 4) is a strictly superior specification to the baseline OLS
(Phase 3).

What happens here
~~~~~~~~~~~~~~~~~
1.  Both models are re-fitted from the Phase 1 processed dataset.
    - OLS  is fitted as in Phase 3  (statsmodels OLS, always ML).
    - LME  is fitted with reml=False so its log-likelihood is on the same
      Full-ML objective function as OLS and can be legitimately compared.

2.  Free parameter counts are computed exactly:
        OLS:  k = (number of predictors + 1 intercept) + 1 sigma^2
                = 6 + 1 = 7
        LME:  k = (number of predictors + 1 intercept) + 1 tau^2 + 1 sigma^2
                = 6 + 2 = 8

3.  AIC and BIC are displayed side-by-side.

4.  The Likelihood Ratio Test is computed step-by-step:
        LR = -2 * (llf_OLS - llf_LME)
        p  = scipy.stats.chi2.sf(LR, df=1)

5.  A business-ready conclusion is printed.

Run with:
    python phase5_validation.py
"""

import logging
import sys

import pandas as pd
import statsmodels.formula.api as smf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# Number of fixed-effect terms in the shared formula:
#   Intercept + Temperature + Fuel_Price + CPI + Unemployment + IsHoliday = 6
_N_FIXED_PARAMS = 6


def run_phase5() -> "ValidationResult":  # noqa: F821
    """
    Fit both models under Full ML, run all validation tests, and print
    the comparison report.

    Returns
    -------
    ValidationResult
    """
    from src.config import PROCESSED_CSV
    from src.modeling.ols import OLS_FORMULA
    from src.validation.model_comparison import ModelComparison

    df = _load_data(PROCESSED_CSV)

    # -----------------------------------------------------------------------
    # Fit OLS (always ML in statsmodels)
    # -----------------------------------------------------------------------
    logger.info("Fitting OLS model (Full ML) ...")
    ols_fitted = smf.ols(OLS_FORMULA, data=df).fit()

    llf_ols  = float(ols_fitted.llf)
    aic_ols  = float(ols_fitted.aic)
    bic_ols  = float(ols_fitted.bic)
    rmse_ols = float((ols_fitted.resid ** 2).mean() ** 0.5)
    # OLS free parameters: p fixed-effect betas + sigma^2
    # (statsmodels OLS counts sigma^2 in the MLE sense; df_resid = n - k_fixed)
    k_ols = _N_FIXED_PARAMS + 1   # 6 betas + sigma^2

    logger.info(
        "OLS  -- llf=%s, AIC=%s, BIC=%s",
        f"{llf_ols:,.4f}", f"{aic_ols:,.4f}", f"{bic_ols:,.4f}",
    )

    # -----------------------------------------------------------------------
    # Fit LME with reml=False (Full ML -- MANDATORY for LRT and IC comparison)
    # -----------------------------------------------------------------------
    logger.info("Fitting LME model (Full ML, reml=False) for LRT ...")
    lme_ml_fitted = smf.mixedlm(
        formula=OLS_FORMULA,
        data=df,
        groups=df["Store"],
    ).fit(reml=False, method="lbfgs")

    llf_lme  = float(lme_ml_fitted.llf)
    aic_lme  = float(lme_ml_fitted.aic)
    bic_lme  = float(lme_ml_fitted.bic)
    rmse_lme = float((lme_ml_fitted.resid ** 2).mean() ** 0.5)
    # LME free parameters: p fixed-effect betas + tau^2 + sigma^2
    k_lme = _N_FIXED_PARAMS + 2   # 6 betas + tau^2 + sigma^2

    logger.info(
        "LME  -- llf=%s, AIC=%s, BIC=%s",
        f"{llf_lme:,.4f}", f"{aic_lme:,.4f}", f"{bic_lme:,.4f}",
    )

    # -----------------------------------------------------------------------
    # Run validation
    # -----------------------------------------------------------------------
    comparator = ModelComparison(lrt_df=1)
    result = comparator.run(
        llf_ols=llf_ols,
        aic_ols=aic_ols,
        bic_ols=bic_ols,
        rmse_ols=rmse_ols,
        k_ols=k_ols,
        llf_lme_ml=llf_lme,
        aic_lme=aic_lme,
        bic_lme=bic_lme,
        rmse_lme=rmse_lme,
        k_lme=k_lme,
        n_obs=len(df),
    )

    comparator.print_report(result)
    return result


def _load_data(processed_csv_path) -> pd.DataFrame:
    """Load the Phase 1 processed dataset."""
    if processed_csv_path.exists():
        logger.info("Loading Phase 1 output: %s", processed_csv_path)
        return pd.read_csv(processed_csv_path, parse_dates=["Date"])

    logger.warning("Phase 1 output not found -- running pipeline first ...")
    from src.data_engineering.loader import RawDataLoader
    from src.data_engineering.preprocessor import DataPreprocessor
    train_df, features_df = RawDataLoader().load()
    return DataPreprocessor(save_output=True).run(train_df, features_df)


if __name__ == "__main__":
    result = run_phase5()
