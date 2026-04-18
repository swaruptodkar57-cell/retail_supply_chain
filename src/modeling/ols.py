"""
ols.py
------
Baseline Ordinary Least Squares regression for the Retail Supply Chain
& Inventory Optimization project.

Purpose of this module
~~~~~~~~~~~~~~~~~~~~~~
This is deliberately a *naive* model -- it treats the entire retail network
as a flat, homogeneous hierarchy.  Every store-week observation is pooled
into a single regression surface with no store-level structure whatsoever.

Why build a model we know will fail?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
This is the scientific control condition.  Before claiming that a
Mixed-Effects Model (Phase 4) improves on OLS, we must first:

  1.  Quantify exactly *how* OLS fails and *where* it fails.
  2.  Show that the failure is *systematic* (correlated with store identity)
      rather than random noise -- a fundamental violation of the Gauss-Markov
      assumptions.

The OLS estimator (beta_hat = (X'X)^{-1} X'y) is BLUE (Best Linear Unbiased
Estimator) only under the classical assumptions:
    A1.  Linearity in parameters.
    A2.  Random sampling / no perfect multicollinearity.
    A3.  Zero conditional mean of errors: E[e | X] = 0.
    A4.  Homoskedasticity: Var(e | X) = sigma^2 I.
    A5.  No serial correlation: Cov(e_i, e_j | X) = 0 for i != j.

When 91.7% of sales variance is store-specific (proven in Phase 2 ANOVA),
assumption A3 is violated: the store-level mean residual is NOT zero -- it
is a systematic function of which store the observation belongs to.
This produces:
    - Biased slope estimates for macro predictors (CPI, Unemployment, etc.)
      because store identity is an omitted confounder correlated with both
      the predictors and the outcome.
    - Standard errors that are too small (underestimated) because the model
      treats 143 weekly observations in the same store as 143 independent
      data points when they are really 143 clustered, correlated draws.
    - Invalid t-statistics and p-values on every coefficient.

This module makes all of the above concrete and measurable.

Formula fitted
~~~~~~~~~~~~~~
    Weekly_Sales ~ Temperature + Fuel_Price + CPI + Unemployment + IsHoliday

No store dummies, no interaction terms, no random effects.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.stats.stattools import durbin_watson

logger = logging.getLogger(__name__)

# The OLS formula -- intentionally omits any store-level structure.
# MarkDown columns are excluded here because their inclusion would partially
# absorb store-level variance and obscure the bias we are trying to expose.
OLS_FORMULA = (
    "Weekly_Sales ~ Temperature + Fuel_Price + CPI + Unemployment + IsHoliday"
)

# Column written back to the DataFrame containing residuals
RESIDUAL_COL = "OLS_Residuals"


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class OLSResult:
    """
    Container for all OLS model outputs.

    Attributes
    ----------
    formula : str
        The Patsy formula string used to fit the model.
    fitted_model : RegressionResultsWrapper
        The fully-fitted statsmodels result object.  Exposes the complete
        model summary, coefficient table, and diagnostic statistics.
    df_with_residuals : pd.DataFrame
        A copy of the input frame with an added 'OLS_Residuals' column.
    store_residual_summary : pd.DataFrame
        Per-store mean, std, and absolute-mean residuals, sorted by mean.
    r_squared : float
        In-sample R^2.
    adj_r_squared : float
        Adjusted R^2 (penalised for number of predictors).
    aic : float
        Akaike Information Criterion (lower = better fit).
    bic : float
        Bayesian Information Criterion (lower = better fit).
    durbin_watson_stat : float
        Durbin-Watson statistic for first-order autocorrelation in residuals.
        DW ~ 2 implies no autocorrelation; DW << 2 implies positive
        autocorrelation from the omitted store-level time structure.
    rmse : float
        Root Mean Squared Error on training data.
    """
    formula: str
    fitted_model: RegressionResultsWrapper = field(repr=False)
    df_with_residuals: pd.DataFrame = field(repr=False)
    store_residual_summary: pd.DataFrame
    r_squared: float
    adj_r_squared: float
    aic: float
    bic: float
    durbin_watson_stat: float
    rmse: float


# ---------------------------------------------------------------------------
# OLS model class
# ---------------------------------------------------------------------------

class OLSBaseline:
    """
    Fits a flat OLS model with no store-level hierarchy and diagnoses the
    resulting store-level residual bias.

    Parameters
    ----------
    formula : str, optional
        Patsy formula string.  Defaults to the project-standard formula
        defined at module level.
    group_col : str, optional
        Column identifying the grouping variable used for residual
        diagnostics (default: "Store").

    Examples
    --------
    >>> model = OLSBaseline()
    >>> result = model.fit(df)
    >>> model.print_report(result)
    """

    def __init__(
        self,
        formula: str = OLS_FORMULA,
        group_col: str = "Store",
    ) -> None:
        self.formula = formula
        self.group_col = group_col
        self._result: OLSResult | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> OLSResult:
        """
        Fit the OLS model, compute residuals, and build the full diagnostic
        summary.

        Parameters
        ----------
        df : pd.DataFrame
            Processed store-week panel (Phase 1 output).

        Returns
        -------
        OLSResult
        """
        logger.info("Fitting baseline OLS model ...")
        logger.info("  Formula : %s", self.formula)
        logger.info("  n_obs   : %d", len(df))

        # ---- Fit via statsmodels formula API ----------------------------
        ols_model = smf.ols(formula=self.formula, data=df)
        fitted = ols_model.fit()

        # ---- Compute residuals and attach to dataframe ------------------
        df_out = df.copy()
        df_out[RESIDUAL_COL] = fitted.resid.values

        # ---- Per-store residual diagnostics -----------------------------
        store_summary = self._build_store_residual_summary(df_out)

        # ---- Durbin-Watson (residuals ordered as they appear in df) -----
        dw_stat = durbin_watson(fitted.resid)

        # ---- RMSE -------------------------------------------------------
        rmse = float(np.sqrt(np.mean(fitted.resid ** 2)))

        result = OLSResult(
            formula=self.formula,
            fitted_model=fitted,
            df_with_residuals=df_out,
            store_residual_summary=store_summary,
            r_squared=float(fitted.rsquared),
            adj_r_squared=float(fitted.rsquared_adj),
            aic=float(fitted.aic),
            bic=float(fitted.bic),
            durbin_watson_stat=float(dw_stat),
            rmse=rmse,
        )

        self._result = result
        logger.info(
            "OLS fit complete -- R^2=%.4f, Adj-R^2=%.4f, RMSE=$%s, DW=%.4f",
            result.r_squared,
            result.adj_r_squared,
            f"{result.rmse:,.0f}",
            result.durbin_watson_stat,
        )
        return result

    def print_report(self, result: OLSResult) -> None:
        """
        Print the full Phase 3 diagnostic report to stdout.

        Sections
        --------
        1.  Model specification recap
        2.  Coefficient table (from statsmodels summary)
        3.  Fit quality metrics
        4.  Durbin-Watson autocorrelation test
        5.  Store-level residual bias table (top 5 positive / top 5 negative)
        6.  Business interpretation
        """
        sep_major = "=" * 72
        sep_minor = "-" * 72

        # ---- Section 1: Model specification ----------------------------
        print(f"\n{sep_major}")
        print("  PHASE 3 -- BASELINE OLS MODEL (Flat Hierarchy, No Store Effects)")
        print(sep_major)
        print(f"  Formula : {result.formula}")
        print(f"  n_obs   : {len(result.df_with_residuals):,}")
        print(f"  Groups  : {result.df_with_residuals[self.group_col].nunique()} stores (IGNORED by this model)")

        # ---- Section 2: Coefficient table ------------------------------
        print(f"\n{sep_minor}")
        print("  COEFFICIENT TABLE")
        print(sep_minor)
        # Extract key parts of the statsmodels summary
        params = result.fitted_model.params
        conf   = result.fitted_model.conf_int()
        tvals  = result.fitted_model.tvalues
        pvals  = result.fitted_model.pvalues

        coef_df = pd.DataFrame({
            "Coefficient": params,
            "Std Error":   result.fitted_model.bse,
            "t-stat":      tvals,
            "p-value":     pvals,
            "CI_lower":    conf[0],
            "CI_upper":    conf[1],
        })
        # Significance stars
        coef_df["Sig"] = coef_df["p-value"].apply(_significance_stars)

        print(
            coef_df[["Coefficient", "Std Error", "t-stat", "p-value", "Sig"]]
            .to_string(float_format=lambda x: f"{x:,.4f}")
        )

        # ---- Section 3: Fit quality ------------------------------------
        print(f"\n{sep_minor}")
        print("  FIT QUALITY METRICS")
        print(sep_minor)
        print(f"  R-squared           : {result.r_squared:.6f}")
        print(f"  Adjusted R-squared  : {result.adj_r_squared:.6f}")
        print(f"  RMSE (train)        : ${result.rmse:>15,.2f}")
        print(f"  AIC                 : {result.aic:>15,.4f}")
        print(f"  BIC                 : {result.bic:>15,.4f}")
        print(f"  Log-likelihood      : {result.fitted_model.llf:>15,.4f}")
        print(f"  F-statistic (model) : {result.fitted_model.fvalue:>15,.4f}")
        print(f"  Prob(F-statistic)   : {result.fitted_model.f_pvalue:>15.6e}")

        # ---- Section 4: Durbin-Watson ----------------------------------
        print(f"\n{sep_minor}")
        print("  DURBIN-WATSON AUTOCORRELATION TEST")
        print(sep_minor)
        dw = result.durbin_watson_stat
        dw_interpretation = _interpret_durbin_watson(dw)
        print(f"  Durbin-Watson statistic : {dw:.6f}")
        print(f"  Interpretation          : {dw_interpretation}")
        print()
        print(
            "  OLS assumption A5 requires Cov(e_i, e_j) = 0 for i != j.\n"
            "  When observations are clustered by store and the store signal\n"
            "  is unmodelled, residuals within the same store are correlated\n"
            "  -- exactly what DW < 2 detects."
        )

        # ---- Section 5: Store-level residual bias ----------------------
        print(f"\n{sep_major}")
        print("  STORE-LEVEL RESIDUAL BIAS -- The Smoking Gun")
        print(sep_major)
        print(
            "  Under a well-specified model the mean residual for every group\n"
            "  should be ~0.  Systematic non-zero group means are the textbook\n"
            "  signature of omitted-variable bias driven by group membership.\n"
        )

        summary = result.store_residual_summary

        # Top 5 positive (OLS chronically under-predicts these stores)
        top_pos = summary.nlargest(5, "Mean_Residual")
        # Top 5 negative (OLS chronically over-predicts these stores)
        top_neg = summary.nsmallest(5, "Mean_Residual")

        print(
            "  TOP 5 STORES -- OLS chronically UNDER-PREDICTS\n"
            "  (large positive mean residual: actual sales >> model prediction)"
        )
        print(sep_minor)
        _print_residual_table(top_pos)

        print()
        print(
            "  TOP 5 STORES -- OLS chronically OVER-PREDICTS\n"
            "  (large negative mean residual: actual sales << model prediction)"
        )
        print(sep_minor)
        _print_residual_table(top_neg)

        # Spread metric
        mean_range = (
            summary["Mean_Residual"].max() - summary["Mean_Residual"].min()
        )
        max_abs = summary["Abs_Mean_Residual"].max()
        grand_mean_sales = result.df_with_residuals["Weekly_Sales"].mean()

        print(f"\n{sep_minor}")
        print("  BIAS MAGNITUDE SUMMARY")
        print(sep_minor)
        print(f"  Mean-residual range (max - min) : ${mean_range:>12,.2f}")
        print(f"  Max absolute mean residual      : ${max_abs:>12,.2f}")
        print(
            f"  Grand mean Weekly_Sales         : ${grand_mean_sales:>12,.2f}"
        )
        print(
            f"  Max bias as % of grand mean     : "
            f"{max_abs / grand_mean_sales * 100:>11.2f}%"
        )

        # ---- Section 6: Business interpretation ----------------------
        print(f"\n{sep_major}")
        print("  STATISTICAL CONCLUSION & BUSINESS INTERPRETATION")
        print(sep_major)
        print()
        print(
            "  The store-level mean residuals above are NOT noise -- they are\n"
            "  a deterministic function of store identity.  The OLS model\n"
            f"  systematically mis-prices high-volume stores (e.g. Store\n"
            f"  {top_pos.index[0]} is under-predicted by ${top_pos['Mean_Residual'].iloc[0]:,.0f}/week)\n"
            f"  and over-prices low-volume stores (e.g. Store {top_neg.index[0]} is\n"
            f"  over-predicted by ${abs(top_neg['Mean_Residual'].iloc[0]):,.0f}/week).\n"
            f"\n"
            f"  The ${mean_range:,.0f} residual swing between the best and\n"
            f"  worst predicted stores -- equal to {mean_range / grand_mean_sales * 100:.1f}% of average\n"
            f"  weekly revenue -- proves that OLS has failed to capture a\n"
            f"  dominant structural signal: the geospatial and physical\n"
            f"  clustering of stores into distinct local market environments.\n"
            f"\n"
            f"  A supply chain system built on this model would:\n"
            f"    - Chronically under-stock high-demand stores (positive residual\n"
            f"      stores), leading to lost sales and shelf stockouts.\n"
            f"    - Chronically over-stock low-demand stores (negative residual\n"
            f"      stores), tying up working capital in excess inventory.\n"
            f"\n"
            f"  These are not model tuning issues.  They are the direct\n"
            f"  consequence of violating the OLS homogeneity assumption by\n"
            f"  ignoring a statistically proven hierarchical structure.\n"
            f"\n"
            f"  Resolution: A Mixed-Effects Model (Phase 4) will introduce\n"
            f"  store-level random intercepts that explicitly absorb this\n"
            f"  systematic bias, restoring the zero-mean-residual property\n"
            f"  within each store and producing valid inference for all\n"
            f"  macro-economic coefficients."
        )
        print(f"\n{sep_major}\n")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_store_residual_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute per-store residual statistics.

        Parameters
        ----------
        df : pd.DataFrame
            Frame containing RESIDUAL_COL and self.group_col.

        Returns
        -------
        pd.DataFrame
            Indexed by Store, columns: Mean_Residual, Std_Residual,
            Abs_Mean_Residual, N_Obs.  Sorted by Mean_Residual descending.
        """
        summary = (
            df.groupby(self.group_col)[RESIDUAL_COL]
            .agg(
                Mean_Residual="mean",
                Std_Residual="std",
                N_Obs="count",
            )
            .assign(Abs_Mean_Residual=lambda x: x["Mean_Residual"].abs())
            .sort_values("Mean_Residual", ascending=False)
        )
        return summary


# ---------------------------------------------------------------------------
# Module-level formatting helpers
# ---------------------------------------------------------------------------

def _significance_stars(p: float) -> str:
    """Return APA-style significance stars for a p-value."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.10:
        return "."
    return ""


def _interpret_durbin_watson(dw: float) -> str:
    """
    Return a plain-English interpretation of a Durbin-Watson statistic.

    The DW statistic ranges from 0 to 4:
        ~2.0  : no autocorrelation
        < 1.5 : positive autocorrelation (nearby residuals have same sign)
        > 2.5 : negative autocorrelation (nearby residuals alternate sign)
    """
    if dw < 1.5:
        return (
            f"DW = {dw:.4f} -- POSITIVE autocorrelation detected.  Residuals "
            "within the same store-timeline cluster together, confirming "
            "unmodelled group structure."
        )
    if dw > 2.5:
        return (
            f"DW = {dw:.4f} -- NEGATIVE autocorrelation detected.  Residuals "
            "alternate in sign more than expected under independence."
        )
    return (
        f"DW = {dw:.4f} -- No strong first-order autocorrelation detected "
        "(2.0 is the null value).  Note: DW only tests lag-1; higher-order "
        "store clustering may still be present."
    )


def _print_residual_table(df: pd.DataFrame) -> None:
    """Print a formatted per-store residual table to stdout."""
    header = (
        f"  {'Store':>6}  {'Mean Residual ($)':>20}  "
        f"{'Std Residual ($)':>18}  {'|Mean| ($)':>12}  {'N Obs':>6}"
    )
    print(header)
    print(f"  {'-'*6}  {'-'*20}  {'-'*18}  {'-'*12}  {'-'*6}")
    for store, row in df.iterrows():
        direction = "(+)" if row["Mean_Residual"] > 0 else "(-)"
        print(
            f"  {store:>6}  {row['Mean_Residual']:>+20,.2f}  "
            f"{row['Std_Residual']:>18,.2f}  "
            f"{row['Abs_Mean_Residual']:>12,.2f}  "
            f"{int(row['N_Obs']):>6}  {direction}"
        )
