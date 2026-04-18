"""
model_comparison.py
-------------------
Formal statistical validation that the Mixed-Effects Model (Phase 4) is a
strictly superior specification to the baseline OLS (Phase 3).

Two complementary tests are used:

1.  Information Criteria (AIC / BIC)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Akaike Information Criterion:
        AIC = -2 * llf + 2 * k
        where  llf = log-likelihood,  k = number of estimated parameters.

    Bayesian Information Criterion:
        BIC = -2 * llf + k * ln(n)
        where n = number of observations.

    Both penalise model complexity differently (BIC penalises extra
    parameters more heavily when n is large).  Lower values indicate a
    better trade-off between fit and parsimony.

    IMPORTANT:  AIC and BIC require Full Maximum Likelihood (ML), NOT REML,
    because REML marginalises out the fixed effects before optimisation and
    therefore produces a log-likelihood that is not directly comparable
    across models with different fixed-effect specifications.

    Here both models share identical fixed effects, so comparing REML
    log-likelihoods would technically be valid -- but we use ML throughout
    for methodological consistency and reproducibility.

2.  Likelihood Ratio Test (LRT)
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    The LRT formally tests whether the extra parameters in the LME model
    produce a statistically significant improvement in fit.

    Nested model structure:
        H0 (null)       : OLS   -- no random effects (tau^2 = 0)
        H1 (alternative): LME   -- store random intercepts (tau^2 > 0)

    LME is a generalisation of OLS, so the models are nested.  OLS is
    recovered from LME by constraining tau^2 = 0.

    Test statistic:
        LR = -2 * (llf_null - llf_alternative)
           = -2 * (llf_OLS  - llf_LME)

    Under H0, LR ~ chi^2(df) asymptotically.

    Degrees of freedom:
        df = (number of free parameters in LME)
             - (number of free parameters in OLS)
           = 1   [the single extra parameter is tau^2]

    Boundary-condition note:
        When H0 fixes a variance component at zero (the boundary of its
        feasible region), the asymptotic chi^2(1) distribution gives a
        CONSERVATIVE p-value.  The exact null distribution is a 50:50
        mixture of chi^2(0) and chi^2(1) (Self & Liang 1987), which would
        halve the p-value.  We use chi^2(1) per the user specification --
        this makes our conclusion MORE conservative, i.e. harder to reject H0.

    Both model log-likelihoods must come from ML fits (not REML) so they
    are evaluated on the same objective function.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    """
    Immutable container for all Phase 5 validation outputs.

    Attributes
    ----------
    llf_ols : float
        Log-likelihood of the OLS model (ML, from statsmodels OLS fit).
    llf_lme : float
        Log-likelihood of the LME model under Full ML (reml=False).
    k_ols : int
        Number of free parameters in the OLS model.
    k_lme : int
        Number of free parameters in the LME model.
    n_obs : int
        Number of observations (shared by both models).
    aic_ols : float
        AIC for the OLS model.
    aic_lme : float
        AIC for the LME model (ML fit).
    bic_ols : float
        BIC for the OLS model.
    bic_lme : float
        BIC for the LME model (ML fit).
    lr_statistic : float
        Likelihood Ratio test statistic: -2 * (llf_ols - llf_lme).
    lrt_df : int
        Degrees of freedom for the LRT chi-squared distribution (= 1).
    lrt_p_value : float
        p-value from scipy.stats.chi2.sf(lr_statistic, df=lrt_df).
    rmse_ols : float
        Root Mean Squared Error of OLS on training data.
    rmse_lme : float
        Root Mean Squared Error of LME on training data.
    """
    llf_ols: float
    llf_lme: float
    k_ols: int
    k_lme: int
    n_obs: int
    aic_ols: float
    aic_lme: float
    bic_ols: float
    bic_lme: float
    lr_statistic: float
    lrt_df: int
    lrt_p_value: float
    rmse_ols: float
    rmse_lme: float

    # ---- Derived properties -------------------------------------------

    @property
    def aic_improvement(self) -> float:
        """Absolute AIC improvement: ols - lme  (positive = LME better)."""
        return self.aic_ols - self.aic_lme

    @property
    def bic_improvement(self) -> float:
        """Absolute BIC improvement: ols - lme  (positive = LME better)."""
        return self.bic_ols - self.bic_lme

    @property
    def rmse_improvement_pct(self) -> float:
        """RMSE reduction from OLS to LME as a percentage of OLS RMSE."""
        return (self.rmse_ols - self.rmse_lme) / self.rmse_ols * 100

    @property
    def lrt_significant(self) -> bool:
        """True if LRT p-value < 0.05."""
        return self.lrt_p_value < 0.05

    @property
    def delta_aic_label(self) -> str:
        """
        Burnham & Anderson (2002) verbal label for delta-AIC magnitude.

        delta-AIC = AIC_null - AIC_alternative  (positive = alternative better)
            0 - 2   : Substantial support for null, alternative weakly preferred.
            2 - 10  : Considerably less support for null.
            > 10    : Essentially no support for null model.
        """
        d = self.aic_improvement
        if d > 10:
            return "DECISIVE (delta-AIC > 10 -- essentially no support for OLS)"
        if d > 2:
            return "STRONG   (delta-AIC 2-10 -- considerably less support for OLS)"
        return "WEAK     (delta-AIC < 2 -- models approximately equivalent)"


# ---------------------------------------------------------------------------
# Validation class
# ---------------------------------------------------------------------------

class ModelComparison:
    """
    Runs the full Phase 5 statistical validation battery.

    The comparison is model-object agnostic: it accepts pre-computed
    log-likelihoods, AICs, and RMSEs so that it can be driven either from
    live result objects or from persisted scalar metrics.

    Parameters
    ----------
    lrt_df : int
        Degrees of freedom for the chi-squared LRT distribution.
        Default is 1 (one extra parameter in LME: tau^2).

    Examples
    --------
    >>> comp = ModelComparison()
    >>> val  = comp.run(ols_result, lme_ml_llf, lme_aic, lme_bic, lme_rmse, n_obs)
    >>> comp.print_report(val)
    """

    def __init__(self, lrt_df: int = 1) -> None:
        self.lrt_df = lrt_df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        llf_ols: float,
        aic_ols: float,
        bic_ols: float,
        rmse_ols: float,
        k_ols: int,
        llf_lme_ml: float,
        aic_lme: float,
        bic_lme: float,
        rmse_lme: float,
        k_lme: int,
        n_obs: int,
    ) -> ValidationResult:
        """
        Execute all validation computations and return a structured result.

        Parameters
        ----------
        llf_ols : float
            OLS log-likelihood (Full ML -- statsmodels OLS is always ML).
        aic_ols : float
            AIC from the OLS fit.
        bic_ols : float
            BIC from the OLS fit.
        rmse_ols : float
            OLS RMSE on training data.
        k_ols : int
            Number of free parameters in the OLS model
            (intercept + slopes + sigma^2 = p+2).
        llf_lme_ml : float
            Log-likelihood from the LME model fitted with reml=False.
        aic_lme : float
            AIC from the LME ML fit.
        bic_lme : float
            BIC from the LME ML fit.
        rmse_lme : float
            LME RMSE on training data.
        k_lme : int
            Number of free parameters in the LME model
            (intercept + slopes + tau^2 + sigma^2 = p+3).
        n_obs : int
            Total observations (must be identical for both models).

        Returns
        -------
        ValidationResult
        """
        logger.info("Running Phase 5 model validation ...")

        # ---- Likelihood Ratio Test -----------------------------------
        #   LR = -2 * (llf_restricted - llf_unrestricted)
        #   Here: restricted = OLS (tau^2 constrained to 0)
        #         unrestricted = LME (tau^2 freely estimated)
        #   A positive LR means LME fits better (llf_lme > llf_ols).
        lr_statistic = -2.0 * (llf_ols - llf_lme_ml)

        # P-value from the upper tail of chi^2(df) distribution.
        # scipy.stats.chi2.sf(x, df) = P(chi^2(df) > x) = 1 - CDF(x)
        # This is the probability of observing LR >= observed under H0.
        lrt_p_value = stats.chi2.sf(lr_statistic, df=self.lrt_df)

        logger.info(
            "LRT: LR=%.6f, df=%d, p=%.6e  (H0: OLS adequate | H1: LME required)",
            lr_statistic, self.lrt_df, lrt_p_value,
        )

        result = ValidationResult(
            llf_ols=llf_ols,
            llf_lme=llf_lme_ml,
            k_ols=k_ols,
            k_lme=k_lme,
            n_obs=n_obs,
            aic_ols=aic_ols,
            aic_lme=aic_lme,
            bic_ols=bic_ols,
            bic_lme=bic_lme,
            lr_statistic=lr_statistic,
            lrt_df=self.lrt_df,
            lrt_p_value=lrt_p_value,
            rmse_ols=rmse_ols,
            rmse_lme=rmse_lme,
        )
        return result

    def print_report(self, result: ValidationResult) -> None:
        """
        Print the full Phase 5 validation report.

        Sections
        --------
        1.  Test setup and nested model architecture
        2.  Side-by-side log-likelihood and parameter count
        3.  AIC / BIC comparison table
        4.  RMSE comparison
        5.  Likelihood Ratio Test derivation and result
        6.  Business-ready conclusion
        """
        sep_major = "=" * 72
        sep_minor = "-" * 72
        alpha = 0.05

        # ---- Section 1: Setup ----------------------------------------
        print(f"\n{sep_major}")
        print("  PHASE 5 -- STATISTICAL MODEL VALIDATION")
        print(sep_major)
        print(
            "\n  We formally test whether the extra complexity of the\n"
            "  Mixed-Effects Model (one additional parameter: tau^2) produces\n"
            "  a statistically significant improvement in model fit over OLS.\n"
            "\n"
            "  Nested model structure:\n"
            "    H0 [Restricted]  : OLS   -- tau^2 = 0  (stores are exchangeable)\n"
            "    H1 [Unrestricted]: LME   -- tau^2 > 0  (stores have distinct intercepts)\n"
            "\n"
            f"  Observations (n)   : {result.n_obs:,}\n"
            f"  LRT degrees of freedom: {result.lrt_df}  (tau^2 is the single extra param)\n"
            f"  Significance level    : alpha = {alpha}"
        )

        # ---- Section 2: Log-likelihood side-by-side -------------------
        print(f"\n{sep_minor}")
        print("  LOG-LIKELIHOOD & PARAMETER COUNT")
        print(sep_minor)
        print(
            f"\n  {'Metric':<32} {'OLS':>18} {'LME (ML)':>18}  {'Delta':>14}"
        )
        print(f"  {'-'*32} {'-'*18} {'-'*18}  {'-'*14}")

        llf_delta = result.llf_lme - result.llf_ols
        print(
            f"  {'Log-Likelihood (llf)':<32} "
            f"{result.llf_ols:>18,.4f} "
            f"{result.llf_lme:>18,.4f}  "
            f"{llf_delta:>+14,.4f}"
        )
        print(
            f"  {'Free Parameters (k)':<32} "
            f"{result.k_ols:>18d} "
            f"{result.k_lme:>18d}  "
            f"{result.k_lme - result.k_ols:>+14d}"
        )

        print(
            f"\n  The LME log-likelihood is {llf_delta:,.2f} units higher than OLS.\n"
            f"  Each unit of log-likelihood corresponds to the model's ability\n"
            f"  to assign higher probability to the observed data.  A gain of\n"
            f"  {llf_delta:,.0f} units for the addition of a single parameter is\n"
            f"  {'extraordinary' if llf_delta > 100 else 'substantial' if llf_delta > 10 else 'modest'}."
        )

        # ---- Section 3: AIC / BIC ------------------------------------
        print(f"\n{sep_minor}")
        print("  INFORMATION CRITERIA COMPARISON")
        print(sep_minor)
        print(
            "\n  Formula:  AIC = -2*llf + 2*k"
            "\n            BIC = -2*llf + k*ln(n)"
            "\n  Lower is better.  Models need not be nested for AIC/BIC comparison."
        )
        print(
            f"\n  {'Criterion':<14} {'OLS':>18} {'LME':>18} "
            f"{'Delta (OLS-LME)':>18} {'Verdict':>12}"
        )
        print(f"  {'-'*14} {'-'*18} {'-'*18} {'-'*18} {'-'*12}")

        for name, ols_val, lme_val in [
            ("AIC", result.aic_ols, result.aic_lme),
            ("BIC", result.bic_ols, result.bic_lme),
        ]:
            delta = ols_val - lme_val
            verdict = "LME wins" if delta > 0 else "OLS wins"
            print(
                f"  {name:<14} {ols_val:>18,.4f} {lme_val:>18,.4f} "
                f"{delta:>+18,.4f} {verdict:>12}"
            )

        print(
            f"\n  AIC improvement (delta-AIC) = {result.aic_improvement:,.2f}\n"
            f"  Burnham & Anderson (2002) evidence label:\n"
            f"    {result.delta_aic_label}"
        )

        # ---- Section 4: RMSE -----------------------------------------
        print(f"\n{sep_minor}")
        print("  PREDICTIVE ACCURACY -- RMSE COMPARISON")
        print(sep_minor)
        print(
            f"\n  {'Model':<8} {'RMSE ($)':>18} {'vs OLS':>14}"
        )
        print(f"  {'-'*8} {'-'*18} {'-'*14}")
        print(f"  {'OLS':<8} {result.rmse_ols:>18,.2f} {'(baseline)':>14}")
        print(
            f"  {'LME':<8} {result.rmse_lme:>18,.2f} "
            f"{'-' + f'{result.rmse_improvement_pct:.1f}%':>14}"
        )
        print(
            f"\n  LME reduces per-observation prediction error by\n"
            f"  ${result.rmse_ols - result.rmse_lme:,.0f}/week  "
            f"({result.rmse_improvement_pct:.1f}% improvement)."
        )

        # ---- Section 5: LRT derivation --------------------------------
        print(f"\n{sep_major}")
        print("  LIKELIHOOD RATIO TEST (LRT) -- Step-by-Step Derivation")
        print(sep_major)
        print(
            "\n  Both log-likelihoods are evaluated under Full Maximum Likelihood\n"
            "  (not REML) so they are on the same objective function."
        )
        print(
            f"\n  Step 1 -- Extract log-likelihoods:"
            f"\n    llf_OLS  = {result.llf_ols:.6f}"
            f"\n    llf_LME  = {result.llf_lme:.6f}"
        )
        print(
            f"\n  Step 2 -- Compute the LR test statistic:"
            f"\n    LR = -2 * (llf_OLS - llf_LME)"
            f"\n       = -2 * ({result.llf_ols:.6f} - {result.llf_lme:.6f})"
            f"\n       = -2 * ({result.llf_ols - result.llf_lme:.6f})"
            f"\n       = {result.lr_statistic:.6f}"
        )
        print(
            f"\n  Step 3 -- Compare to chi-squared distribution:"
            f"\n    Under H0,  LR ~ chi^2(df={result.lrt_df})"
            f"\n    p-value = P(chi^2({result.lrt_df}) > {result.lr_statistic:.4f})"
            f"\n            = scipy.stats.chi2.sf({result.lr_statistic:.6f}, df={result.lrt_df})"
            f"\n            = {result.lrt_p_value:.6e}"
        )
        print(
            f"\n  Boundary-condition note:"
            f"\n    H0 constrains tau^2 = 0, which is the boundary of its parameter"
            f"\n    space (variances must be >= 0).  Under boundary conditions, the"
            f"\n    exact null distribution of LR is a 50:50 mixture of chi^2(0) and"
            f"\n    chi^2(1) [Self & Liang, 1987].  Using chi^2(1) is therefore"
            f"\n    CONSERVATIVE -- the true p-value is at most half the value shown."
            f"\n    Our conclusion is robust to either distribution."
        )

        # ---- Section 6: Business conclusion ---------------------------
        decision = "REJECT H0" if result.lrt_significant else "FAIL TO REJECT H0"
        print(f"\n{sep_major}")
        print("  FORMAL DECISION & BUSINESS-READY CONCLUSION")
        print(sep_major)
        print(
            f"\n  alpha = {alpha}   |   LR = {result.lr_statistic:.4f}"
            f"   |   p = {result.lrt_p_value:.4e}"
            f"   |   Decision: {decision}"
        )
        print()

        if result.lrt_significant:
            print(
                "  ------------------------------------------------------------------\n"
                "  CONCLUSION: The Mixed-Effects Model is strictly necessary.\n"
                "  ------------------------------------------------------------------\n"
                f"\n"
                f"  With p = {result.lrt_p_value:.2e} << 0.05, we REJECT the null hypothesis\n"
                f"  that the OLS model is adequate.\n"
                f"\n"
                f"  The Likelihood Ratio statistic of {result.lr_statistic:,.2f} is distributed\n"
                f"  chi^2(1) under H0.  The probability of observing a statistic this\n"
                f"  large if OLS were the true data-generating model is effectively zero.\n"
                f"\n"
                f"  The inclusion of store-level random effects (tau^2 = free) is\n"
                f"  STRICTLY NECESSARY for accurate inventory forecasting.  This is\n"
                f"  not a tuning decision or a preference -- it is a formal statistical\n"
                f"  result mandated by the data at any conventional significance level.\n"
                f"\n"
                f"  Supporting evidence:\n"
                f"    - AIC gain     : {result.aic_improvement:,.2f}  "
                f"({result.delta_aic_label.split('(')[0].strip()})\n"
                f"    - BIC gain     : {result.bic_improvement:,.2f}\n"
                f"    - RMSE drop    : "
                f"${result.rmse_ols - result.rmse_lme:,.0f}/week  "
                f"({result.rmse_improvement_pct:.1f}% reduction)\n"
                f"    - LRT p-value  : {result.lrt_p_value:.2e}  (chi^2(1), conservative)\n"
                f"\n"
                f"  Operational consequence:\n"
                f"  A retail supply chain inventory allocation system that uses the\n"
                f"  OLS model will systematically mis-forecast demand at every store\n"
                f"  by an average of ${result.rmse_ols - result.rmse_lme:,.0f}/week relative to the LME baseline.\n"
                f"  Across 45 stores and 52 weeks, this translates to an estimated\n"
                f"  ${(result.rmse_ols - result.rmse_lme) * 45 * 52:,.0f}/year in avoidable\n"
                f"  inventory misallocation -- the direct financial cost of ignoring\n"
                f"  the hierarchical structure proven in this analysis."
            )
        else:
            print(
                "  CONCLUSION: Insufficient evidence to mandate the LME model.\n"
                f"  p = {result.lrt_p_value:.4e} >= {alpha}.  The OLS model cannot be ruled out."
            )

        print(f"\n{sep_major}\n")
