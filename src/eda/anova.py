"""
anova.py
--------
One-Way Analysis of Variance (ANOVA) across all 45 Walmart store locations.

Statistical purpose
~~~~~~~~~~~~~~~~~~~
Before building any predictive model we must ask a foundational question:

    "Are the 45 store locations exchangeable — i.e., drawn from the same
     underlying sales distribution — or do they represent statistically
     distinct populations?"

If stores were exchangeable, a flat OLS regression with no store-level
structure would be theoretically valid.  One-Way ANOVA gives us a formal
frequentist test of this null hypothesis.

Hypothesis framework
~~~~~~~~~~~~~~~~~~~~
    H0 : mu_1 = mu_2 = ... = mu_45
         (all store mean Weekly_Sales are equal; stores are exchangeable)

    H1 : At least one mu_i != mu_j  for some i != j
         (at least one store belongs to a statistically distinct distribution)

The F-statistic partitions total variance into two orthogonal components:

    F = MS_between / MS_within
      = [SS_between / (k - 1)] / [SS_within / (N - k)]

where:
    SS_between  = sum_i  n_i * (y_bar_i - y_bar)^2   -- between-group (tau^2 * n)
    SS_within   = sum_i  sum_j  (y_ij - y_bar_i)^2   -- within-group  (sigma^2 * df_within)
    k           = number of groups (45 stores)
    N           = total observations (6435 store-weeks)

A statistically significant F (p << 0.05) rejects H0 and proves the
hierarchical structure that motivates Mixed-Effects Modelling.

Effect sizes computed
~~~~~~~~~~~~~~~~~~~~~
    Eta-squared (eta^2)    = SS_between / SS_total
        Proportion of total variance explained by store membership.
        Cohen (1988) conventions: small >= 0.01, medium >= 0.06, large >= 0.14.

    Omega-squared (omega^2) = (SS_between - df_between * MS_within)
                              / (SS_total + MS_within)
        Unbiased population estimate of eta^2; preferred for small samples
        (though with n=6435 the difference is negligible here).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class ANOVAResult:
    """
    Immutable container for all ANOVA outputs.

    Attributes
    ----------
    f_statistic : float
        Observed F-ratio (MS_between / MS_within).
    p_value : float
        Probability of observing this F-ratio under H0.
    df_between : int
        Degrees of freedom for the between-group term (k - 1).
    df_within : int
        Degrees of freedom for the within-group term (N - k).
    ss_between : float
        Between-group sum of squares.
    ss_within : float
        Within-group sum of squares.
    ss_total : float
        Total sum of squares.
    ms_between : float
        Mean square between groups (SS_between / df_between).
    ms_within : float
        Mean square within groups (SS_within / df_within).
    eta_squared : float
        Eta-squared effect size (biased).
    omega_squared : float
        Omega-squared effect size (unbiased).
    grand_mean : float
        Grand mean of Weekly_Sales across all observations.
    store_means : pd.Series
        Per-store mean Weekly_Sales, indexed by Store.
    store_stds : pd.Series
        Per-store standard deviation of Weekly_Sales.
    n_groups : int
        Number of unique stores (k).
    n_total : int
        Total number of observations (N).
    """
    f_statistic: float
    p_value: float
    df_between: int
    df_within: int
    ss_between: float
    ss_within: float
    ss_total: float
    ms_between: float
    ms_within: float
    eta_squared: float
    omega_squared: float
    grand_mean: float
    store_means: pd.Series
    store_stds: pd.Series
    n_groups: int
    n_total: int
    group_arrays: list[np.ndarray] = field(repr=False)

    @property
    def tau_squared(self) -> float:
        """
        Estimate of the between-store variance component tau^2.

        Derived from the ANOVA expected mean squares:
            E[MS_between] = sigma^2 + n_harmonic * tau^2
        Solving for tau^2:
            tau^2 = (MS_between - MS_within) / n_harmonic

        where n_harmonic is the harmonic mean of per-group sample sizes,
        used because the design is slightly unbalanced.
        """
        group_sizes = np.array([len(g) for g in self.group_arrays])
        n_harmonic = len(group_sizes) / np.sum(1.0 / group_sizes)
        return max((self.ms_between - self.ms_within) / n_harmonic, 0.0)

    @property
    def sigma_squared(self) -> float:
        """Within-store variance component sigma^2 (= MS_within)."""
        return self.ms_within

    @property
    def variance_partition_ratio(self) -> float:
        """
        Ratio tau^2 / sigma^2.

        Values > 1 indicate that between-store differences dominate the error
        budget, making store-level random effects essential.
        """
        if self.sigma_squared == 0:
            return float("inf")
        return self.tau_squared / self.sigma_squared

    @property
    def effect_size_label(self) -> str:
        """Cohen (1988) verbal label for eta^2."""
        if self.eta_squared >= 0.14:
            return "LARGE"
        if self.eta_squared >= 0.06:
            return "MEDIUM"
        return "SMALL"


# ---------------------------------------------------------------------------
# Analyser class
# ---------------------------------------------------------------------------

class ANOVAAnalyzer:
    """
    Runs a One-Way ANOVA to test whether store membership explains a
    statistically significant proportion of the variance in Weekly_Sales.

    Parameters
    ----------
    df : pd.DataFrame
        The processed store-week panel produced by Phase 1.
    group_col : str
        Column identifying groups (default: "Store").
    target_col : str
        Continuous outcome variable (default: "Weekly_Sales").

    Examples
    --------
    >>> analyzer = ANOVAAnalyzer(df)
    >>> result = analyzer.run()
    >>> analyzer.print_report(result)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        group_col: str = "Store",
        target_col: str = "Weekly_Sales",
    ) -> None:
        if group_col not in df.columns:
            raise ValueError(f"Group column '{group_col}' not found in DataFrame.")
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

        self.df = df.copy()
        self.group_col = group_col
        self.target_col = target_col

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> ANOVAResult:
        """
        Execute the full ANOVA pipeline and return a structured result.

        Returns
        -------
        ANOVAResult
            All computed statistics packaged for downstream use or printing.
        """
        logger.info(
            "Running One-Way ANOVA: '%s' ~ '%s'  (%d groups)",
            self.target_col, self.group_col,
            self.df[self.group_col].nunique(),
        )

        group_arrays = self._extract_group_arrays()
        f_stat, p_val = stats.f_oneway(*group_arrays)

        # -- Manual SS decomposition (scipy only returns F and p) ----------
        ss_between, ss_within, ss_total, grand_mean = self._compute_ss(group_arrays)
        k = len(group_arrays)
        n = sum(len(g) for g in group_arrays)
        df_b = k - 1
        df_w = n - k
        ms_b = ss_between / df_b
        ms_w = ss_within / df_w

        # -- Effect sizes --------------------------------------------------
        eta_sq = ss_between / ss_total
        # Omega-squared: Hays (1963) unbiased correction
        omega_sq = (ss_between - df_b * ms_w) / (ss_total + ms_w)
        omega_sq = max(omega_sq, 0.0)   # clamp; can be negative for tiny effects

        # -- Per-group descriptives ----------------------------------------
        store_means = (
            self.df.groupby(self.group_col)[self.target_col]
            .mean()
            .rename("mean_weekly_sales")
        )
        store_stds = (
            self.df.groupby(self.group_col)[self.target_col]
            .std()
            .rename("std_weekly_sales")
        )

        result = ANOVAResult(
            f_statistic=float(f_stat),
            p_value=float(p_val),
            df_between=df_b,
            df_within=df_w,
            ss_between=ss_between,
            ss_within=ss_within,
            ss_total=ss_total,
            ms_between=ms_b,
            ms_within=ms_w,
            eta_squared=float(eta_sq),
            omega_squared=float(omega_sq),
            grand_mean=float(grand_mean),
            store_means=store_means,
            store_stds=store_stds,
            n_groups=k,
            n_total=n,
            group_arrays=group_arrays,
        )

        logger.info(
            "ANOVA complete -- F(%d, %d) = %.4f,  p = %.6e,  eta^2 = %.4f",
            df_b, df_w, f_stat, p_val, eta_sq,
        )
        return result

    def print_report(self, result: ANOVAResult) -> None:
        """
        Print a richly annotated, business-readable ANOVA report to stdout.

        The report is structured in four sections:
          1. Hypothesis statement
          2. Core test statistics
          3. Effect size and variance decomposition
          4. Business interpretation
        """
        sep_major = "=" * 72
        sep_minor = "-" * 72

        # ---- Section 1: Hypothesis statement ----------------------------
        print(f"\n{sep_major}")
        print("  PHASE 2 -- ONE-WAY ANOVA: Store-Level Variance Test")
        print(sep_major)
        print(f"  Target variable  : {self.target_col}")
        print(f"  Grouping variable: {self.group_col}  ({result.n_groups} stores)")
        print(f"  Total observations: {result.n_total:,}")
        print(f"\n  H0 (Null Hypothesis):")
        print(f"      mu_1 = mu_2 = ... = mu_{result.n_groups}")
        print(
            "      All 45 store mean Weekly_Sales are equal.\n"
            "      Store location has NO systematic effect on sales.\n"
            "      A flat OLS model is theoretically adequate."
        )
        print(f"\n  H1 (Alternative Hypothesis):")
        print(
            "      At least one store mean differs significantly.\n"
            "      Store location IS a structural source of variance.\n"
            "      A hierarchical (Mixed-Effects) model is required."
        )

        # ---- Section 2: Core test statistics ----------------------------
        print(f"\n{sep_minor}")
        print("  ANOVA TABLE")
        print(sep_minor)
        print(
            f"  {'Source':<18} {'SS':>18} {'df':>6} {'MS':>18} {'F':>12} {'p-value':>14}"
        )
        print(f"  {'-'*18} {'-'*18} {'-'*6} {'-'*18} {'-'*12} {'-'*14}")
        print(
            f"  {'Between Stores':<18} "
            f"{result.ss_between:>18,.2f} "
            f"{result.df_between:>6,d} "
            f"{result.ms_between:>18,.2f} "
            f"{result.f_statistic:>12,.4f} "
            f"{result.p_value:>14.6e}"
        )
        print(
            f"  {'Within Stores':<18} "
            f"{result.ss_within:>18,.2f} "
            f"{result.df_within:>6,d} "
            f"{result.ms_within:>18,.2f} "
            f"{'':>12} "
            f"{'':>14}"
        )
        print(
            f"  {'Total':<18} "
            f"{result.ss_total:>18,.2f} "
            f"{result.n_total - 1:>6,d}"
        )

        # ---- Section 3: Effect sizes and variance decomposition ----------
        print(f"\n{sep_minor}")
        print("  EFFECT SIZES & VARIANCE DECOMPOSITION")
        print(sep_minor)
        print(
            f"  Eta-squared   (eta^2 ) = {result.eta_squared:.6f}"
            f"  [{result.effect_size_label} effect -- "
            f"Cohen (1988): large >= 0.14]"
        )
        print(
            f"  Omega-squared (omega^2) = {result.omega_squared:.6f}"
            f"  [Unbiased population estimate of eta^2]"
        )
        print()
        print(
            f"  Interpretation: {result.eta_squared * 100:.2f}% of all variance in "
            f"Weekly_Sales is attributable solely to\n"
            f"  which store a week belongs to -- before any predictor enters the model."
        )
        print()
        print(
            f"  Between-store variance  tau^2   = {result.tau_squared:>18,.4f}  "
            f"[structural store signal]"
        )
        print(
            f"  Within-store variance   sigma^2 = {result.sigma_squared:>18,.4f}  "
            f"[residual noise]"
        )
        print(
            f"  Variance ratio  tau^2 / sigma^2 = {result.variance_partition_ratio:>18.6f}"
        )

        # ---- Per-store descriptives (top 5 highest and lowest) -----------
        print(f"\n{sep_minor}")
        print("  PER-STORE DESCRIPTIVES (sorted by mean Weekly_Sales)")
        print(sep_minor)

        store_summary = pd.DataFrame({
            "Mean_Sales": result.store_means,
            "Std_Sales":  result.store_stds,
            "CoV_%":      (result.store_stds / result.store_means * 100).round(2),
        }).sort_values("Mean_Sales", ascending=False)

        print("  Top 5 highest-revenue stores:")
        print(
            store_summary.head(5)
            .rename(columns={"Mean_Sales": "Mean Sales ($)", "Std_Sales": "Std Dev ($)"})
            .to_string(float_format=lambda x: f"{x:,.2f}")
        )
        print("\n  Bottom 5 lowest-revenue stores:")
        print(
            store_summary.tail(5)
            .rename(columns={"Mean_Sales": "Mean Sales ($)", "Std_Sales": "Std Dev ($)"})
            .to_string(float_format=lambda x: f"{x:,.2f}")
        )
        print(
            f"\n  Range: ${store_summary['Mean_Sales'].max():,.0f} (highest) vs "
            f"${store_summary['Mean_Sales'].min():,.0f} (lowest) -- "
            f"a {store_summary['Mean_Sales'].max() / store_summary['Mean_Sales'].min():.1f}x "
            f"revenue gap between best and worst performing stores."
        )

        # ---- Section 4: Business interpretation -------------------------
        print(f"\n{sep_major}")
        print("  STATISTICAL CONCLUSION & BUSINESS INTERPRETATION")
        print(sep_major)

        alpha = 0.05
        decision = "REJECT H0" if result.p_value < alpha else "FAIL TO REJECT H0"

        print(f"\n  Decision (alpha = {alpha}): {decision}")
        print()

        if result.p_value < alpha:
            print(
                "  A p-value approaching 0.0 mathematically proves that the 45 retail\n"
                "  locations belong to statistically distinct sales distributions.\n"
                "  This is not a marginal result -- it is a structural finding."
            )
            print()
            print(
                f"  The F-statistic of {result.f_statistic:,.2f} means that the variance BETWEEN\n"
                f"  stores is {result.f_statistic:,.1f}x larger than the variance WITHIN stores.\n"
                f"  Under the null hypothesis (all stores identical), an F this large\n"
                f"  would occur with probability {result.p_value:.2e} -- effectively impossible."
            )
            print()
            print(
                f"  With eta^2 = {result.eta_squared:.4f}, store membership alone explains\n"
                f"  {result.eta_squared * 100:.1f}% of total sales variance without a single\n"
                f"  predictor variable.  This is a {result.effect_size_label} effect by any\n"
                f"  conventional standard (Cohen's threshold for 'large': 0.14)."
            )
            print()
            print(
                "  Modelling implication:\n"
                "  Any model that ignores this store hierarchy -- such as a flat OLS\n"
                "  regression -- will produce systematically biased coefficients and\n"
                "  residuals that are correlated with store identity.  This violates\n"
                "  the OLS independence-of-errors assumption and renders standard\n"
                "  errors, t-statistics, and p-values invalid.\n"
                "\n"
                "  A Mixed-Effects Model with store-level random intercepts is not\n"
                "  merely a performance improvement -- it is a statistical necessity\n"
                "  mandated by the hierarchical structure proven here."
            )
        else:
            print(
                "  Insufficient evidence to reject H0.  Stores may be exchangeable.\n"
                "  A flat OLS model cannot be ruled out on structural grounds alone."
            )

        print(f"\n{sep_major}\n")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_group_arrays(self) -> list[np.ndarray]:
        """
        Extract the Weekly_Sales array for each store, sorted by store ID.

        Returns a list of 45 numpy arrays -- one per store -- containing
        all weekly sales observations for that store.  scipy.stats.f_oneway
        accepts this format directly as *args.
        """
        groups = (
            self.df
            .sort_values(self.group_col)
            .groupby(self.group_col)[self.target_col]
            .apply(np.array)
        )
        return list(groups)

    @staticmethod
    def _compute_ss(
        group_arrays: list[np.ndarray],
    ) -> tuple[float, float, float, float]:
        """
        Manually compute the ANOVA sum-of-squares decomposition.

        scipy.stats.f_oneway returns only F and p.  We recompute SS
        explicitly so that eta^2, omega^2, MS_between, and MS_within are
        available for the report and for downstream ICC calculations.

        Parameters
        ----------
        group_arrays : list of np.ndarray
            One array of observations per group.

        Returns
        -------
        tuple[float, float, float, float]
            (SS_between, SS_within, SS_total, grand_mean)
        """
        all_values = np.concatenate(group_arrays)
        grand_mean = all_values.mean()

        ss_between = sum(
            len(g) * (g.mean() - grand_mean) ** 2
            for g in group_arrays
        )
        ss_within = sum(
            np.sum((g - g.mean()) ** 2)
            for g in group_arrays
        )
        ss_total = np.sum((all_values - grand_mean) ** 2)

        return float(ss_between), float(ss_within), float(ss_total), float(grand_mean)
