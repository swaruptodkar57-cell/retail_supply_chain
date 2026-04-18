"""
preprocessor.py
---------------
Transforms the two raw Walmart DataFrames produced by :class:`RawDataLoader`
into a single, analysis-ready store-week panel.

Pipeline (in order)
~~~~~~~~~~~~~~~~~~~
1.  **Aggregate** departmental sales → total weekly sales per Store-Date.
2.  **Merge** macroeconomic features from features.csv (left join on Store + Date).
3.  **Impute** slow-moving macro series (CPI, Unemployment) with time-ordered
    forward-fill → backward-fill *within each store's own timeline*.
    This respects the temporal hierarchy: we never carry a future store's
    reading back to a past store, and we never drop a row.
4.  **Impute** MarkDown columns with the same strategy.  MarkDowns are
    structurally absent before mid-2011 (the promotion programme did not
    exist); the ffill/bfill within-store approach correctly handles both
    the structural leading NAs and any sporadic missing observations.
5.  **Encode** IsHoliday as a binary integer (1 = holiday week, 0 = normal).
6.  **Validate** that zero NAs remain in the columns required for modelling.

No rows are ever dropped.  This is enforced by a post-pipeline assertion.
"""

from __future__ import annotations

import logging
from typing import Final

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED_DIR,
    FEATURES_COLS,
    FFILL_COLS,
    MACRO_COLS,
    MARKDOWN_COLS,
    MERGE_KEYS,
    PROCESSED_CSV,
    TARGET_COL,
)

logger = logging.getLogger(__name__)

# Columns that must be fully populated after imputation (no NAs allowed).
# MarkDowns are excluded because they legitimately remain NA for stores that
# never ran a promotion — they will be zero-filled in the modelling layer.
_REQUIRED_COMPLETE_COLS: Final[list[str]] = [
    "Store", "Date", "Weekly_Sales", "IsHoliday",
    "Temperature", "Fuel_Price", "CPI", "Unemployment",
]


class DataPreprocessor:
    """
    Orchestrates the full data engineering pipeline for Phase 1.

    Parameters
    ----------
    save_output : bool
        If True (default), the processed DataFrame is written to
        ``data/processed/store_weekly_merged.csv``.

    Attributes
    ----------
    processed_df : pd.DataFrame
        Set after calling :meth:`run`.

    Examples
    --------
    >>> from src.data_engineering.loader import RawDataLoader
    >>> from src.data_engineering.preprocessor import DataPreprocessor
    >>>
    >>> train_df, features_df = RawDataLoader().load()
    >>> prep = DataPreprocessor()
    >>> df = prep.run(train_df, features_df)
    """

    def __init__(self, save_output: bool = True) -> None:
        self.save_output = save_output
        self.processed_df: pd.DataFrame | None = None
        self._n_rows_before: int = 0   # tracked for the no-drop assertion

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        train_df: pd.DataFrame,
        features_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Execute the full preprocessing pipeline.

        Parameters
        ----------
        train_df : pd.DataFrame
            Raw departmental sales frame from :class:`RawDataLoader`.
        features_df : pd.DataFrame
            Raw macroeconomic features frame from :class:`RawDataLoader`.

        Returns
        -------
        pd.DataFrame
            Clean, analysis-ready store-week panel.
        """
        logger.info("=== Phase 1: Data Engineering Pipeline ===")

        df = self._aggregate_sales(train_df)
        df = self._merge_features(df, features_df)
        df = self._impute_time_series(df)
        df = self._encode_holiday(df)
        df = self._sort_and_reset(df)
        self._validate_no_rows_dropped(df, train_df)
        self._validate_required_completeness(df)

        self.processed_df = df

        if self.save_output:
            self._persist(df)

        logger.info(
            "Pipeline complete. Output shape: %d rows × %d columns.",
            df.shape[0], df.shape[1],
        )
        return df

    # ------------------------------------------------------------------
    # Step 1: Aggregate departmental sales to store-week totals
    # ------------------------------------------------------------------

    def _aggregate_sales(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """
        Collapse the department-level rows in train.csv into a single row per
        (Store, Date) by summing Weekly_Sales across all departments.

        IsHoliday is a store-week flag (identical for every department in a
        given store-week), so we take the first non-null value per group.

        Parameters
        ----------
        train_df : pd.DataFrame
            Raw departmental sales.

        Returns
        -------
        pd.DataFrame
            Columns: Store, Date, Weekly_Sales, IsHoliday
        """
        logger.info("Step 1 — Aggregating departmental sales to store-week totals …")

        agg_df = (
            train_df
            .groupby(["Store", "Date"], sort=False, as_index=False)
            .agg(
                Weekly_Sales=("Weekly_Sales", "sum"),
                IsHoliday=("IsHoliday", "first"),   # same for all depts
            )
        )

        self._n_rows_before = agg_df["Store"].nunique() * agg_df["Date"].nunique()

        logger.info(
            "  >> %d store-week observations across %d stores and %d unique weeks.",
            len(agg_df),
            agg_df["Store"].nunique(),
            agg_df["Date"].nunique(),
        )
        return agg_df

    # ------------------------------------------------------------------
    # Step 2: Left-merge macroeconomic features
    # ------------------------------------------------------------------

    def _merge_features(
        self,
        sales_df: pd.DataFrame,
        features_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Perform a left join from the aggregated sales frame onto features.csv
        on (Store, Date).

        A left join is deliberate: it guarantees that every store-week
        observation from the sales data is retained even if features.csv
        happens to be missing a record for that (Store, Date) pair.  Any
        resulting NAs are handled in the imputation step.

        Only the macroeconomic columns defined in ``MACRO_COLS`` are brought
        across — the duplicate IsHoliday from features.csv is dropped to
        avoid a collision with the one already in the sales frame.

        Parameters
        ----------
        sales_df : pd.DataFrame
            Aggregated store-week sales.
        features_df : pd.DataFrame
            Raw macroeconomic features.

        Returns
        -------
        pd.DataFrame
        """
        logger.info("Step 2 — Left-merging macroeconomic features …")

        # Keep only what we need from features to avoid column collisions.
        # IsHoliday already lives in sales_df from the aggregation step.
        features_slim = features_df[MERGE_KEYS + MACRO_COLS].copy()

        merged = sales_df.merge(features_slim, on=MERGE_KEYS, how="left")

        # Diagnostic: how many store-weeks are missing at least one feature?
        n_missing_rows = merged[MACRO_COLS].isnull().any(axis=1).sum()
        logger.info(
            "  >> Merge complete. %d of %d store-weeks have at least one "
            "missing macro feature (will be imputed in Step 3).",
            n_missing_rows, len(merged),
        )
        return merged

    # ------------------------------------------------------------------
    # Step 3: Time-series imputation (ffill → bfill within each store)
    # ------------------------------------------------------------------

    def _impute_time_series(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values in macro columns using a time-aware strategy.

        Strategy
        ~~~~~~~~
        For each store's chronologically sorted sub-series:
          1. **Forward-fill (ffill)**: propagate the last known value forward.
             Handles the common case where a measurement was not updated in a
             given week (CPI/Unemployment are monthly releases; Fuel_Price and
             Temperature are occasionally missing).
          2. **Backward-fill (bfill)**: fills any remaining NAs at the very
             *start* of a store's timeline where no prior observation exists.

        This two-pass approach within each store prevents cross-store
        contamination: store 12's CPI never bleeds into store 7's timeline.

        MarkDown columns receive the same treatment.  Their structural leading
        NAs (before November 2011 when the programme launched) are filled
        backward with the store's earliest observed promotion value.  For
        stores that *never* ran promotions, all MarkDown values remain NaN and
        are later replaced with 0 in the modelling layer.

        Parameters
        ----------
        df : pd.DataFrame
            Merged sales + features frame.

        Returns
        -------
        pd.DataFrame
        """
        logger.info(
            "Step 3 -- Applying within-store ffill -> bfill on time-series columns ..."
        )

        # Sort chronologically within each store before filling so that
        # pandas ffill/bfill operates in the correct temporal direction.
        df = df.sort_values(["Store", "Date"]).copy()

        impute_cols = FFILL_COLS + MARKDOWN_COLS
        # Also impute Temperature and Fuel_Price which may have sporadic gaps.
        impute_cols = list(dict.fromkeys(["Temperature", "Fuel_Price"] + impute_cols))

        # Count NAs before imputation for the log report
        na_before = df[impute_cols].isnull().sum()

        # Perform within-store imputation
        df[impute_cols] = (
            df
            .groupby("Store", sort=False)[impute_cols]
            .transform(lambda col: col.ffill().bfill())
        )

        na_after = df[impute_cols].isnull().sum()

        # Build a concise before/after report
        report_lines = []
        for col in impute_cols:
            before = na_before[col]
            after = na_after[col]
            status = "[OK] fully imputed" if after == 0 else f"[!!] {after} NAs remain"
            if before > 0:
                report_lines.append(
                    f"    {col:<15}: {before:>5} NAs -> {after:>5}  {status}"
                )

        logger.info(
            "  >> Imputation report:\n%s",
            "\n".join(report_lines) if report_lines else "    No missing values found.",
        )
        return df

    # ------------------------------------------------------------------
    # Step 4: Encode IsHoliday as binary integer
    # ------------------------------------------------------------------

    def _encode_holiday(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert the boolean/string IsHoliday flag to a numeric binary (1 / 0).

        Keeping it as a boolean would break some statsmodels formula parsers
        and makes arithmetic (e.g. holiday-week mean comparisons) less natural.

        Parameters
        ----------
        df : pd.DataFrame

        Returns
        -------
        pd.DataFrame
        """
        logger.info("Step 4 — Encoding IsHoliday as binary integer …")

        # Handle both boolean (True/False) and string ('TRUE'/'FALSE') variants
        # that may arise depending on how pandas read the CSV.
        if df["IsHoliday"].dtype == object:
            df["IsHoliday"] = df["IsHoliday"].str.upper().map(
                {"TRUE": 1, "FALSE": 0}
            )
        else:
            df["IsHoliday"] = df["IsHoliday"].astype(int)

        logger.info(
            "  >> Holiday weeks: %d  |  Regular weeks: %d",
            (df["IsHoliday"] == 1).sum(),
            (df["IsHoliday"] == 0).sum(),
        )
        return df

    # ------------------------------------------------------------------
    # Step 5: Sort & reset index
    # ------------------------------------------------------------------

    def _sort_and_reset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the frame sorted by Store then Date with a clean RangeIndex."""
        return df.sort_values(["Store", "Date"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Validation guards
    # ------------------------------------------------------------------

    def _validate_no_rows_dropped(
        self,
        df: pd.DataFrame,
        original_train: pd.DataFrame,
    ) -> None:
        """
        Assert that the number of unique (Store, Date) pairs in the processed
        frame matches what was present in the original training data.

        This is the project's core data-integrity contract: zero rows dropped.
        """
        original_pairs = original_train[["Store", "Date"]].drop_duplicates()
        processed_pairs = df[["Store", "Date"]].drop_duplicates()

        if len(original_pairs) != len(processed_pairs):
            raise AssertionError(
                f"Row count mismatch — original: {len(original_pairs)} "
                f"store-week pairs, processed: {len(processed_pairs)}. "
                "A merge or aggregation step silently dropped rows."
            )
        logger.info(
            "  [OK] Row-count integrity check passed: %d store-week pairs preserved.",
            len(processed_pairs),
        )

    def _validate_required_completeness(self, df: pd.DataFrame) -> None:
        """
        Assert that all columns required for modelling contain zero NAs.

        Raises
        ------
        ValueError
            If any required column still has missing values after imputation.
        """
        na_summary = df[_REQUIRED_COMPLETE_COLS].isnull().sum()
        still_missing = na_summary[na_summary > 0]

        if not still_missing.empty:
            raise ValueError(
                "Post-imputation validation failed — required columns still "
                f"contain NAs:\n{still_missing.to_string()}"
            )
        logger.info(
            "  [OK] Completeness check passed: zero NAs in all required modelling columns."
        )

    # ------------------------------------------------------------------
    # Persist output
    # ------------------------------------------------------------------

    def _persist(self, df: pd.DataFrame) -> None:
        """Write the processed frame to CSV in data/processed/."""
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_CSV, index=False)
        logger.info("  >> Processed dataset saved to: %s", PROCESSED_CSV)
