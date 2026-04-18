"""
loader.py
---------
Responsible for reading the raw Kaggle Walmart CSV files from disk and
performing lightweight structural validation before any transformation
takes place.

Design philosophy
~~~~~~~~~~~~~~~~~
* The loader does *nothing* to the data beyond reading and validating it.
  All business-logic transformations belong in preprocessor.py.
* It raises explicit, descriptive errors so that a user running this for
  the first time gets actionable feedback rather than a cryptic pandas
  traceback.
* Missing values are intentionally left in place — removing them here
  would violate the project's strict no-drop policy and would also hide
  imputation requirements from downstream modules.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import (
    FEATURES_COLS,
    FEATURES_CSV,
    TRAIN_COLS,
    TRAIN_CSV,
)

logger = logging.getLogger(__name__)


class RawDataLoader:
    """
    Loads and structurally validates the two raw Walmart CSV files.

    Parameters
    ----------
    train_path : Path or str, optional
        Override the default path to train.csv.
    features_path : Path or str, optional
        Override the default path to features.csv.

    Attributes
    ----------
    train_df : pd.DataFrame
        Raw departmental sales frame.  Set after calling :meth:`load`.
    features_df : pd.DataFrame
        Raw macroeconomic features frame.  Set after calling :meth:`load`.

    Examples
    --------
    >>> loader = RawDataLoader()
    >>> train, features = loader.load()
    """

    def __init__(
        self,
        train_path: Path | str | None = None,
        features_path: Path | str | None = None,
    ) -> None:
        self.train_path = Path(train_path) if train_path else TRAIN_CSV
        self.features_path = Path(features_path) if features_path else FEATURES_CSV
        self.train_df: pd.DataFrame | None = None
        self.features_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Read both CSVs, parse dates, and validate column presence.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            (train_df, features_df) — raw frames, NAs intact.

        Raises
        ------
        FileNotFoundError
            If either CSV cannot be found at the expected path.
        ValueError
            If any expected column is absent from a loaded frame.
        """
        self.train_df = self._load_single(
            path=self.train_path,
            expected_cols=TRAIN_COLS,
            date_col="Date",
            label="train",
        )
        self.features_df = self._load_single(
            path=self.features_path,
            expected_cols=FEATURES_COLS,
            date_col="Date",
            label="features",
            na_values=["NA", "na", "N/A", ""],   # Walmart uses literal "NA"
        )

        self._log_load_summary()
        return self.train_df, self.features_df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_single(
        self,
        path: Path,
        expected_cols: list[str],
        date_col: str,
        label: str,
        na_values: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Load a single CSV, coerce the date column to datetime, and validate
        that all expected columns are present.

        Parameters
        ----------
        path : Path
            File system location of the CSV.
        expected_cols : list[str]
            Column names that must exist in the loaded frame.
        date_col : str
            Name of the column to parse as datetime.
        label : str
            Human-readable label used in log/error messages.
        na_values : list[str], optional
            Additional strings to treat as NaN on read.

        Returns
        -------
        pd.DataFrame
        """
        if not path.exists():
            raise FileNotFoundError(
                f"[{label}] CSV not found at: {path}\n"
                "Ensure the Kaggle Walmart dataset files are placed in the "
                "project root (d:/stat/) or in data/raw/."
            )

        logger.info("[%s] Reading %s …", label, path)
        df = pd.read_csv(
            path,
            na_values=na_values or [],
            keep_default_na=True,
        )

        # Validate columns before any further work
        missing_cols = set(expected_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"[{label}] Expected columns not found: {sorted(missing_cols)}\n"
                f"Actual columns: {sorted(df.columns)}"
            )

        # Parse date column — store as datetime64 so time-series operations
        # (sort, resample, ffill) behave correctly downstream.
        df[date_col] = pd.to_datetime(df[date_col])

        # Enforce Store as integer (sometimes read as float if sparse)
        df["Store"] = df["Store"].astype(int)

        logger.info(
            "[%s] Loaded %d rows × %d columns. Missing values present:\n%s",
            label,
            len(df),
            len(df.columns),
            df.isnull().sum()[df.isnull().sum() > 0].to_string(),
        )
        return df

    def _log_load_summary(self) -> None:
        """Emit a consolidated load summary to the logger."""
        assert self.train_df is not None and self.features_df is not None
        stores_in_train = self.train_df["Store"].nunique()
        stores_in_features = self.features_df["Store"].nunique()
        weeks_in_train = self.train_df["Date"].nunique()
        weeks_in_features = self.features_df["Date"].nunique()
        depts = self.train_df["Dept"].nunique()

        logger.info(
            "\n=== Load Summary ===\n"
            "  train.csv    : %d rows | %d stores | %d departments | %d unique weeks\n"
            "  features.csv : %d rows | %d stores | %d unique weeks",
            len(self.train_df), stores_in_train, depts, weeks_in_train,
            len(self.features_df), stores_in_features, weeks_in_features,
        )
