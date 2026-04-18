"""
dashboard/app.py
----------------
Phase 6 -- Interactive Streamlit & Plotly BI Dashboard

Retail Supply Chain & Inventory Optimization
Mixed-Effects Model -- Store Baseline Performance Analysis

This app visualises the results of a Frequentist Linear Mixed-Effects Model
fitted across 45 Walmart store locations.  It replaces a traditional Power BI
report with a fully reproducible, Python-native, self-contained dashboard.

What the dashboard shows
~~~~~~~~~~~~~~~~~~~~~~~~
1.  Executive Summary       -- Business narrative of the modelling approach.
2.  Model Validation Panel  -- Side-by-side OLS vs LME scorecard (AIC, RMSE, LRT).
3.  Store Baseline Chart    -- Random intercepts (u_i) ranked by magnitude;
                               the isolated sales deviation caused purely by
                               physical store location after controlling for all
                               macro-economic factors.
4.  Fixed Effects Panel     -- How the macro-economic coefficients changed between
                               OLS (biased) and LME (unbiased).
5.  Residual Diagnosis      -- Per-store mean residual collapse from OLS to LME.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Path bootstrap -- allow the dashboard to be run from any working directory
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_PROCESSED_DIR, PROCESSED_CSV  # noqa: E402

# ---------------------------------------------------------------------------
# Plotly / Streamlit theme constants
# ---------------------------------------------------------------------------
_COLOUR_POSITIVE = "#27ae60"   # green -- outperformers
_COLOUR_NEGATIVE = "#e74c3c"   # red   -- underperformers
_COLOUR_OLS      = "#e67e22"   # orange for OLS elements
_COLOUR_LME      = "#2980b9"   # blue  for LME elements
_COLOUR_NEUTRAL  = "#7f8c8d"   # grey  for neutral/reference elements

_FONT_FAMILY = "Inter, Arial, sans-serif"
_PLOTLY_TEMPLATE = "plotly_white"

# Known Phase 3 / Phase 5 scalar results (from the CLI runs).
# These are stored as constants so the dashboard renders instantly without
# re-fitting models; they are cross-validated against the artefact CSVs.
_OLS_COEFFICIENTS = {
    "Intercept":    1_726_523.39,
    "Temperature":      -724.17,
    "Fuel_Price":    -10_167.88,
    "CPI":            -1_598.87,
    "Unemployment":  -41_552.28,
    "IsHoliday":      74_891.66,
}
_LME_COEFFICIENTS = {
    "Intercept":    1_050_665.85,
    "Temperature":      -836.25,
    "Fuel_Price":    -37_671.66,
    "CPI":            2_097.45,
    "Unemployment":  -23_901.08,
    "IsHoliday":      69_566.79,
}
_VALIDATION_METRICS = {
    "aic_ols":       188_550.21,
    "aic_lme":       172_839.84,
    "bic_ols":       188_590.83,
    "bic_lme":       172_894.00,
    "rmse_ols":      557_097.29,
    "rmse_lme":      159_527.47,
    "llf_ols":       -94_269.11,
    "llf_lme":       -86_411.92,
    "lr_statistic":   15_714.37,
    "lrt_p_value":    0.0,
    "icc":            0.9242,
    "tau_sq":         312_834_863_351.0,
    "sigma_sq":       25_647_444_163.0,
    "eta_squared":    0.9174,
    "f_statistic":    1_613.30,
}


# ===========================================================================
# Data loading helpers
# ===========================================================================

@st.cache_data(show_spinner="Loading random effects ...")
def load_random_effects() -> pd.DataFrame:
    """
    Load the per-store random intercepts written by Phase 4.

    Returns a DataFrame with columns:
        Store_ID               : int
        Baseline_Sales_Deviation: float  (the u_i BLUP in dollars/week)
        Direction              : str    "Outperformer" | "Underperformer"
        Abs_Deviation          : float  (for sorting / sizing)
    """
    re_path = DATA_PROCESSED_DIR / "lme_random_effects.csv"

    if not re_path.exists():
        st.error(
            f"Random effects file not found at {re_path}.  "
            "Please run `python phase4_mixed_effects.py` first."
        )
        st.stop()

    df = pd.read_csv(re_path)
    df = df.rename(columns={"Store": "Store_ID", "Random_Intercept": "Baseline_Sales_Deviation"})
    df["Store_ID"] = df["Store_ID"].astype(int)
    df["Direction"] = df["Baseline_Sales_Deviation"].apply(
        lambda v: "Outperformer" if v >= 0 else "Underperformer"
    )
    df["Abs_Deviation"] = df["Baseline_Sales_Deviation"].abs()
    df = df.sort_values("Baseline_Sales_Deviation", ascending=True).reset_index(drop=True)
    return df


@st.cache_data(show_spinner="Loading residual data ...")
def load_residuals() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load OLS and LME per-store mean residuals for the residual comparison chart.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (ols_store_means, lme_store_means)  each indexed by Store with
        a column 'Mean_Residual'.
    """
    ols_path = DATA_PROCESSED_DIR / "ols_residuals.csv"
    lme_path = DATA_PROCESSED_DIR / "lme_residuals.csv"

    ols_means = lme_means = None

    if ols_path.exists():
        ols_df = pd.read_csv(ols_path, usecols=["Store", "OLS_Residuals"])
        ols_means = (
            ols_df.groupby("Store")["OLS_Residuals"]
            .mean()
            .reset_index()
            .rename(columns={"OLS_Residuals": "Mean_Residual", "Store": "Store_ID"})
        )

    if lme_path.exists():
        lme_df = pd.read_csv(lme_path, usecols=["Store", "LME_Residuals"])
        lme_means = (
            lme_df.groupby("Store")["LME_Residuals"]
            .mean()
            .reset_index()
            .rename(columns={"LME_Residuals": "Mean_Residual", "Store": "Store_ID"})
        )

    return ols_means, lme_means


@st.cache_data(show_spinner="Loading sales panel ...")
def load_sales_panel() -> pd.DataFrame | None:
    """Load the Phase 1 processed store-week panel (used for sparklines)."""
    if PROCESSED_CSV.exists():
        return pd.read_csv(PROCESSED_CSV, parse_dates=["Date"])
    return None


# ===========================================================================
# Chart builders
# ===========================================================================

def build_random_effects_chart(df: pd.DataFrame) -> go.Figure:
    """
    Horizontal bar chart ranking all 45 stores by their isolated
    Baseline_Sales_Deviation (random intercept u_i).

    Design choices
    ~~~~~~~~~~~~~~
    - Horizontal orientation keeps store labels legible for 45 groups.
    - Diverging green / red colour coding encodes direction at a glance.
    - A vertical reference line at x=0 anchors the visual to the
      population mean.
    - Hover tooltip shows dollar amount and percentile rank.
    """
    df = df.copy()
    df["Store_Label"] = "Store " + df["Store_ID"].astype(str)
    df["Hover_Text"] = df.apply(
        lambda r: (
            f"<b>Store {r['Store_ID']}</b><br>"
            f"Baseline Deviation: <b>${r['Baseline_Sales_Deviation']:+,.0f}/week</b><br>"
            f"Direction: {r['Direction']}<br>"
            f"Rank: #{int(r.name) + 1} of {len(df)}"
        ),
        axis=1,
    )

    colour_map = {
        "Outperformer":  _COLOUR_POSITIVE,
        "Underperformer": _COLOUR_NEGATIVE,
    }

    fig = px.bar(
        df,
        x="Baseline_Sales_Deviation",
        y="Store_Label",
        orientation="h",
        color="Direction",
        color_discrete_map=colour_map,
        hover_name="Store_Label",
        custom_data=["Hover_Text"],
        title="Store Isolated Baseline Performance<br>"
              "<sup>Random intercepts (u_i) from Mixed-Effects Model -- "
              "variance caused strictly by physical store location</sup>",
    )

    # Override the default hover with our rich template
    fig.update_traces(
        hovertemplate="%{customdata[0]}<extra></extra>",
        marker_line_width=0,
    )

    # Reference line at zero (the grand mean baseline)
    fig.add_vline(
        x=0,
        line_dash="solid",
        line_color=_COLOUR_NEUTRAL,
        line_width=2,
        annotation_text="  Population baseline",
        annotation_position="top right",
        annotation_font_color=_COLOUR_NEUTRAL,
        annotation_font_size=11,
    )

    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        font_family=_FONT_FAMILY,
        height=max(600, len(df) * 18),
        margin=dict(l=20, r=40, t=80, b=40),
        xaxis=dict(
            title="Weekly Sales Deviation from Population Baseline ($)",
            tickformat="$,.0f",
            zeroline=False,
            gridcolor="#ecf0f1",
        ),
        yaxis=dict(
            title="",
            tickfont=dict(size=11),
            autorange=True,
        ),
        legend=dict(
            title="Store Classification",
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
            font=dict(size=12),
        ),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        title_font=dict(size=15, color="#2c3e50"),
    )
    return fig


def build_model_scorecard_chart() -> go.Figure:
    """
    Grouped bar chart comparing OLS vs LME on AIC, BIC, and RMSE.
    Uses a dual-axis layout to handle the scale difference between
    information criteria and RMSE.
    """
    metrics = ["AIC", "BIC", "RMSE ($/week)"]
    ols_vals = [
        _VALIDATION_METRICS["aic_ols"],
        _VALIDATION_METRICS["bic_ols"],
        _VALIDATION_METRICS["rmse_ols"],
    ]
    lme_vals = [
        _VALIDATION_METRICS["aic_lme"],
        _VALIDATION_METRICS["bic_lme"],
        _VALIDATION_METRICS["rmse_lme"],
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="OLS (Biased Baseline)",
        x=metrics,
        y=ols_vals,
        marker_color=_COLOUR_OLS,
        text=[f"{v:,.0f}" for v in ols_vals],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="LME (Mixed-Effects)",
        x=metrics,
        y=lme_vals,
        marker_color=_COLOUR_LME,
        text=[f"{v:,.0f}" for v in lme_vals],
        textposition="outside",
    ))

    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        font_family=_FONT_FAMILY,
        title=dict(
            text="Model Comparison: OLS vs Mixed-Effects<br>"
                 "<sup>Lower is better for all three metrics</sup>",
            font=dict(size=15, color="#2c3e50"),
        ),
        barmode="group",
        yaxis=dict(
            title="Value (lower = better)",
            tickformat=",.0f",
            gridcolor="#ecf0f1",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        height=420,
        margin=dict(l=20, r=20, t=90, b=40),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
    )
    return fig


def build_coefficient_shift_chart() -> go.Figure:
    """
    Diverging dot-and-line chart showing how each macro-economic coefficient
    changed from OLS to LME once the store-level confound was removed.
    """
    predictors = [p for p in _OLS_COEFFICIENTS if p != "Intercept"]
    ols_vals = [_OLS_COEFFICIENTS[p] for p in predictors]
    lme_vals = [_LME_COEFFICIENTS[p] for p in predictors]
    shifts   = [lme_vals[i] - ols_vals[i] for i in range(len(predictors))]

    fig = go.Figure()

    # Connecting lines between OLS and LME dots
    for i, pred in enumerate(predictors):
        fig.add_trace(go.Scatter(
            x=[ols_vals[i], lme_vals[i]],
            y=[pred, pred],
            mode="lines",
            line=dict(color="#bdc3c7", width=2),
            showlegend=False,
            hoverinfo="skip",
        ))

    # OLS dots
    fig.add_trace(go.Scatter(
        x=ols_vals,
        y=predictors,
        mode="markers",
        name="OLS (Biased)",
        marker=dict(color=_COLOUR_OLS, size=12, symbol="circle"),
        hovertemplate="<b>%{y}</b><br>OLS: $%{x:,.2f}<extra></extra>",
    ))

    # LME dots
    fig.add_trace(go.Scatter(
        x=lme_vals,
        y=predictors,
        mode="markers",
        name="LME (Unbiased)",
        marker=dict(color=_COLOUR_LME, size=12, symbol="diamond"),
        hovertemplate="<b>%{y}</b><br>LME: $%{x:,.2f}<extra></extra>",
    ))

    fig.add_vline(x=0, line_dash="dash", line_color=_COLOUR_NEUTRAL, line_width=1)

    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        font_family=_FONT_FAMILY,
        title=dict(
            text="Coefficient Debiasing: OLS vs LME Fixed Effects<br>"
                 "<sup>Removing store-level confounding shifts every slope estimate</sup>",
            font=dict(size=15, color="#2c3e50"),
        ),
        xaxis=dict(
            title="Coefficient Value ($/unit)",
            tickformat="$,.0f",
            gridcolor="#ecf0f1",
        ),
        yaxis=dict(title=""),
        height=360,
        margin=dict(l=20, r=20, t=90, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
    )
    return fig


def build_residual_comparison_chart(
    ols_means: pd.DataFrame,
    lme_means: pd.DataFrame,
) -> go.Figure:
    """
    Side-by-side scatter chart showing per-store mean residuals under OLS
    (large, systematic) vs LME (collapsed to ~0 for all stores).
    """
    merged = ols_means.merge(lme_means, on="Store_ID", suffixes=("_OLS", "_LME"))
    merged = merged.sort_values("Mean_Residual_OLS", ascending=False)
    merged["Store_Label"] = "Store " + merged["Store_ID"].astype(str)

    fig = go.Figure()

    # OLS residuals -- large and scattered
    fig.add_trace(go.Scatter(
        x=merged["Store_Label"],
        y=merged["Mean_Residual_OLS"],
        mode="markers",
        name="OLS Mean Residual",
        marker=dict(
            color=merged["Mean_Residual_OLS"],
            colorscale=[[0, _COLOUR_NEGATIVE], [0.5, "#f0f0f0"], [1, _COLOUR_OLS]],
            size=10,
            symbol="circle",
            line=dict(width=0.5, color="white"),
        ),
        hovertemplate="<b>%{x}</b><br>OLS residual: $%{y:+,.0f}/week<extra></extra>",
    ))

    # LME residuals -- near zero
    fig.add_trace(go.Scatter(
        x=merged["Store_Label"],
        y=merged["Mean_Residual_LME"],
        mode="markers",
        name="LME Mean Residual",
        marker=dict(color=_COLOUR_LME, size=8, symbol="diamond"),
        hovertemplate="<b>%{x}</b><br>LME residual: $%{y:+,.2f}/week<extra></extra>",
    ))

    # Zero reference line
    fig.add_hline(y=0, line_dash="dash", line_color=_COLOUR_NEUTRAL, line_width=1.5)

    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        font_family=_FONT_FAMILY,
        title=dict(
            text="Per-Store Mean Residual: OLS vs LME<br>"
                 "<sup>LME collapses systematic bias to approximately $0 for every store</sup>",
            font=dict(size=15, color="#2c3e50"),
        ),
        xaxis=dict(
            title="",
            tickangle=-45,
            tickfont=dict(size=9),
            gridcolor="#ecf0f1",
        ),
        yaxis=dict(
            title="Mean Weekly Residual ($)",
            tickformat="$,.0f",
            gridcolor="#ecf0f1",
        ),
        height=420,
        margin=dict(l=20, r=20, t=90, b=90),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
    )
    return fig


def build_variance_decomposition_chart() -> go.Figure:
    """
    Donut chart decomposing total post-model variance into tau^2 (location)
    and sigma^2 (residual noise).
    """
    tau_sq    = _VALIDATION_METRICS["tau_sq"]
    sigma_sq  = _VALIDATION_METRICS["sigma_sq"]
    total     = tau_sq + sigma_sq
    icc       = tau_sq / total

    fig = go.Figure(go.Pie(
        labels=["Store Location Effect (tau^2)", "Residual Noise (sigma^2)"],
        values=[tau_sq, sigma_sq],
        hole=0.55,
        marker=dict(colors=[_COLOUR_LME, "#bdc3c7"]),
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Variance: %{value:,.0f}<br>"
            "Share: %{percent}<extra></extra>"
        ),
        textinfo="label+percent",
        textfont=dict(size=11),
    ))

    fig.add_annotation(
        text=f"<b>ICC</b><br>{icc:.1%}",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=17, color="#2c3e50", family=_FONT_FAMILY),
    )

    fig.update_layout(
        template=_PLOTLY_TEMPLATE,
        font_family=_FONT_FAMILY,
        title=dict(
            text="Post-Model Variance Decomposition<br>"
                 "<sup>After controlling for all macro-economic factors</sup>",
            font=dict(size=15, color="#2c3e50"),
        ),
        height=360,
        margin=dict(l=10, r=10, t=80, b=20),
        showlegend=False,
        paper_bgcolor="#ffffff",
    )
    return fig


# ===========================================================================
# App layout
# ===========================================================================

def main() -> None:
    """Entry point for the Streamlit application."""

    st.set_page_config(
        page_title="Retail Supply Chain -- Mixed-Effects Analysis",
        page_icon="📦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("## 📦 Retail Supply Chain")
        st.markdown("### Mixed-Effects Model Dashboard")
        st.markdown("---")
        st.markdown(
            "**Dataset:** Walmart Recruiting (Kaggle)  \n"
            "**Stores:** 45 locations  \n"
            "**Period:** Feb 2010 -- Oct 2012  \n"
            "**Observations:** 6,435 store-weeks"
        )
        st.markdown("---")
        st.markdown("**Model Formula**")
        st.code(
            "Weekly_Sales ~\n"
            "  Temperature\n"
            "+ Fuel_Price\n"
            "+ CPI\n"
            "+ Unemployment\n"
            "+ IsHoliday\n"
            "+ (1 | Store)",
            language="r",
        )
        st.markdown("---")
        st.markdown("**Phase Pipeline**")
        phases = [
            ("1", "Data Engineering", True),
            ("2", "ANOVA + ICC", True),
            ("3", "OLS Baseline", True),
            ("4", "Mixed-Effects", True),
            ("5", "LRT Validation", True),
            ("6", "Dashboard", True),
        ]
        for num, name, done in phases:
            icon = "✅" if done else "⬜"
            st.markdown(f"{icon} Phase {num}: {name}")

        st.markdown("---")
        st.caption("Run `python phase1_data_engineering.py` through `phase5_validation.py` to refresh artefacts.")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    re_df = load_random_effects()
    ols_means, lme_means = load_residuals()
    panel_df = load_sales_panel()

    n_positive = (re_df["Direction"] == "Outperformer").sum()
    n_negative = (re_df["Direction"] == "Underperformer").sum()
    top_store  = re_df.loc[re_df["Baseline_Sales_Deviation"].idxmax()]
    bot_store  = re_df.loc[re_df["Baseline_Sales_Deviation"].idxmin()]

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    st.markdown(
        "<h1 style='color:#2c3e50; font-family:Inter,sans-serif;'>"
        "Retail Supply Chain & Inventory Optimization</h1>"
        "<p style='color:#7f8c8d; font-size:1.05rem;'>"
        "Frequentist Mixed-Effects Model -- Isolating Store-Level Variance</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ------------------------------------------------------------------
    # Top KPI row
    # ------------------------------------------------------------------
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        label="LRT p-value",
        value="0.00e+00",
        delta="H0 REJECTED",
        delta_color="normal",
        help="Likelihood Ratio Test: probability that OLS is adequate. Effectively zero.",
    )
    k2.metric(
        label="AIC Improvement",
        value=f"{_VALIDATION_METRICS['aic_ols'] - _VALIDATION_METRICS['aic_lme']:,.0f}",
        delta="LME wins decisively",
        help="Delta-AIC > 10 is 'decisive' evidence for the Mixed-Effects Model.",
    )
    k3.metric(
        label="RMSE Reduction",
        value="71.4%",
        delta=f"-${_VALIDATION_METRICS['rmse_ols'] - _VALIDATION_METRICS['rmse_lme']:,.0f}/wk",
        help="Per-observation prediction error reduction from OLS to LME.",
    )
    k4.metric(
        label="ICC (Post-Model)",
        value=f"{_VALIDATION_METRICS['icc']:.1%}",
        delta="Store effect dominates",
        help="Intraclass Correlation after controlling for all macro factors.",
    )
    k5.metric(
        label="Stores Analysed",
        value="45",
        delta=f"{n_positive} over / {n_negative} under baseline",
        help="Stores classified as outperformers (u_i > 0) or underperformers (u_i < 0).",
    )

    st.markdown("---")

    # ------------------------------------------------------------------
    # Tabs
    # ------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Store Baseline Performance",
        "🔬 Model Validation",
        "📈 Coefficient Debiasing",
        "🎯 Residual Diagnosis",
    ])

    # ==================== TAB 1: Store Baseline Performance ====================
    with tab1:

        # -- Executive Summary ------------------------------------------
        st.markdown(
            """
            <div style='
                background: linear-gradient(135deg, #1a252f 0%, #2c3e50 100%);
                border-left: 5px solid #27ae60;
                padding: 24px 28px;
                border-radius: 8px;
                margin-bottom: 24px;
            '>
                <h3 style='color:#ecf0f1; margin:0 0 10px 0; font-family:Inter,sans-serif;'>
                    Executive Summary
                </h3>
                <p style='color:#bdc3c7; margin:0; line-height:1.7; font-size:0.97rem;'>
                    By isolating variance through a Frequentist Mixed-Effects Model, we decompose
                    each store's weekly sales into two components: <strong style='color:#27ae60;'>
                    macro-economic drivers</strong> (shared fixed effects) and a
                    <strong style='color:#3498db;'>store-specific baseline deviation</strong>
                    (random intercept u<sub>i</sub>). The chart below ranks all 45 stores by this
                    isolated baseline — the sales premium or discount attributable purely to physical
                    location after stripping away all external economic noise.
                </p>
                <p style='color:#bdc3c7; margin:12px 0 0 0; line-height:1.7; font-size:0.97rem;'>
                    This identifies <strong style='color:#27ae60;'>stores that overperform their
                    economic conditions</strong> (candidates for premium inventory allocation and
                    higher safety-stock targets) and <strong style='color:#e74c3c;'>stores that
                    underperform despite favorable local economies</strong> (candidates for
                    operational audits, layout reviews, and demand-sensing initiatives).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # -- Insight cards ----------------------------------------------
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown(
                f"""
                <div style='background:#eafaf1; border:1px solid #27ae60; border-radius:8px; padding:16px;'>
                    <div style='font-size:0.8rem; color:#27ae60; font-weight:600; letter-spacing:0.05em;'>
                        TOP OUTPERFORMER
                    </div>
                    <div style='font-size:1.6rem; font-weight:700; color:#2c3e50; margin:4px 0;'>
                        Store {int(top_store['Store_ID'])}
                    </div>
                    <div style='font-size:0.95rem; color:#27ae60;'>
                        +${top_store['Baseline_Sales_Deviation']:,.0f} / week
                    </div>
                    <div style='font-size:0.78rem; color:#7f8c8d; margin-top:4px;'>
                        Structural demand premium above macro-predicted baseline
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_b:
            st.markdown(
                f"""
                <div style='background:#fdf2f8; border:1px solid #e74c3c; border-radius:8px; padding:16px;'>
                    <div style='font-size:0.8rem; color:#e74c3c; font-weight:600; letter-spacing:0.05em;'>
                        MOST UNDERPERFORMER
                    </div>
                    <div style='font-size:1.6rem; font-weight:700; color:#2c3e50; margin:4px 0;'>
                        Store {int(bot_store['Store_ID'])}
                    </div>
                    <div style='font-size:0.95rem; color:#e74c3c;'>
                        ${bot_store['Baseline_Sales_Deviation']:,.0f} / week
                    </div>
                    <div style='font-size:0.78rem; color:#7f8c8d; margin-top:4px;'>
                        Structural demand deficit below macro-predicted baseline
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_c:
            spread = top_store["Baseline_Sales_Deviation"] - bot_store["Baseline_Sales_Deviation"]
            st.markdown(
                f"""
                <div style='background:#fef9e7; border:1px solid #f39c12; border-radius:8px; padding:16px;'>
                    <div style='font-size:0.8rem; color:#f39c12; font-weight:600; letter-spacing:0.05em;'>
                        LOCATION SPREAD
                    </div>
                    <div style='font-size:1.6rem; font-weight:700; color:#2c3e50; margin:4px 0;'>
                        ${spread:,.0f}
                    </div>
                    <div style='font-size:0.95rem; color:#f39c12;'>
                        per week
                    </div>
                    <div style='font-size:0.78rem; color:#7f8c8d; margin-top:4px;'>
                        Peak-to-trough location effect range across the network
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")

        # -- Sidebar filter --
        col_chart, col_filter = st.columns([4, 1])
        with col_filter:
            st.markdown("**Filter stores**")
            show_pos = st.checkbox("Outperformers", value=True)
            show_neg = st.checkbox("Underperformers", value=True)
            st.markdown("---")
            st.markdown("**Sort order**")
            sort_desc = st.radio("", ["Highest first", "Lowest first"], index=0)
            st.markdown("---")
            if panel_df is not None:
                selected_store = st.selectbox(
                    "Inspect store timeline",
                    options=sorted(re_df["Store_ID"].tolist()),
                    index=0,
                )
            else:
                selected_store = None

        # Apply filters
        plot_df = re_df.copy()
        if not show_pos:
            plot_df = plot_df[plot_df["Direction"] != "Outperformer"]
        if not show_neg:
            plot_df = plot_df[plot_df["Direction"] != "Underperformer"]
        if sort_desc == "Lowest first":
            plot_df = plot_df.sort_values("Baseline_Sales_Deviation", ascending=True)
        else:
            plot_df = plot_df.sort_values("Baseline_Sales_Deviation", ascending=False)
        plot_df = plot_df.reset_index(drop=True)

        with col_chart:
            st.plotly_chart(
                build_random_effects_chart(plot_df),
                use_container_width=True,
            )

        # -- Variance decomposition donut --
        st.markdown("---")
        col_donut, col_text = st.columns([1, 2])
        with col_donut:
            st.plotly_chart(
                build_variance_decomposition_chart(),
                use_container_width=True,
            )
        with col_text:
            st.markdown("### What this donut tells you")
            st.markdown(
                """
                The donut decomposes the **total variance remaining in Weekly_Sales after
                the macro-economic fixed effects have been subtracted**.

                | Component | Value | Meaning |
                |---|---|---|
                | **τ² (Store Location)** | $312.8B | Variance caused purely by which physical store the observation belongs to |
                | **σ² (Residual Noise)** | $25.6B | Genuine week-to-week unpredictable fluctuation |
                | **ICC** | **92.4%** | Fraction of residual variance that is locational, not random |

                An ICC of **0.924** means that even after controlling for Temperature,
                Fuel Price, CPI, Unemployment, and Holiday weeks — **92 cents of every
                dollar of unexplained sales variance is determined by store location**.

                This is why the OLS model — which treats all stores as identical —
                produces residuals with up to **$1.09M systematic bias per store per week**.
                """,
                unsafe_allow_html=False,
            )

        # -- Store timeline sparkline --
        if panel_df is not None and selected_store is not None:
            st.markdown("---")
            st.markdown(f"### Weekly Sales Timeline — Store {selected_store}")
            store_data = panel_df[panel_df["Store"] == selected_store].sort_values("Date")
            u_i = re_df.loc[re_df["Store_ID"] == selected_store, "Baseline_Sales_Deviation"].values[0]

            fig_line = px.line(
                store_data,
                x="Date",
                y="Weekly_Sales",
                title=f"Store {selected_store} — Baseline Deviation: ${u_i:+,.0f}/week",
                labels={"Weekly_Sales": "Weekly Sales ($)", "Date": ""},
                color_discrete_sequence=[_COLOUR_POSITIVE if u_i >= 0 else _COLOUR_NEGATIVE],
            )
            fig_line.update_layout(
                template=_PLOTLY_TEMPLATE,
                height=280,
                font_family=_FONT_FAMILY,
                margin=dict(l=20, r=20, t=60, b=20),
                yaxis_tickformat="$,.0f",
                plot_bgcolor="#ffffff",
                paper_bgcolor="#ffffff",
            )
            st.plotly_chart(fig_line, use_container_width=True)

    # ==================== TAB 2: Model Validation ====================
    with tab2:
        st.markdown("### Formal Statistical Validation: OLS vs Mixed-Effects Model")
        st.markdown(
            "All three tests unanimously confirm that the Mixed-Effects Model is "
            "the statistically necessary specification."
        )

        # LRT highlight box
        st.markdown(
            f"""
            <div style='
                background:#eaf4fb; border-left:5px solid #2980b9;
                padding:20px 24px; border-radius:8px; margin-bottom:20px;
            '>
                <h4 style='color:#2c3e50; margin:0 0 8px 0;'>
                    Likelihood Ratio Test Result
                </h4>
                <p style='margin:0; color:#2c3e50; line-height:1.6;'>
                    <strong>LR = {_VALIDATION_METRICS['lr_statistic']:,.2f}</strong>
                    &nbsp;|&nbsp;
                    <strong>df = 1</strong>
                    &nbsp;|&nbsp;
                    <strong>p = {_VALIDATION_METRICS['lrt_p_value']:.2e}</strong>
                    &nbsp;&nbsp;
                    <span style='
                        background:#27ae60; color:white; padding:2px 10px;
                        border-radius:4px; font-size:0.85rem; font-weight:600;
                    '>REJECT H0</span>
                </p>
                <p style='margin:10px 0 0 0; color:#555; font-size:0.93rem;'>
                    With p &lt; 0.05, we formally <strong>reject the null hypothesis</strong> that the
                    OLS model is adequate. The inclusion of store-level random effects is
                    <strong>strictly necessary</strong> for accurate inventory forecasting.
                    The LR statistic of {_VALIDATION_METRICS['lr_statistic']:,.0f} on chi²(1)
                    is statistically impossible under H₀ by any conventional standard.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            # Metric table
            metrics_data = {
                "Metric":    ["Log-Likelihood", "AIC", "BIC", "RMSE ($/wk)", "Params (k)"],
                "OLS":       [
                    f"{_VALIDATION_METRICS['llf_ols']:,.2f}",
                    f"{_VALIDATION_METRICS['aic_ols']:,.2f}",
                    f"{_VALIDATION_METRICS['bic_ols']:,.2f}",
                    f"${_VALIDATION_METRICS['rmse_ols']:,.2f}",
                    "7",
                ],
                "LME":       [
                    f"{_VALIDATION_METRICS['llf_lme']:,.2f}",
                    f"{_VALIDATION_METRICS['aic_lme']:,.2f}",
                    f"{_VALIDATION_METRICS['bic_lme']:,.2f}",
                    f"${_VALIDATION_METRICS['rmse_lme']:,.2f}",
                    "8",
                ],
                "Delta":     [
                    f"+{_VALIDATION_METRICS['llf_lme'] - _VALIDATION_METRICS['llf_ols']:,.2f}",
                    f"-{_VALIDATION_METRICS['aic_ols'] - _VALIDATION_METRICS['aic_lme']:,.2f}",
                    f"-{_VALIDATION_METRICS['bic_ols'] - _VALIDATION_METRICS['bic_lme']:,.2f}",
                    f"-{_VALIDATION_METRICS['rmse_ols'] - _VALIDATION_METRICS['rmse_lme']:,.2f}",
                    "+1",
                ],
                "Winner":    ["LME", "LME", "LME", "LME", "—"],
            }
            st.dataframe(
                pd.DataFrame(metrics_data).set_index("Metric"),
                use_container_width=True,
                height=220,
            )

        with c2:
            st.plotly_chart(
                build_model_scorecard_chart(),
                use_container_width=True,
            )

        st.markdown(
            """
            **Burnham & Anderson (2002) evidence framework for delta-AIC:**
            - Δ-AIC 0–2 → Substantial support for the simpler model
            - Δ-AIC 2–10 → Considerably less support for the simpler model
            - **Δ-AIC > 10 → Essentially no support for the simpler model (DECISIVE)**

            Our Δ-AIC = **15,710** — more than 1,500× the "decisive" threshold.
            """
        )

    # ==================== TAB 3: Coefficient Debiasing ====================
    with tab3:
        st.markdown("### How OLS Slopes Are Biased by the Omitted Store Effect")
        st.markdown(
            "When a store-level confounder is omitted from a regression, every coefficient "
            "absorbs a fraction of the store variance it shares correlation with. "
            "The dot chart shows how each slope changes once the random intercepts "
            "absorb the confounding store signal."
        )
        st.plotly_chart(
            build_coefficient_shift_chart(),
            use_container_width=True,
        )

        # Coefficient table
        coef_rows = []
        for pred in [p for p in _OLS_COEFFICIENTS if p != "Intercept"]:
            ols_c = _OLS_COEFFICIENTS[pred]
            lme_c = _LME_COEFFICIENTS[pred]
            shift = lme_c - ols_c
            pct   = shift / abs(ols_c) * 100 if ols_c != 0 else 0
            coef_rows.append({
                "Predictor":    pred,
                "OLS ($)":      f"{ols_c:+,.2f}",
                "LME ($)":      f"{lme_c:+,.2f}",
                "Shift ($)":    f"{shift:+,.2f}",
                "Shift (%)":    f"{pct:+.1f}%",
                "Interpretation": _coef_interpretation(pred, shift),
            })

        st.dataframe(
            pd.DataFrame(coef_rows).set_index("Predictor"),
            use_container_width=True,
            height=230,
        )

        st.info(
            "**The CPI sign flip is the most diagnostic finding.**  "
            "OLS reported CPI coefficient = −$1,599 (higher prices → lower sales).  "
            "LME reports CPI = +$2,097 (higher prices → higher sales) — the economically "
            "correct direction.  The reversal occurred because high-CPI urban stores are "
            "also high-sales stores; without controlling for store location, CPI absorbed "
            "the negative signal from the store-selection mechanism."
        )

    # ==================== TAB 4: Residual Diagnosis ====================
    with tab4:
        st.markdown("### Per-Store Residual Collapse: OLS vs LME")
        st.markdown(
            "A well-specified model produces mean residuals of approximately $0 for "
            "every group.  The chart below shows the dramatic difference between the "
            "OLS systematic bias and the LME near-zero residuals."
        )

        if ols_means is not None and lme_means is not None:
            st.plotly_chart(
                build_residual_comparison_chart(ols_means, lme_means),
                use_container_width=True,
            )

            max_ols = ols_means["Mean_Residual"].abs().max()
            max_lme = lme_means["Mean_Residual"].abs().max()
            st.success(
                f"**Bias reduction:** Maximum absolute mean residual dropped from "
                f"**${max_ols:,.0f}** (OLS) to **${max_lme:,.2f}** (LME) — "
                f"a **{max_ols / max(max_lme, 0.01):,.0f}× improvement**."
            )
        else:
            st.warning(
                "Residual artefacts not found.  Run `phase3_ols_baseline.py` and "
                "`phase4_mixed_effects.py` to generate them."
            )

        st.markdown("---")
        st.markdown("### OLS Assumption Violations Diagnosed")
        assumptions = pd.DataFrame({
            "OLS Assumption": [
                "A3: E[ε | X] = 0",
                "A4: Homoskedasticity",
                "A5: No serial correlation",
                "A6: No omitted variables",
            ],
            "Status in OLS": [
                "VIOLATED -- mean residual up to $1.09M per store",
                "VIOLATED -- residual variance differs across stores",
                "VIOLATED -- DW = 0.114 (severe positive autocorrelation)",
                "VIOLATED -- store identity is an omitted confounder",
            ],
            "Status in LME": [
                "SATISFIED -- mean residual < $1,000 for all stores",
                "Substantially improved via per-store intercepts",
                "Improved -- within-store temporal correlation absorbed",
                "SATISFIED -- random intercepts capture store effects",
            ],
        })
        st.dataframe(assumptions.set_index("OLS Assumption"), use_container_width=True, height=200)


# ===========================================================================
# Helper utilities
# ===========================================================================

def _coef_interpretation(predictor: str, shift: float) -> str:
    """Return a one-line business interpretation of a coefficient shift."""
    interpretations = {
        "Temperature": (
            "Slightly stronger cold-weather demand suppression once store size is controlled"
        ),
        "Fuel_Price": (
            "True fuel-price elasticity is 3.7x larger -- OLS was severely downward-biased"
        ),
        "CPI":  (
            "SIGN FLIP: OLS wrongly showed negative relationship; LME recovers correct positive effect"
        ),
        "Unemployment": (
            "True unemployment effect is weaker -- OLS over-estimated due to geographic confounding"
        ),
        "IsHoliday": (
            "Holiday premium is stable across both models; robust to store-level controls"
        ),
    }
    return interpretations.get(predictor, "")


if __name__ == "__main__":
    main()
