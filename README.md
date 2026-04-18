# Retail Supply Chain & Inventory Optimization

A production-style analytical pipeline for retail demand forecasting that demonstrates why **Linear Mixed-Effects (LME)** models outperform flat **Ordinary Least Squares (OLS)** on hierarchical store-week panel data.

This project uses the Walmart Recruiting dataset to show that store-level structure dominates demand variation (high ICC), causing OLS to produce biased coefficients and inflated errors. The LME approach models store-specific random intercepts (partial pooling), materially improving fit and forecast reliability for supply chain planning.

## Executive Summary (LME vs OLS)

- Retail panel data violates i.i.d assumptions because observations are clustered by store over time.
- A flat OLS baseline ignores this hierarchy and exhibits strong misspecification symptoms (systematic store residual bias, severe autocorrelation, coefficient distortion).
- The mixed-effects model introduces store-level random intercepts to separate structural location effects from within-store temporal effects.
- In this dataset, LME delivers substantially better statistical fit and error reduction versus OLS, making it the correct modeling strategy for operational inventory decisions.

For full statistical derivations and empirical evidence, see `METHODOLOGY.md`.

## Project Structure

```text
retail-supply-chain/
├── METHODOLOGY.md
├── README.md
├── phase1_data_engineering.py
├── phase2_eda_anova.py
├── phase3_ols_baseline.py
├── phase4_mixed_effects.py
├── phase5_validation.py
├── src/
│   ├── config.py
│   ├── data_engineering/
│   ├── eda/
│   ├── modeling/
│   └── validation/
└── dashboard/
    └── app.py
```

## Data Requirements (Kaggle)

Download the **Walmart Recruiting - Store Sales Forecasting** dataset from Kaggle and place the required raw CSV files in your local `data/raw/` directory:

- `train.csv`
- `features.csv`

Optional (not required for the core five-phase pipeline in this repository):
- `stores.csv`
- `test.csv`

> The `data/` directory is intentionally excluded from archives for portability. You must supply Kaggle data locally before running the pipeline.

## Setup & Installation

### 1) Clone the repository

```bash
git clone <your-repo-url>
cd retail-supply-chain
```

### 2) Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows (PowerShell):
```bash
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

### 3) Install dependencies

If a `requirements.txt` is present:

```bash
pip install -r requirements.txt
```

Otherwise install core packages:

```bash
pip install pandas numpy scipy statsmodels streamlit plotly
```

### 4) Prepare data directories

Create directories if they do not already exist:

```bash
mkdir -p data/raw data/processed
```

Then copy Kaggle files into `data/raw/`.

## Quick Start

Run phases in order from the project root:

### Phase 1 — Data Engineering

```bash
python phase1_data_engineering.py
```

### Phase 2 — ANOVA Hierarchy Proof

```bash
python phase2_eda_anova.py
```

### Phase 3 — OLS Baseline

```bash
python phase3_ols_baseline.py
```

### Phase 4 — Mixed-Effects Model

```bash
python phase4_mixed_effects.py
```

### Phase 5 — Statistical Validation

```bash
python phase5_validation.py
```

### Launch the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Outputs

Typical generated artifacts (under `data/processed/`) include:

- `store_weekly_merged.csv`
- `ols_residuals.csv`
- `lme_residuals.csv`
- `lme_random_effects.csv`

## Documentation

- `METHODOLOGY.md`: full technical deep dive into model assumptions, derivations, diagnostics, and validation logic.
- `README.md` (this file): GitHub-facing project overview and usage guide.
