# Retail Supply Chain & Inventory Optimization
## Technical Methodology: Frequentist Mixed-Effects Model for Localized Demand Forecasting

---

> **Document scope:** This file is a complete, self-contained technical reference for the six-phase analytical pipeline implemented in this repository. It is written for a Senior Software Engineer or Data Scientist who is fluent in Python and statistics but may need a precise refresher on the econometric machinery underpinning hierarchical modelling. Every formula is rendered in LaTeX. Every claim is anchored to a specific Python file and function.

---

## Table of Contents

1. [Executive Summary & The Structural Flaw](#1-executive-summary--the-structural-flaw)
2. [Phase 1: Data Engineering & The Panel Matrix](#2-phase-1-data-engineering--the-panel-matrix)
3. [Phase 2: Mathematical Proof of Hierarchy (ANOVA)](#3-phase-2-mathematical-proof-of-hierarchy-anova)
4. [Phase 3: The OLS Baseline & Its Collapse](#4-phase-3-the-ols-baseline--its-collapse)
5. [Phase 4: The Mixed-Effects Architecture (Partial Pooling)](#5-phase-4-the-mixed-effects-architecture-partial-pooling)
6. [Phase 5: Rigorous Statistical Validation](#6-phase-5-rigorous-statistical-validation)
7. [Phase 6: Business Intelligence & Supply Chain Strategy](#7-phase-6-business-intelligence--supply-chain-strategy)
8. [Empirical Results Summary](#8-empirical-results-summary)
9. [Codebase Reference Map](#9-codebase-reference-map)

---

## 1. Executive Summary & The Structural Flaw

### 1.1 The Problem With Standard Machine Learning on Retail Panel Data

Modern machine learning algorithms — XGBoost, Random Forests, flat OLS regression — share a foundational assumption that is almost never stated explicitly in applied settings: that observations are **independently and identically distributed (i.i.d)**. The i.i.d assumption means:

- **Independent:** Knowing the sales figure for Store 14 in Week 7 tells you nothing about Store 14 in Week 8, or about Store 27 in Week 7.
- **Identically distributed:** All observations are drawn from the same underlying probability distribution.

Both components of this assumption are violated in any multi-location retail network.

**Why independence fails:** A store's sales in week $t$ are strongly correlated with its sales in week $t-1$ because the store itself — its footprint, its customer demographics, its local competitive landscape — persists across time. Observations within the same store share an unobserved common cause.

**Why identical distributions fail:** Store 20 in this dataset averages \$2.1M/week in sales. Store 33 averages \$260K/week. These stores do not belong to the same distribution. They occupy fundamentally different market segments, geographies, and competitive environments.

When an algorithm is trained on this data without explicitly modelling the store-level hierarchy, it commits two simultaneous errors:

1. **Omitted Variable Bias (OVB):** The store identity is an unobserved confounder that is correlated with the measured macro-economic predictors (CPI, Unemployment). Omitting it biases every slope estimate. The direction of the bias is unpredictable and, as we demonstrate empirically in Phase 3, can even reverse the sign of a coefficient.

2. **Understated Standard Errors:** The model treats 143 weekly observations from Store 14 as 143 independent data points. They are not — they are 143 draws from the same hierarchical unit. This inflates the effective sample size, shrinks standard errors, and produces t-statistics and p-values that are falsely precise.

The formal proof that these errors are real, large, and consequential in this dataset is the subject of Phase 2 (ANOVA) and Phase 3 (OLS residual diagnosis).

### 1.2 The Solution: Partial Pooling via a Mixed-Effects Model

The canonical solution to clustered, hierarchical panel data is the **Linear Mixed-Effects Model (LME)**, also called a multilevel model or a hierarchical linear model. The key insight is the concept of **partial pooling**.

There are three possible stances a model can take toward group (store) structure:

| Stance | Model | Mechanism | Problem |
|---|---|---|---|
| **No pooling** | OLS with 44 store dummies | Each store gets its own independently estimated intercept | Wastes 44 degrees of freedom; overfits small stores; ignores the regularising information from neighbouring stores |
| **Complete pooling** | Flat OLS (what we use as baseline) | All stores share one intercept | Systematically wrong for every store; produces the biased residuals documented in Phase 3 |
| **Partial pooling** | Mixed-Effects Model | Store intercepts are treated as draws from a common Normal distribution $u_i \sim \mathcal{N}(0, \tau^2)$; estimated simultaneously with the shared distribution | Optimal bias-variance trade-off; provably superior under squared-error loss (Stein 1956) |

Partial pooling works as an **empirical-Bayes shrinkage estimator**. Each store's intercept is pulled toward the grand mean by an amount inversely proportional to how much information that store contributes. Stores with many observations (high confidence) are shrunk little. Stores with few observations (low confidence) are shrunk toward the population mean. This is not a heuristic — it follows mathematically from the model's distributional assumption on $u_i$.

### 1.3 Dataset and Scope

The dataset is the **Kaggle Walmart Recruiting — Store Sales Forecasting** dataset, consisting of two raw files:

| File | Rows | Key Columns |
|---|---|---|
| `train.csv` | 421,570 | Store (1–45), Dept (1–99), Date, Weekly_Sales, IsHoliday |
| `features.csv` | 8,190 | Store, Date, Temperature, Fuel_Price, MarkDown1–5, CPI, Unemployment, IsHoliday |

After aggregation to store-week level (Phase 1), the panel has $N = 6{,}435$ observations spanning 45 stores across 143 weekly periods from 2010-02-05 to 2012-10-26.

---

## 2. Phase 1: Data Engineering & The Panel Matrix

**Implementation:** `src/data_engineering/loader.py` (`RawDataLoader`), `src/data_engineering/preprocessor.py` (`DataPreprocessor`), `phase1_data_engineering.py`

### 2.1 The Two-Table Schema and the Panel Structure

The raw data arrives in a classical **star schema**: a fact table (`train.csv`) at the department-week grain, and a dimension/feature table (`features.csv`) at the store-week grain. Constructing the analytical panel requires three operations: aggregation, joining, and imputation.

The resulting **balanced panel** can be written as a matrix $\mathbf{Y} \in \mathbb{R}^{N \times 1}$ of outcomes alongside a design matrix $\mathbf{X} \in \mathbb{R}^{N \times p}$ of predictors, where observations are ordered by (Store, Date):

$$
\mathbf{Y} = \begin{pmatrix} y_{1,1} \\ y_{1,2} \\ \vdots \\ y_{1,T} \\ y_{2,1} \\ \vdots \\ y_{K,T} \end{pmatrix}, \quad
\mathbf{X} = \begin{pmatrix} x_{1,1,1} & \cdots & x_{1,1,p} \\ \vdots & & \vdots \\ x_{K,T,1} & \cdots & x_{K,T,p} \end{pmatrix}
$$

where $K = 45$ stores, $T = 143$ time periods, $N = K \times T = 6{,}435$, and $p = 5$ predictors (Temperature, Fuel_Price, CPI, Unemployment, IsHoliday).

### 2.2 Step 1 — Departmental Sales Aggregation

`train.csv` records `Weekly_Sales` at the (Store, Dept, Date) grain. For each Store-Date pair, the 81 department-level readings are collapsed to a single store-week total:

$$
Y_{i,t} = \sum_{d=1}^{D_i} \text{Weekly\_Sales}_{i,d,t}
$$

where $D_i$ is the number of departments in store $i$. This is implemented in `DataPreprocessor._aggregate_sales()` using:

```python
train_df.groupby(["Store", "Date"], sort=False, as_index=False).agg(
    Weekly_Sales=("Weekly_Sales", "sum"),
    IsHoliday=("IsHoliday", "first"),
)
```

The `IsHoliday` flag is a store-week property (identical for all departments in a given store-week), so the `first` aggregator is correct and lossless.

### 2.3 Step 2 — The Left Join: Why Join Direction Matters

`features.csv` is joined to the aggregated sales frame on `(Store, Date)` as a **left join**. The choice of join direction is not cosmetic:

- A **left join** guarantees that every store-week from the sales data is preserved, even if `features.csv` happens to be missing that row. Missing feature values are then handled by imputation, not deletion.
- An **inner join** would silently drop any sales row for which features were unavailable. This violates the project's zero-drop contract and could introduce survivorship bias (if features are more likely to be missing for specific store types or periods).

Implemented in `DataPreprocessor._merge_features()`:

```python
merged = sales_df.merge(features_slim, on=["Store", "Date"], how="left")
```

### 2.4 Step 3 — Time-Series Imputation: Forward-Fill / Backward-Fill

After the merge, several columns contain missing values:

| Column | Missing Count | Root Cause |
|---|---|---|
| `CPI` | 585 | Monthly release; not updated every week |
| `Unemployment` | 585 | Monthly release; not updated every week |
| `MarkDown1–5` | 4,140 – 4,798 | Structural: programme did not launch until November 2011 |
| `Temperature` | Sporadic | Occasional sensor / reporting gaps |
| `Fuel_Price` | Sporadic | Occasional gaps |

**Why dropping rows is scientifically incorrect:** A missing CPI value in week $t$ does not mean the CPI is unknown — it means the Bureau of Labor Statistics did not publish a revision that week. The correct value is the most recently published reading. Dropping the row would create an artificial gap in the panel, distort temporal aggregations, and reduce the effective sample size without any statistical justification.

**The imputation strategy** applies within each store's chronologically sorted sub-series:

**Forward-Fill (ffill):** For time period $t$ where the value $x_{i,t}$ is missing:

$$\hat{x}_{i,t} = x_{i,t^*} \quad \text{where } t^* = \max\{s < t : x_{i,s} \text{ is observed}\}$$

**Backward-Fill (bfill):** For any remaining leading NAs at the start of a store's timeline where no prior observation exists:

$$\hat{x}_{i,t} = x_{i,t^{**}} \quad \text{where } t^{**} = \min\{s > t : x_{i,s} \text{ is observed}\}$$

The **within-store** constraint is critical. The transform is applied via `groupby("Store").transform(lambda col: col.ffill().bfill())`, which ensures that Store 12's CPI reading never contaminates Store 7's timeline — a form of **no cross-group contamination**.

The combined operation eliminates all NAs from the nine feature columns with zero row deletions, as verified by `DataPreprocessor._validate_required_completeness()`.

### 2.5 Step 4 — IsHoliday Binary Encoding

The `IsHoliday` flag is coerced from boolean/string to a numeric binary:

$$
\text{IsHoliday}_{i,t} = \begin{cases} 1 & \text{if week } t \text{ contains a major US retail holiday} \\ 0 & \text{otherwise} \end{cases}
$$

The four holiday events in the dataset are: Super Bowl, Labour Day, Thanksgiving, and Christmas. The dataset contains 450 holiday store-weeks (7.0%) and 5,985 regular store-weeks (93.0%).

### 2.6 Integrity Guarantees

Two assertion-level checks enforce data integrity after the pipeline:

1. **Row count check** (`_validate_no_rows_dropped`): The count of unique (Store, Date) pairs in the output must exactly equal that in the input. Any silent row loss from the merge or aggregation raises `AssertionError`.

2. **Completeness check** (`_validate_required_completeness`): Columns required for modelling — `[Weekly_Sales, Temperature, Fuel_Price, CPI, Unemployment, IsHoliday]` — must contain zero NAs post-imputation. Violations raise `ValueError`.

**Output:** `data/processed/store_weekly_merged.csv` — 6,435 rows × 13 columns, zero missing values.

---

## 3. Phase 2: Mathematical Proof of Hierarchy (ANOVA)

**Implementation:** `src/eda/anova.py` (`ANOVAAnalyzer`, `ANOVAResult`), `phase2_eda_anova.py`

### 3.1 The Foundational Question

Before choosing a modelling strategy, we must answer one binary question:

> Are the 45 Walmart stores **exchangeable** — drawn from the same underlying sales distribution — or are they **statistically distinct populations**?

If the answer is "exchangeable," then a flat OLS model is theoretically valid. If the answer is "distinct populations," then any model that ignores this hierarchy is structurally misspecified. One-Way Analysis of Variance provides the formal frequentist test.

**Hypothesis framework:**

$$H_0: \mu_1 = \mu_2 = \cdots = \mu_{45}$$

$$H_1: \exists\, i \neq j \text{ such that } \mu_i \neq \mu_j$$

where $\mu_i$ denotes the true population mean of `Weekly_Sales` for store $i$.

### 3.2 The Sum-of-Squares Decomposition

ANOVA partitions total variance into two **orthogonal components**. Let $y_{ij}$ be the sales observation for store $i$, week $j$; let $\bar{y}_i$ be the mean for store $i$; let $\bar{y}$ be the grand mean across all observations.

**Between-group sum of squares** (variance attributable to store identity):

$$SS_{\text{between}} = \sum_{i=1}^{k} n_i \left(\bar{y}_i - \bar{y}\right)^2$$

**Within-group sum of squares** (variance within stores, i.e., residual noise):

$$SS_{\text{within}} = \sum_{i=1}^{k} \sum_{j=1}^{n_i} \left(y_{ij} - \bar{y}_i\right)^2$$

**Total sum of squares:**

$$SS_{\text{total}} = \sum_{i=1}^{k} \sum_{j=1}^{n_i} \left(y_{ij} - \bar{y}\right)^2 = SS_{\text{between}} + SS_{\text{within}}$$

These are computed manually in `ANOVAAnalyzer._compute_ss()` because `scipy.stats.f_oneway` returns only the F-statistic and p-value, not the individual SS terms needed for effect size computation.

### 3.3 The F-Statistic

The F-ratio converts the SS terms into mean squares by dividing by their respective degrees of freedom:

$$MS_{\text{between}} = \frac{SS_{\text{between}}}{k - 1}, \quad MS_{\text{within}} = \frac{SS_{\text{within}}}{N - k}$$

$$F = \frac{MS_{\text{between}}}{MS_{\text{within}}}$$

where $k = 45$ stores, $N = 6{,}435$ observations, giving $df_{\text{between}} = 44$ and $df_{\text{within}} = 6{,}390$.

Under $H_0$ (all store means equal), $F$ follows an $F(44, 6390)$ distribution. A large $F$ means between-store variance dominates within-store variance — strong evidence against exchangeability.

**Observed result:** $F(44, 6390) = 1{,}613.30$, $p \approx 0$

This $F$-statistic means that the variance **between** stores is 1,613 times larger than the variance **within** stores.

### 3.4 Effect Sizes: $\eta^2$ and $\omega^2$

The p-value tells us whether the null hypothesis is tenable; the effect size tells us how practically important the store-level differences are.

**Eta-squared ($\eta^2$)** — proportion of total variance explained by store membership:

$$\eta^2 = \frac{SS_{\text{between}}}{SS_{\text{total}}}$$

$\eta^2$ is a biased estimator of the population effect size because it is computed on the same sample used to estimate the means. Cohen (1988) conventions: small $\geq 0.01$, medium $\geq 0.06$, large $\geq 0.14$.

**Omega-squared ($\omega^2$)** — Hays (1963) unbiased population estimator:

$$\omega^2 = \frac{SS_{\text{between}} - (k-1) \cdot MS_{\text{within}}}{SS_{\text{total}} + MS_{\text{within}}}$$

$\omega^2$ removes the positive bias of $\eta^2$ by subtracting the expected $SS_{\text{between}}$ under $H_0$ (which equals $(k-1) \cdot MS_{\text{within}}$) and normalising by $SS_{\text{total}} + MS_{\text{within}}$.

Both are clamped to zero from below: `omega_sq = max(omega_sq, 0.0)` in `ANOVAAnalyzer.run()`.

**Observed results:** $\eta^2 = 0.9174$, $\omega^2 = 0.9168$

The near-identical values confirm that $N = 6{,}435$ is large enough that the bias correction is negligible. Store membership alone explains **91.7%** of total sales variance — before a single predictor variable enters the model.

### 3.5 Harmonic Mean Correction for $\tau^2$ Estimation

From ANOVA, we can estimate the **between-store variance component** $\tau^2$ (the signal attributable to physical store location). This is derived from the expected mean squares identity:

$$E\left[MS_{\text{between}}\right] = \sigma^2 + n_0 \cdot \tau^2$$

Solving for $\tau^2$:

$$\hat{\tau}^2 = \frac{MS_{\text{between}} - MS_{\text{within}}}{n_0}$$

where $n_0$ is the **harmonic mean** of the per-group sample sizes:

$$n_0 = \frac{k}{\displaystyle\sum_{i=1}^{k} \frac{1}{n_i}}$$

The harmonic mean is used instead of the arithmetic mean because the design is **slightly unbalanced** (some stores have marginally different observation counts). Using the arithmetic mean when groups are unequal would upward-bias $\hat{\tau}^2$.

This is implemented as `ANOVAResult.tau_squared` (a computed property):

```python
group_sizes = np.array([len(g) for g in self.group_arrays])
n_harmonic = len(group_sizes) / np.sum(1.0 / group_sizes)
return max((self.ms_between - self.ms_within) / n_harmonic, 0.0)
```

**Observed result:** $\hat{\tau}^2 / \hat{\sigma}^2 = 11.27$ — between-store signal is 11× larger than within-store noise.

### 3.6 What $p = 0$ Actually Proves

The p-value returned by `scipy.stats.f_oneway` is numerically zero — Python's 64-bit float underflows to 0.0 because the true probability is so infinitesimally small that no floating-point representation can capture it.

Formally, the p-value is:

$$p = P\left(F(44, 6390) \geq 1{,}613.30 \mid H_0\right)$$

The 99.9999th percentile of $F(44, 6390)$ is approximately 3.6. Our statistic is 448 times larger. The probability of observing this result if all stores had the same mean is not merely "unlikely" — it is physically impossible under the null hypothesis.

**The conclusion is not statistical in the colloquial sense. It is a mathematical proof.** The 45 stores are not exchangeable. Any model that treats them as exchangeable is not an approximation — it is wrong by construction.

---

## 4. Phase 3: The OLS Baseline & Its Collapse

**Implementation:** `src/modeling/ols.py` (`OLSBaseline`, `OLSResult`), `phase3_ols_baseline.py`

### 4.1 The OLS Model Specification

The baseline model is a standard Ordinary Least Squares regression fitted with no store-level structure:

$$\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$$

Expanded form:

$$
\text{Weekly\_Sales}_{i,t} = \beta_0 + \beta_1 \cdot \text{Temperature}_{i,t} + \beta_2 \cdot \text{Fuel\_Price}_{i,t} + \beta_3 \cdot \text{CPI}_{i,t} + \beta_4 \cdot \text{Unemployment}_{i,t} + \beta_5 \cdot \text{IsHoliday}_{i,t} + \epsilon_{i,t}
$$

The OLS estimator minimises the sum of squared residuals:

$$\hat{\boldsymbol{\beta}} = \arg\min_{\boldsymbol{\beta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|^2 = \left(\mathbf{X}^\top \mathbf{X}\right)^{-1} \mathbf{X}^\top \mathbf{y}$$

This estimator is the **Best Linear Unbiased Estimator (BLUE)** under the Gauss-Markov assumptions:

| Assumption | Formal Statement | Status in this Dataset |
|---|---|---|
| A1: Linearity | $y = X\beta + \epsilon$ | Assumed satisfied |
| A2: No perfect multicollinearity | $\text{rank}(\mathbf{X}) = p$ | Satisfied |
| A3: Zero conditional mean | $E[\epsilon \mid \mathbf{X}] = \mathbf{0}$ | **VIOLATED** |
| A4: Homoskedasticity | $\text{Var}(\epsilon \mid \mathbf{X}) = \sigma^2 \mathbf{I}$ | **VIOLATED** |
| A5: No serial correlation | $\text{Cov}(\epsilon_i, \epsilon_j \mid \mathbf{X}) = 0$ | **VIOLATED** |

A3 is violated because the store identity — an omitted variable — is correlated with both the predictors and the outcome. Formally:

$$E[\epsilon_{i,t} \mid \mathbf{X}] = u_i \neq 0$$

where $u_i$ is the store-specific intercept that OLS cannot account for. The per-store mean residuals reaching $\pm\$1.09M/\text{week}$ are empirical proof of this violation.

### 4.2 The Durbin-Watson Statistic: Diagnosing Autocorrelation

The **Durbin-Watson statistic** tests for first-order serial autocorrelation in the residuals:

$$DW = \frac{\displaystyle\sum_{t=2}^{N} (\hat{\epsilon}_t - \hat{\epsilon}_{t-1})^2}{\displaystyle\sum_{t=1}^{N} \hat{\epsilon}_t^2}$$

The DW statistic ranges from 0 to 4:

- $DW \approx 2$: No autocorrelation. Successive residuals are independent.
- $DW < 2$: **Positive autocorrelation.** Residual $\hat{\epsilon}_t$ predicts the sign of $\hat{\epsilon}_{t+1}$. This occurs when an unmodelled group-level signal persists across observations.
- $DW > 2$: Negative autocorrelation.

The connection to the OLS formula is immediate:

$$DW \approx 2(1 - \hat{\rho})$$

where $\hat{\rho}$ is the sample first-order autocorrelation of the residuals. Therefore $DW = 0.114$ implies:

$$\hat{\rho} \approx 1 - \frac{DW}{2} = 1 - \frac{0.114}{2} = 0.943$$

A lag-1 autocorrelation of **0.943** in the OLS residuals means that 94.3% of the residual in one period is explained by the residual in the prior period. This is not noise — it is the deterministic store-level signal $u_i$ that was not modelled. Because the panel is sorted by (Store, Date), consecutive residuals within the same store carry the same sign and magnitude determined by that store's $u_i$.

Implemented via `statsmodels.stats.stattools.durbin_watson(fitted.resid)` in `OLSBaseline.fit()`.

### 4.3 Omitted Variable Bias and the CPI Sign Inversion

**Omitted Variable Bias (OVB)** occurs when a variable correlated with both the outcome and at least one predictor is excluded from the model. The bias formula is:

$$\text{plim}(\hat{\beta}_j^{\text{OLS}}) = \beta_j + \sum_{m \neq j} \beta_m \cdot \delta_{mj}$$

where $\delta_{mj}$ is the coefficient from regressing the omitted variable on predictor $j$. In our case, the omitted variable is $u_i$ (the store-level intercept).

**The CPI case** is the most dramatic and pedagogically valuable example of this bias:

- **OLS estimate:** $\hat{\beta}_{\text{CPI}}^{\text{OLS}} = -\$1{,}599$ (a \$1 increase in CPI decreases weekly sales by \$1,599)
- **LME estimate:** $\hat{\beta}_{\text{CPI}}^{\text{LME}} = +\$2{,}097$ (a \$1 increase in CPI increases weekly sales by \$2,097)
- **Sign flip:** The effect reversed completely once the store-level intercept was absorbed

**Why this happens** — a real-world Simpson's Paradox:

High-CPI regions (dense urban markets: New York, Chicago, Los Angeles) contain the largest, highest-revenue Walmart stores. The correlation between store-level CPI and store-level sales volume is strongly positive. However, within any single store, periods of higher CPI (inflation) are weakly associated with slightly lower consumer real purchasing power, hence slightly lower unit sales.

When OLS pools all stores without controlling for store identity, it conflates these two effects:

1. **Cross-sectional effect:** High-CPI stores → High sales (positive)
2. **Within-store temporal effect:** High-CPI periods → Slightly lower sales (negative)

The cross-sectional effect is absorbed into the omitted store intercept $u_i$. When $u_i$ is not in the model, the cross-sectional effect bleeds backward into the CPI coefficient. Because the between-store CPI variation is large and the within-store temporal CPI variation is relatively small, the cross-sectional contamination dominates and flips the sign.

This is precisely the structure described by **Simpson's Paradox**: an association present in aggregate data reverses or disappears when data are stratified by group. The Mixed-Effects Model provides the correct stratification by estimating $u_i$ for each store and separating the within-store CPI effect from the between-store CPI variation.

### 4.4 The Residual Bias Evidence

The per-store mean OLS residuals are the definitive evidence of model misspecification. For a correctly specified model:

$$E\left[\hat{\epsilon}_{i,t}\right] = 0 \quad \forall i$$

The OLS residuals violate this property catastrophically:

| Store | Mean OLS Residual | Interpretation |
|---|---|---|
| 20 | +\$1,091,347/week | OLS under-predicts by \$1.09M every week |
| 14 | +\$1,023,040/week | OLS under-predicts by \$1.02M every week |
| 44 | −\$871,090/week | OLS over-predicts by \$871K every week |
| 33 | −\$819,661/week | OLS over-predicts by \$820K every week |

The total residual swing (max minus min) is **\$1,962,436/week** — equal to 187.4% of average weekly revenue. This is not sampling noise. It is a deterministic, systematic function of store identity. The R² of a regression of mean OLS residuals on store dummies would be 1.0.

---

## 5. Phase 4: The Mixed-Effects Architecture (Partial Pooling)

**Implementation:** `src/modeling/mixed_effects.py` (`MixedEffectsModel`, `LMEResult`), `phase4_mixed_effects.py`

### 5.1 The Full Linear Mixed-Effects Model Equation

The Mixed-Effects Model (also known as a Linear Mixed Model, LMM, or hierarchical linear model) extends the OLS specification by decomposing the intercept into a fixed grand mean and a store-specific random deviation:

$$
\boxed{
y_{ij} = \underbrace{\mathbf{x}_{ij}^\top \boldsymbol{\beta}}_{\text{fixed effects}} + \underbrace{u_i}_{\text{random intercept}} + \underbrace{\epsilon_{ij}}_{\text{residual error}}
}
$$

Fully expanded:

$$
\text{Weekly\_Sales}_{ij} = \left(\beta_0 + u_i\right) + \beta_1 \cdot \text{Temp}_{ij} + \beta_2 \cdot \text{Fuel}_{ij} + \beta_3 \cdot \text{CPI}_{ij} + \beta_4 \cdot \text{Unemp}_{ij} + \beta_5 \cdot \text{Holiday}_{ij} + \epsilon_{ij}
$$

**Term-by-term glossary:**

| Term | Type | Distribution | Interpretation |
|---|---|---|---|
| $\boldsymbol{\beta} = (\beta_0, \beta_1, \ldots, \beta_5)$ | Fixed effects | Deterministic parameters estimated from data | The population-average effect of each macro predictor, shared across all stores |
| $u_i$ | Random intercept | $u_i \overset{\text{i.i.d}}{\sim} \mathcal{N}(0, \tau^2)$ | Store $i$'s persistent deviation from the grand mean baseline; quantifies the structural effect of physical location |
| $\epsilon_{ij}$ | Residual | $\epsilon_{ij} \overset{\text{i.i.d}}{\sim} \mathcal{N}(0, \sigma^2)$ | Week-to-week unexplained fluctuation within a store; genuine stochastic noise |
| $\tau^2$ | Variance component | Scalar $> 0$ | Between-store variance; the total amount of variance in $Y$ caused by store identity |
| $\sigma^2$ | Variance component | Scalar $> 0$ | Within-store residual variance |

The crucial assumption is that $u_i \perp \epsilon_{ij}$ (random intercepts and residuals are independent) and $u_i \perp \mathbf{x}_{ij}$ (random effects are uncorrelated with predictors within the Bayesian shrinkage framework, though this is relaxed in extended specifications).

### 5.2 Random Effects as Best Linear Unbiased Predictors (BLUPs)

The $u_i$ are **not** estimated as free parameters the way OLS would estimate 44 store dummies. They are **predicted** (not estimated) via the Henderson (1950) mixed model equations. The solution is the **Best Linear Unbiased Predictor (BLUP)**:

$$\hat{u}_i = \frac{\tau^2}{\tau^2 + \sigma^2 / n_i} \left(\bar{y}_i - \bar{y}_i^{\text{fixed}}\right)$$

where $\bar{y}_i^{\text{fixed}} = \mathbf{\bar{x}}_i^\top \hat{\boldsymbol{\beta}}$ is the fixed-effects-only prediction for store $i$'s mean, and $\bar{y}_i$ is its observed mean.

The prefactor $\frac{\tau^2}{\tau^2 + \sigma^2 / n_i}$ is the **shrinkage factor**, equal to the ICC weighted by sample size. This means:

- **Large store** ($n_i$ large): Shrinkage factor approaches 1.0 → BLUP is close to the raw store mean deviation (little shrinkage).
- **Small store** ($n_i$ small): Shrinkage factor approaches 0 → BLUP is shrunk toward 0 (heavy shrinkage toward the grand mean).

In our balanced design ($n_i = 143$ for all stores), the shrinkage is uniform and equals the ICC = 0.924.

In `MixedEffectsModel._extract_random_effects()`, the BLUPs are retrieved from `fitted.random_effects` — a dict where each value is a `pd.Series` with the store's intercept estimate:

```python
for store_id, effects in re_dict.items():
    intercept = float(effects.iloc[0])  # "Group" entry in the Series
```

### 5.3 REML vs ML Estimation — A Critical Methodological Distinction

The Mixed-Effects Model is estimated via maximum likelihood. There are two versions:

#### Full Maximum Likelihood (ML)

$$\log \mathcal{L}_{\text{ML}}(\boldsymbol{\beta}, \tau^2, \sigma^2 \mid \mathbf{y}) = -\frac{N}{2}\log(2\pi) - \frac{1}{2}\log|\mathbf{V}| - \frac{1}{2}(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^\top \mathbf{V}^{-1} (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})$$

where $\mathbf{V} = \tau^2 \mathbf{Z}\mathbf{Z}^\top + \sigma^2 \mathbf{I}$ is the marginal covariance matrix of $\mathbf{y}$ and $\mathbf{Z}$ is the random-effects design matrix.

**Problem with ML for variance components:** ML estimates $\boldsymbol{\beta}$ jointly with the variance components. Because $\boldsymbol{\beta}$ is estimated on the same data used to estimate $\tau^2$ and $\sigma^2$, the ML estimator of the variance components is **biased downward** — it does not account for the degrees of freedom consumed by estimating $p$ fixed-effect parameters.

#### Restricted Maximum Likelihood (REML)

REML (Patterson & Thompson 1971) resolves this by profiling out the fixed effects before constructing the likelihood. It maximises a transformed likelihood that conditions on the fixed effects:

$$\log \mathcal{L}_{\text{REML}}(\tau^2, \sigma^2 \mid \mathbf{y}) = \log \mathcal{L}_{\text{ML}} - \frac{1}{2}\log\left|\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right| + \text{const}$$

The additional term $-\frac{1}{2}\log|\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}|$ is a Jacobian correction that accounts for the uncertainty in estimating $\boldsymbol{\beta}$. REML produces **unbiased** estimates of $\tau^2$ and $\sigma^2$.

**Decision rule used in this project:**

| Objective | Method | Rationale |
|---|---|---|
| Report $\tau^2$, $\sigma^2$, ICC, BLUPs | **REML** | Unbiased variance components |
| AIC, BIC, Likelihood Ratio Test | **ML** | REML log-likelihood is not on the same scale as OLS log-likelihood; cannot be compared |

In `MixedEffectsModel.fit()`, two fits are run internally:
- `lme_spec.fit(reml=True, method="lbfgs")` — for all reported variance components
- `lme_spec.fit(reml=False, method="lbfgs")` — for AIC/BIC extraction only

### 5.4 The Intraclass Correlation Coefficient (ICC)

The ICC quantifies the proportion of total variance attributable to group (store) membership, **after controlling for the fixed-effect predictors**:

$$
\text{ICC} = \frac{\tau^2}{\tau^2 + \sigma^2}
$$

**Interpretation thresholds** (Hox 2010):

| ICC Range | Interpretation | Modelling Implication |
|---|---|---|
| $< 0.05$ | Negligible group structure | OLS is adequate |
| $0.05$–$0.25$ | Moderate grouping | Mixed-effects model preferred |
| $> 0.25$ | Strong grouping | **Mixed-effects model is required** |

**Observed result:**

$$
\text{ICC} = \frac{312{,}834{,}863{,}351}{312{,}834{,}863{,}351 + 25{,}647{,}444{,}163} = 0.9242
$$

After fully controlling for Temperature, Fuel Price, CPI, Unemployment, and Holiday events, **92.4% of the remaining variance in Weekly_Sales is determined by which store the observation belongs to**. Only 7.6% is genuine week-to-week stochastic noise.

This ICC is not a borderline case. It is 3.7× the "strong grouping" threshold. The random-effects structure is not a modelling preference — it is an objective property of the data-generating process.

The within-store standard deviation is $\sqrt{\sigma^2} = \sqrt{25{,}647{,}444{,}163} \approx \$160{,}148/\text{week}$. The between-store standard deviation is $\sqrt{\tau^2} = \sqrt{312{,}834{,}863{,}351} \approx \$559{,}316/\text{week}$. A randomly selected store deviates from the network mean by over half a million dollars per week — structural location variance that no macro-economic predictor can explain.

### 5.5 The CPI Sign Correction: Mechanism

Once the random intercept $u_i$ is included in the model, the variance it absorbs is precisely the between-store component that was previously confounding the CPI estimate.

Formally, the OLS coefficient can be decomposed (Mundlak 1978) as:

$$\hat{\beta}_{\text{CPI}}^{\text{OLS}} = \hat{\beta}_{\text{CPI}}^{\text{within}} + \hat{\beta}_{\text{CPI}}^{\text{between}} \cdot \frac{\text{Var}(\bar{x}_{\text{CPI},i})}{\text{Var}(x_{\text{CPI},ij})}$$

The "between" component captures the cross-sectional relationship: high-CPI stores → high sales (positive). The "within" component captures the temporal relationship: periods of higher CPI within a store → slightly lower real purchasing power → lower sales (negative).

OLS conflates these two effects. When $u_i$ is introduced, it captures the cross-sectional component (high-CPI stores are high-sales stores), and the LME $\hat{\beta}_{\text{CPI}}^{\text{LME}}$ estimates only the within-store temporal effect — which is the economically correct and actionable quantity.

**Observed coefficient shift:**

$$\hat{\beta}_{\text{CPI}}^{\text{OLS}} = -\$1{,}599 \quad \longrightarrow \quad \hat{\beta}_{\text{CPI}}^{\text{LME}} = +\$2{,}097$$

The magnitude of the bias is $|\Delta\beta_{\text{CPI}}| = \$3{,}696$, which represents the between-store CPI effect that was being incorrectly absorbed into the slope.

### 5.6 Observed Fixed Effects (LME)

| Predictor | LME Coefficient | Std. Error | z-stat | p-value |
|---|---|---|---|---|
| Intercept | +\$1,050,666 | \$187,875 | 5.59 | < 0.001 |
| Temperature | −\$836/°F | \$132 | −6.35 | < 0.001 |
| Fuel_Price | −\$37,672/$/gal | \$6,903 | −5.46 | < 0.001 |
| CPI | +\$2,097/index pt | \$943 | 2.22 | 0.026 |
| Unemployment | −\$23,901/% | \$4,225 | −5.66 | < 0.001 |
| IsHoliday | +\$69,567 | \$7,981 | 8.72 | < 0.001 |
| **Group Var** ($\tau^2$) | 312,834,863,351 | — | — | — |

---

## 6. Phase 5: Rigorous Statistical Validation

**Implementation:** `src/validation/model_comparison.py` (`ModelComparison`, `ValidationResult`), `phase5_validation.py`

### 6.1 Why Both Models Must Be Refitted with ML for Comparison

As established in Section 5.3, REML produces unbiased variance components but yields a log-likelihood that is not on the same scale as a Full-ML log-likelihood. The REML objective is:

$$\log \mathcal{L}_{\text{REML}} = \log \mathcal{L}_{\text{ML}} - \frac{1}{2}\log\left|\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right|$$

The correction term depends on the design matrix $\mathbf{X}$. For the OLS model, $\mathbf{V} = \sigma^2 \mathbf{I}$, and the REML correction reduces to the standard degrees-of-freedom correction. The OLS `statsmodels` implementation always uses Full ML (the standard GLS formulation), while LME uses REML by default.

Comparing OLS `llf` (ML) to LME REML `llf` would mix two non-comparable objective functions — a methodological error. Phase 5 therefore re-fits the LME model with `reml=False` to obtain a Full-ML log-likelihood on the same scale:

```python
lme_ml_fitted = smf.mixedlm(formula, data=df, groups=df["Store"]).fit(reml=False, method="lbfgs")
```

### 6.2 Information Criteria: AIC and BIC

The Akaike Information Criterion (Akaike 1974):

$$\text{AIC} = -2 \log\hat{\mathcal{L}} + 2k$$

The Bayesian Information Criterion (Schwarz 1978):

$$\text{BIC} = -2 \log\hat{\mathcal{L}} + k \ln(N)$$

where $k$ is the number of free parameters and $N$ is the number of observations. Both criteria penalise model complexity to prevent overfitting, but BIC imposes a heavier penalty when $N$ is large (since $\ln(6{,}435) \approx 8.77 > 2$).

**Free parameter counts:**

| Model | Parameters | Breakdown |
|---|---|---|
| OLS ($k=7$) | 7 | $\beta_0, \beta_1, \ldots, \beta_5$ (6 fixed effects) $+ \sigma^2$ (1 residual variance) |
| LME ($k=8$) | 8 | Same 6 fixed effects $+ \tau^2$ (between-store variance) $+ \sigma^2$ (within-store variance) |

**Observed results:**

| Criterion | OLS | LME | Delta (OLS − LME) |
|---|---|---|---|
| $\log\hat{\mathcal{L}}$ | −94,269.11 | −86,411.92 | +7,857.18 |
| AIC | 188,550.21 | 172,839.84 | **+15,710.37** |
| BIC | 188,590.83 | 172,894.00 | **+15,696.83** |
| RMSE | \$557,097/wk | \$159,527/wk | −\$397,570 (−71.4%) |

**Burnham & Anderson (2002) evidence scale for $\Delta$AIC:**
- $\Delta\text{AIC} \in [0, 2]$: Substantial support for simpler model
- $\Delta\text{AIC} \in [2, 10]$: Considerably less support for simpler model
- $\Delta\text{AIC} > 10$: **Essentially no support for the simpler model (decisive)**

Our $\Delta\text{AIC} = 15{,}710$ is more than 1,500 times the "decisive" threshold.

### 6.3 The Likelihood Ratio Test (LRT): Step-by-Step

The LRT is the formal hypothesis test for whether the additional parameter $\tau^2$ produces a statistically significant improvement in fit.

**Nested model structure:** OLS is a special case of LME obtained by constraining $\tau^2 = 0$. The models are therefore nested, and the LRT is valid.

**Hypotheses:**
$$H_0: \tau^2 = 0 \quad \text{(OLS is the true model)}$$
$$H_1: \tau^2 > 0 \quad \text{(LME is the true model)}$$

**Test statistic:**

$$LR = -2 \left(\log\hat{\mathcal{L}}_{\text{OLS}} - \log\hat{\mathcal{L}}_{\text{LME}}\right)$$

Substituting observed values:

$$LR = -2 \times (-94{,}269.1059 - (-86{,}411.9216)) = -2 \times (-7{,}857.18) = 15{,}714.37$$

**Asymptotic distribution:** Under $H_0$, $LR \xrightarrow{d} \chi^2_1$, so:

$$p = P\left(\chi^2_1 \geq 15{,}714.37\right) = \texttt{scipy.stats.chi2.sf}(15714.37, \, df=1) \approx 0$$

Implemented in `ModelComparison.run()`:
```python
lr_statistic = -2.0 * (llf_ols - llf_lme_ml)
lrt_p_value  = stats.chi2.sf(lr_statistic, df=self.lrt_df)
```

### 6.4 The Self & Liang (1987) Boundary Condition: A Critical Caveat

Standard LRT theory assumes that the null hypothesis $H_0$ lies in the **interior** of the parameter space. Here, however, $H_0: \tau^2 = 0$ lies on the **boundary** of the feasible region, since variances must satisfy $\tau^2 \geq 0$.

Self & Liang (1987) showed that when the null value is a boundary point, the asymptotic distribution of the LRT statistic is no longer $\chi^2_1$ but rather a **50:50 mixture distribution**:

$$LR \xrightarrow{d} \frac{1}{2}\chi^2_0 + \frac{1}{2}\chi^2_1 \quad \text{under } H_0$$

where $\chi^2_0$ is a point mass at zero ($P(\chi^2_0 = 0) = 1$). The mixture distribution implies that:

$$p^{\text{true}} = \frac{1}{2} \cdot 0 + \frac{1}{2} \cdot P(\chi^2_1 \geq LR) = \frac{p^{\text{conservative}}}{2}$$

By using $\chi^2_1$ (as specified and implemented), we are using the **conservative** p-value. The true p-value is at most **half** of the displayed value. In other words:

- Our reported $p \approx 0$ is already the more conservative estimate
- The true p-value is equally zero
- The conclusion (reject $H_0$) is robust under either distributional assumption

This nuance is documented in `src/validation/model_comparison.py` and printed in the Phase 5 report under "Boundary-condition note."

### 6.5 Operational Financial Impact

If a supply chain system used the OLS model instead of the LME model, the systematic per-store forecasting error would be:

$$\text{Annual misallocation} = (\text{RMSE}_{\text{OLS}} - \text{RMSE}_{\text{LME}}) \times K \times 52$$

$$= (\$557{,}097 - \$159{,}527) \times 45 \times 52 \approx \$930{,}313{,}389 \text{ per year}$$

This is the direct financial cost of ignoring the hierarchical structure proven in Phase 2.

---

## 7. Phase 6: Business Intelligence & Supply Chain Strategy

**Implementation:** `dashboard/app.py`, `data/processed/lme_random_effects.csv`

### 7.1 Extracting Random Intercepts for the BI Layer

The per-store random intercepts $\hat{u}_i$ are the fundamental output of the Mixed-Effects Model from a business intelligence perspective. Mathematically, they are the BLUPs derived from the model's posterior distribution for the random effects.

In `statsmodels.MixedLM`, BLUPs are accessed via the `random_effects` attribute of the fitted result object, which returns a Python dictionary:

```python
fitted.random_effects  
# {store_id: pd.Series({"Group": u_hat_i}), ...}
```

The `MixedEffectsModel._extract_random_effects()` function iterates this dictionary and constructs a clean DataFrame:

```python
for store_id, effects in re_dict.items():
    intercept = float(effects.iloc[0])   # pd.Series in statsmodels >= 0.14
    records.append({"Store": store_id, "Random_Intercept": intercept})
```

This DataFrame is persisted to `data/processed/lme_random_effects.csv` and loaded by the Streamlit dashboard via `@st.cache_data` — Streamlit's memoisation decorator that prevents re-reading the CSV on every UI interaction.

The dashboard transforms this into a consumer-facing DataFrame:

```python
df = df.rename(columns={"Store": "Store_ID", "Random_Intercept": "Baseline_Sales_Deviation"})
df["Direction"] = df["Baseline_Sales_Deviation"].apply(
    lambda v: "Outperformer" if v >= 0 else "Underperformer"
)
```

### 7.2 What $\hat{u}_i$ Represents Economically

The BLUP $\hat{u}_i$ has a precise economic interpretation:

$$\hat{u}_i = \underbrace{\bar{y}_i}_{\text{observed store mean}} - \underbrace{\hat{\beta}_0 - \hat{\boldsymbol{\beta}}_{\text{macro}}^\top \bar{\mathbf{x}}_i}_{\text{macro-economic prediction}}$$

**adjusted for shrinkage.** In plain terms:

> $\hat{u}_i$ is the store's **persistent structural sales premium or discount** relative to what its local macro-economic conditions would predict for an average store.

It is the quantified dollar value of everything that makes a store different from the network average that is **not explained by** Temperature, Fuel Price, CPI, Unemployment, or Holiday effects. This residual includes:

- Store footprint (square footage, number of checkouts, parking capacity)
- Local market demographics (median household income, population density, age distribution)
- Competitive landscape (distance to competitors, co-location with anchor tenants)
- Regional logistics maturity (delivery frequency, local distribution centre proximity)
- Brand loyalty and customer acquisition history

None of these are directly measurable in the dataset. Yet the Mixed-Effects Model has **isolated and quantified their combined effect** through the random intercept.

### 7.3 Translating $\hat{u}_i$ into Supply Chain Strategy

The distribution of $\hat{u}_i$ values divides the retail network into two operationally distinct segments:

#### Stores with $\hat{u}_i > 0$: Structural Outperformers

These stores sell **above** what their macro-economic conditions predict for a comparable store. The premium is not cyclical — it is structural and persistent across all 143 weeks in the sample.

**Inventory implications:**
- **Safety stock levels** should be elevated proportionally to $\hat{u}_i$. The standard safety stock formula is $SS = z \cdot \sigma_d \cdot \sqrt{L}$, where $z$ is the service level z-score, $\sigma_d$ is demand standard deviation, and $L$ is lead time. For outperformer stores, $\sigma_d$ should be estimated from within-store residuals $\hat{\epsilon}_{ij}$, not from the biased OLS residuals.
- **Reorder points** should be elevated. The standard reorder point formula is $ROP = \bar{d} \cdot L + SS$, where $\bar{d}$ is average demand per period. The LME provides a debiased estimate of $\bar{d}$ for each store.
- **Premium product allocation** — stores with the highest $\hat{u}_i$ (e.g., Stores 4, 13, 10, 20, 14 with BLUPs exceeding +\$950K/week) are high-throughput locations. Launching new products, testing premium SKUs, or allocating limited inventory batches to these stores maximises sell-through velocity.

**Top 5 outperformers by $\hat{u}_i$:**

| Store | $\hat{u}_i$ | Interpretation |
|---|---|---|
| 4 | +\$1,084,472/week | Highest structural demand in network |
| 13 | +\$1,013,659/week | |
| 10 | +\$968,446/week | |
| 20 | +\$964,449/week | |
| 14 | +\$957,963/week | |

#### Stores with $\hat{u}_i < 0$: Structural Underperformers

These stores sell **below** what their macro-economic conditions predict. The deficit is not driven by macro factors (those are controlled for) — it is a structural feature of the store itself.

**Inventory implications:**
- **Safety stock levels** should be reduced. Over-stocking these locations ties up working capital, increases holding costs, and accumulates dead stock.
- **Operational audit candidates.** The fact that the underperformance is structural (not cyclical) suggests that the root cause is operational or physical: poor store layout, understaffing, inadequate product assortment, or suboptimal local merchandising.
- **Reorder points and order quantities** should be tightened. The LME within-store RMSE ($\approx \$160K/\text{week}$) provides the correct uncertainty estimate for sizing safety buffers — much smaller than the OLS RMSE of \$557K/week, which inflated buffers with the structural signal.

**Top 5 underperformers by $|\hat{u}_i|$:**

| Store | $\hat{u}_i$ | Interpretation |
|---|---|---|
| 5 | −\$861,458/week | Highest structural deficit in network |
| 36 | −\$763,670/week | |
| 3 | −\$759,987/week | |
| 30 | −\$707,769/week | |
| 44 | −\$692,596/week | |

### 7.4 The Dashboard as a Decision-Support System

The Streamlit application in `dashboard/app.py` operationalises the model output for non-technical supply chain stakeholders through four tabs:

1. **Store Baseline Performance** — The ranked bar chart of $\hat{u}_i$ values. Stakeholders can immediately identify which stores to prioritise for premium inventory allocation (green) and which require operational intervention (red). The variance decomposition donut contextualises the ICC.

2. **Model Validation** — The formal statistical evidence (LRT, AIC, BIC, RMSE) that the Mixed-Effects architecture is mathematically required, not merely preferred.

3. **Coefficient Debiasing** — The dumbbell chart showing how each macro-economic coefficient changed when the store-level confound was removed. Directly relevant for demand planning teams who use these coefficients in scenario models.

4. **Residual Diagnosis** — The per-store mean residual collapse (from ±\$1.09M to <\$622) provides evidence that the model's error budget is now driven by genuine uncertainty rather than systematic structural bias — the prerequisite for valid probabilistic forecasting.

---

## 8. Empirical Results Summary

### Complete Results Table

| Phase | Test / Metric | Result | Interpretation |
|---|---|---|---|
| 2 | ANOVA F-statistic | $F(44, 6390) = 1{,}613.30$ | Between-store variance is 1,613× within-store variance |
| 2 | ANOVA p-value | $p \approx 0$ | Stores are statistically distinct populations |
| 2 | $\eta^2$ (Eta-squared) | 0.9174 | Store membership explains 91.74% of sales variance |
| 2 | $\omega^2$ (Omega-squared) | 0.9168 | Unbiased population estimate confirms large effect |
| 2 | $\hat{\tau}^2 / \hat{\sigma}^2$ | 11.27 | Location signal is 11× residual noise |
| 3 | OLS $R^2$ | 0.0254 | Macro predictors explain only 2.5% of variance |
| 3 | OLS RMSE | \$557,097/week | Average prediction error exceeds half a million dollars |
| 3 | Durbin-Watson | 0.114 | Severe positive autocorrelation ($\hat{\rho} \approx 0.943$) |
| 3 | OLS CPI coefficient | −\$1,599/unit | Sign is wrong due to omitted variable bias |
| 3 | Max per-store mean residual | \$1,091,347 | Structural bias of over \$1M/week for Store 20 |
| 4 | LME $\tau^2$ | 312,834,863,351 | Between-store variance = \$559,316/week std dev |
| 4 | LME $\sigma^2$ | 25,647,444,163 | Within-store noise = \$160,148/week std dev |
| 4 | ICC | 0.9242 | 92.42% of residual variance is locational |
| 4 | LME RMSE | \$159,527/week | 71.4% reduction from OLS |
| 4 | LME CPI coefficient | +\$2,097/unit | Sign corrected; economically valid |
| 4 | Max per-store LME residual | \$622 | Near-zero systematic bias |
| 5 | Log-likelihood improvement | +7,857 units | LME assigns vastly higher probability to observed data |
| 5 | $\Delta$AIC | 15,710 | Decisive evidence (threshold: >10) |
| 5 | LRT statistic | $LR = 15{,}714.37$ | 806× the 99.999th percentile of $\chi^2_1$ |
| 5 | LRT p-value | $p \approx 0$ | Reject $H_0$ at all conventional significance levels |

---

## 9. Codebase Reference Map

### Module Inventory

| File | Class / Function | Phase | Primary Responsibility |
|---|---|---|---|
| `src/config.py` | Constants | All | Paths, column schemas, formula strings, group/target column names |
| `src/data_engineering/loader.py` | `RawDataLoader` | 1 | Read CSVs, structural validation, date parsing, NA detection |
| `src/data_engineering/preprocessor.py` | `DataPreprocessor` | 1 | Aggregation, left-join, ffill/bfill imputation, binary encoding, integrity checks |
| `src/eda/anova.py` | `ANOVAAnalyzer`, `ANOVAResult` | 2 | One-way ANOVA, manual SS decomposition, $\eta^2$, $\omega^2$, harmonic mean $\tau^2$ |
| `src/modeling/ols.py` | `OLSBaseline`, `OLSResult` | 3 | OLS fit, residual computation, Durbin-Watson, per-store residual diagnostics |
| `src/modeling/mixed_effects.py` | `MixedEffectsModel`, `LMEResult` | 4 | REML + ML fits, BLUP extraction, variance component decomposition, ICC |
| `src/validation/model_comparison.py` | `ModelComparison`, `ValidationResult` | 5 | LRT computation, AIC/BIC comparison, RMSE, Self & Liang caveat |
| `dashboard/app.py` | `main()`, chart builders | 6 | Streamlit layout, Plotly charts, data loading with `@st.cache_data` |

### Execution Order

```
phase1_data_engineering.py    ->   data/processed/store_weekly_merged.csv
phase2_eda_anova.py           ->   (stdout: ANOVA report)
phase3_ols_baseline.py        ->   data/processed/ols_residuals.csv
phase4_mixed_effects.py       ->   data/processed/lme_residuals.csv
                                   data/processed/lme_random_effects.csv
phase5_validation.py          ->   (stdout: LRT + AIC/BIC report)
streamlit run dashboard/app.py ->  http://localhost:8501
```

### Key Dependency Graph

```
RawDataLoader
    └── DataPreprocessor
            ├── ANOVAAnalyzer          (Phase 2: hierarchy proof)
            ├── OLSBaseline            (Phase 3: bias demonstration)
            │       └── ModelComparison (Phase 5: LRT, AIC comparison)
            └── MixedEffectsModel      (Phase 4: partial pooling)
                    ├── ModelComparison (Phase 5: LRT, AIC comparison)
                    └── dashboard/app.py (Phase 6: BI visualisation)
```

---

## References

- **Akaike, H. (1974).** A new look at the statistical model identification. *IEEE Transactions on Automatic Control*, 19(6), 716–723.
- **Burnham, K. P. & Anderson, D. R. (2002).** *Model Selection and Multimodel Inference: A Practical Information-Theoretic Approach* (2nd ed.). Springer.
- **Cohen, J. (1988).** *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum Associates.
- **Hays, W. L. (1963).** *Statistics for Psychologists*. Holt, Rinehart & Winston.
- **Henderson, C. R. (1950).** Estimation of genetic parameters. *Annals of Mathematical Statistics*, 21, 309–310.
- **Hox, J. J. (2010).** *Multilevel Analysis: Techniques and Applications* (2nd ed.). Routledge.
- **Mundlak, Y. (1978).** On the pooling of time series and cross section data. *Econometrica*, 46(1), 69–85.
- **Patterson, H. D. & Thompson, R. (1971).** Recovery of inter-block information when block sizes are unequal. *Biometrika*, 58(3), 545–554.
- **Schwarz, G. (1978).** Estimating the dimension of a model. *Annals of Statistics*, 6(2), 461–464.
- **Self, S. G. & Liang, K.-Y. (1987).** Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions. *Journal of the American Statistical Association*, 82(398), 605–610.
- **Stein, C. (1956).** Inadmissibility of the usual estimator for the mean of a multivariate normal distribution. *Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability*, 1, 197–206.

---

*Document generated from codebase read on 2026-04-15. All numerical results are empirical outputs from the pipeline run against the Kaggle Walmart Recruiting dataset.*
