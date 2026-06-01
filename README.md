# Empirical Analysis Code Documentation

## Project Overview

This notebook implements the empirical analysis for the undergraduate thesis **“The Impact of ESG Ratings on Corporate Debt Financing Costs: Evidence from Chinese A-share Listed Companies.”** The code constructs a firm-year panel dataset, merges financial statements with ESG rating data and firm-level characteristics, and estimates the relationship between ESG ratings, ESG rating disagreement, and corporate debt financing costs.

The empirical workflow includes data cleaning, variable construction, descriptive statistics, two-way fixed-effects regressions, mediation tests, robustness checks, heterogeneity analyses, instrumental-variable regressions, and Oster-type omitted-variable sensitivity analysis.

## Main Research Question

The core question examined by the code is whether higher ESG ratings reduce firms’ debt financing costs, and whether this effect varies across firm characteristics, institutional environments, pollution intensity, financing constraints, ownership type, and rating disagreement levels.

The baseline empirical specification is:

```text
Cost_it = β ESG_HZ_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
```

where `Cost_it` is the debt financing cost of firm `i` in year `t`, `ESG_HZ_it` is the Huazheng ESG rating score, and `Controls_it` includes firm size, leverage, profitability, cash flow, asset tangibility, revenue growth, and firm age.

A parallel baseline model uses ESG rating disagreement as the key explanatory variable:

```text
Cost_it = β Disagreement_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
```

## Required Python Packages

The notebook mainly relies on the following packages:

```python
import pandas as pd
import numpy as np
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects
from linearmodels.iv import IV2SLS
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
from collections import OrderedDict
```

Additional packages are used for Bootstrap mediation tests:

```python
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
```

The Excel output files require `openpyxl`.

## Data Sources Used in the Notebook

The notebook reads multiple raw Excel files and merges them into a unified firm-year panel dataset. The main data sources are summarized below.

| Data source | Purpose in the notebook |
|---|---|
| Balance sheet | Constructs assets, liabilities, fixed assets, and retained earnings variables. |
| Income statement | Provides revenue, profit, and net profit variables. |
| Cash flow statement | Provides operating cash flow. |
| Huazheng ESG rating data | Main ESG rating variable, `ESG_HZ`. |
| SynTao Green Finance ESG rating data | Alternative ESG rating source used to construct ESG rating disagreement. |
| Debt financing cost data | Provides `Cost2`, renamed as `Cost`. |
| Industry code data | Used for industry classification, heavy-polluting industry identification, and industry-year IV construction. |
| SA index data | Used to measure financing constraints through `SA_adj`. |
| Merton distance-to-default data | Used to measure default risk through `MertonDD`. |
| Company province data | Used to merge province-level marketization and green finance variables. |
| Marketization index data | Used to construct `market`, `market_c`, and `HighMarket`. |
| Ownership nature data | Used to construct the state-owned enterprise dummy variable `SOE`. |
| Provincial green finance index data | Used to construct the green-credit-based instrumental variable. |

## Data Construction Workflow

### 1. Financial Statement Processing

The notebook first reads the balance sheet, income statement, and cash flow statement. It keeps only consolidated statements where `Typrep == 'A'`, converts accounting period dates into datetime format, and retains annual observations ending in December.

The three financial statements are then merged into a single dataset. The original CSMAR-style financial statement codes are renamed into readable variable names:

| Original code | Renamed variable |
|---|---|
| `A001100000` | `Current_Assets` |
| `A001212000` | `Fixed_Assets` |
| `A001000000` | `Total_Assets` |
| `A002000000` | `Total_Liabilities` |
| `A002100000` | `Current_Liabilities` |
| `A003105000` | `Retained_Earnings` |
| `B001101000` | `Revenue` |
| `B001300000` | `Profit` |
| `B002000000` | `Net_Profit` |
| `C001000000` | `Operating_CF` |

### 2. Huazheng ESG Rating Variable

The Huazheng ESG rating data are cleaned and merged by firm code and year. Stock codes are standardized as strings with leading zeros removed to ensure correct matching.

The Huazheng rating grades are converted into numerical values as follows:

| Rating | Score |
|---|---:|
| C | 1 |
| CC | 2 |
| CCC | 3 |
| B | 4 |
| BB | 5 |
| BBB | 6 |
| A | 7 |
| AA | 8 |
| AAA | 9 |

The resulting variable is named `ESG_HZ` and serves as the main explanatory variable.

### 3. SynTao ESG Rating and Rating Disagreement

The SynTao Green Finance ESG rating data are also converted into numerical scores:

| Rating | Score |
|---|---:|
| C- | 1 |
| C | 2 |
| C+ | 3 |
| B- | 4 |
| B | 5 |
| B+ | 6 |
| A- | 7 |
| A | 8 |
| A+ | 9 |

The notebook then standardizes both Huazheng and SynTao ratings using their empirical cumulative distributions. Specifically, each rating level is mapped to a percentile-based score on a 1–10 scale. ESG rating disagreement is constructed as the absolute distance between the two standardized scores:

```text
Disagreement = |HZ_std - RT_std|
```

This variable captures cross-agency ESG rating inconsistency.

### 4. Debt Financing Cost

The debt financing cost variable is read from the debt financing cost dataset. The notebook uses `Cost2`, renames it as `Cost`, excludes ST/PT firms and financial firms, and multiplies the value by 100 for percentage interpretation.

```text
Cost = Cost2 × 100
```

The dataset also provides `ListYear`, which is later used to construct firm age.

### 5. Control Variables

The notebook constructs the following firm-level controls:

| Variable | Definition |
|---|---|
| `Size` | Natural logarithm of total assets. |
| `Lev` | Total liabilities divided by total assets. |
| `ROA` | Net profit divided by total assets. |
| `Cashflow` | Operating cash flow divided by total assets. |
| `Tang` | Fixed assets divided by total assets. |
| `Growth` | Firm-level revenue growth rate. |
| `Age` | Natural logarithm of firm age, defined as `ln(Year - ListYear + 1)`. |

### 6. Mechanism Variables

The notebook constructs two main mechanism variables.

First, `SA_adj` is created from the SA index. Since the original SA index is negative in many applications, the notebook uses:

```text
SA_adj = -SA
```

A larger `SA_adj` is interpreted as stronger financing constraints.

Second, the notebook merges the Merton distance-to-default variable `MertonDD`. For each firm-year, the code keeps the last available observation within the year. It also constructs lagged and risk-oriented versions:

```text
MertonDD_lag1 = lag(MertonDD)
MertonRisk = -MertonDD
MertonRisk_lag1 = lag(MertonRisk)
```

A larger `MertonDD` indicates lower default risk, while a larger `MertonRisk` indicates higher default risk.

### 7. Institutional Environment and Province Variables

Company province data are merged with the marketization index. Province names are mapped into standardized two-digit province codes. The notebook constructs:

| Variable | Definition |
|---|---|
| `market` | Province-level marketization index. |
| `market_c` | Centered marketization index. |
| `HighMarket` | Dummy variable equal to 1 if the province-year marketization index is above the annual median. |

### 8. Final Panel Dataset

The final dataset is stored as `panel_df`, indexed by firm and year:

```python
panel_df = df.set_index(["Stkcd", "Year"]).sort_index()
```

This multi-index structure is required for `PanelOLS` fixed-effects regressions.

## Sample Cleaning and Winsorization

The notebook applies several sample restrictions and data-cleaning steps:

1. Keeps observations from 2015 to 2024.
2. Drops observations with non-positive debt financing cost, `Cost <= 0`.
3. Winsorizes selected continuous variables at the 1st and 99th percentiles.
4. Recalculates key grouping variables such as `HighMarket`, `LargeSize`, and `HighSA` when needed.

The main winsorized variables include:

```text
Cost, Disagreement, Size, Lev, ROA, Cashflow, Tang, Growth, Age,
SA_adj, market, market_c, MertonDD, MertonDD_lag1, MertonRisk, MertonRisk_lag1
```

## Descriptive Statistics

The notebook generates descriptive statistics for the main variables, including count, mean, standard deviation, minimum, quartiles, median, maximum, and number of missing values.

The descriptive table is exported as:

```text
描述性统计.xlsx
```

## Baseline Regression

The baseline regressions are estimated using two-way fixed effects with firm and year fixed effects. Standard errors are clustered at both the firm and year levels.

The baseline models are:

```text
M1: Cost_it = β ESG_HZ_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
M2: Cost_it = β Disagreement_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
```

The notebook estimates these models using:

```python
PanelOLS(
    y,
    X,
    entity_effects=True,
    time_effects=True,
    drop_absorbed=True,
    check_rank=False
)
```

The output includes model summaries, coefficient tables with significance stars, and detailed coefficient statistics. Results are exported as:

```text
基准回归.xlsx
基准回归.txt
```

## Mediation Analysis

The notebook examines whether ESG affects debt financing cost through financing constraints and default risk.

### 1. Financing Constraint Channel: `SA_adj`

The mediation models are:

```text
(1) Cost_it = β ESG_HZ_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
(2) SA_adj_it = α ESG_HZ_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
(3) Cost_it = β ESG_HZ_it + θ SA_adj_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
```

The indirect effect is calculated as:

```text
Indirect effect = α × θ
```

For this channel, the notebook excludes `Size` and `Age` from the controls because these variables are mechanically related to the SA index.

### 2. Default Risk Channel: `MertonDD`

The default-risk mediation models are:

```text
(1) Cost_it = β ESG_HZ_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
(2) MertonDD_it = α ESG_HZ_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
(3) Cost_it = β ESG_HZ_it + θ MertonDD_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
```

Because higher `MertonDD` means lower default risk, the expected mechanism is that ESG increases `MertonDD`, and higher `MertonDD` reduces financing cost.

Results are exported as:

```text
mediation_SA_MertonDD_results.xlsx
mediation_SA_MertonDD_results.txt
```

## Bootstrap Mediation Test

The notebook further validates the mediation effects using firm-level Bootstrap resampling with 5,000 iterations.

The Bootstrap procedure:

1. Resamples firms with replacement.
2. Rebuilds the firm-year panel using the sampled firms.
3. Re-estimates the mediation equations under two-way fixed effects.
4. Stores the coefficients `a`, `b`, the direct effect, and the indirect effect `a × b`.
5. Computes the 2.5% and 97.5% confidence intervals for the indirect effect.

The Bootstrap procedure is run separately for:

```text
SA_adj mediation channel
MertonDD mediation channel
```

Results are exported as:

```text
bootstrap_SA_MertonDD_5000.xlsx
```

## Robustness Checks

### 1. Lagged Explanatory Variables

The notebook constructs one-period lagged versions of the main explanatory variables:

```text
ESG_HZ_lag1 = lag(ESG_HZ)
Disagreement_lag1 = lag(Disagreement)
```

It then estimates:

```text
Cost_it = β ESG_HZ_lag1_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
Cost_it = β Disagreement_lag1_it + γ Controls_it + Firm FE_i + Year FE_t + ε_it
```

Results are exported as:

```text
lag1_robustness_results.xlsx
lag1_robustness_results.txt
```

### 2. Special Period: 2020–2021

The notebook tests whether the results are affected by the abnormal period of 2020–2021. It uses two approaches:

1. Excluding observations from 2020 and 2021.
2. Adding interaction terms between the key explanatory variables and a `Shock2020_2021` dummy.

The interaction terms are:

```text
ESG_HZ_x_Shock = ESG_HZ × Shock2020_2021
Disagreement_x_Shock = Disagreement × Shock2020_2021
```

Results are exported as:

```text
special_period_2020_2021_results.xlsx
special_period_2020_2021_results.txt
```

## Heterogeneity Analysis

The notebook conducts several heterogeneity tests using both subgroup regressions and interaction models.

### 1. ESG Rating Disagreement Groups

The sample is divided into low-disagreement and high-disagreement groups based on the median of `Disagreement`.

```text
HighDis = 1 if Disagreement is above the median, otherwise 0
ESG_HZ_x_HighDis = ESG_HZ × HighDis
```

Results are exported as:

```text
grouped_and_interaction_results.xlsx
```

### 2. Ownership Heterogeneity

The notebook merges ownership nature data and constructs:

```text
SOE = 1 if the firm is state-owned, otherwise 0
ESG_HZ_x_SOE = ESG_HZ × SOE
```

It estimates separate regressions for SOEs and non-SOEs, and then estimates a full-sample interaction model.

Results are exported as:

```text
ownership_heterogeneity_results.xlsx
```

### 3. Marketization Heterogeneity

The sample is divided into low- and high-marketization groups using the annual median of the province-level marketization index.

```text
HighMarket = 1 if market is above the annual median, otherwise 0
ESG_HZ_x_HighMarket = ESG_HZ × HighMarket
```

Results are exported as:

```text
market_heterogeneity_results.xlsx
```

### 4. Heavy-Polluting Industry Heterogeneity

The notebook identifies heavy-polluting industries using industry codes such as:

```text
B06, B07, B08, B09,
C17, C19, C22, C25, C26, C27, C28,
C30, C31, C32, C33,
D44
```

The heavy-polluting dummy is defined as:

```text
HeavyPollute = 1 if the firm belongs to a heavy-polluting industry, otherwise 0
ESG_HZ_x_Heavy = ESG_HZ × HeavyPollute
```

Results are exported as:

```text
heavy_pollution_heterogeneity_results.xlsx
```

### 5. Financing Constraint Heterogeneity

The sample is divided by the median of `SA_adj`:

```text
HighSA = 1 if SA_adj is above the median, otherwise 0
ESG_HZ_x_HighSA = ESG_HZ × HighSA
```

Results are exported as:

```text
SA_heterogeneity_results.xlsx
```

### 6. Firm Size Heterogeneity

The sample is divided by the median of `Size`:

```text
LargeSize = 1 if Size is above the median, otherwise 0
ESG_HZ_x_LargeSize = ESG_HZ × LargeSize
```

When firm size is used for grouping, `Size` is excluded from the control variables to avoid mechanical overlap.

Results are exported as:

```text
size_heterogeneity_results.xlsx
```

### 7. Ownership and Time-Period Heterogeneity

The notebook also examines whether the ESG effect differs by ownership type before and after 2020. It constructs:

```text
Post2020 = 1 for years 2020–2024, otherwise 0
ESG_HZ_x_SOE = ESG_HZ × SOE
ESG_HZ_x_Post2020 = ESG_HZ × Post2020
ESG_HZ_x_SOE_x_Post2020 = ESG_HZ × SOE × Post2020
```

It estimates separate ownership interaction models for 2015–2019 and 2020–2024, as well as a full-sample triple-interaction model.

## Instrumental Variable Analysis

The notebook implements two instrumental-variable strategies.

### 1. Leave-One-Out Industry-Year Average ESG

The first IV is the leave-one-out average ESG score among firms in the same industry-year group:

```text
IV_industry_ESG_it = average ESG_HZ of other firms in the same industry-year group
```

The leave-one-out construction avoids mechanically including firm `i`’s own ESG score in its instrument.

The notebook uses two-way fixed-effects residualization before running 2SLS:

1. Residualize `Cost`, `ESG_HZ`, `IV_industry_ESG`, and controls with respect to firm and year fixed effects.
2. Run IV regression on the residualized variables using `IV2SLS`.

Results are exported as:

```text
IV_industry_results_redo.xlsx
```

### 2. Green Credit × Heavy-Polluting Industry IV

The second IV combines provincial green credit development with a heavy-polluting industry dummy:

```text
IV_greencredit_heavy = GreenCredit_lag1 × HeavyPollute
```

The logic is that green credit policy intensity should be more relevant to ESG behavior among heavy-polluting firms. The notebook again uses two-way fixed-effects residualization before the 2SLS estimation.

Results are exported as:

```text
IV_green_credit_heavy_results.xlsx
```

## Oster Omitted-Variable Sensitivity Test

The notebook applies an Oster-type sensitivity analysis using residualized variables after removing firm and year fixed effects.

It estimates two OLS models on the fixed-effect residuals:

```text
Model 0: Cost residual = β ESG_HZ residual + error
Model 1: Cost residual = β ESG_HZ residual + Controls residual + error
```

It then computes:

```text
Rmax = min(1.3 × R_tilde, 1)
```

and reports:

| Output | Meaning |
|---|---|
| `beta_dot` | ESG coefficient without controls. |
| `beta_tilde` | ESG coefficient with controls. |
| `R_dot` | R-squared without controls. |
| `R_tilde` | R-squared with controls. |
| `Rmax` | Assumed maximum attainable R-squared. |
| `beta_star_delta1` | Oster-adjusted coefficient when delta equals 1. |
| `delta_to_zero` | Relative strength of unobserved selection needed to reduce the ESG coefficient to zero. |

Results are exported as:

```text
oster_test_results.xlsx
```

## Output Files

The notebook generates multiple Excel and text files in the regression results directory. The main output files include:

| Output file | Content |
|---|---|
| `描述性统计.xlsx` | Descriptive statistics. |
| `基准回归.xlsx` | Baseline regression tables. |
| `基准回归.txt` | Text version of baseline regression summaries. |
| `mediation_SA_MertonDD_results.xlsx` | SA and MertonDD mediation results. |
| `mediation_SA_MertonDD_results.txt` | Text version of mediation results. |
| `bootstrap_SA_MertonDD_5000.xlsx` | Bootstrap mediation results. |
| `lag1_robustness_results.xlsx` | Lagged explanatory variable robustness check. |
| `special_period_2020_2021_results.xlsx` | 2020–2021 special-period robustness check. |
| `grouped_and_interaction_results.xlsx` | High- and low-rating-disagreement heterogeneity results. |
| `ownership_heterogeneity_results.xlsx` | SOE and non-SOE heterogeneity results. |
| `market_heterogeneity_results.xlsx` | Marketization heterogeneity results. |
| `heavy_pollution_heterogeneity_results.xlsx` | Heavy-polluting industry heterogeneity results. |
| `SA_heterogeneity_results.xlsx` | Financing constraint heterogeneity results. |
| `size_heterogeneity_results.xlsx` | Firm size heterogeneity results. |
| `IV_industry_results_redo.xlsx` | Industry-year ESG instrumental-variable results. |
| `IV_green_credit_heavy_results.xlsx` | Green-credit-based instrumental-variable results. |
| `oster_test_results.xlsx` | Oster omitted-variable sensitivity test. |
| `panel_sample_summary.xlsx` | Final panel sample summary. |

## Notes for Reproduction

1. The notebook uses absolute Windows file paths. For better reproducibility, it is recommended to define a project root path at the beginning of the notebook and use relative paths.

```python
from pathlib import Path

ROOT = Path(r"E:\Courses\作业\本科毕业论文\数据")
RESULT_DIR = ROOT / "回归结果"
```

2. Several sections reuse variable names such as `df`, `res_low`, `res_high`, and `res_inter`. Therefore, the notebook should be run in order, or each empirical section should be modularized into functions to avoid overwriting previous objects.

3. The final panel object `panel_df` must be constructed before running any regression, heterogeneity analysis, IV regression, or Oster test.

4. The heterogeneity and IV sections require additional variables to be constructed beforehand. For example, `SOE` must be merged before ownership heterogeneity, `HeavyPollute` must be constructed before heavy-pollution heterogeneity and the green-credit IV, and `Province_std` must be available before merging province-level policy variables.

5. The main fixed-effects model uses both firm and year fixed effects. Since time-invariant variables such as `SOE` may be absorbed by firm fixed effects, the notebook focuses on interaction terms such as `ESG_HZ_x_SOE` rather than the standalone dummy coefficient.

6. The coefficient tables use the following significance-star convention:

```text
*** p < 0.01
**  p < 0.05
*   p < 0.10
```

## Suggested Code Organization

For future maintenance, the notebook can be reorganized into the following structure:

```text
01_imports_and_paths
02_data_loading
03_variable_construction
04_sample_cleaning_and_winsorization
05_descriptive_statistics
06_baseline_regression
07_mediation_analysis
08_bootstrap_mediation
09_robustness_checks
10_heterogeneity_analysis
11_instrumental_variable_analysis
12_oster_test
13_sample_summary
```

This structure would make the empirical workflow easier to reproduce, debug, and present in the thesis appendix.
