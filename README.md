# ACA Medicaid Expansion: Effects on Health Insurance Coverage and Local Labor Markets

**Research question.** Did the Affordable Care Act's Medicaid expansion reduce uninsurance among low-income adults, and did it change local labor markets (unemployment, health care employment and wages)?

States expanded Medicaid at different times (2014, 2015, 2016, 2019, …), and some never expanded. This staggered rollout is used as a natural experiment in a county-level panel.

## Data

A county × year panel built entirely from official public sources:

| Source | Variables |
|---|---|
| U.S. Census Bureau, SAHIE | % uninsured, adults 18–64, income ≤138% of poverty (main outcome) |
| BLS Local Area Unemployment Statistics (via USDA ERS) | Unemployment rate, employment, labor force |
| BLS Quarterly Census of Employment and Wages | Health care employment and weekly wages |
| U.S. Census Bureau, SAIPE and population estimates | Poverty rate, median household income, population |
| USDA ERS | Rural-urban codes, education |
| KFF State Health Facts | Medicaid expansion implementation dates |
| FRED (BLS LAUS) | Monthly state unemployment (forecasting module) |

**Main sample:** 2,970 counties in 45 states, 2008–2019 (35,640 county-years).
Full source list, treatment coding and variable dictionary: [`data/SOURCES.md`](data/SOURCES.md).

## Methods

1. Descriptive analysis and raw trends
2. Two-way fixed effects difference-in-differences, with Goodman-Bacon decomposition
3. **Staggered DID (Callaway & Sant'Anna 2021)** with event-study estimates — main specification
4. 2SLS: expansion as an instrument for insurance coverage
5. Robustness: Sun & Abraham, not-yet-treated controls, placebo timing, HonestDiD sensitivity, 2020–2023 extension
6. Heterogeneous effects with causal forests
7. Synthetic control case study (Louisiana, 2016)
8. Forecasting: ARIMA vs. LSTM on monthly state unemployment

## Repository structure

```
code/
  00_download_data.sh     re-downloads the two large raw datasets (SAHIE, QCEW)
  01_build_panel.py       cleans and merges all sources into the county panel
  02_descriptives_did.py  descriptives, TWFE DID, Goodman-Bacon, Callaway & Sant'Anna event studies
  03_robustness_2sls.py   2SLS / Wald-DID, alternative estimators, robustness, sensitivity
  04_causal_forest.py     heterogeneous effects (causal forest) with out-of-sample validation
  05_synthetic_control.py Louisiana synthetic control with placebo inference
  06_forecasting.py       ARIMA vs gradient boosting vs LSTM forecasts of state unemployment
  did_utils.py            Callaway & Sant'Anna and Goodman-Bacon implementations
  plot_style.py           shared chart style
data/
  raw/                    original downloaded files (SAHIE and QCEW are re-downloaded, not stored)
  processed/
    county_panel_main.csv       main analysis sample, 2008–2019
    county_panel.csv            all counties, 2008–2023
    state_unemployment_monthly.csv
  SOURCES.md              sources, treatment coding, variable dictionary
output/                   figures, tables and results write-ups
```

## Reproduce

```bash
pip install -r requirements.txt
bash code/00_download_data.sh
python code/01_build_panel.py
python code/02_descriptives_did.py
python code/03_robustness_2sls.py
python code/04_causal_forest.py
python code/05_synthetic_control.py
python code/06_forecasting.py
```

The processed datasets are already included, so the analysis can be run without rebuilding them.

## Status

- [x] Data collection and panel construction
- [x] Descriptive analysis
- [x] DID and event study (TWFE, Goodman-Bacon, Callaway & Sant'Anna) — see [`output/RESULTS_step2_did.md`](output/RESULTS_step2_did.md)
- [x] 2SLS and robustness (alternative estimators, placebo, sensitivity) — see [`output/RESULTS_step3_robustness_2sls.md`](output/RESULTS_step3_robustness_2sls.md)
- [x] Causal forest and synthetic control
- [x] Forecasting module (ARIMA, gradient boosting, LSTM) — see [`output/RESULTS_step4_ml_synth_forecast.md`](output/RESULTS_step4_ml_synth_forecast.md)
- [ ] Final report
