# Data sources and variable dictionary

All files downloaded on **30 November 2026** from official public sources. Raw files are in `data/raw/`. The merged panel is built by `code/01_build_panel.py`.

## Sources (cite these in the report)

| # | Dataset | Publisher | What we use | URL |
|---|---|---|---|---|
| 1 | Small Area Health Insurance Estimates (SAHIE), 2008–2024 | U.S. Census Bureau | County % uninsured, adults 18–64, (a) ≤138% of poverty and (b) all incomes | https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/ |
| 2 | Local Area Unemployment Statistics (LAUS), county annual averages 2000–2023 | U.S. Bureau of Labor Statistics, as republished by USDA Economic Research Service | Labor force, employed, unemployed, unemployment rate | https://www.ers.usda.gov/data-products/county-level-data-sets/county-level-data-sets-download-data |
| 3 | Quarterly Census of Employment and Wages (QCEW), annual county files 2008–2024 | U.S. Bureau of Labor Statistics | Total employment; private health care & social assistance (NAICS 62) employment, average weekly wage, establishments | https://www.bls.gov/cew/downloadable-data-files.htm (files from https://data.bls.gov/cew/data/) |
| 4 | Small Area Income and Poverty Estimates (SAIPE), 2008–2023 | U.S. Census Bureau | County poverty rate, median household income | https://www2.census.gov/programs-surveys/saipe/datasets/ |
| 5 | County population estimates (vintages 2000–2010 intercensal, 2019, 2024) | U.S. Census Bureau | Total resident population | https://www2.census.gov/programs-surveys/popest/datasets/ |
| 6 | Rural-Urban Continuum Codes 2013 | USDA Economic Research Service | Rural/urban classification | https://www.ers.usda.gov/data-products/rural-urban-continuum-codes |
| 7 | Educational attainment, 2008–12 ACS | USDA Economic Research Service (from Census ACS) | % adults with bachelor's degree; % without high school | https://www.ers.usda.gov/data-products/county-level-data-sets/county-level-data-sets-download-data |
| 8 | Status of State Action on the Medicaid Expansion Decision | KFF State Health Facts | Expansion implementation dates by state | https://www.kff.org/affordable-care-act/state-indicator/state-activity-around-expanding-medicaid-under-the-affordable-care-act/ |
| 9 | State unemployment rate, monthly, seasonally adjusted (series `{ST}UR`) | BLS LAUS via FRED, Federal Reserve Bank of St. Louis | Forecasting module (ARIMA vs LSTM) | https://fred.stlouisfed.org/ |

## Treatment coding (`data/raw/kff/medicaid_expansion_dates.csv`)

- `treat_year` = calendar year the expansion took effect. If implemented **after July 1**, the following year is the first treated year (AK 9/2015 → 2016; NH 8/2014 → 2015; NE 10/2020 → 2021; MO 10/2021 → 2022; NC 12/2023 → 2024). Louisiana (7/1/2016) is coded 2016, with 2017 as a robustness check.
- **Excluded from the main sample** (`early_coverage_exclude = 1`): DE, DC, MA, NY and VT, which offered comparable coverage to low-income adults before 2014, and WI, which covers adults to 100% of poverty through a waiver without expanding.
- `early_option_2010_2011 = 1` flags CA, CT, MN, NJ, WA (and DC), which expanded partially before 2014. Dropping them is a robustness check.

## Processed files (`data/processed/`)

| File | Contents |
|---|---|
| `county_panel.csv` | All counties, 2008–2023 (50,267 county-years, 3,157 counties) |
| `county_panel_main.csv` | **Main analysis sample**: 2008–2019, excluded states removed, balanced on the main outcome (35,640 county-years; 2,970 counties; 45 states). States expanding after 2019 are coded as controls (not yet treated). |
| `state_unemployment_monthly.csv` | 51 states × monthly unemployment rate, 1976–2026 |

## Key variables

| Variable | Definition | Source |
|---|---|---|
| `uninsured_rate_le138` | **Main outcome.** % uninsured, age 18–64, income ≤138% of poverty | SAHIE |
| `uninsured_rate_all` | % uninsured, age 18–64, all incomes | SAHIE |
| `uninsured_rate_le138_moe` | 90% margin of error of the main outcome | SAHIE |
| `unemployment_rate` | Annual average unemployment rate (%) | LAUS |
| `emp_pop_ratio` | Employed ÷ total population × 100 | LAUS, Census |
| `emp_health`, `log_health_emp` | Private health care & social assistance employment (missing where BLS suppresses small-county data, about 37% of rows) | QCEW |
| `health_emp_per_1000` | Health care employment per 1,000 residents | QCEW, Census |
| `wkly_wage_health`, `log_health_wage` | Average weekly wage, private health care | QCEW |
| `emp_total` | Total covered employment, all industries | QCEW |
| `poverty_rate`, `median_hh_income` | County poverty rate; median household income | SAIPE |
| `population` | Resident population | Census |
| `rucc_2013`, `rural` | Rural-Urban Continuum Code; `rural` = 1 if nonmetro (codes 4–9) | USDA |
| `pct_bachelors_2008_12`, `pct_no_hs_2008_12` | Education, measured before expansion | USDA/ACS |
| `treat_year` | First treated year (0 = not expanded within the sample window) | KFF |
| `post` | 1 if the county's state has expanded by this year | derived |
| `event_time` | Year minus `treat_year` (expansion states only) | derived |

## Known data limitations (for the report)

- SAHIE values are **model-based estimates** with margins of error. They are noisier for small counties, so consider weighting by population.
- BLS **suppresses** QCEW health care data in small counties to protect employer confidentiality. Health care outcomes are therefore estimated on a smaller, more urban subsample.
- A 2013 SAHIE methodology update exists; we use the updated 2013 release, which is consistent with later years.
- Years after 2019 are affected by the COVID-19 pandemic and the Medicaid continuous-enrollment rule, so they are used only in robustness checks.
