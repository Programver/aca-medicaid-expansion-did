# Step 3 results: 2SLS, alternative estimators, robustness, sensitivity

Code: `code/03_robustness_2sls.py` (estimators in `code/did_utils.py`). Same main sample as step 2: 2,970 counties in 45 states, 2008–2019. Standard errors are clustered by state, using 999 bootstrap draws for the Callaway–Sant'Anna (CS) estimates.

## Bottom line

1. **The coverage effect is robust.** Every estimator, sample and specification gives about −7.6 to −8.6 percentage points, and the placebo is zero.
2. **There is no credible employment effect.** The small positive employment estimate does not survive the checks: the placebo test fails and the sensitivity analysis rejects it.
3. **2SLS gives the same answer.** Expansion strongly predicts coverage (F = 25), but the coverage gains do not translate into detectable changes in employment, unemployment or health care jobs.

## A. 2SLS: expansion as an instrument for insurance coverage (Table 6)

- **Instrument:** Medicaid expansion in effect in the county's state.
- **Endogenous variable:** % of adults 18–64 uninsured (all incomes), the county-wide coverage measure.
- **Fixed effects:** county and year.

| Outcome | First stage | First-stage F | OLS | 2SLS (TWFE-IV) | 95% CI | Wald-DID (CS ratio) | 95% CI |
|---|---|---|---|---|---|---|---|
| Employment / population (pp) | −3.30 | 25.2 | −0.02 | −0.15 | −0.40 to 0.11 | −0.20 | −0.56 to 0.02 |
| Unemployment rate (pp) | −3.30 | 25.2 | 0.06 | 0.03 | −0.22 to 0.27 | 0.07 | −0.18 to 0.25 |
| Log health care employment | −2.82 | 25.2 | −0.004 | −0.004 | −0.019 to 0.011 | −0.003 | −0.011 to 0.008 |

**How to read it:** the coefficient is the effect of a 1-point *increase in the uninsured rate*. The negative employment coefficient therefore means that more coverage goes with slightly more employment: one point lower uninsurance → about 0.15–0.20 points higher employment/population. The confidence intervals include zero, so we cannot rule out no effect.

- **Strong instrument.** The first-stage F of 25 is above the conventional threshold of 10, so weak-instrument bias is not a concern.
- **Wald-DID.** This divides the CS reduced form by the CS first stage, which avoids the staggered-timing problems of TWFE-IV. Its confidence interval comes from the joint bootstrap. Both approaches agree.
- **Exclusion restriction (discuss in the report).** For 2SLS to be valid, expansion must affect employment *only through* coverage. This is debatable: expansion also brought federal money into hospitals and state budgets, which could affect local jobs directly. The 2SLS estimates should therefore be read as an upper bound on the role of coverage itself, not as a clean causal effect.

## B. Alternative staggered-DID estimators (Table 7, Fig. 5)

| Estimator | Effect on % uninsured (≤138% FPL) | 95% CI |
|---|---|---|
| CS, never-treated controls (main) | −8.15 | −10.39 to −5.90 |
| CS, not-yet-treated controls | −8.15 | −10.37 to −5.92 |
| CS, covariate-adjusted (outcome regression) | −7.97 | −10.40 to −5.54 |
| Gardner two-stage DID (did2s) | −8.62 | −10.67 to −6.56 |
| Sun & Abraham (post-period event estimates) | identical to CS | — |
| TWFE (static) | −8.50 | −10.52 to −6.48 |

- **Covariates:** 2013 poverty rate, log median income, log population, rural indicator and % with a bachelor's degree. The covariate-adjusted CS matches the `differences` package's outcome-regression estimator at all 44 group-time cells.
- **Sun & Abraham:** with never-treated controls and no covariates, its post-period estimates equal CS's exactly. That's a known result, and the numbers confirm it.
- **Event studies:** all four estimators give the same pattern (Fig. 5) — flat before expansion, a drop of about 6 points in year 0, then about 8–9 points from year 1 on.

## C. Robustness (Table 8, Fig. 6)

| Specification | Uninsured ≤138% FPL | 95% CI | Employment / pop. | 95% CI |
|---|---|---|---|---|
| Baseline | −8.15 | −10.39 to −5.90 | 0.66 | −0.06 to 1.39 |
| Not-yet-treated controls | −8.15 | −10.37 to −5.92 | 0.64 | −0.06 to 1.34 |
| Covariate-adjusted | −7.97 | −10.40 to −5.54 | 0.67 | 0.04 to 1.30 |
| Population-weighted | −7.64 | −9.97 to −5.32 | 0.82 | 0.37 to 1.26 ⚠ pre-trend p = 0.04 |
| Louisiana coded as 2017 | −8.09 | −10.35 to −5.84 | 0.69 | −0.03 to 1.41 |
| Drop early-option states | −8.58 | −10.91 to −6.25 | 0.63 | −0.17 to 1.43 |
| Drop 2019 cohort | −8.20 | −10.54 to −5.86 | 0.67 | −0.07 to 1.42 |
| Extended sample 2008–2022 | −7.58 | −9.76 to −5.40 | −0.16 | −0.86 to 0.53 |
| **Placebo: fake expansion 3 years early** | **−0.27** | −1.03 to 0.49 | **−0.37** | **−0.69 to −0.04** ✗ |

- **Coverage:** the effect stays within −7.6 to −8.6 across every specification, and the placebo is small and insignificant.
- **Employment is fragile:**
  - It is significant in only two specifications, and one of those (population-weighted) fails its own pre-trend test.
  - It disappears in the 2008–2022 sample.
  - **The placebo is significant:** counties in later-expanding states already show differential employment changes *before* expansion. This means the employment comparison is contaminated by pre-existing differences in trends.

## D. Sensitivity to violations of parallel trends (Table 9, Fig. 7)

**Method: relative-magnitudes bounds**, following the logic of Rambachan & Roth (2023).
- **Assumption:** after expansion, the trend gap between the groups changes by at most M̄ times the largest year-to-year change seen before expansion.
- **Implementation:** my own simplified, conservative version (bootstrap bounds). It is *not* the optimal confidence intervals of the official HonestDiD package; state this in the report.

- **Uninsured rate:** the average effect over years 0–5 stays significantly negative up to **M̄ = 1.5**. Hidden trend changes after expansion could be 1.5 times larger than the worst pre-expansion change, and the conclusion would still hold. Since the largest pre-expansion change is only 0.46 points, this is a strong result.
- **Employment / population:** the confidence interval includes zero even at M̄ = 0, so the employment effect is not robust.

## How to describe this in the report

> ACA Medicaid expansion reduced the uninsured rate among low-income adults by about 8 percentage points (about 22%). This estimate is stable across five estimators, eight alternative specifications and a placebo test, and it is robust to violations of parallel trends up to 1.5 times the largest pre-period deviation. Using expansion as an instrument, we find no statistically significant effect of the resulting coverage gains on county employment, unemployment or health care employment. A small positive employment estimate in some specifications is not robust: it fails a placebo test and the sensitivity analysis.

## Next (step 4)

- **Causal forest:** which counties gained the most coverage?
- **Synthetic control:** Louisiana case study.
- **Forecasting:** ARIMA vs. LSTM on monthly state unemployment.
