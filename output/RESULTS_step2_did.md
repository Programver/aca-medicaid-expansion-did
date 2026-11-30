# Step 2 results: descriptives, TWFE, Goodman-Bacon, Callaway & Sant'Anna

Sample: 2,970 counties in 45 states, 2008–2019. Expansion cohorts: 2014 (1,086 counties), 2015 (169), 2016 (145) and 2019 (149). The comparison group is the 1,421 counties in states that had not expanded by 2019. Standard errors are clustered by state, because treatment is assigned at the state level.
Code: `code/02_descriptives_did.py`, `code/did_utils.py`. All numbers below are reproduced by running the script.

## 1. Before expansion, the two groups differed in levels (Table 1)

In 2013, counties in states that later expanded had a **lower** uninsured rate among low-income adults than non-expansion counties (35.8% vs 42.7%). They also had lower poverty (16.1% vs 18.8%), higher median income ($48.1k vs $43.1k) and slightly fewer rural counties (61% vs 67%).
DID does not require equal levels, only parallel *trends*, but these differences motivate the pre-trend tests below and the covariate-adjusted robustness checks planned for step 3.
→ `output/tables/table1_pre_period_means_2013.md`, `output/figures/fig1_trends_uninsured_by_cohort.png`

## 2. Main result: expansion cut uninsurance among low-income adults by about 8 points

| Estimator | Effect on % uninsured (≤138% FPL) | 95% CI |
|---|---|---|
| **Callaway & Sant'Anna, overall ATT (main)** | **−8.15 pp** | −10.39 to −5.90 |
| TWFE DID, unweighted | −8.50 pp | −10.52 to −6.48 |
| TWFE DID, population-weighted | −6.99 pp | −9.35 to −4.63 |

- Relative to the treated counties' pre-expansion mean of 36.8%, the effect is a **reduction of about 22%** in the uninsured rate.
- **Event study (Fig. 2):** the effect is −5.9 pp in the first year, then deepens to −8.5 to −9.1 pp in years 1–3 and stays there through year 5. This fits gradual enrollment take-up.
- **Parallel trends:** all pre-expansion estimates (years −5 to −1) are below 0.5 pp in absolute value. A joint test cannot reject that they are all zero (χ²(5) = 5.4, p = 0.37).
- **Coverage for adults of all incomes:** −3.3 pp (CI −4.7 to −1.9; pre-trend p = 0.89). This is smaller, as expected, because most adults above 138% FPL were not eligible.

## 3. Is the TWFE estimate biased? Here, only slightly (Goodman-Bacon decomposition)

The TWFE estimate (−8.50) is a weighted average of 16 simple 2×2 comparisons; the weighted sum reproduces it exactly.

| Comparison type | Weight | Average 2×2 estimate |
|---|---|---|
| Treated vs never treated (clean) | 85.4% | −8.65 |
| Earlier vs later, while the later group is not yet treated (clean) | 10.8% | −7.93 |
| Later vs earlier, with the earlier group already treated ("forbidden") | 3.8% | −6.58 |

Only 3.8% of the TWFE weight comes from the problematic comparisons, because most counties are either 2014 expanders or never-treated. That explains why TWFE (−8.50) and Callaway–Sant'Anna (−8.15) are close.
**Takeaway for the report:** the staggered-timing bias is real in theory but small in this application. Showing this with the decomposition, rather than assuming it, is the point.
→ `output/figures/fig3_bacon_decomposition.png`, `output/tables/table3_bacon_*.csv`

## 4. Labor markets: no clear effects (Fig. 4, Table 4)

| Outcome (Callaway & Sant'Anna) | Overall ATT | 95% CI | Pre-trend p |
|---|---|---|---|
| Unemployment rate (pp) | −0.23 | −0.90 to 0.43 | 0.075 |
| Employment / population (pp) | +0.66 | −0.06 to 1.39 | 0.35 |
| Log private health care employment | +0.009 | −0.017 to 0.034 | 0.46 |
| Log health care weekly wage | +0.005 | −0.009 to 0.019 | 0.036 |

- **No statistically significant effect on unemployment.** The estimate is small and the confidence interval rules out effects larger than about 0.9 pp in either direction.
- **Employment-to-population ratio:** a small positive point estimate (+0.66 pp) that is borderline (CI just includes zero). The population-weighted TWFE is +0.59 pp (p = 0.013). This is suggestive only; step 3's robustness checks will show whether it holds.
- **Health care jobs and wages:** no detectable effect. These use only the 1,278 counties where BLS reports health care data in every year (mostly larger counties).
- **Caution:** the health care wage outcome fails the pre-trend test (p = 0.036, driven by year −5), and unemployment is borderline (p = 0.075). Treat these outcomes as descriptive, not causal.

## 5. Notes for the methods section

- **Callaway & Sant'Anna estimator:** unconditional parallel trends, never-treated controls, "varying" base period, and group-size-weighted aggregation, following the CS (2021) defaults.
- **Validation:** my implementation reproduces all 44 group-time ATTs of the `differences` Python package to machine precision.
- **Why state-cluster bootstrap:** the package's default standard errors treat counties as independent and are about 8 times smaller (0.15 vs 1.15). They would overstate precision, because the treatment varies only across states.
- **Population weighting:** unweighted results describe the average county; population-weighted results describe the average person. The smaller weighted effect (−7.0 vs −8.5) suggests larger effects in smaller counties. Step 4's causal forest will test this directly.

## Next (step 3)

- 2SLS: expansion as an instrument for coverage
- Sun–Abraham estimator
- Not-yet-treated controls
- Covariate-adjusted (doubly robust) Callaway–Sant'Anna
- Placebo timing
- Louisiana coded as 2017; dropping early-option states; extending to 2022
- HonestDiD sensitivity analysis
