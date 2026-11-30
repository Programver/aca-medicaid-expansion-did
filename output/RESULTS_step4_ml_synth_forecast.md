# Step 4 results: causal forest, synthetic control, forecasting

Code: `code/04_causal_forest.py`, `code/05_synthetic_control.py`, `code/06_forecasting.py`.

## Bottom line

1. **Causal forest:** the coverage gain was much larger in some counties than others. The largest gains were in counties with higher pre-expansion uninsurance, higher poverty and higher bachelor's-degree shares. The out-of-sample check confirms this: −13.6 points in the top quartile vs −5.5 in the bottom.
2. **Synthetic control (Louisiana):** uninsurance fell about 12.7 points below a synthetic Louisiana in 2017–2019, the largest gap among all 17 states (placebo p = 0.059, the smallest p-value possible with 16 donor states). There was no effect on unemployment.
3. **Forecasting:**
   - **1 month ahead:** gradient boosting and the LSTM beat ARIMA by a small but significant margin.
   - **12 months ahead:** ARIMA wins and both machine-learning models do worse.

   This is a predictive exercise, not a causal one.

---

## A. Causal forest: who gained the most coverage? (Table 10, Figs. 8–9)

**Design**
- **Sample:** 2,507 counties in 37 states. Expansion counties are in states that expanded in 2014 (1,086); comparison counties are in states not expanded by 2019 (1,421).
- **Outcome:** change in % uninsured (adults ≤138% FPL), from the 2011–13 average to the 2014–19 average. The forest therefore estimates a *conditional difference-in-differences*.
- **Inputs:** nine pre-expansion county characteristics (Table 10).
- **Method:** `econml` CausalForestDML with 2,000 honest trees and cross-fitting grouped by state.

**Average effects**

| | Estimate |
|---|---|
| Simple 2×2 DID (expansion vs comparison counties) | −8.39 pp (SE 1.36, clustered by state) |
| Forest average over **expansion counties** (DID analogue) | −9.89 pp |
| Forest average over **all** counties | −10.99 pp |
| Middle 80% of county-level predicted effects (10th–90th percentile) | −15.5 to −7.1 pp |

- **Why the all-county average is larger:** comparison counties had higher uninsured rates, so the forest predicts bigger effects for them (−11.8) if they had expanded.
- **Note on the forest's confidence intervals:** they do not account for clustering by state, so they are too narrow. The validation below uses state-clustered errors instead.

**Out-of-sample validation (the key check)**
1. Forests were trained on 4/5 of the states and predicted effects for the held-out 1/5, five times over.
2. Counties were grouped by predicted effect.
3. The *actual* DID was estimated within each group.

| Group (by predicted effect) | Predicted | Actual DID | 95% CI | Expansion counties |
|---|---|---|---|---|
| Q1 (largest predicted drop) | −15.1 | −13.6 | −15.1 to −12.1 | 121 |
| Q2 | −12.3 | −12.9 | −16.2 to −9.7 | 192 |
| Q3 | −9.7 | −8.6 | −10.5 to −6.6 | 268 |
| Q4 (smallest predicted drop) | −6.8 | −5.5 | −7.8 to −3.2 | 505 |

The actual effects line up with the predictions, and the Q1–Q4 difference is −8.1 pp (p < 0.001). The heterogeneity is real, not overfitting.

**Who benefits most?** Expansion counties in Q1 vs Q4, measured in 2013:

| Characteristic | Q1 | Q4 |
|---|---|---|
| Uninsured rate | 42.7% | 28.9% |
| Poverty | 21.4% | 13.5% |
| Population | smaller | larger |
| Location | more rural | less rural |
| Adults with bachelor's degree | 21.0% | 10.9% |

The two most important features are the **bachelor's-degree share** (49% of splits) and the **baseline uninsured rate** (36%). Simple subgroup DIDs confirm both gradients (Fig. 9):
- Effect by baseline uninsured quartile: −6.1 → −10.1 → −12.8 → −13.0
- Effect by bachelor's share quartile: −5.2 → −13.4

**Interpretation and caveats for the report**
- **Baseline uninsurance:** the larger effect where more people were uninsured is intuitive — more eligible people and more room to fall.
- **The education result should be read cautiously.** With only 37 states, county characteristics that differ systematically across states can partly stand in for state-level factors, such as outreach effort or how the state ran its expansion. Only 19% of Q1 counties are expansion counties, versus 80% of Q4, so the groups also differ in composition.
- **Forest vs DID averages:** the forest's expansion-county average (−9.9) is larger than the simple DID (−8.4) because the forest adjusts for differences in these characteristics between the groups.

## B. Synthetic control: Louisiana, expanded July 2016 (Table 11, Fig. 10)

**Design**
- **Donor pool:** the 16 states not expanded by 2019.
- **Fit period:** 2008–2015, matching on four pre-period outcome years plus poverty, income and either unemployment or uninsurance.
- **Inference:** in-space placebo test using the ratio of post- to pre-period fit error (RMSPE).

| | Uninsured ≤138% FPL | Unemployment rate |
|---|---|---|
| Pre-period fit (RMSPE) | 0.58 pp | 0.54 pp |
| Average gap 2016–2019 | −10.6 pp | +0.74 pp |
| Average gap 2017–2019 (first full years) | **−12.7 pp** | +0.59 pp |
| Placebo rank (of 17) | **1st** | 9th |
| Placebo p-value | **0.059** | 0.53 |
| Synthetic Louisiana weights | MS 0.45, ID 0.40, TX 0.11, NE 0.04 | MS 0.53, SD 0.32, WY 0.11, OK 0.04 |

- **Uninsured rate:** synthetic Louisiana tracks the real one within about 1 point through 2015. Afterwards the synthetic version stays flat at about 32%, while Louisiana falls to about 19%. No placebo state shows a gap this large relative to its pre-period fit.
- **The effect is larger than the DID average (−8.1)**, consistent with the causal forest: Louisiana had a high baseline uninsured rate (42.8% in 2013).
- **Unemployment:** Louisiana diverged from its synthetic version in **2014–2015, before expansion**. This coincides with the oil-price collapse, which hit oil-producing Louisiana. After 2016 the gap shrinks, and the placebo test finds no effect. This supports the DID conclusion of no labor-market effect.
- **The p-value of 0.059** is the smallest possible with 16 donors (1/17). Report it as "Louisiana has the largest effect of all 17 states", not as conventional significance at 5%.

## C. Forecasting monthly state unemployment (Table 12, Figs. 11–12)

**Design**
- **Data:** 51 states, monthly, 1976–2019.
- **Split:** train through 2014; validate on 2015–16 (used to tune models and stop LSTM training early); test on 2017–19 — 1,836 forecasts per model and horizon.
- **Rolling origin:** each forecast uses only data available at the time it is made.

| Model | RMSE, 1 month | vs ARIMA (DM p) | RMSE, 12 months | vs ARIMA (DM p) |
|---|---|---|---|---|
| Naive (random walk) | 0.0735 | worse (p < 0.001) | 0.507 | no difference (p = 0.53) |
| ARIMA (per state, AIC-selected) | 0.0616 | — | **0.491** | — |
| Gradient boosting (global) | **0.0594** | better (p = 0.003) | 0.553 | worse (p = 0.012) |
| LSTM (global, 24-month window) | 0.0602 | better (p = 0.018) | 0.557 | worse (p < 0.001) |

**Interpretation**
- **1 month ahead:** the two global ML models, trained on all 51 states at once, beat ARIMA by about 3–4%, and the gain is statistically significant. Most of the improvement over the naive forecast comes from momentum in unemployment changes, which all three models capture.
- **12 months ahead:** both ML models are worse than ARIMA, and ARIMA is barely better than the naive forecast. The LSTM's error rose from 0.46 in validation to 0.56 in the test period. That suggests the 2017–19 period, with steady low unemployment, differed from the earlier data the models learned from. Long-horizon forecasts of a series close to a random walk are hard, and more model flexibility does not help.
- **Honest takeaway:** deep learning is not automatically better for small macro panels. Its advantage here is limited to short horizons, and the gain is small.
- **Small detail:** at 1 month ahead, ARIMA has a lower RMSE but a *higher* MAE than the naive forecast. ARIMA avoids large errors but makes slightly more small ones.

## Next (step 5)

The final report, bringing steps 1–4 together.
