"""
03_robustness_2sls.py
Step 3 of the analysis.

  A. 2SLS / Wald-DID: Medicaid expansion as an instrument for insurance coverage
  B. Alternative staggered-DID estimators (CS not-yet-treated, CS with covariates, Sun-Abraham,
     Gardner two-stage DID, TWFE) for the main outcome
  C. Specification and sample robustness (population weights, Louisiana timing, early-option states,
     2008-2022 extension, placebo treatment timing)
  D. Sensitivity to violations of parallel trends: relative-magnitudes bounds in the spirit of
     Rambachan & Roth (2023), simplified implementation (see bounds_rm())

Input : data/processed/county_panel_main.csv, data/processed/county_panel.csv
Output: output/tables/table6-9*.csv, output/figures/fig5-7*.png
"""
import os
import sys
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from did_utils import cs_did  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "output", "tables")
FIG = os.path.join(ROOT, "output", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
N_BOOT = 999
MAIN = "uninsured_rate_le138"
COVS = ["x_poverty", "x_log_income", "x_log_pop", "x_rural", "x_bachelors"]
EARLY_OPTION = ["CA", "CT", "MN", "NJ", "WA"]

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
})


# ------------------------------------------------------------------ data
def add_baseline(d, base_year=2013):
    """Time-invariant baseline covariates and weights, measured in 2013 (before any expansion)."""
    b = d[d.year == base_year].set_index("county_id")
    x = pd.DataFrame({
        "x_poverty": b.poverty_rate, "x_log_income": np.log(b.median_hh_income),
        "x_log_pop": np.log(b.population), "x_rural": b.rural, "x_bachelors": b.pct_bachelors_2008_12,
        "w_pop_le138": b.pop_18_64_le138, "w_pop": b.population})
    return d.drop(columns=[c for c in x.columns if c in d.columns]).merge(x, left_on="county_id", right_index=True)


def balanced(d, cols):
    """Keep counties observed in every sample year with no missing values in `cols`
    (also drops counties that appear or disappear, e.g. Connecticut's 2022 switch to planning regions)."""
    cols = [cols] if isinstance(cols, str) else cols
    n_years = d.year.nunique()
    ok = d.groupby("county_id")[cols].apply(lambda s: len(s) == n_years and s.notna().all().all())
    return d[d.county_id.isin(ok[ok].index)].copy()


def load_main():
    d = pd.read_csv(os.path.join(ROOT, "data", "processed", "county_panel_main.csv"),
                    dtype={"fips": str, "state_fips": str})
    d["state_id"] = d.state_fips.astype(int)
    return add_baseline(d)


def load_extended(last_year=2022):
    d = pd.read_csv(os.path.join(ROOT, "data", "processed", "county_panel.csv"),
                    dtype={"fips": str, "state_fips": str})
    d = d[(d.year <= last_year) & (d.early_coverage_exclude == 0)].copy()
    d.loc[d.treat_year > last_year, "treat_year"] = 0
    d["post"] = ((d.treat_year > 0) & (d.year >= d.treat_year)).astype(int)
    d["state_id"] = d.state_fips.astype(int)
    return add_baseline(d)


def summarize(r, label, outcome):
    return {"specification": label, "outcome": outcome, "att": r["overall_att"], "se": r["overall_se"],
            "ci_low": r["overall_att"] - 1.96 * r["overall_se"], "ci_high": r["overall_att"] + 1.96 * r["overall_se"],
            "pretrend_p": r["pretrend_p"], "n_counties": r["n_units"], "n_states": r["n_clusters"]}


# ------------------------------------------------------------------ A. 2SLS
def iv_analysis(d):
    """
    Endogenous regressor: % of adults 18-64 uninsured (all incomes), the county-wide coverage measure.
    Instrument: state Medicaid expansion in effect (post). Outcomes: county labor-market measures.
    (1) TWFE-IV with county and year fixed effects (classic 2SLS);
    (2) Wald-DID: ratio of Callaway-Sant'Anna ATTs (reduced form / first stage), which avoids the
        staggered-timing problems of TWFE; CI from the joint state-cluster bootstrap.
    """
    endog = "uninsured_rate_all"
    outcomes = {"emp_pop_ratio": "Employment / population (pp)", "unemployment_rate": "Unemployment rate (pp)",
                "log_health_emp": "Log health care employment"}
    rows = []
    for y, lab in outcomes.items():
        s = balanced(d, [y, endog])
        fs = pf.feols(f"{endog} ~ post | county_id + year", data=s, vcov={"CRV1": "state_fips"}).tidy().loc["post"]
        rf = pf.feols(f"{y} ~ post | county_id + year", data=s, vcov={"CRV1": "state_fips"}).tidy().loc["post"]
        iv = pf.feols(f"{y} ~ 1 | county_id + year | {endog} ~ post", data=s, vcov={"CRV1": "state_fips"})
        ivt = iv.tidy().loc[endog]
        ols = pf.feols(f"{y} ~ {endog} | county_id + year", data=s, vcov={"CRV1": "state_fips"}).tidy().loc[endog]
        # Wald-DID with CS; identical seed and clusters => identical bootstrap draws for both pieces
        r_y = cs_did(s, y, n_boot=N_BOOT)
        r_d = cs_did(s, endog, n_boot=N_BOOT)
        ratio = r_y["overall_att"] / r_d["overall_att"]
        bratio = r_y["boot_overall"] / r_d["boot_overall"]
        lo, hi = np.nanpercentile(bratio, [2.5, 97.5])
        rows.append({
            "outcome": y, "label": lab, "n_counties": s.county_id.nunique(), "n_states": s.state_fips.nunique(),
            "first_stage_coef": fs["Estimate"], "first_stage_se": fs["Std. Error"],
            "first_stage_F": (fs["Estimate"] / fs["Std. Error"]) ** 2,
            "reduced_form_coef": rf["Estimate"], "reduced_form_se": rf["Std. Error"],
            "ols_coef": ols["Estimate"], "ols_se": ols["Std. Error"],
            "twfe_iv_coef": ivt["Estimate"], "twfe_iv_se": ivt["Std. Error"],
            "twfe_iv_ci_low": ivt["2.5%"], "twfe_iv_ci_high": ivt["97.5%"],
            "cs_first_stage": r_d["overall_att"], "cs_reduced_form": r_y["overall_att"],
            "cs_wald_did": ratio, "cs_wald_did_ci_low": lo, "cs_wald_did_ci_high": hi,
        })
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table6_2sls_wald_did.csv"), index=False)
    return t


# ------------------------------------------------------------------ B. estimators
def did2s_event(d, y, lo=-5, hi=5):
    s = d.copy()
    s["rel"] = np.where(s.treat_year > 0, (s.year - s.treat_year).clip(lo - 1, hi), -1).astype(int)
    f = pf.did2s(s, yname=y, first_stage="~ 0 | county_id + year", second_stage="~ i(rel, ref=-1)",
                 treatment="post", cluster="state_id")
    t = f.tidy().reset_index()
    t["e"] = t.Coefficient.str.extract(r"\[?(-?\d+)\]?$").astype(int)
    static = pf.did2s(s, yname=y, first_stage="~ 0 | county_id + year", second_stage="~ post",
                      treatment="post", cluster="state_id").tidy().loc["post"]
    t = t.rename(columns={"Estimate": "att", "Std. Error": "se"})[["e", "att", "se"]]
    return t[(t.e >= lo) & (t.e <= hi)], static


def sun_abraham_event(d, y):
    f = pf.event_study(d, yname=y, idname="county_id", tname="year", gname="treat_year",
                       estimator="saturated", cluster="state_id")
    a = f.aggregate().reset_index()
    a = a.rename(columns={"period": "e", "Estimate": "att", "Std. Error": "se"})
    a["e"] = a.e.astype(float).astype(int)
    a = pd.concat([a[["e", "att", "se"]], pd.DataFrame([{"e": -1, "att": 0.0, "se": 0.0}])]).sort_values("e")
    return a


def estimator_comparison(d):
    s = balanced(d, MAIN)
    res = {
        "CS, never-treated controls (main)": cs_did(s, MAIN, n_boot=N_BOOT),
        "CS, not-yet-treated controls": cs_did(s, MAIN, n_boot=N_BOOT, control="notyet"),
        "CS, covariate-adjusted": cs_did(s, MAIN, n_boot=N_BOOT, covariates=COVS),
    }
    rows = [summarize(r, k, MAIN) for k, r in res.items()]
    g_ev, g_static = did2s_event(s, MAIN)
    rows.append({"specification": "Gardner two-stage DID (did2s)", "outcome": MAIN, "att": g_static["Estimate"],
                 "se": g_static["Std. Error"], "ci_low": g_static["2.5%"], "ci_high": g_static["97.5%"],
                 "pretrend_p": np.nan, "n_counties": s.county_id.nunique(), "n_states": s.state_fips.nunique()})
    sa_ev = sun_abraham_event(s, MAIN)
    tw = pf.feols(f"{MAIN} ~ post | county_id + year", data=s, vcov={"CRV1": "state_fips"}).tidy().loc["post"]
    rows.append({"specification": "TWFE (static)", "outcome": MAIN, "att": tw["Estimate"], "se": tw["Std. Error"],
                 "ci_low": tw["2.5%"], "ci_high": tw["97.5%"], "pretrend_p": np.nan,
                 "n_counties": s.county_id.nunique(), "n_states": s.state_fips.nunique()})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table7_estimator_comparison.csv"), index=False)

    evs = []
    for k, r in res.items():
        evs.append(r["event"][["e", "att", "se"]].assign(estimator=k))
    evs.append(g_ev.assign(estimator="Gardner two-stage DID"))
    evs.append(sa_ev.assign(estimator="Sun & Abraham"))
    ev = pd.concat(evs)
    ev = ev[(ev.e >= -5) & (ev.e <= 5)]
    ev.to_csv(os.path.join(TAB, "table7_estimator_comparison_event.csv"), index=False)

    show = [("CS, never-treated controls (main)", "o"), ("CS, covariate-adjusted", "D"),
            ("Gardner two-stage DID", "s"), ("Sun & Abraham", "^")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(-0.5, color=INK2, linewidth=0.8, linestyle=":")
    for i, ((name, mk), col) in enumerate(zip(show, SERIES)):
        e = ev[ev.estimator == name]
        x = e.e + (i - 1.5) * 0.14
        ax.errorbar(x, e.att, yerr=1.96 * e.se, fmt=mk, color=col, markersize=5, elinewidth=1.8, capsize=0, label=name)
    ax.set_xticks(range(-5, 6))
    ax.set_xlabel("Years relative to expansion")
    ax.set_ylabel("Effect on % uninsured (pp)")
    ax.set_title("Four staggered-DID estimators agree (uninsured rate, adults ≤138% FPL)", loc="left", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.text(0.01, 0.01, "95% CIs, clustered by state. Pre-periods: CS and Gardner compare adjacent years; "
             "Sun & Abraham compares each year with year −1.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, "fig5_estimator_comparison.png"))
    plt.close(fig)
    return t, res


# ------------------------------------------------------------------ C. robustness
def robustness(d, outcomes=(MAIN, "emp_pop_ratio")):
    rows = []
    for y in outcomes:
        s = balanced(d, [y] + COVS)
        rows.append(summarize(cs_did(s, y, n_boot=N_BOOT), "Baseline (CS, never-treated)", y))
        rows.append(summarize(cs_did(s, y, n_boot=N_BOOT, control="notyet"), "Not-yet-treated controls", y))
        rows.append(summarize(cs_did(s, y, n_boot=N_BOOT, covariates=COVS), "Covariate-adjusted (2013 baseline)", y))
        w = "w_pop_le138" if y.startswith("uninsured") else "w_pop"
        rows.append(summarize(cs_did(s, y, n_boot=N_BOOT, weights=w), "Population-weighted", y))
        la = s.copy()
        la.loc[la.state_abbr == "LA", "treat_year"] = 2017
        rows.append(summarize(cs_did(la, y, n_boot=N_BOOT), "Louisiana coded as 2017", y))
        rows.append(summarize(cs_did(s[~s.state_abbr.isin(EARLY_OPTION)], y, n_boot=N_BOOT),
                              "Drop early-option states (CA, CT, MN, NJ, WA)", y))
        rows.append(summarize(cs_did(s[s.treat_year != 2019], y, n_boot=N_BOOT), "Drop 2019 cohort (VA, ME)", y))
        ext = balanced(load_extended(), y)
        rows.append(summarize(cs_did(ext, y, n_boot=N_BOOT), "Extended sample 2008-2022 (COVID years)", y))
        # placebo: pretend each cohort expanded 3 years early, using only pre-expansion years 2008-2013
        pl = s[(s.year <= 2013) & (s.treat_year != 2019)].copy()
        pl["treat_year"] = np.where(pl.treat_year > 0, pl.treat_year - 3, 0)
        rows.append(summarize(cs_did(pl, y, n_boot=N_BOOT), "Placebo: fake expansion 3 years early (2008-2013)", y))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table8_robustness.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, y, title in zip(axes, outcomes, ["Uninsured rate, adults ≤138% FPL (pp)", "Employment / population (pp)"]):
        u = t[t.outcome == y].reset_index(drop=True)
        pos = np.arange(len(u))[::-1]
        placebo = u.specification.str.startswith("Placebo").to_numpy()
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.axvline(u.att.iloc[0], color=SERIES[0], linewidth=1, linestyle="--", alpha=0.6)
        ax.errorbar(u.att[~placebo], pos[~placebo], xerr=1.96 * u.se[~placebo], fmt="o", color=SERIES[0],
                    elinewidth=1.8, markersize=5, capsize=0)
        ax.errorbar(u.att[placebo], pos[placebo], xerr=1.96 * u.se[placebo], fmt="s", color=SERIES[1],
                    elinewidth=1.8, markersize=5, capsize=0)
        ax.set_yticks(pos)
        ax.set_yticklabels(u.specification, fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Overall ATT with 95% CI")
    fig.suptitle("Robustness of the Callaway & Sant'Anna estimates (dashed line = baseline; square = placebo)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_robustness.png"))
    plt.close(fig)
    return t


# ------------------------------------------------------------------ D. sensitivity
def bounds_rm(r, mbar_grid=np.arange(0, 3.01, 0.25), post=range(0, 6), pre=range(-5, 0)):
    """
    Relative-magnitudes sensitivity, simplified version of Rambachan & Roth (2023), Delta^RM(Mbar):
    the change in the counterfactual trend between consecutive post-treatment years is assumed to be at
    most Mbar times the largest change between consecutive pre-treatment years.
    With CS's "varying" base period, each pre-period estimate ATT(e<0) is a one-year change, so the
    largest pre-period violation is m = max_e<0 |ATT(e)|. The bias of the post effect at event time e
    (measured from base year -1) can then accumulate to at most (e+1)*Mbar*m, and for the average
    effect over e = 0..5 to at most Mbar*m*mean(e+1).
    Identified set: theta_hat +/- Mbar*m*mean(e+1). CI: 2.5% quantile of the bootstrap lower bound and
    97.5% quantile of the bootstrap upper bound (each draw re-estimates both theta and m).
    This is NOT the optimal (FLCI / conditional-hybrid) inference of the HonestDiD package; it is a
    transparent, conservative approximation.
    """
    post, pre = list(post), list(pre)
    ev = r["event"].set_index("e")
    B = r["boot_event"]
    theta = ev.loc[post, "att"].mean()
    m = ev.loc[pre, "att"].abs().max()
    th_b = B[post].mean(axis=1).to_numpy()
    m_b = B[pre].abs().max(axis=1).to_numpy()
    k = np.mean([e + 1 for e in post])
    rows = []
    for mb in mbar_grid:
        rows.append({"Mbar": mb, "theta": theta, "max_pre_violation": m,
                     "id_set_low": theta - mb * m * k, "id_set_high": theta + mb * m * k,
                     "ci_low": np.nanpercentile(th_b - mb * m_b * k, 2.5),
                     "ci_high": np.nanpercentile(th_b + mb * m_b * k, 97.5)})
    t = pd.DataFrame(rows)
    t["excludes_zero"] = (t.ci_high < 0) | (t.ci_low > 0)
    return t


def plot_sensitivity(t):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, y, title in zip(axes, [MAIN, "emp_pop_ratio"],
                            ["Uninsured rate, adults ≤138% FPL (pp)", "Employment / population (pp)"]):
        u = t[t.outcome == y]
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.vlines(u.Mbar, u.ci_low, u.ci_high, color=SERIES[0], linewidth=2.2, label="95% CI")
        ax.vlines(u.Mbar, u.id_set_low, u.id_set_high, color=SERIES[1], linewidth=5, alpha=0.85, label="Identified set")
        ax.set_xlabel("M̄ (post-period trend change relative to largest pre-period change)")
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(fontsize=8.5, loc="upper left")
        robust = u[u.excludes_zero]
        if robust.empty:
            note = "CI includes 0 even with exact\nparallel trends (M̄ = 0)"
        else:
            note = f"CI excludes 0 for M̄ ≤ {robust.Mbar.max():.2f}"
        ax.text(0.02, 0.04, note, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, color=INK2)
    axes[0].set_ylabel("Average effect, years 0-5")
    fig.suptitle("Sensitivity to violations of parallel trends (relative-magnitudes bounds, simplified Rambachan & Roth)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig7_sensitivity_parallel_trends.png"))
    plt.close(fig)


def sensitivity(res_main, d):
    s = balanced(d, "emp_pop_ratio")
    r_emp = cs_did(s, "emp_pop_ratio", n_boot=N_BOOT)
    out = []
    for y, r in [(MAIN, res_main), ("emp_pop_ratio", r_emp)]:
        out.append(bounds_rm(r).assign(outcome=y))
    t = pd.concat(out)
    t.to_csv(os.path.join(TAB, "table9_sensitivity_relative_magnitudes.csv"), index=False)

    plot_sensitivity(t)
    return t


def main():
    pd.set_option("display.width", 220)
    d = load_main()
    iv = iv_analysis(d)
    print("\nTABLE 6  2SLS / Wald-DID\n", iv.drop(columns=["label"]).round(4).T.to_string())
    est, res = estimator_comparison(d)
    print("\nTABLE 7  Estimator comparison\n", est.round(3).to_string(index=False))
    rob = robustness(d)
    print("\nTABLE 8  Robustness\n", rob.round(3).to_string(index=False))
    sen = sensitivity(res["CS, never-treated controls (main)"], d)
    print("\nTABLE 9  Sensitivity\n", sen.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
