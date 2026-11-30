"""
02_descriptives_did.py
Step 2 of the analysis: descriptive statistics, baseline two-way fixed effects (TWFE) DID,
Goodman-Bacon decomposition, and the main Callaway & Sant'Anna (2021) staggered DID event studies.

Input : data/processed/county_panel_main.csv  (2008-2019, 2,970 counties, 45 states)
Output: output/tables/*.csv|.md, output/figures/*.png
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
from did_utils import bacon_decomp, cs_did  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "output", "tables")
FIG = os.path.join(ROOT, "output", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
N_BOOT = 999

OUTCOMES = {
    "uninsured_rate_le138": "Uninsured rate, adults 18-64 ≤138% FPL (pp)",
    "uninsured_rate_all": "Uninsured rate, adults 18-64, all incomes (pp)",
    "unemployment_rate": "Unemployment rate (pp)",
    "emp_pop_ratio": "Employment-to-population ratio (pp)",
    "log_health_emp": "Log private health care employment",
    "log_health_wage": "Log avg. weekly wage, private health care",
}

# ---- chart style (reference palette, light surface; text in neutral inks, never series colors)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # categorical slots 1-4, fixed order
NEUTRAL = "#8c8c8c"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
})


def load():
    d = pd.read_csv(os.path.join(ROOT, "data", "processed", "county_panel_main.csv"),
                    dtype={"fips": str, "state_fips": str})
    d["group"] = np.where(d.treat_year > 0, "Expansion (by 2019)", "Non-expansion")
    return d


def balanced(d, y):
    """Counties observed in every year for outcome y (needed for the 2x2-based estimators)."""
    ok = d.groupby("county_id")[y].apply(lambda s: s.notna().all())
    return d[d.county_id.isin(ok[ok].index)].copy()


# ------------------------------------------------------------------ 1. Descriptives
def table1(d):
    pre = d[d.year == 2013]
    vars_ = {"uninsured_rate_le138": "Uninsured rate, ≤138% FPL (%)", "uninsured_rate_all": "Uninsured rate, all incomes (%)",
             "unemployment_rate": "Unemployment rate (%)", "emp_pop_ratio": "Employment / population (%)",
             "health_emp_per_1000": "Health care jobs per 1,000 residents", "wkly_wage_health": "Health care weekly wage ($)",
             "poverty_rate": "Poverty rate (%)", "median_hh_income": "Median household income ($)",
             "population": "Population", "rural": "Rural (nonmetro) county (share)",
             "pct_bachelors_2008_12": "Adults with bachelor's degree (%)"}
    rows = []
    for v, lab in vars_.items():
        a = pre.loc[pre.group == "Expansion (by 2019)", v].dropna()
        b = pre.loc[pre.group == "Non-expansion", v].dropna()
        rows.append({"Variable": lab, "Expansion mean": a.mean(), "Expansion SD": a.std(),
                     "Non-expansion mean": b.mean(), "Non-expansion SD": b.std(), "Difference": a.mean() - b.mean()})
    t = pd.DataFrame(rows)
    n = pre.groupby("group").size()
    t.loc[len(t)] = ["Counties", n["Expansion (by 2019)"], np.nan, n["Non-expansion"], np.nan, np.nan]
    t.loc[len(t)] = ["States", pre[pre.group == "Expansion (by 2019)"].state_abbr.nunique(), np.nan,
                     pre[pre.group == "Non-expansion"].state_abbr.nunique(), np.nan, np.nan]
    t.to_csv(os.path.join(TAB, "table1_pre_period_means_2013.csv"), index=False)
    md = t.copy()
    for c in md.columns[1:]:
        md[c] = md[c].map(lambda x: "" if pd.isna(x) else (f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.2f}"))
    with open(os.path.join(TAB, "table1_pre_period_means_2013.md"), "w") as f:
        f.write("Table 1. County characteristics in 2013 (before expansion)\n\n" + md.to_markdown(index=False))
    return t


def fig_trends(d):
    cohorts = [(2014, "Expanded 2014"), (2015, "Expanded 2015"), (2016, "Expanded 2016"), (2019, "Expanded 2019")]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    g = d.groupby(["treat_year", "year"]).apply(
        lambda s: np.average(s.uninsured_rate_le138, weights=s.pop_18_64_le138), include_groups=False).unstack(0)
    ax.plot(g.index, g[0], color=NEUTRAL, linestyle="--", label="Not expanded by 2019")
    ax.text(2019.15, g[0].iloc[-1], "Not expanded", color=INK2, va="center", fontsize=9)
    for (c, lab), col in zip(cohorts, SERIES):
        ax.plot(g.index, g[c], color=col, label=lab, marker="o", markersize=4)
        ax.text(2019.15, g[c].iloc[-1], str(c), color=INK2, va="center", fontsize=9)
    for c, col in zip([2014, 2015, 2016, 2019], SERIES):
        ax.axvline(c - 0.5, color=col, linewidth=1, alpha=0.35)
    ax.set_xlim(2007.6, 2020.2)
    ax.set_ylabel("% uninsured (population-weighted)")
    ax.set_title("Uninsured rate among low-income adults (18–64, ≤138% FPL), by expansion cohort",
                 loc="left", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    fig.text(0.01, 0.01, "Source: Census SAHIE; KFF expansion dates. Vertical lines mark each cohort's first expansion year.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, "fig1_trends_uninsured_by_cohort.png"))
    plt.close(fig)
    g.to_csv(os.path.join(TAB, "fig1_data_trends_by_cohort.csv"))


# ------------------------------------------------------------------ 2. TWFE
def twfe_table(d):
    rows = []
    for y, lab in OUTCOMES.items():
        s = balanced(d, y)
        for wlab, w in [("unweighted", None), ("population-weighted", "population")]:
            f = pf.feols(f"{y} ~ post | county_id + year", data=s, vcov={"CRV1": "state_fips"}, weights=w)
            t = f.tidy().loc["post"]
            rows.append({"outcome": y, "label": lab, "weights": wlab, "coef": t["Estimate"], "se": t["Std. Error"],
                         "p_value": t["Pr(>|t|)"], "ci_low": t["2.5%"], "ci_high": t["97.5%"],
                         "n_obs": f._N, "n_counties": s.county_id.nunique(), "n_states": s.state_fips.nunique(),
                         "pre_mean_treated": s[(s.treat_year > 0) & (s.year < s.treat_year)][y].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table2_twfe_did.csv"), index=False)
    return t


def twfe_event(d, y="uninsured_rate_le138", lo=-6, hi=5):
    s = d.copy()
    s["rel"] = np.where(s.treat_year > 0, (s.year - s.treat_year).clip(lo, hi), -1).astype(int)
    f = pf.feols(f"{y} ~ i(rel, ref=-1) | county_id + year", data=s, vcov={"CRV1": "state_fips"})
    t = f.tidy().reset_index()
    t["e"] = t.Coefficient.str.extract(r"\[?(-?\d+)\]?$").astype(int)
    t = t.rename(columns={"Estimate": "att", "Std. Error": "se", "2.5%": "ci_low", "97.5%": "ci_high"})
    t = pd.concat([t[["e", "att", "se", "ci_low", "ci_high"]],
                   pd.DataFrame([{"e": -1, "att": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0}])]).sort_values("e")
    return t


# ------------------------------------------------------------------ 3. Goodman-Bacon
def bacon(d, y="uninsured_rate_le138", twfe_coef=None):
    tab, total = bacon_decomp(d, y)
    tab.to_csv(os.path.join(TAB, "table3_bacon_decomposition.csv"), index=False)
    summ = tab.groupby("type").apply(lambda s: pd.Series({
        "total_weight": s.weight.sum(), "weighted_avg_estimate": np.average(s.estimate, weights=s.weight),
        "n_comparisons": len(s)}), include_groups=False).reset_index()
    summ.to_csv(os.path.join(TAB, "table3_bacon_summary.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    types = ["Treated vs Never treated", "Earlier vs Later (not yet treated)", "Later vs Earlier (already treated)"]
    markers = ["o", "s", "^"]
    for typ, col, mk in zip(types, SERIES[:3], markers):
        s = tab[tab.type == typ]
        ax.scatter(s.weight, s.estimate, s=55, color=col, marker=mk, edgecolor="white", linewidth=1.5, label=typ, zorder=3)
    ax.axhline(total, color=INK2, linestyle="--", linewidth=1)
    ax.text(ax.get_xlim()[1], total, f"  TWFE = {total:.2f}", color=INK2, va="bottom", ha="right", fontsize=8.5)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xlabel("Weight in TWFE estimate")
    ax.set_ylabel("2×2 DID estimate (pp)")
    ax.set_title("Goodman-Bacon decomposition of the TWFE estimate (uninsured rate, ≤138% FPL)", loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_bacon_decomposition.png"))
    plt.close(fig)
    if twfe_coef is not None:
        assert abs(total - twfe_coef) < 1e-6, "Bacon weighted sum must equal the TWFE coefficient"
    return summ, total


# ------------------------------------------------------------------ 4. Callaway & Sant'Anna
def cs_all(d):
    res, rows, events = {}, [], []
    for y, lab in OUTCOMES.items():
        s = balanced(d, y)
        r = cs_did(s, y, n_boot=N_BOOT)
        res[y] = r
        rows.append({"outcome": y, "label": lab, "overall_att": r["overall_att"], "se": r["overall_se"],
                     "ci_low": r["overall_att"] - 1.96 * r["overall_se"], "ci_high": r["overall_att"] + 1.96 * r["overall_se"],
                     "pretrend_chi2": r["pretrend_chi2"], "pretrend_df": r["pretrend_df"], "pretrend_p": r["pretrend_p"],
                     "n_counties": r["n_units"], "n_states": r["n_clusters"], "bootstrap_draws": r["n_boot"]})
        ev = r["event"].copy()
        ev.insert(0, "outcome", y)
        events.append(ev)
        r["gt"].assign(outcome=y).to_csv(os.path.join(TAB, f"cs_group_time_{y}.csv"), index=False)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(TAB, "table4_callaway_santanna_overall.csv"), index=False)
    pd.concat(events).to_csv(os.path.join(TAB, "table5_callaway_santanna_event_study.csv"), index=False)
    return summ, res


def fig_event_main(cs_ev, tw_ev):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    cs_ev = cs_ev[(cs_ev.e >= -6) & (cs_ev.e <= 5)]
    off = 0.12
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.axvline(-0.5, color=INK2, linewidth=0.8, linestyle=":")
    ax.errorbar(cs_ev.e - off, cs_ev.att, yerr=1.96 * cs_ev.se, fmt="o", color=SERIES[0], markersize=6,
                capsize=0, elinewidth=2, label="Callaway & Sant'Anna (main)")
    ax.errorbar(tw_ev.e + off, tw_ev.att, yerr=1.96 * tw_ev.se, fmt="s", color=SERIES[1], markersize=5,
                capsize=0, elinewidth=2, label="TWFE event study")
    ax.set_xticks(range(-6, 6))
    ax.set_xlabel("Years relative to expansion (−6 and 5 are binned endpoints for TWFE)")
    ax.set_ylabel("Effect on % uninsured (pp)")
    ax.set_title("Event study: Medicaid expansion and the uninsured rate (adults ≤138% FPL)", loc="left", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.text(0.01, 0.01, "95% confidence intervals; standard errors clustered by state (CS: state-cluster bootstrap, 999 draws).",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, "fig2_event_study_uninsured.png"))
    plt.close(fig)


def fig_event_grid(res):
    keys = ["uninsured_rate_all", "unemployment_rate", "emp_pop_ratio", "log_health_emp", "log_health_wage"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, y in zip(axes.flat, keys):
        ev = res[y]["event"]
        ev = ev[(ev.e >= -5) & (ev.e <= 5)]
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.axvline(-0.5, color=INK2, linewidth=0.8, linestyle=":")
        ax.errorbar(ev.e, ev.att, yerr=1.96 * ev.se, fmt="o", color=SERIES[0], markersize=4.5, elinewidth=1.8, capsize=0)
        ax.set_title(OUTCOMES[y], loc="left", fontsize=9)
        ax.set_xticks(range(-5, 6))
        ax.tick_params(labelsize=8)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.6, "Callaway & Sant'Anna event studies\n(never-treated controls).\n\n"
                       "x-axis: years relative to expansion\ny-axis: effect estimate\n"
                       "Bars: 95% CI, state-cluster bootstrap.\n\nHealth care outcomes use counties\n"
                       "with non-suppressed QCEW data in\nevery year.", fontsize=8.5, color=INK2, va="top")
    fig.suptitle("Secondary outcomes: coverage for all incomes and local labor markets", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_event_studies_secondary.png"))
    plt.close(fig)


def main():
    d = load()
    t1 = table1(d)
    fig_trends(d)
    tw = twfe_table(d)
    main_coef = tw[(tw.outcome == "uninsured_rate_le138") & (tw.weights == "unweighted")].coef.iloc[0]
    tw_ev = twfe_event(d)
    tw_ev.to_csv(os.path.join(TAB, "twfe_event_study_uninsured.csv"), index=False)
    bsum, btot = bacon(d, twfe_coef=main_coef)
    cs_summ, res = cs_all(d)
    fig_event_main(res["uninsured_rate_le138"]["event"], tw_ev)
    fig_event_grid(res)

    pd.set_option("display.width", 200)
    print("\nTABLE 1 (2013 means)\n", t1.round(2).to_string(index=False))
    print("\nTABLE 2 TWFE\n", tw[["outcome", "weights", "coef", "se", "p_value", "n_counties", "n_states", "pre_mean_treated"]]
          .round(4).to_string(index=False))
    print(f"\nBACON (sum = {btot:.4f}, TWFE = {main_coef:.4f})\n", bsum.round(3).to_string(index=False))
    print("\nTABLE 4 Callaway-Sant'Anna\n", cs_summ[["outcome", "overall_att", "se", "ci_low", "ci_high", "pretrend_p",
                                                     "n_counties", "n_states"]].round(4).to_string(index=False))
    print("\nCS event study, main outcome\n", res["uninsured_rate_le138"]["event"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
