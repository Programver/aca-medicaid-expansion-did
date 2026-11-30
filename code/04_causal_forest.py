"""
04_causal_forest.py
Heterogeneous effects of Medicaid expansion on coverage with a causal forest (Athey, Tibshirani &
Wager 2019; implemented as CausalForestDML in econml).

Design (a 2x2 DID in first differences, so the forest estimates a conditional DID):
  units     : counties in states that expanded in 2014 (T = 1) vs states not expanded by 2019 (T = 0)
  outcome   : change in % uninsured (adults 18-64, <=138% FPL), mean(2014-2019) - mean(2011-2013)
  features X: pre-expansion county characteristics (2013 or earlier)
  identifying assumption: parallel trends conditional on X
Validation of heterogeneity: out-of-sample "sorted group" analysis. Forests are trained on 4/5 of the
states and predict effects for the held-out states (5-fold, grouped by state); counties are then sorted
into quartiles of predicted effect and the *actual* DID is estimated within each quartile.

Output: output/tables/table10_*.csv, output/figures/fig8-9*.png
"""
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as ps  # noqa: E402

ps.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "output", "tables")
FIG = os.path.join(ROOT, "output", "figures")
SEED = 20140101

FEATURES = {
    "uninsured_2013": "Uninsured rate ≤138% FPL, 2013",
    "pretrend_uninsured": "Change in uninsured rate, 2010-2013",
    "poverty_2013": "Poverty rate, 2013",
    "log_income_2013": "Log median household income, 2013",
    "unemployment_2013": "Unemployment rate, 2013",
    "log_pop_2013": "Log population, 2013",
    "rucc_2013": "Rural-urban code (1 = metro ... 9 = remote)",
    "pct_bachelors": "% adults with bachelor's degree",
    "pct_no_hs": "% adults without high school diploma",
}


def build():
    d = pd.read_csv(os.path.join(ROOT, "data", "processed", "county_panel_main.csv"),
                    dtype={"fips": str, "state_fips": str})
    d = d[d.treat_year.isin([0, 2014])]
    y = "uninsured_rate_le138"
    w = d.pivot(index="county_id", columns="year", values=y)
    b = d[d.year == 2013].set_index("county_id")
    c = pd.DataFrame({
        "dY": w[list(range(2014, 2020))].mean(axis=1) - w[[2011, 2012, 2013]].mean(axis=1),
        "T": (b.treat_year == 2014).astype(int),
        "state": b.state_abbr,
        "uninsured_2013": w[2013],
        "pretrend_uninsured": w[2013] - w[2010],
        "poverty_2013": b.poverty_rate,
        "log_income_2013": np.log(b.median_hh_income),
        "unemployment_2013": b.unemployment_rate,
        "log_pop_2013": np.log(b.population),
        "rucc_2013": b.rucc_2013,
        "pct_bachelors": b.pct_bachelors_2008_12,
        "pct_no_hs": b.pct_no_hs_2008_12,
    }).dropna()
    return c


def make_forest():
    return CausalForestDML(
        model_y=RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
        model_t=RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
        discrete_treatment=True, cv=5, n_estimators=2000, min_samples_leaf=10, max_samples=0.45,
        honest=True, inference=True, random_state=SEED, n_jobs=-1)


def did_cluster(s):
    """2x2 DID within a subgroup = difference in mean dY, SE clustered by state."""
    m = smf.ols("dY ~ T", data=s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.state)[0]})
    return m.params["T"], m.bse["T"]


def main():
    c = build()
    X = c[list(FEATURES)].to_numpy()
    groups = pd.factorize(c.state)[0]

    # ---- full-sample forest: ATE, CATEs, feature importance
    cf = make_forest()
    cf.fit(c.dY.to_numpy(), c["T"].to_numpy(), X=X, groups=groups)
    ate = cf.ate_inference(X=X)
    ate_ci = ate.conf_int_mean()
    c["cate"] = cf.effect(X)
    simple_did, simple_se = did_cluster(c)
    imp = pd.DataFrame({"feature": list(FEATURES), "label": list(FEATURES.values()),
                        "importance": cf.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(TAB, "table10_causal_forest_importance.csv"), index=False)

    # ---- out-of-sample sorted-group validation (grouped 5-fold by state)
    c["cate_oos"] = np.nan
    for tr, te in GroupKFold(n_splits=5).split(X, groups=groups):
        f = make_forest()
        f.fit(c.dY.to_numpy()[tr], c["T"].to_numpy()[tr], X=X[tr], groups=groups[tr])
        c.iloc[te, c.columns.get_loc("cate_oos")] = f.effect(X[te])
    c["q_oos"] = pd.qcut(c.cate_oos, 4, labels=["Q1 (largest predicted drop)", "Q2", "Q3", "Q4 (smallest)"])
    gates = []
    for q, s in c.groupby("q_oos", observed=True):
        est, se = did_cluster(s)
        gates.append({"group": q, "predicted_mean": s.cate_oos.mean(), "actual_did": est, "se": se,
                      "n_counties": len(s), "n_treated": int(s["T"].sum())})
    gates = pd.DataFrame(gates)
    top, bot = c[c.q_oos == gates.group.iloc[0]], c[c.q_oos == gates.group.iloc[-1]]
    s2 = pd.concat([top.assign(top=1), bot.assign(top=0)])
    diff = smf.ols("dY ~ T * top", data=s2).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s2.state)[0]})
    gates.to_csv(os.path.join(TAB, "table10_causal_forest_sorted_groups.csv"), index=False)

    # ---- describe who benefits most: characteristics by out-of-sample quartile (treated counties)
    prof = c[c["T"] == 1].groupby("q_oos", observed=True)[list(FEATURES)].mean().T
    prof.index = [FEATURES[i] for i in prof.index]
    prof.to_csv(os.path.join(TAB, "table10_causal_forest_profiles.csv"))

    # ---- subgroup DIDs on the two most important features (transparent check)
    sub = []
    for feat in imp.feature.iloc[:2]:
        c["bin"] = pd.qcut(c[feat], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
        for q, s in c.groupby("bin", observed=True):
            est, se = did_cluster(s)
            sub.append({"feature": FEATURES[feat], "quartile": q, "range": f"{s[feat].min():.2f} – {s[feat].max():.2f}",
                        "did": est, "se": se, "n": len(s)})
    sub = pd.DataFrame(sub)
    sub.to_csv(os.path.join(TAB, "table10_subgroup_did.csv"), index=False)

    summary = pd.DataFrame([{
        "n_counties": len(c), "n_treated": int(c["T"].sum()), "n_states": c.state.nunique(),
        # ATE averages predicted effects over ALL counties (incl. non-expansion ones, which had higher
        # baseline uninsurance); the ATT averages over expansion counties only and is the DID analogue.
        "forest_ate": ate.mean_point, "forest_ate_ci_low": ate_ci[0], "forest_ate_ci_high": ate_ci[1],
        "forest_att_treated": c.loc[c["T"] == 1, "cate"].mean(),
        "forest_mean_cate_controls": c.loc[c["T"] == 0, "cate"].mean(),
        "simple_did": simple_did, "simple_did_se": simple_se,
        "cate_p10": np.percentile(c.cate, 10), "cate_p50": np.percentile(c.cate, 50), "cate_p90": np.percentile(c.cate, 90),
        "top_minus_bottom_quartile": diff.params["T:top"], "top_minus_bottom_se": diff.bse["T:top"],
        "top_minus_bottom_p": diff.pvalues["T:top"],
    }])
    summary.to_csv(os.path.join(TAB, "table10_causal_forest_summary.csv"), index=False)

    # ---- figures
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    i2 = imp.iloc[::-1]
    ax.barh(i2.label, i2.importance, color=ps.SERIES[0], height=0.6)
    ax.set_xlabel("Share of splits (importance)")
    ax.set_title("What drives differences in the effect?", loc="left", fontsize=10)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    x = np.arange(len(gates))
    ax.axhline(0, color=ps.INK2, linewidth=0.8)
    ax.scatter(x - 0.1, gates.predicted_mean, color=ps.SERIES[1], marker="s", s=40, zorder=3, label="Forest prediction (held-out states)")
    ax.errorbar(x + 0.1, gates.actual_did, yerr=1.96 * gates.se, fmt="o", color=ps.SERIES[0], elinewidth=1.8,
                markersize=6, capsize=0, label="Actual DID in group (95% CI)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1\nlargest\npredicted drop", "Q2", "Q3", "Q4\nsmallest\npredicted drop"], fontsize=8.5)
    ax.set_ylabel("Effect on % uninsured (pp)")
    ax.set_title("Out-of-sample check: predicted vs actual effects", loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Causal forest: heterogeneity in the coverage effect (2014 expansion vs non-expansion counties)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig8_causal_forest.png"))
    plt.close(fig)

    feats = list(imp.feature.iloc[:2])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, feat in zip(axes, feats):
        u = sub[sub.feature == FEATURES[feat]].reset_index(drop=True)
        ax.axhline(0, color=ps.INK2, linewidth=0.8)
        ax.axhline(simple_did, color=ps.INK2, linewidth=1, linestyle="--")
        ax.errorbar(range(4), u.did, yerr=1.96 * u.se, fmt="o", color=ps.SERIES[0], elinewidth=2, markersize=6, capsize=0)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{q}\n{r}" for q, r in zip(u.quartile, u.range)], fontsize=8)
        ax.set_title(FEATURES[feat], loc="left", fontsize=10)
    axes[0].set_ylabel("DID effect on % uninsured (pp)")
    axes[0].text(3.3, simple_did, "all counties", color=ps.INK2, fontsize=8, va="bottom", ha="right")
    fig.suptitle("Simple DID by quartile of the two most important features (95% CI, clustered by state)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig9_subgroup_did.png"))
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(summary.round(3).T.to_string())
    print("\nImportance\n", imp[["label", "importance"]].round(3).to_string(index=False))
    print("\nSorted groups (out of sample)\n", gates.round(3).to_string(index=False))
    print("\nProfiles of treated counties by predicted-effect quartile\n", prof.round(2).to_string())
    print("\nSubgroup DIDs\n", sub.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
