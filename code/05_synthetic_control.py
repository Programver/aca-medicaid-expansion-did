"""
05_synthetic_control.py
Case study: Louisiana's Medicaid expansion (implemented 1 July 2016) with the synthetic control method
(Abadie, Diamond & Hainmueller 2010), implemented with pysyncon.

  treated unit : Louisiana
  donor pool   : the 16 states that had not expanded by 2019 (same control group as the DID analysis;
                 Wisconsin excluded because of its partial-coverage waiver)
  pre-period   : 2008-2015 (fit),  post-period: 2016-2019 (2016 is partly treated)
  outcomes     : % uninsured, adults 18-64 <=138% FPL (main); unemployment rate (secondary)
  inference    : in-space placebo test (each donor state treated as if it had expanded in 2016);
                 p-value = rank of Louisiana's post/pre RMSPE ratio among all units.
State values are aggregated from the county data (uninsured and unemployment as ratios of totals,
poverty and income as population-weighted averages).

Output: output/tables/table11_*.csv, output/figures/fig10_synthetic_control_louisiana.png
"""
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pysyncon import Dataprep, Synth
from pysyncon.utils import PlaceboTest

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as ps  # noqa: E402

ps.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "output", "tables")
FIG = os.path.join(ROOT, "output", "figures")
TREATED, T0 = "LA", 2016
YEARS = range(2008, 2020)
PRE = range(2008, 2016)


def state_panel():
    d = pd.read_csv(os.path.join(ROOT, "data", "processed", "county_panel.csv"), dtype={"fips": str, "state_fips": str})
    d = d[d.year.isin(YEARS)]
    g = d.groupby(["state_abbr", "year"])
    s = pd.DataFrame({
        "uninsured_le138": 100 * g.n_uninsured_le138.sum() / g.pop_18_64_le138.sum(),
        "uninsured_all": 100 * g.n_uninsured_all.sum() / g.pop_18_64.sum(),
        "unemployment": 100 * g.unemployed.sum() / g.labor_force.sum(),
        "poverty": g.apply(lambda x: np.average(x.poverty_rate, weights=x.population), include_groups=False),
        "log_income": g.apply(lambda x: np.average(np.log(x.median_hh_income), weights=x.population), include_groups=False),
    }).reset_index()
    meta = d.drop_duplicates("state_abbr").set_index("state_abbr")
    donors = sorted(meta[((meta.treat_year == 0) | (meta.treat_year > 2019)) & (meta.early_coverage_exclude == 0)].index)
    return s, donors


def run(s, donors, outcome, label):
    others = [v for v in ["uninsured_le138", "unemployment", "poverty", "log_income"] if v != outcome]
    dp = Dataprep(
        foo=s, predictors=others, predictors_op="mean", dependent=outcome,
        unit_variable="state_abbr", time_variable="year",
        treatment_identifier=TREATED, controls_identifier=donors,
        time_predictors_prior=PRE, time_optimize_ssr=PRE,
        special_predictors=[(outcome, [y], "mean") for y in (2009, 2011, 2013, 2015)])
    sc = Synth()
    sc.fit(dataprep=dp, optim_method="Nelder-Mead", optim_initial="equal")
    w = sc.weights(round=4)
    w = w[w > 0.001].sort_values(ascending=False)

    Z0, Z1 = dp.make_outcome_mats(time_period=YEARS)
    synth = Z0 @ sc.W
    path = pd.DataFrame({"year": list(YEARS), "louisiana": Z1.to_numpy(), "synthetic": synth.to_numpy()})
    path["gap"] = path.louisiana - path.synthetic
    pre_rmspe = np.sqrt((path[path.year < T0].gap ** 2).mean())
    post_gap = path[path.year >= T0].gap.mean()
    post_gap_full = path[path.year >= T0 + 1].gap.mean()

    # in-space placebo test
    pt = PlaceboTest()
    pt.fit(dataprep=dp, scm=Synth(), scm_options={"optim_method": "Nelder-Mead", "optim_initial": "equal"},
           verbose=False)
    gaps = pt.gaps.copy()
    gaps.index = gaps.index.astype(int)
    pval = pt.pvalue(treatment_time=T0)

    def ratio(g):
        return np.sqrt((g[g.index >= T0] ** 2).mean()) / np.sqrt((g[g.index < T0] ** 2).mean())
    ratios = {u: ratio(gaps[u]) for u in gaps.columns}
    ratios[TREATED] = ratio(path.set_index("year").gap)
    rank = sorted(ratios, key=ratios.get, reverse=True).index(TREATED) + 1
    # Abadie et al. (2010) permutation p-value: share of all units (treated + placebos) whose
    # post/pre RMSPE ratio is at least as large as Louisiana's. With 16 donors the minimum is 1/17.
    p_rank = rank / len(ratios)

    path.to_csv(os.path.join(TAB, f"table11_synth_path_{outcome}.csv"), index=False)
    w.rename("weight").to_csv(os.path.join(TAB, f"table11_synth_weights_{outcome}.csv"))
    res = {"outcome": outcome, "label": label, "pre_rmspe": pre_rmspe, "avg_gap_2016_2019": post_gap,
           "avg_gap_2017_2019": post_gap_full, "placebo_p_value": p_rank, "pysyncon_pvalue": pval,
           "rmspe_ratio_rank": rank,
           "n_units": len(ratios), "donor_weights": "; ".join(f"{k} {v:.3f}" for k, v in w.items())}
    return res, path, gaps


def plot(results):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    for row, (res, path, gaps) in enumerate(results):
        ax = axes[row, 0]
        ax.axvline(T0 - 0.5, color=ps.INK2, linewidth=0.8, linestyle=":")
        ax.plot(path.year, path.louisiana, color=ps.SERIES[0], marker="o", markersize=4, label="Louisiana")
        ax.plot(path.year, path.synthetic, color=ps.NEUTRAL, linestyle="--", label="Synthetic Louisiana")
        ax.set_title(res["label"], loc="left", fontsize=10)
        ax.legend(fontsize=8.5, loc="best")
        ax.text(T0 - 0.4, ax.get_ylim()[0], " expansion\n July 2016", fontsize=8, color=ps.INK2, va="bottom")
        ax = axes[row, 1]
        ax.axhline(0, color=ps.INK2, linewidth=0.8)
        ax.axvline(T0 - 0.5, color=ps.INK2, linewidth=0.8, linestyle=":")
        for u in gaps.columns:
            ax.plot(gaps.index, gaps[u], color="#c8c8c8", linewidth=1)
        ax.plot(path.year, path.gap, color=ps.SERIES[0], linewidth=2.4)
        ax.set_title(f"Gap: Louisiana (blue) vs {len(gaps.columns)} placebo states (gray)", loc="left", fontsize=10)
        ax.text(0.02, 0.04, f"Placebo p-value = {res['placebo_p_value']:.3f} (rank {res['rmspe_ratio_rank']} of {res['n_units']})",
                transform=ax.transAxes, fontsize=8.5, color=ps.INK2)
    for ax in axes.flat:
        ax.set_xticks(range(2008, 2020, 2))
    axes[0, 0].set_ylabel("% uninsured")
    axes[0, 1].set_ylabel("Gap (pp)")
    axes[1, 0].set_ylabel("% unemployed")
    axes[1, 1].set_ylabel("Gap (pp)")
    fig.suptitle("Synthetic control: Louisiana's 2016 Medicaid expansion", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig10_synthetic_control_louisiana.png"))
    plt.close(fig)


def main():
    s, donors = state_panel()
    print("Donor pool:", ", ".join(donors))
    out = [run(s, donors, "uninsured_le138", "Uninsured rate, adults 18-64 ≤138% FPL"),
           run(s, donors, "unemployment", "Unemployment rate")]
    summ = pd.DataFrame([r for r, _, _ in out])
    summ.to_csv(os.path.join(TAB, "table11_synthetic_control_summary.csv"), index=False)
    plot(out)
    pd.set_option("display.width", 200)
    print(summ.drop(columns="label").round(3).T.to_string())
    for r, p, _ in out:
        print(f"\n{r['outcome']}\n", p.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
