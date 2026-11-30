"""
did_utils.py
Transparent implementations of the staggered difference-in-differences tools used in the project.

  cs_did()           Callaway & Sant'Anna (2021) group-time ATTs, unconditional parallel trends,
                     with event-study / overall aggregations and state-cluster bootstrap inference.
  bacon_decomp()     Goodman-Bacon (2021) decomposition of the two-way fixed effects DID estimate.

Both functions take a *balanced* long panel: one row per unit-year, with a cohort column holding the
first treated year (0 = never treated within the sample window).
"""
import numpy as np
import pandas as pd


def _wide(df, y, unit, time):
    w = df.pivot(index=unit, columns=time, values=y)
    if w.isna().any().any():
        raise ValueError(f"{y}: panel must be balanced with no missing values")
    return w


# ------------------------------------------------------------------ Callaway & Sant'Anna (2021)
def cs_did(df, y, unit="county_id", time="year", cohort="treat_year", cluster="state_fips",
           control="never", n_boot=999, seed=12345, weights=None, pretest_window=5, covariates=None):
    """
    ATT(g,t) = E[Y_t - Y_b | G=g] - E[Y_t - Y_b | control]
      b = g-1 for post periods (t >= g); b = t-1 for pre periods ("varying" base period, CS default).
      control = "never"  : never-treated units
              = "notyet" : never-treated + units not yet treated by max(t, b)
    Aggregations follow CS (2021): event-time ATT(e) averages ATT(g, g+e) across cohorts weighted by
    cohort size; the overall ATT averages all post-treatment ATT(g,t) weighted by cohort size.
    Inference: nonparametric cluster bootstrap, resampling clusters (states) with replacement.
    covariates: optional list of time-invariant (baseline) unit covariates. If given, conditional
      parallel trends is imposed with CS's outcome-regression ("reg") estimator: dY is regressed on the
      covariates in the control group, and ATT(g,t) = mean over treated of [dY - X'b_control].
    Bootstrap draws of the event-time and overall estimates are returned (same seed + same clusters
    give identical draws across outcomes, which allows joint inference, e.g. for Wald-DID ratios).
    """
    Y = _wide(df, y, unit, time)
    meta = df.drop_duplicates(unit).set_index(unit).loc[Y.index]
    G = meta[cohort].to_numpy()
    cl = meta[cluster].to_numpy()
    w0 = np.ones(len(Y)) if weights is None else meta[weights].to_numpy(dtype=float)
    years = np.array(Y.columns)
    Ym = Y.to_numpy(dtype=float)
    col = {t: i for i, t in enumerate(years)}
    cohorts = sorted(c for c in np.unique(G) if c > 0 and c > years.min())
    X = None
    if covariates:
        X = np.column_stack([np.ones(len(Y)), meta[covariates].to_numpy(dtype=float)])
        if np.isnan(X).any():
            raise ValueError("covariates contain missing values")

    cells = []                                     # (g, t, base, dY, treated mask, control mask)
    for g in cohorts:
        for t in years[1:]:
            b = g - 1 if t >= g else t - 1
            if b not in col:
                continue
            dY = Ym[:, col[t]] - Ym[:, col[b]]
            tr = G == g
            if control == "never":
                co = G == 0
            else:
                co = (G == 0) | ((G > max(t, b)) & (G != g))
            if co.sum() == 0:
                continue
            cells.append((g, t, b, dY, tr, co))

    def cell_att(uw, dY, tr, co):
        wt, wc = uw * tr, uw * co
        if wt.sum() <= 0 or wc.sum() <= 0:
            return np.nan
        if X is None:
            return np.sum(wt * dY) / wt.sum() - np.sum(wc * dY) / wc.sum()
        sw = np.sqrt(wc[co])
        beta = np.linalg.lstsq(X[co] * sw[:, None], dY[co] * sw, rcond=None)[0]
        return np.sum(wt * (dY - X @ beta)) / wt.sum()

    def estimate(uw):
        att = np.array([cell_att(uw, dY, tr, co) for (_, _, _, dY, tr, co) in cells])
        size = {g: np.sum(uw * (G == g)) for g in cohorts}
        gt = pd.DataFrame({"g": [c[0] for c in cells], "t": [c[1] for c in cells], "att": att})
        gt["e"] = gt.t - gt.g
        gt["n"] = gt.g.map(size)
        ok = gt.dropna(subset=["att"])
        ev = ok.groupby("e").apply(lambda s: np.average(s.att, weights=s.n), include_groups=False)
        post = ok[ok.e >= 0]
        overall = np.average(post.att, weights=post.n)
        return gt, ev, overall

    gt, ev, overall = estimate(w0)

    rng = np.random.default_rng(seed)
    uniq = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in uniq}
    B_gt, B_ev, B_all = [], [], []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        mult = np.zeros(len(Y))
        for c, k in zip(*np.unique(draw, return_counts=True)):
            mult[idx[c]] += k
        g_b, e_b, o_b = estimate(w0 * mult)
        B_gt.append(g_b.att.to_numpy())
        B_ev.append(e_b.reindex(ev.index).to_numpy())
        B_all.append(o_b)
    B_gt, B_ev, B_all = np.array(B_gt), np.array(B_ev), np.array(B_all)

    gt["se"] = np.nanstd(B_gt, axis=0, ddof=1)
    event = pd.DataFrame({"e": ev.index, "att": ev.to_numpy(), "se": np.nanstd(B_ev, axis=0, ddof=1)})
    for d in (gt, event):
        d["ci_low"], d["ci_high"] = d.att - 1.96 * d.se, d.att + 1.96 * d.se
    # joint pre-trend test over the standard window e = -pretest_window ... -1 (bootstrap vcov,
    # using draws in which every pre-period estimate in the window is defined)
    pre_mask = (event.e < 0) & (event.e >= -pretest_window)
    pre = event[pre_mask]
    Bp = B_ev[:, pre_mask.to_numpy()]
    Bp = Bp[~np.isnan(Bp).any(axis=1)]
    chi2 = float(pre.att.to_numpy() @ np.linalg.pinv(np.cov(Bp, rowvar=False)) @ pre.att.to_numpy())
    out = {
        "outcome": y, "control": control,
        "overall_att": overall, "overall_se": np.nanstd(B_all, ddof=1),
        "n_units": len(Y), "n_clusters": len(uniq), "n_boot": len(B_all),
        "gt": gt, "event": event,
        "pretrend_chi2": chi2,
        "pretrend_df": int(len(pre)),
        "boot_event": pd.DataFrame(B_ev, columns=event.e.to_numpy()),
        "boot_overall": B_all,
    }
    from scipy import stats
    out["pretrend_p"] = float(1 - stats.chi2.cdf(out["pretrend_chi2"], out["pretrend_df"]))
    return out


# ------------------------------------------------------------------ Goodman-Bacon (2021)
def bacon_decomp(df, y, unit="county_id", time="year", cohort="treat_year"):
    """
    Decomposes the TWFE coefficient on a binary, absorbing treatment in a balanced panel into
    all 2x2 DIDs (Goodman-Bacon 2021, Theorem 1):
      - "Treated vs Never treated"
      - "Earlier vs Later (later group not yet treated)"   -- clean comparisons
      - "Later vs Earlier (earlier group already treated)" -- the 'forbidden' comparisons
    Returns a table of 2x2 estimates and weights (weights sum to 1) and the weighted sum,
    which equals the TWFE coefficient.
    """
    Y = _wide(df, y, unit, time)
    meta = df.drop_duplicates(unit).set_index(unit).loc[Y.index]
    G = meta[cohort].to_numpy()
    years = np.array(Y.columns)
    T = len(years)
    Ym = Y.to_numpy(dtype=float)
    cohorts = sorted(c for c in np.unique(G) if c > years.min())   # treated within window
    groups = [0] + [c for c in cohorts if c > 0]
    n = {g: np.mean(G == g) for g in groups}
    Dbar = {g: (0.0 if g == 0 else np.mean(years >= g)) for g in groups}
    mean_y = {g: Ym[G == g].mean(axis=0) for g in groups}

    def dd(treat, ctrl, pre_mask, post_mask):
        mt, mc = mean_y[treat], mean_y[ctrl]
        return (mt[post_mask].mean() - mt[pre_mask].mean()) - (mc[post_mask].mean() - mc[pre_mask].mean())

    rows = []
    treated = [g for g in groups if g > 0]
    for k in treated:
        # k vs never treated
        if n[0] > 0:
            nku = n[k] / (n[k] + n[0])
            s = (n[k] + n[0]) ** 2 * nku * (1 - nku) * Dbar[k] * (1 - Dbar[k])
            rows.append(("Treated vs Never treated", k, 0, dd(k, 0, years < k, years >= k), s))
        for l in treated:
            if l <= k:
                continue
            nkl = n[k] / (n[k] + n[l])
            # earlier k treated, later l as control, window before l is treated
            s_k = ((n[k] + n[l]) * (1 - Dbar[l])) ** 2 * nkl * (1 - nkl) * \
                  ((Dbar[k] - Dbar[l]) / (1 - Dbar[l])) * ((1 - Dbar[k]) / (1 - Dbar[l]))
            win = years < l
            rows.append(("Earlier vs Later (not yet treated)", k, l,
                         dd(k, l, win & (years < k), win & (years >= k)), s_k))
            # later l treated, earlier k (already treated) as control, window after k is treated
            s_l = ((n[k] + n[l]) * Dbar[k]) ** 2 * nkl * (1 - nkl) * \
                  (Dbar[l] / Dbar[k]) * ((Dbar[k] - Dbar[l]) / Dbar[k])
            win = years >= k
            rows.append(("Later vs Earlier (already treated)", l, k,
                         dd(l, k, win & (years < l), win & (years >= l)), s_l))
    out = pd.DataFrame(rows, columns=["type", "treated_cohort", "control_cohort", "estimate", "raw_weight"])
    out["weight"] = out.raw_weight / out.raw_weight.sum()
    out = out.drop(columns="raw_weight")
    return out, float((out.estimate * out.weight).sum())
