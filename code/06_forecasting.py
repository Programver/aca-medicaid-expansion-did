"""
06_forecasting.py
Predictive module (not causal): forecasting monthly state unemployment rates with
  1. Naive random walk            (benchmark: next value = last value)
  2. ARIMA, one model per state   (order chosen by AIC; statsmodels)
  3. Gradient boosting, global    (one model for all states; lagged changes as features; scikit-learn)
  4. LSTM, global                 (recurrent neural network on the last 24 months; PyTorch)

Data  : 51 states, monthly seasonally adjusted unemployment rate (BLS LAUS via FRED), 1976-2019.
Split : training targets <= 2014-12, validation 2015-01..2016-12 (model selection / early stopping),
        test 2017-01..2019-12 (36 months x 51 states; stops before COVID-19).
Horizons: h = 1 and h = 12 months ahead, rolling forecast origin (each forecast uses only data
        available at its origin). ML models predict the change y[t+h] - y[t] ("direct" strategy).
Comparison: RMSE, MAE; Diebold-Mariano test of equal squared-error loss vs ARIMA, using the monthly
        cross-state average loss differential and Newey-West standard errors (h-1 lags).

Output: output/tables/table12_*.csv, output/figures/fig11-12*.png
"""
import itertools
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_style as ps  # noqa: E402

ps.apply()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "output", "tables")
FIG = os.path.join(ROOT, "output", "figures")
SEED = 7
LAGS = 24
HORIZONS = (1, 12)
TRAIN_END, VAL_END, TEST_END = pd.Timestamp("2014-12-01"), pd.Timestamp("2016-12-01"), pd.Timestamp("2019-12-01")
TEST_START = pd.Timestamp("2017-01-01")
MODELS = ["Naive (random walk)", "ARIMA", "Gradient boosting", "LSTM"]

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(4)


def load():
    s = pd.read_csv(os.path.join(ROOT, "data", "processed", "state_unemployment_monthly.csv"), parse_dates=["date"])
    s = s[s.date <= TEST_END]
    return s.pivot(index="date", columns="state_abbr", values="unemployment_rate").asfreq("MS")


# ------------------------------------------------------------------ supervised samples for ML models
def make_samples(Y, h):
    """One row per (state, origin t): features from y[t-LAGS+1..t], target y[t+h] - y[t]."""
    rows = []
    for st in Y.columns:
        y = Y[st].to_numpy()
        dates = Y.index
        dy = np.diff(y, prepend=np.nan)
        for i in range(LAGS, len(y) - h):
            seq = np.column_stack([dy[i - LAGS + 1:i + 1], y[i - LAGS + 1:i + 1] / 10.0])
            rows.append((st, dates[i], dates[i + h], y[i], y[i + h], seq))
    df = pd.DataFrame(rows, columns=["state", "origin", "target_date", "y_origin", "y_target", "seq"])
    df["target"] = df.y_target - df.y_origin
    return df


def split(df):
    tr = df[df.target_date <= TRAIN_END]
    va = df[(df.target_date > TRAIN_END) & (df.target_date <= VAL_END)]
    te = df[(df.target_date >= TEST_START) & (df.target_date <= TEST_END)]
    return tr, va, te


def tab_features(df):
    seq = np.stack(df.seq.to_numpy())
    return np.column_stack([seq[:, :, 0], seq[:, -1, 1]])      # 24 lagged changes + current level


# ------------------------------------------------------------------ models
def fit_gbm(tr, va, te):
    best, best_rmse = None, np.inf
    for lr, leaf in itertools.product([0.03, 0.1], [20, 50]):
        m = HistGradientBoostingRegressor(learning_rate=lr, max_iter=1000, min_samples_leaf=leaf, early_stopping=True,
                                          validation_fraction=0.15, random_state=SEED)
        m.fit(tab_features(tr), tr.target)
        r = np.sqrt(np.mean((m.predict(tab_features(va)) - va.target) ** 2))
        if r < best_rmse:
            best, best_rmse = (lr, leaf, m.n_iter_), r
    lr, leaf, n_iter = best
    m = HistGradientBoostingRegressor(learning_rate=lr, max_iter=n_iter, min_samples_leaf=leaf, early_stopping=False,
                                      random_state=SEED)
    trva = pd.concat([tr, va])
    m.fit(tab_features(trva), trva.target)
    return te.y_origin.to_numpy() + m.predict(tab_features(te)), {"learning_rate": lr, "min_samples_leaf": leaf,
                                                                    "iterations": n_iter, "val_rmse": best_rmse}


class LSTMNet(torch.nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=2, hidden_size=hidden, num_layers=1, batch_first=True)
        self.drop = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


def fit_lstm(tr, va, te, epochs=80, patience=10):
    torch.manual_seed(SEED)
    to_t = lambda d: (torch.tensor(np.stack(d.seq.to_numpy()), dtype=torch.float32),  # noqa: E731
                      torch.tensor(d.target.to_numpy(), dtype=torch.float32))
    Xtr, ytr = to_t(tr)
    Xva, yva = to_t(va)
    Xte, _ = to_t(te)
    net = LSTMNet()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    lossf = torch.nn.MSELoss()
    gen = torch.Generator().manual_seed(SEED)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(net(Xtr[b]), ytr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(torch.sqrt(lossf(net(Xva), yva)))
        hist.append(v)
        if v < best - 1e-4:
            best, best_state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(Xte).numpy()
    return te.y_origin.to_numpy() + pred, {"epochs_run": len(hist), "best_epoch": int(np.argmin(hist)) + 1,
                                           "val_rmse": best}


def arima_forecasts(Y, te_index):
    """Order (p,1,q) by AIC on data through 2016-12; parameters fixed; rolling origins over the test window."""
    preds, orders = {}, {}
    for st in Y.columns:
        y = Y[st]
        fit_y = y[y.index <= VAL_END]
        best = None
        for p, q in itertools.product(range(0, 4), range(0, 3)):
            try:
                r = ARIMA(fit_y, order=(p, 1, q), trend="n").fit()
            except Exception:
                continue
            if best is None or r.aic < best.aic:
                best = r
        orders[st] = best.model.order
        for h in HORIZONS:
            for target in pd.date_range(TEST_START, TEST_END, freq="MS"):
                origin = target - pd.DateOffset(months=h)
                r_o = best.apply(y[y.index <= origin])
                preds[(st, h, target)] = float(r_o.forecast(h).iloc[-1])
    return preds, orders


# ------------------------------------------------------------------ evaluation
def dm_test(e_model, e_bench, dates, h):
    """Diebold-Mariano on squared errors; d_t = monthly cross-state mean of e_model^2 - e_bench^2."""
    d = pd.Series(e_model ** 2 - e_bench ** 2).groupby(np.asarray(dates)).mean().to_numpy()
    T, dbar = len(d), d.mean()
    lag = max(h - 1, 0)
    gamma = [np.mean((d[k:] - dbar) * (d[:T - k] - dbar)) for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    stat = dbar / np.sqrt(var / T)
    return stat, 2 * (1 - stats.t.cdf(abs(stat), T - 1))


def main():
    Y = load()
    print(f"Panel: {Y.shape[1]} states, {Y.index.min():%Y-%m} to {Y.index.max():%Y-%m}")
    arima_pred, orders = arima_forecasts(Y, None)
    results, details, allpred = [], [], []
    for h in HORIZONS:
        df = make_samples(Y, h)
        tr, va, te = split(df)
        te = te.reset_index(drop=True)
        p_naive = te.y_origin.to_numpy()
        p_arima = np.array([arima_pred[(s, h, t)] for s, t in zip(te.state, te.target_date)])
        p_gbm, info_g = fit_gbm(tr, va, te)
        p_lstm, info_l = fit_lstm(tr, va, te)
        details += [dict(model="Gradient boosting", h=h, **info_g), dict(model="LSTM", h=h, **info_l)]
        preds = dict(zip(MODELS, [p_naive, p_arima, p_gbm, p_lstm]))
        y = te.y_target.to_numpy()
        e_arima = p_arima - y
        for name, p in preds.items():
            e = p - y
            row = {"horizon_months": h, "model": name, "rmse": np.sqrt(np.mean(e ** 2)), "mae": np.mean(np.abs(e)),
                   "n_forecasts": len(e)}
            if name != "ARIMA":
                row["dm_stat_vs_arima"], row["dm_p_vs_arima"] = dm_test(e, e_arima, te.target_date, h)
            results.append(row)
            allpred.append(pd.DataFrame({"state": te.state, "target_date": te.target_date, "horizon": h,
                                         "model": name, "forecast": p, "actual": y}))
        print(f"h={h}: train {len(tr):,}  val {len(va):,}  test {len(te):,} samples")
    res = pd.DataFrame(results)
    res["rmse_relative_to_naive"] = res.rmse / res.groupby("horizon_months").rmse.transform(
        lambda s: s[res.loc[s.index, "model"] == MODELS[0]].iloc[0])
    res.to_csv(os.path.join(TAB, "table12_forecast_accuracy.csv"), index=False)
    pd.DataFrame(details).to_csv(os.path.join(TAB, "table12_ml_model_details.csv"), index=False)
    pd.Series({k: str(v) for k, v in orders.items()}, name="arima_order").to_csv(os.path.join(TAB, "table12_arima_orders.csv"))
    P = pd.concat(allpred)
    P.to_csv(os.path.join(TAB, "table12_forecasts_test_period.csv"), index=False)

    # ---- figure: accuracy
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, h in zip(axes, HORIZONS):
        r = res[res.horizon_months == h].set_index("model").loc[MODELS]
        bars = ax.bar(range(4), r.rmse, color=ps.SERIES, width=0.6)
        for b, v in zip(bars, r.rmse):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color=ps.INK)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Naive", "ARIMA", "Gradient\nboosting", "LSTM"], fontsize=9)
        ax.set_title(f"{h}-month-ahead forecasts", loc="left", fontsize=10)
        ax.set_ylabel("RMSE (pp), test 2017-2019")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Forecast accuracy for monthly state unemployment rates (51 states × 36 months)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig11_forecast_accuracy.png"))
    plt.close(fig)

    # ---- figure: example states, 12-month-ahead forecasts
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, st in zip(axes, ["LA", "CA"]):
        hist = Y[st][(Y.index >= "2014-01-01")]
        ax.plot(hist.index, hist, color=ps.INK2, linewidth=2, label="Actual")
        q = P[(P.state == st) & (P.horizon == 12)]
        for name, col in zip(MODELS[1:], ps.SERIES[1:]):
            u = q[q.model == name]
            ax.plot(u.target_date, u.forecast, color=col, linewidth=1.8, label=name)
        ax.axvline(TEST_START, color=ps.INK2, linewidth=0.8, linestyle=":")
        ax.set_title(f"{'Louisiana' if st == 'LA' else 'California'}: 12-month-ahead forecasts", loc="left", fontsize=10)
        ax.set_ylabel("Unemployment rate (%)")
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig12_forecast_examples.png"))
    plt.close(fig)

    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(pd.DataFrame(details).round(4).to_string(index=False))
    print("ARIMA orders (count):", pd.Series(orders).astype(str).value_counts().head(6).to_dict())


if __name__ == "__main__":
    main()
