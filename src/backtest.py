"""Walk-forward runs, VaR backtests and forecast comparison (experiments exp04-exp05).

I_t = 1{r_t < VaR_t}. Kupiec unconditional coverage, Christoffersen independence / conditional coverage,
Dynamic Quantile test (Engle-Manganelli), pinball loss, Diebold-Mariano tests (Newey-West) with Holm
correction, and a DM test pooled across the four assets. valid = Kupiec AND Christoffersen-ind not
rejected at 5%.
"""
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from scipy.special import xlogy

from . import config as C
from .data import safe, cached, loss_series, holm_adjust, test_position


# ------------------------------------------------------------------ walk-forward (exp04)
def network_forecasts(tk, ret, cfgs, dl_models):
    """Walk-forward forecasts of every recurrent model for one asset (cached per configuration hash)."""
    from .models import rnn_walk_forward
    test_pos = test_position(ret)
    fc, per_seed = {}, {}
    for name in dl_models:
        cfg = cfgs[name]
        mode = "finetune" if name == "GRU_FT" else "scratch"
        h = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
        freq = C.RETRAIN_FREQ if mode == "scratch" else f"{C.FT_FREQ}{C.FT_EPOCHS}w{C.FT_WINDOW}"
        path = C.CACHE / f"{safe(tk)}_{cfg['cell']}_{h}_{mode}{freq}_s{C.N_SEEDS}_{C.TAG}.pkl"
        fc[name], per_seed[name] = cached(path, lambda cfg=cfg, mode=mode: rnn_walk_forward(ret, test_pos, cfg, mode=mode))
    return fc, per_seed


def add_combos(fc):
    for name, members in C.COMBOS.items():
        if all(m in fc for m in members):
            fc[name] = sum(fc[m] for m in members) / len(members)
    return fc


# ------------------------------------------------------------------ coverage tests
def kupiec_uc(h, alpha):
    n, x = len(h), int(np.sum(h))
    phat = x / n
    ll0 = xlogy(n - x, 1 - alpha) + xlogy(x, alpha)
    ll1 = xlogy(n - x, 1 - phat) + xlogy(x, phat)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return lr, chi2.sf(lr, 1)


def christoffersen_ind(h):
    a, b = h[:-1], h[1:]
    n00 = int(np.sum((a == 0) & (b == 0))); n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0))); n11 = int(np.sum((a == 1) & (b == 1)))
    p01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_ind = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    ll_pool = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    lr = max(-2.0 * (ll_pool - ll_ind), 0.0)
    return lr, chi2.sf(lr, 1)


def dq_test(h, var, alpha, lags=4):
    h = np.asarray(h, float); var = np.asarray(var, float); T = len(h)
    if T < lags + 20 or h.sum() < 2:
        return np.nan
    hit = h - alpha
    X = np.column_stack([np.ones(T - lags)] + [hit[lags - k:T - k] for k in range(1, lags + 1)] + [var[lags:]])
    beta = np.linalg.lstsq(X, hit[lags:], rcond=None)[0]
    stat = beta @ (X.T @ X) @ beta / (alpha * (1 - alpha))
    return chi2.sf(stat, X.shape[1])


def evaluate_var(actual, var, alpha):
    a, v = np.asarray(actual, float), np.asarray(var, float)
    h = (a < v).astype(int)
    n, x = len(h), int(h.sum())
    lr_uc, p_uc = kupiec_uc(h, alpha)
    lr_ind, p_ind = christoffersen_ind(h)
    return {"n": n, "violations": x, "viol_rate": x / n, "viol_ratio": x / n / alpha,
            "kupiec_p": p_uc, "christ_ind_p": p_ind, "christ_cc_p": chi2.sf(lr_uc + lr_ind, 2),
            "dq_p": dq_test(h, v, alpha), "pinball": float(np.mean(loss_series(a, v, alpha))),
            "mean_VaR": float(v.mean())}


def backtest_table(ret, forecasts, regimes=C.REGIMES, min_obs=20):
    rows = []
    for name, F in forecasts.items():
        for a in C.ALPHAS:
            for rname, (s, e) in regimes.items():
                idx = F.index[(F.index >= s) & (F.index < e)]
                if len(idx) < min_obs:
                    continue
                rows.append({"model": name, "alpha": a, "regime": rname,
                             **evaluate_var(ret.loc[idx].values, F.loc[idx, a].values, a)})
    out = pd.DataFrame(rows)
    out["valid"] = (out["kupiec_p"] >= 0.05) & (out["christ_ind_p"] >= 0.05)
    return out


# ------------------------------------------------------------------ Diebold-Mariano (exp05)
def dm_test(actual, var_ref, var_alt, alpha, max_lag=5):
    """d_t = L_ref - L_alt; mean(d) > 0 means the ALT model has the lower loss."""
    d = loss_series(actual, var_ref, alpha) - loss_series(actual, var_alt, alpha)
    T, dbar = len(d), d.mean()
    e = d - dbar
    lrv = e @ e / T
    for l in range(1, max_lag + 1):
        lrv += 2 * (1 - l / (max_lag + 1)) * (e[l:] @ e[:-l]) / T
    if lrv <= 0:
        return dbar, np.nan, np.nan
    stat = dbar / np.sqrt(lrv / T)
    return dbar, stat, 2 * norm.sf(abs(stat))


def dm_pairs(ret, forecasts, pairs, regimes, min_obs=60):
    rows = []
    for ref, alt in pairs:
        if ref not in forecasts or alt not in forecasts:
            continue
        for a in C.ALPHAS:
            for rname, (s, e) in regimes.items():
                idx = forecasts[alt].index[(forecasts[alt].index >= s) & (forecasts[alt].index < e)]
                if len(idx) < min_obs:
                    continue
                dbar, stat, p = dm_test(ret.loc[idx].values, forecasts[ref].loc[idx, a].values,
                                        forecasts[alt].loc[idx, a].values, a)
                rows.append({"ref": ref, "model": alt, "alpha": a, "regime": rname,
                             "loss_ref-loss_model": dbar, "DM_stat": stat, "p_value": p})
    return pd.DataFrame(rows)


def add_holm(df):
    if df.empty:
        return df
    df = df.copy()
    df["p_holm"] = df.groupby(["ticker", "alpha", "regime"])["p_value"].transform(
        lambda s: pd.Series(holm_adjust(s.to_numpy()), index=s.index))
    return df


def dm_pooled(ALL, pair, alpha, max_lag=5):
    """Cross-asset pooled DM: per asset d_t = (L_ref - L_alt) / mean(L_ref), averaged date by date across
    assets (keeps the cross-asset correlation in the Newey-West variance). > 0 = challenger better."""
    ref, alt = pair
    ds = []
    for tk, R in ALL.items():
        fc = R["forecasts"]
        if ref not in fc or alt not in fc:
            continue
        idx = fc[alt].index
        y = R["ret"].loc[idx].values
        lr = loss_series(y, fc[ref].loc[idx, alpha].values, alpha)
        la = loss_series(y, fc[alt].loc[idx, alpha].values, alpha)
        ds.append(pd.Series((lr - la) / lr.mean(), index=idx, name=tk))
    if not ds:
        return None
    d = pd.concat(ds, axis=1).mean(axis=1).dropna().to_numpy()
    T, dbar = len(d), d.mean(); e = d - dbar
    lrv = e @ e / T + sum(2 * (1 - l / (max_lag + 1)) * (e[l:] @ e[:-l]) / T for l in range(1, max_lag + 1))
    if lrv <= 1e-18:
        return {"n_assets": len(ds), "rel_loss_gain": dbar, "DM_stat": np.nan, "p_value": np.nan}
    stat = dbar / np.sqrt(lrv / T)
    return {"n_assets": len(ds), "rel_loss_gain": dbar, "DM_stat": stat, "p_value": 2 * norm.sf(abs(stat))}


def hypothesis_pairs(dl_models):
    pairs = {"H1 GRU vs LSTM": ("LSTM", "GRU"), "H2 TPE vs random": ("GRU_RS", "GRU"),
             "H3 robust vs mean obj.": ("GRU_meanobj", "GRU"), "H4 hybrid vs plain": ("GRU", "GARCH-GRU")}
    if "GARCH-GRU" not in dl_models and "GRU_ewma" in dl_models:
        pairs["H4 hybrid vs plain"] = ("GRU_ewma", "GRU")
    return pairs


def pooled_table(ALL, pairs, label="hypothesis"):
    rows = []
    for h, pr in pairs.items():
        for a in C.ALPHAS:
            r = dm_pooled(ALL, pr, a)
            if r:
                rows.append({label: h, "ref": pr[0], "challenger": pr[1], "VaR": f"{int((1 - a) * 100)}%", **r})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm_adjust(df["p_value"].to_numpy())
    return df


def scorecard(results):
    """Descriptive ranking from regime-level calibration and full-sample pinball loss (not a test)."""
    reg = results[results.regime != "Full test"].copy()
    reg["abs_dev"] = (reg["viol_ratio"] - 1).abs()
    reg["kupiec_ok"] = reg["kupiec_p"] >= 0.05
    s = reg.groupby(["ticker", "model"]).agg(mean_abs_ratio_dev=("abs_dev", "mean"),
                                             share_kupiec_ok=("kupiec_ok", "mean"),
                                             share_valid=("valid", "mean")).reset_index()
    full = results[results.regime == "Full test"].copy()
    full["pinball_rel"] = full["pinball"] / full.groupby(["ticker", "alpha"])["pinball"].transform("mean")
    pr = full.groupby(["ticker", "model"])["pinball_rel"].mean().reset_index()
    s = s.merge(pr, on=["ticker", "model"])
    for col, asc in [("mean_abs_ratio_dev", True), ("share_valid", False), ("pinball_rel", True)]:
        s["rank_" + col] = s.groupby("ticker")[col].rank(ascending=asc, method="average")
    s["avg_rank"] = s[[c for c in s.columns if c.startswith("rank_")]].mean(axis=1)
    return s.sort_values(["ticker", "avg_rank"]).reset_index(drop=True)


def plot_var(ax, ret, forecasts, alpha, models, main=C.MAIN_DL):
    idx = forecasts[main].index
    ax.plot(idx, ret.loc[idx], lw=0.5, color="grey", label="return")
    for m in models:
        if m in forecasts:
            ax.plot(idx, forecasts[m].loc[idx, alpha], lw=1.0, label=m)
    lv = forecasts[main].loc[idx, alpha]
    viol = ret.loc[idx][ret.loc[idx].values < lv.values]
    ax.scatter(viol.index, viol.values, s=14, color="red", zorder=5, label=f"{main} violations")
    ax.set_ylabel("%"); ax.legend(ncol=4, fontsize=8)
    return ax
