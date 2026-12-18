"""Data acquisition, preprocessing and small shared utilities (experiment exp01)."""
import os
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, jarque_bera

from . import config as C


def safe(ticker):
    return ticker.replace("^", "")


def raw_path(ticker):
    return C.DATA_RAW / f"{safe(ticker)}_{C.START}_{C.END}.csv"


def load_returns(ticker):
    """Adjusted closes (cached CSV in data/raw/) -> daily log returns in percent, r_t = 100 ln(P_t / P_{t-1})."""
    path = raw_path(ticker)
    if path.exists():
        close = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        import yfinance as yf
        px = yf.download(ticker, start=C.START, end=C.END, auto_adjust=True, progress=False)
        if px.empty:
            raise ValueError(f"No data downloaded for {ticker}")
        close = px["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close.rename("price").to_csv(path)
    close = close.dropna().rename("price")
    if (close <= 0).any():                    # e.g. continuous oil futures in April 2020
        raise ValueError(f"{ticker}: non-positive prices; use an ETF (e.g. USO) instead")
    ret = (100 * np.log(close / close.shift(1))).rename("return")
    out = pd.concat([close, ret], axis=1).dropna()
    out.to_csv(C.DATA_PROCESSED / f"{safe(ticker)}_returns.csv")
    return out


def load_all(tickers=None):
    tickers = tickers or list(dict.fromkeys(list(C.TICKERS) + list(C.TUNE_TICKERS)))
    return {tk: load_returns(tk) for tk in tickers}


def stylized_facts(ret):
    """Descriptive statistics of the pre-test history (fat tails, volatility clustering, leverage)."""
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    pre = ret[ret.index < C.TEST_START]
    _, jb_p = jarque_bera(pre)
    _, lm_p, _, _ = het_arch(pre.values, nlags=10)
    lb = acorr_ljungbox(pre ** 2, lags=[10], return_df=True)
    return pd.Series({
        "n": len(pre), "mean": pre.mean(), "std": pre.std(), "skewness": skew(pre),
        "excess_kurtosis": kurtosis(pre, fisher=True), "min": pre.min(), "max": pre.max(),
        "jarque_bera_p": jb_p, "arch_lm10_p": lm_p, "ljung_box_sq10_p": float(lb["lb_pvalue"].iloc[0]),
        "leverage_corr": np.corrcoef(pre.values[:-1], pre.values[1:] ** 2)[0, 1],
    })


def calendar_blocks(index, test_start_pos, freq="Y"):
    """Contiguous (start, end) position blocks over the test sample: one per year / quarter / month."""
    y, m = index.year.values, index.month.values
    key = {"Y": y, "Q": y * 10 + (m - 1) // 3 + 1, "M": y * 100 + m}[freq]
    blocks = []
    for k in np.unique(key[test_start_pos:]):
        pos = np.where(key == k)[0]
        blocks.append((max(int(pos[0]), test_start_pos), int(pos[-1]) + 1))
    return blocks


def test_position(ret):
    return int(np.searchsorted(ret.index, pd.Timestamp(C.TEST_START)))


def loss_series(actual, var, alpha):
    """Pinball (quantile) loss of a VaR forecast, day by day."""
    err = np.asarray(actual, float) - np.asarray(var, float)
    return np.maximum(alpha * err, (alpha - 1) * err)


def historical_simulation(ret, test_pos, window=C.HS_WINDOW, alphas=C.ALPHAS):
    arr, n = ret.values, len(ret)
    out = np.empty((n - test_pos, len(alphas)))
    for i in range(test_pos, n):
        out[i - test_pos] = np.quantile(arr[i - window:i], alphas)
    return pd.DataFrame(out, index=ret.index[test_pos:], columns=list(alphas))


def holm_adjust(p):
    p = np.asarray(p, float); adj = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]; m = len(order); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx]); adj[idx] = min(running, 1.0)
    return adj


def cached(path, fn):
    path = str(path)
    if os.path.exists(path):
        return pd.read_pickle(path)
    out = fn(); pd.to_pickle(out, path)
    return out
