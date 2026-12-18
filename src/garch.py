"""GARCH-family and historical-simulation benchmarks (experiment exp02).

Parameters are estimated on data strictly before each block of REFIT_EVERY days and held fixed inside
the block, while the conditional variance is filtered every day: the forecast for day t uses
information up to t-1.  VaR_t = mu + sigma_t * q_alpha(z).
"""
import numpy as np
import pandas as pd
from arch import arch_model

from . import config as C
from .data import safe, cached, historical_simulation, test_position


def make_arch(y, model, dist):
    spec = {"GARCH": dict(vol="GARCH", p=1, o=0, q=1),
            "EGARCH": dict(vol="EGARCH", p=1, o=1, q=1),
            "GJR": dict(vol="GARCH", p=1, o=1, q=1)}[model]
    fit_dist = "normal" if dist == "fhs" else dist
    return arch_model(y, mean=C.GARCH_MEAN, dist=fit_dist, **spec)


def std_innovation_quantiles(am, params, alphas):
    d = am.distribution
    k = d.num_params
    dp = np.asarray(params)[len(params) - k:] if k > 0 else None
    return {a: float(np.ravel(d.ppf(np.array([a]), dp))[0]) for a in alphas}


def rolling_garch_var(y, test_start_pos, model, dist, alphas=C.ALPHAS, refit_every=C.REFIT_EVERY):
    n = len(y)
    out = np.full((n - test_start_pos, len(alphas)), np.nan)
    params, emp_q, n_fail, checked = None, None, 0, False
    for i0 in range(test_start_pos, n, refit_every):
        i1 = min(i0 + refit_every, n)
        res = None
        try:
            res = make_arch(y.iloc[:i0], model, dist).fit(disp="off", show_warning=False)
            if res.convergence_flag != 0 and params is not None:
                raise RuntimeError("optimizer did not converge")
            params = res.params
            if dist == "fhs":            # filtered historical simulation: empirical residual quantile
                z = res.std_resid.dropna().to_numpy()
                emp_q = {a: float(np.quantile(z, a)) for a in alphas}
        except Exception:
            n_fail += 1
            res = None
            if params is None:
                raise
        am = make_arch(y.iloc[:i1 - 1], model, dist)
        f = am.fix(np.asarray(params)).forecast(start=i0 - 1, horizon=1, reindex=False)
        mu = f.mean.iloc[:, 0].to_numpy()
        var = f.variance.iloc[:, 0].to_numpy()
        assert len(var) == i1 - i0, "forecast block has wrong length"
        if res is not None and not checked:   # filtered forecast == plain forecast of the fresh fit
            ref = res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]
            assert np.isclose(ref, var[0], rtol=1e-4), f"alignment error: {ref} vs {var[0]}"
            checked = True
        q = emp_q if dist == "fhs" else std_innovation_quantiles(am, params, alphas)
        for j, a in enumerate(alphas):
            out[i0 - test_start_pos:i1 - test_start_pos, j] = mu + np.sqrt(var) * q[a]
    if n_fail:
        print(f"   [{model}-{dist}] {n_fail} refit(s) failed -> previous parameters reused")
    return pd.DataFrame(out, index=y.index[test_start_pos:], columns=list(alphas))


def tail_diagnostic(data):
    """Model vs empirical alpha-quantile of standardized residuals (history only). model - empirical > 0
    means the assumed innovation law understates the left tail."""
    rows = []
    for tk in C.TICKERS:
        pre = data[tk].loc[data[tk].index < C.TEST_START, "return"]
        for m, dist in [s for s in C.GARCH_SPECS if s[1] != "fhs"]:
            res = make_arch(pre, m, dist).fit(disp="off", show_warning=False)
            z = res.std_resid.dropna().to_numpy()
            qm = std_innovation_quantiles(res.model, res.params, C.ALPHAS)
            for a in C.ALPHAS:
                emp = float(np.quantile(z, a))
                rows.append({"ticker": tk, "model": f"{m}_{dist}", "alpha": a, "empirical_q": emp,
                             "model_q": qm[a], "model_minus_empirical": qm[a] - emp})
    return pd.DataFrame(rows)


def garch_path(tk, m, d):
    return C.CACHE / f"{safe(tk)}_{m}_{d}_{C.GARCH_MEAN}_refit{C.REFIT_EVERY}_{C.TAG}.pkl"


def benchmark_forecasts(tk, ret):
    """All GARCH specs + HS-250 for one asset (GARCH forecasts cached in results/cache/)."""
    test_pos = test_position(ret)
    fc = {}
    for m, d in C.GARCH_SPECS:
        fc[f"{m}_{d}"] = cached(garch_path(tk, m, d), lambda m=m, d=d: rolling_garch_var(ret, test_pos, m, d))
    fc[f"HS{C.HS_WINDOW}"] = historical_simulation(ret, test_pos)
    return fc
