"""Bayesian hyper-parameter optimization of the recurrent quantile networks (experiment exp03).

Three equal-budget searches (same space, folds, objective, pruner, budget): GRU-TPE (main), GRU-random
(H2) and LSTM-TPE (H1). Objective on four pre-2020 crisis folds: J = (1-l)*mean_f S_f + l*max_f S_f,
with S_f the pinball loss relative to the unconditional historical quantile. Studies are stored in
SQLite (results/cache/optuna_v6_<run>.db) and resume after an interruption.
"""
import json
import time
import numpy as np
import pandas as pd
import optuna
from scipy.stats import spearmanr

from . import config as C
from .models import relative_pinball, train_predict, rnn_param_count

optuna.logging.set_verbosity(optuna.logging.WARNING)
DB_NAME = f"optuna_v6_{C.RUN}.db"
STORAGE = f"sqlite:///{C.CACHE / DB_NAME}"
ALL_METHODS = {"GRU_tpe": ("GRU", "tpe"), "GRU_random": ("GRU", "random"), "LSTM_tpe": ("LSTM", "tpe")}


def suggest_cfg(trial, cell):
    u1 = trial.suggest_int("units1", 8, 64, log=True)
    depth = trial.suggest_int("depth", 1, 2)
    return dict(cell=cell,
                lookback=trial.suggest_categorical("lookback", [20, 40, 60, 90, 120]),
                units=(u1,) if depth == 1 else (u1, max(u1 // 2, 4)),
                dropout=trial.suggest_float("dropout", 0.0, 0.3),
                lr=trial.suggest_float("lr", 3e-4, 1e-2, log=True),
                l2=trial.suggest_float("l2", 1e-7, 1e-3, log=True),
                dense=trial.suggest_categorical("dense", [0, 16]),
                batch=trial.suggest_categorical("batch", [32, 64, 128]),
                vol_features=trial.suggest_categorical("vol_features", [False, True]),
                scale=trial.suggest_categorical("scale", ["none", "ewma", "garch"]))


def robust_J(fold_scores, lam=C.ROBUST_LAMBDA):
    s = np.asarray(fold_scores, float)
    return float((1 - lam) * s.mean() + lam * s.max())


def fold_positions(ret):
    out = []
    for tr_end, ev_end in C.TUNE_FOLDS:
        assert pd.Timestamp(ev_end) < pd.Timestamp(C.TEST_START), "tuning must end before the test sample"
        he = int(np.searchsorted(ret.index, pd.Timestamp(tr_end), side="right"))
        ee = int(np.searchsorted(ret.index, pd.Timestamp(ev_end), side="right"))
        out.append((he, ee))
    return out


def fold_score(ret, he, ee, cfg, seeds, epochs=C.EPOCHS_TUNE):
    te = np.arange(he, ee)
    sc = [relative_pinball(ret.values[te], train_predict(ret.values, he, te, cfg, seed, epochs)[0], ret.values[:he])
          for seed in seeds]
    return float(np.mean(sc))


def make_objective(cell, ret_dict):
    folds = {tk: fold_positions(r) for tk, r in ret_dict.items()}

    def objective(trial):
        cfg = suggest_cfg(trial, cell)
        trial.set_user_attr("cfg", json.dumps(cfg))
        trial.set_user_attr("n_params", rnn_param_count(cfg))
        scores = []
        for f in range(len(C.TUNE_FOLDS)):
            s = np.mean([fold_score(r, *folds[tk][f], cfg, seeds=range(C.TUNE_SEEDS)) for tk, r in ret_dict.items()])
            scores.append(float(s))
            trial.set_user_attr(f"fold{f}", float(s))
            trial.report(float(np.mean(scores)), f)          # running mean -> median pruner
            if C.USE_PRUNER and trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("mean_score", float(np.mean(scores)))
        return robust_J(scores)
    return objective


def n_done(study):
    return sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)


def run_study(name, cell, sampler_kind, ret_dict, seed, log_path=None):
    pruner = (optuna.pruners.MedianPruner(n_startup_trials=C.TPE_STARTUP, n_warmup_steps=1)
              if C.USE_PRUNER else optuna.pruners.NopPruner())
    study = (optuna.load_study(study_name=name, storage=STORAGE) if name in optuna.get_all_study_names(STORAGE)
             else optuna.create_study(study_name=name, storage=STORAGE, direction="minimize"))
    for t in study.trials:                                    # trial left RUNNING by a killed session
        if t.state == optuna.trial.TrialState.RUNNING:
            study.tell(t.number, state=optuna.trial.TrialState.FAIL)
    s = seed + 7919 * len(study.trials)                       # re-seed on resume (no replayed draws)
    study.sampler = (optuna.samplers.TPESampler(seed=s, multivariate=True, n_startup_trials=C.TPE_STARTUP)
                     if sampler_kind == "tpe" else optuna.samplers.RandomSampler(seed=s))
    study.pruner = pruner
    deadline = time.time() + C.SESSION_HOURS * 3600 if C.SESSION_HOURS else None

    def log_trial(st, trial):
        if log_path is None:
            return
        dur = (trial.datetime_complete - trial.datetime_start).total_seconds() if trial.datetime_complete else np.nan
        try:
            best = st.best_value
        except ValueError:
            best = np.nan
        row = pd.DataFrame([{"study": name, "trial": trial.number, "state": trial.state.name,
                             "J_robust": trial.value, "best_so_far": best, "seconds": dur,
                             "warmup": trial.number < C.TPE_STARTUP}])
        row.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)

    while n_done(study) < C.N_TRIALS and (deadline is None or time.time() < deadline):
        study.optimize(make_objective(cell, ret_dict), n_trials=C.N_TRIALS - n_done(study), catch=(Exception,),
                       timeout=None if deadline is None else deadline - time.time(),
                       callbacks=[log_trial], show_progress_bar=False)
        if sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials) > C.N_TRIALS:
            raise RuntimeError(f"{name}: more failed trials than the budget")
    return study


def study_name(method, seed):
    return f"v6_{method}_s{seed}_n{C.N_TRIALS}_w{C.TPE_STARTUP}_{C.TAG}"


def run_searches(tune_data, log_path=None):
    """Run (or resume) the three equal-budget searches. Returns {name: study}."""
    studies = {}
    for method in C.SEARCH_METHODS:
        cell, kind = ALL_METHODS[method]
        for base in C.SEARCH_SEEDS:
            seed = base + C.SEED_OFFSET.get(method, 0)
            print(f"--- study {method}_s{seed} ---")
            studies[f"{method}_s{seed}"] = run_study(study_name(method, seed), cell, kind, tune_data, seed, log_path)
    return studies


def trials_frame(study, method, seed):
    rows = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        folds = [t.user_attrs[f"fold{f}"] for f in range(len(C.TUNE_FOLDS))]
        rows.append({"method": method, "search_seed": seed, "trial": t.number, "J_robust": t.value,
                     "J_mean": float(np.mean(folds)), **{f"fold{f}": v for f, v in enumerate(folds)},
                     "n_params": t.user_attrs["n_params"], "cfg": t.user_attrs["cfg"]})
    return pd.DataFrame(rows)


def select_from_trials(df, crit, ret_dict, cache_name):
    """Re-evaluate the TOP_K trials under `crit` with RE_SEEDS fresh seeds, then keep the smallest network
    within TUNE_TOL of the best re-evaluated score."""
    path = C.CACHE / f"reeval_v6_n{C.N_TRIALS}_w{C.TPE_STARTUP}_{cache_name}_{C.RUN}.csv"
    top = df.sort_values(crit).head(C.TOP_K)
    if path.exists():
        re = pd.read_csv(path)
    else:
        rows = []
        for _, row in top.iterrows():
            cfg = json.loads(row["cfg"]); cfg["units"] = tuple(cfg["units"])
            seeds = range(100, 100 + C.RE_SEEDS)              # seeds never used in the search
            sc = [np.mean([fold_score(r, *fold_positions(r)[f], cfg, seeds) for r in ret_dict.values()])
                  for f in range(len(C.TUNE_FOLDS))]
            rows.append({"search_seed": row["search_seed"], "trial": row["trial"], "re_J_robust": robust_J(sc),
                         "re_J_mean": float(np.mean(sc)), "n_params": row["n_params"], "cfg": row["cfg"]})
        re = pd.DataFrame(rows); re.to_csv(path, index=False)
    key = "re_" + crit
    best = re[key].min()
    pick = re[re[key] <= best * (1 + C.TUNE_TOL)].sort_values(["n_params", key]).iloc[0]
    cfg = json.loads(pick["cfg"]); cfg["units"] = tuple(cfg["units"])
    return cfg, re


def select_configs(method_dfs, tune_data):
    """Configurations used in the walk-forward (all decided on pre-2020 data). Cached as JSON."""
    path = C.CACHE / f"selected_configs_v6_n{C.N_TRIALS}_w{C.TPE_STARTUP}_{C.RUN}.json"
    if path.exists():
        cfgs = json.load(open(path))
    else:
        cfgs = {}
        cfgs["GRU"], _ = select_from_trials(method_dfs["GRU_tpe"], "J_robust", tune_data, "GRU_tpe_robust")
        cfgs["GRU_meanobj"], _ = select_from_trials(method_dfs["GRU_tpe"], "J_mean", tune_data, "GRU_tpe_mean")
        cfgs["GRU_RS"], _ = select_from_trials(method_dfs["GRU_random"], "J_robust", tune_data, "GRU_random_robust")
        cfgs["LSTM"], _ = select_from_trials(method_dfs["LSTM_tpe"], "J_robust", tune_data, "LSTM_tpe_robust")
        cfgs["GARCH-GRU"] = {**cfgs["GRU"], "scale": "garch"}
        cfgs["GRU_FT"] = dict(cfgs["GRU"])
        json.dump(cfgs, open(path, "w"), indent=1)
    for k in cfgs:
        cfgs[k]["units"] = tuple(cfgs[k]["units"])
    dl_models = list(C.DL_MODELS)
    if cfgs["GARCH-GRU"] == cfgs["GRU"]:
        # the selected GRU is already GARCH-filtered: H4 becomes GRU vs the same net with EWMA / no scaling
        cfgs["GRU_ewma"] = {**cfgs["GRU"], "scale": "ewma"}
        cfgs["GRU_none"] = {**cfgs["GRU"], "scale": "none"}
        dl_models = [m for m in dl_models if m != "GARCH-GRU"] + ["GRU_ewma", "GRU_none"]
    return cfgs, dl_models


def search_summary(studies, method_dfs):
    """Equal-budget comparison and budget curve (best J after b trials)."""
    rows = []
    for name, st in studies.items():
        tr = [t for t in st.trials if t.state.name in ("COMPLETE", "PRUNED")]
        vals = [t.value if t.state.name == "COMPLETE" else np.inf for t in tr]
        df = method_dfs[name.rsplit("_s", 1)[0]]
        row = {"study": name, "completed": sum(t.state.name == "COMPLETE" for t in tr),
               "pruned": sum(t.state.name == "PRUNED" for t in tr),
               "best_J_robust": float(np.min(vals)), "median_J_robust": float(df["J_robust"].median()),
               "best_trial_found_at": int(tr[int(np.argmin(vals))].number)}
        for b in (15, 30, 50, 75, 100):
            if b <= len(vals):
                row[f"best@{b}"] = float(np.min(vals[:b]))
        rows.append(row)
    return pd.DataFrame(rows)


def objective_agreement(gru_df):
    rho = spearmanr(gru_df["J_mean"], gru_df["J_robust"]).correlation
    worst = gru_df[[f"fold{f}" for f in range(len(C.TUNE_FOLDS))]].idxmax(axis=1).value_counts()
    return rho, worst


def fanova(study):
    imp = optuna.importance.get_param_importances(study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
    return pd.Series(imp, name="importance")
