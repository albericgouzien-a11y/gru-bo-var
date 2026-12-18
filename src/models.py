"""GRU / LSTM quantile networks and the walk-forward protocol (experiments exp03-exp04).

Both networks predict the 1% and 5% return quantiles jointly with a non-crossing head
(q_1% then q_1% + softplus), trained on the pinball loss. The only difference between GRU and LSTM is
the recurrent cell. Input scaling "garch" = GARCH-filtered GRU: a GJR-GARCH(1,1)-t fitted on the
history standardises the inputs and VaR_t = mu + sigma_t * u_alpha, where u_alpha is learned.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import (ALPHAS, BATCH_SIZE, EPOCHS, PATIENCE, VAL_FRAC, N_SEEDS, RETRAIN_FREQ, FT_FREQ,
                     FT_EPOCHS, FT_WINDOW, FT_LR_MULT, GARCH_MEAN)
from .data import calendar_blocks, loss_series
from .garch import make_arch


def build_features(r, vol_features=True):
    r = np.asarray(r, dtype=float)
    return np.column_stack([r, np.abs(r), r ** 2]) if vol_features else r[:, None]


LAMBDA_FAST, LAMBDA_SLOW = 0.94, 0.985
HYBRID_GARCH = ("GJR", "t")                                     # GARCH filter used by scale="garch"
Q = tf.constant(list(ALPHAS), dtype=tf.float32)


# ---------------------------------------------------------------- inputs
def ewma_vol(win, lam):
    # win: (N, L) past returns, most recent LAST. Normalised-weight EWMA standard deviation over the window.
    w = lam ** np.arange(win.shape[1] - 1, -1, -1)
    w = w / w.sum()
    return np.sqrt((w * win ** 2).sum(axis=1) + 1e-12)


_GARCH_CACHE = {}
def garch_filter(values, ref_end):
    # GJR-t fitted on r[:ref_end] ONLY, then run with FIXED parameters over the whole series.
    # sigma[t] is the one-step-ahead conditional s.d. for day t, a function of r[:t] only -> no look-ahead.
    r = np.asarray(values, dtype=float)
    key = (len(r), int(ref_end), round(float(r[:ref_end].sum()), 8))
    if key not in _GARCH_CACHE:
        m, d = HYBRID_GARCH
        res = make_arch(pd.Series(r[:ref_end]), m, d).fit(disp="off", show_warning=False)
        full = make_arch(pd.Series(r), m, d).fix(np.asarray(res.params))
        sigma = np.asarray(full.conditional_volatility, dtype=float)
        mu = float(res.params.iloc[0]) if GARCH_MEAN == "Constant" else 0.0
        _GARCH_CACHE[key] = (mu, sigma)
    return _GARCH_CACHE[key]


def make_samples(values, ref_end, targets, cfg):
    # Inputs for target position t use ONLY r[t-L : t]; normalisers (scaler, GARCH parameters, long-run level)
    # are fitted on r[:ref_end] with ref_end <= first target.  Returns X (N,L,F), ctx (N,2) or None,
    # y (N,1) in model units, scale (N,), shift (N,) such that  return = scale * model_output + shift.
    r = np.asarray(values, dtype=float)
    L, targets = cfg["lookback"], np.asarray(targets)
    tgt = r[targets]
    ref = r[:ref_end].std()                                       # long-run level from history only
    if cfg["scale"] == "ewma":
        win = np.stack([r[t - L:t] for t in targets])
        s_f, s_s = ewma_vol(win, LAMBDA_FAST), ewma_vol(win, LAMBDA_SLOW)
        z = np.clip(win / s_f[:, None], -8.0, 8.0)
        X = np.stack([z] + ([np.abs(z)] if cfg["vol_features"] else []), axis=-1)
        ctx = np.column_stack([np.log(s_f / ref), np.log(s_s / ref)])
        scale, shift = s_f, np.zeros(len(targets))
    elif cfg["scale"] == "garch":
        mu, sig = garch_filter(r, ref_end)
        zall = np.clip((r - mu) / sig, -8.0, 8.0)
        z = np.stack([zall[t - L:t] for t in targets])
        X = np.stack([z] + ([np.abs(z)] if cfg["vol_features"] else []), axis=-1)
        s_t = sig[targets]                                        # sigma_t: known at the end of day t-1
        s_s = ewma_vol(np.stack([r[t - L:t] for t in targets]), LAMBDA_SLOW)
        ctx = np.column_stack([np.log(s_t / ref), np.log(s_s / ref)])
        scale, shift = s_t, np.full(len(targets), mu)
    else:
        feats = build_features(r, cfg["vol_features"])
        sc = StandardScaler().fit(feats[:ref_end])
        Xs = sc.transform(feats)
        X = np.stack([Xs[t - L:t] for t in targets])
        ctx = None
        scale, shift = np.full(len(targets), sc.scale_[0]), np.full(len(targets), sc.mean_[0])
    y = (tgt - shift) / scale
    return (X.astype("float32"), None if ctx is None else ctx.astype("float32"),
            y.reshape(-1, 1).astype("float32"), scale, shift)


def head_bias_init(y_train):
    # Untrained network outputs the UNCONDITIONAL quantiles of the training targets (inverse softplus increments).
    q0 = np.quantile(y_train, ALPHAS)
    d = np.maximum(np.diff(q0), 1e-3)
    return np.concatenate([[q0[0]], np.log(np.expm1(d))]).astype("float32")


def n_input_features(cfg):
    if cfg["scale"] in ("ewma", "garch"):
        return 2 if cfg["vol_features"] else 1
    return 3 if cfg["vol_features"] else 1


def rnn_param_count(cfg, n_out=len(ALPHAS)):
    gates = 3 if cfg["cell"] == "GRU" else 4
    p, inp = 0, n_input_features(cfg)
    for u in cfg["units"]:
        # Keras GRU (reset_after=True) has two bias vectors per gate; LSTM has one.
        p += gates * (u * (inp + u) + (2 * u if cfg["cell"] == "GRU" else u)); inp = u
    if cfg["scale"] != "none":
        inp += 2                                                  # context concatenated to the recurrent output
    if cfg["dense"] > 0:
        p += inp * cfg["dense"] + cfg["dense"]; inp = cfg["dense"]
    return p + inp * n_out + n_out


# ---------------------------------------------------------------- network
def pinball_tf(y_true, y_pred):
    y_true = tf.cast(y_true, y_pred.dtype)
    err = y_true - y_pred                                         # (B,1) - (B,K) -> (B,K)
    return tf.reduce_mean(tf.reduce_sum(tf.maximum(Q * err, (Q - 1.0) * err), axis=-1))


class NonCrossingQuantiles(layers.Layer):
    # q_1 = x_0 ; q_k = q_{k-1} + softplus(x_k)  -> quantiles are increasing in alpha.
    def call(self, x):
        base = x[:, :1]
        return tf.concat([base, base + tf.cumsum(tf.nn.softplus(x[:, 1:]), axis=1)], axis=1)


def build_rnn(n_features, n_ctx, n_out, cfg, bias0):
    Cell = {"GRU": layers.GRU, "LSTM": layers.LSTM}[cfg["cell"]]
    reg = keras.regularizers.l2(cfg["l2"]) if cfg["l2"] > 0 else None
    seq = layers.Input(shape=(cfg["lookback"], n_features), name="seq")
    inputs, h = [seq], seq
    for i, u in enumerate(cfg["units"]):
        h = Cell(u, return_sequences=(i < len(cfg["units"]) - 1), kernel_regularizer=reg)(h)
        if cfg["dropout"] > 0:
            h = layers.Dropout(cfg["dropout"])(h)
    if n_ctx > 0:
        ctx = layers.Input(shape=(n_ctx,), name="ctx")
        inputs.append(ctx)
        h = layers.Concatenate()([h, ctx])
    if cfg["dense"] > 0:
        h = layers.Dense(cfg["dense"], activation="relu", kernel_regularizer=reg)(h)
    head = layers.Dense(n_out)
    model = keras.Model(inputs, NonCrossingQuantiles()(head(h)))
    w0, _ = head.get_weights()                                    # start AT the unconditional quantiles
    head.set_weights([np.zeros_like(w0), np.asarray(bias0, dtype="float32")])
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr"], clipnorm=1.0), loss=pinball_tf)
    return model


def _pack(X, C):
    return X if C is None else [X, C]


def _callbacks():
    return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5)]


def fit_model(values, hist_end, cfg, seed, epochs=EPOCHS, clear=True):
    # Train from scratch on targets in [lookback, hist_end); the last VAL_FRAC is the early-stopping block.
    lb = cfg["lookback"]
    tr_all = np.arange(lb, hist_end)
    n_val = max(int(VAL_FRAC * len(tr_all)), 1)
    Xtr, Ctr, ytr, _, _ = make_samples(values, hist_end, tr_all[:-n_val], cfg)
    Xva, Cva, yva, _, _ = make_samples(values, hist_end, tr_all[-n_val:], cfg)
    if clear:                                                     # not when other live models must be kept (fine-tuning)
        keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_rnn(Xtr.shape[2], 0 if Ctr is None else Ctr.shape[1], len(ALPHAS), cfg, head_bias_init(ytr))
    model.fit(_pack(Xtr, Ctr), ytr, validation_data=(_pack(Xva, Cva), yva), epochs=epochs,
              batch_size=cfg.get("batch", BATCH_SIZE), callbacks=_callbacks(), verbose=0)
    return model, (len(Xtr), len(Xva))


def predict_var(model, values, ref_end, targets, cfg):
    X, C, _, sc, sh = make_samples(values, ref_end, targets, cfg)
    u = model.predict(_pack(X, C), verbose=0, batch_size=1024)
    return u * sc[:, None] + sh[:, None]


def train_predict(values, hist_end, te_targets, cfg, seed, epochs=EPOCHS):
    model, sizes = fit_model(values, hist_end, cfg, seed, epochs)
    return predict_var(model, values, hist_end, te_targets, cfg), (*sizes, len(te_targets))


def relative_pinball(actual, pred_q, hist_returns):
    # Mean over alphas of  pinball(model) / pinball(unconditional historical quantile).  < 1 = beats the static quantile.
    bench = np.quantile(hist_returns, ALPHAS)
    ratios = []
    for j, a in enumerate(ALPHAS):
        num = loss_series(actual, pred_q[:, j], a).mean()
        den = loss_series(actual, np.full(len(actual), bench[j]), a).mean()
        ratios.append(num / den)
    return float(np.mean(ratios))


def rnn_walk_forward(ret, test_start_pos, cfg, n_seeds=N_SEEDS, mode="scratch"):
    # mode="scratch":  a new network per calendar block (RETRAIN_FREQ), trained on all data before the block.
    # mode="finetune": a network is trained from scratch once (data before the test sample), then at the start of
    #                  every FT_FREQ block it is warm-started and updated for FT_EPOCHS epochs on the last FT_WINDOW
    #                  days, with learning rate lr * FT_LR_MULT. Normalisers are re-fitted on data before the block.
    n_out, n_test = len(ALPHAS), len(ret) - test_start_pos
    vals = ret.values
    per_seed = {s: np.full((n_test, n_out), np.nan) for s in range(n_seeds)}
    blocks = calendar_blocks(ret.index, test_start_pos, RETRAIN_FREQ if mode == "scratch" else FT_FREQ)
    models = {}
    for b, (s0, e0) in enumerate(blocks):
        te = np.arange(s0, e0)
        for seed in range(n_seeds):
            if mode == "scratch" or b == 0:
                model, _ = fit_model(vals, s0, cfg, seed, clear=(mode == "scratch"))
                models[seed] = model
            else:
                model = models[seed]
                tr = np.arange(max(cfg["lookback"], s0 - FT_WINDOW), s0)
                X, C, y, _, _ = make_samples(vals, s0, tr, cfg)
                model.optimizer.learning_rate.assign(cfg["lr"] * FT_LR_MULT)
                model.fit(_pack(X, C), y, epochs=FT_EPOCHS, batch_size=cfg.get("batch", BATCH_SIZE),
                          shuffle=True, verbose=0)
            per_seed[seed][s0 - test_start_pos:e0 - test_start_pos] = predict_var(model, vals, s0, te, cfg)
        if mode == "scratch" or b % 12 == 0:
            print(f"   [{cfg['cell']}/{cfg['scale']}/{mode}] block {ret.index[s0].date()} -> {ret.index[e0 - 1].date()} done")
    idx = ret.index[test_start_pos:]
    seeds_df = {s: pd.DataFrame(a, index=idx, columns=list(ALPHAS)) for s, a in per_seed.items()}
    ensemble = pd.DataFrame(np.mean(list(per_seed.values()), axis=0), index=idx, columns=list(ALPHAS))
    assert not ensemble.isna().any().any(), "NaN in network forecasts"
    return ensemble, seeds_df