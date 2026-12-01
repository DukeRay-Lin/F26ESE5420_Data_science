"""Train C (MLP on A's inputs) and C+ (MLP on B's inputs) on the revised 2012 folds.

Architecture fixed: 2 hidden ReLU layers x 64 units, Adam (lr 1e-3, batch 256), squared-error loss,
L2 weight decay alpha tuned over {1e-5,1e-4,1e-3,1e-2} with identical effort for both models.
Early stopping: last 10% of each fold's training window, in time order; patience 20, max 300 epochs;
then refit on the full training window for the best epoch count. 5 seeds per setting. Target is standardized for training.
"""
import copy, json, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

train_path, out = sys.argv[1], sys.argv[2]
TARGET = sys.argv[3] if len(sys.argv) > 3 else "raw"   # "raw" or "log" (log1p, back-transformed with expm1)
SUF = "" if TARGET == "raw" else "_log"
FEATURES = "season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed".split()
CAT = ["hr", "weekday", "mnth", "season", "weathersit"]
NUM = [f for f in FEATURES if f not in CAT]
ALPHAS = [float(a) for a in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1e-5, 1e-4, 1e-3, 1e-2]
if len(sys.argv) > 4: SUF += "_a" + sys.argv[4].replace(",", "_")
SEEDS = range(5)
MAX_EPOCHS, PATIENCE = 300, 20

d = pd.read_csv(train_path)
d["date"] = pd.to_datetime(d.dteday)
d = d.sort_values(["date", "hr"]).reset_index(drop=True)
y = d.cnt.values.astype(float)
fwd = (lambda v: v) if TARGET == "raw" else np.log1p
bwd = (lambda v: v) if TARGET == "raw" else np.expm1
yt = fwd(y)

days = pd.date_range("2012-02-01", d.date.max())
w = len(days) // 5
folds = []
for k in range(5):
    s = days[k * w]; e = days[(k + 1) * w - 1] if k < 4 else days[-1]
    folds.append((np.where(d.date < s)[0], np.where((d.date >= s) & (d.date <= e))[0]))

def make_pre(kind):
    if kind == "C":
        return ColumnTransformer([("sc", StandardScaler(), FEATURES)])
    return ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                              ("sc", StandardScaler(), NUM)])

def fit_one(kind, fold, alpha, seed):
    tr, va = folds[fold]
    n_stop = int(round(0.1 * len(tr)))
    fit_idx, stop_idx = tr[:-n_stop], tr[-n_stop:]          # time-ordered holdout for early stopping
    pre = make_pre(kind).fit(d.iloc[fit_idx][FEATURES])
    Xf, Xs, Xv = (pre.transform(d.iloc[i][FEATURES]) for i in (fit_idx, stop_idx, va))
    mu, sd = yt[fit_idx].mean(), yt[fit_idx].std()
    yf = (yt[fit_idx] - mu) / sd
    m = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", solver="adam", alpha=alpha,
                     batch_size=256, learning_rate_init=1e-3, shuffle=True, random_state=seed)
    best, best_loss, bad, best_ep = None, np.inf, 0, 0
    for ep in range(MAX_EPOCHS):
        m.partial_fit(Xf, yf)
        loss = np.mean((m.predict(Xs) * sd + mu - yt[stop_idx]) ** 2)
        if loss < best_loss - 1e-9:
            best_loss, bad, best_ep = loss, 0, ep + 1
            best = (copy.deepcopy(m.coefs_), copy.deepcopy(m.intercepts_))
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    # Refit on the whole training window for the chosen number of epochs, so the final fit sees the
    # most recent hours (e.g. January 2012 in fold 1), exactly as the linear models do.
    pre = make_pre(kind).fit(d.iloc[tr][FEATURES])
    Xt, Xv = pre.transform(d.iloc[tr][FEATURES]), pre.transform(d.iloc[va][FEATURES])
    mu, sd = yt[tr].mean(), yt[tr].std()
    m = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", solver="adam", alpha=alpha,
                     batch_size=256, learning_rate_init=1e-3, shuffle=True, random_state=seed)
    for _ in range(max(best_ep, 1)):
        m.partial_fit(Xt, (yt[tr] - mu) / sd)
    pv = bwd(m.predict(Xv) * sd + mu)
    return dict(kind=kind, fold=fold, alpha=alpha, seed=seed, epochs=best_ep,
                mae=float(np.mean(np.abs(y[va] - pv))), pred=pv.tolist())

jobs = [(k, f, a, s) for k in ("C", "C+") for a in ALPHAS for f in range(5) for s in SEEDS]
t0 = time.time()
res = Parallel(n_jobs=-1, verbose=5)(delayed(fit_one)(*j) for j in jobs)
print(f"{len(res)} fits in {time.time() - t0:.0f}s")

va_all = np.concatenate([f[1] for f in folds])
summary = {"tuning": {}, "chosen": {}}
preds = {}
for kind in ("C", "C+"):
    rows = [r for r in res if r["kind"] == kind]
    tab = pd.DataFrame([{k: r[k] for k in ("alpha", "fold", "seed", "mae", "epochs")} for r in rows])
    by_alpha = tab.groupby("alpha").mae.mean()
    summary["tuning"][kind] = {str(a): float(v) for a, v in by_alpha.items()}
    a_best = float(by_alpha.idxmin())
    sel = tab[tab.alpha == a_best]
    seed_mae = []
    P = np.full((5, len(d)), np.nan)
    for r in rows:
        if r["alpha"] == a_best:
            P[r["seed"], folds[r["fold"]][1]] = r["pred"]
    for s in SEEDS:
        seed_mae.append(float(np.mean(np.abs(y[va_all] - P[s, va_all]))))
    preds[kind] = P[:, va_all]
    summary["chosen"][kind] = {
        "alpha": a_best,
        "fold_mae_mean_over_seeds": sel.groupby("fold").mae.mean().tolist(),
        "fold_mae_sd_over_seeds": sel.groupby("fold").mae.std().tolist(),
        "pooled_mae_per_seed": seed_mae,
        "pooled_mae_mean": float(np.mean(seed_mae)), "pooled_mae_sd": float(np.std(seed_mae, ddof=1)),
        "median_epochs": float(sel.epochs.median()),
    }
np.savez(f"{out}/mlp_val_preds{SUF}.npz", va_idx=va_all, C=preds["C"], Cplus=preds["C+"],
         dteday=d.dteday.values[va_all], y=y[va_all])
json.dump(summary, open(f"{out}/mlp_summary{SUF}.json", "w"), indent=2)
print(json.dumps(summary, indent=1))
