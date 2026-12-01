"""Final evaluation: refit every frozen model on the full training period and score the test period once."""
import copy, json, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

train_path, test_path, cfg_path, out = sys.argv[1:5]
cfg = json.load(open(cfg_path))
FEATURES = "season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed".split()
CAT = ["hr", "weekday", "mnth", "season", "weathersit"]
CAT_PLUS = ["hr_wd", "weekday", "mnth", "season", "weathersit"]
NUM = [f for f in FEATURES if f not in CAT]

def load(p):
    d = pd.read_csv(p); d["date"] = pd.to_datetime(d.dteday)
    d = d.sort_values(["date", "hr"]).reset_index(drop=True)
    d["hr_wd"] = d.hr.astype(str) + "_" + d.workingday.astype(str)
    return d
tr, te = load(train_path), load(test_path)
assert tr.date.max() < te.date.min()
X_cols = FEATURES + ["hr_wd"]
ytr, yte = tr.cnt.values.astype(float), te.cnt.values.astype(float)

def ridge(cat, a):
    pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                             ("sc", StandardScaler(), NUM)])
    return Pipeline([("p", pre), ("m", Ridge(alpha=a, solver="svd"))])

P = {}
P["Mean"] = np.full(len(te), ytr.mean())
P["HourMean"] = te.hr.map(tr.groupby("hr").cnt.mean()).values
P["A"] = Pipeline([("s", StandardScaler()), ("m", LinearRegression())]).fit(tr[FEATURES], ytr).predict(te[FEATURES])
P["B"] = ridge(CAT, cfg["B"]["lambda"]).fit(tr[X_cols], ytr).predict(te[X_cols])
P["B+"] = ridge(CAT_PLUS, cfg["B+"]["lambda"]).fit(tr[X_cols], ytr).predict(te[X_cols])
P["logB+"] = np.expm1(ridge(CAT_PLUS, cfg["logB+"]["lambda"]).fit(tr[X_cols], np.log1p(ytr)).predict(te[X_cols]))

def pre_for(kind):
    if kind in ("C", "logC"):
        return ColumnTransformer([("sc", StandardScaler(), FEATURES)])
    return ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                              ("sc", StandardScaler(), NUM)])

def mlp(alpha, seed):
    return MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", solver="adam", alpha=alpha,
                        batch_size=256, learning_rate_init=1e-3, shuffle=True, random_state=seed)

def fit_mlp(kind, seed):
    alpha = cfg[kind]["alpha"]; log = kind.startswith("log")
    yt = np.log1p(ytr) if log else ytr
    n_stop = int(round(0.1 * len(tr)))
    fi, si = np.arange(len(tr) - n_stop), np.arange(len(tr) - n_stop, len(tr))
    pre = pre_for(kind).fit(tr.iloc[fi][FEATURES])
    Xf, Xs = pre.transform(tr.iloc[fi][FEATURES]), pre.transform(tr.iloc[si][FEATURES])
    mu, sd = yt[fi].mean(), yt[fi].std()
    m = mlp(alpha, seed); best, bad, best_ep = np.inf, 0, 0
    for ep in range(300):
        m.partial_fit(Xf, (yt[fi] - mu) / sd)
        loss = np.mean((m.predict(Xs) * sd + mu - yt[si]) ** 2)
        if loss < best - 1e-9: best, bad, best_ep = loss, 0, ep + 1
        else:
            bad += 1
            if bad >= 20: break
    pre = pre_for(kind).fit(tr[FEATURES])
    Xt, Xte = pre.transform(tr[FEATURES]), pre.transform(te[FEATURES])
    mu, sd = yt.mean(), yt.std()
    m = mlp(alpha, seed)
    for _ in range(max(best_ep, 1)):
        m.partial_fit(Xt, (yt - mu) / sd)
    p = m.predict(Xte) * sd + mu
    return kind, seed, best_ep, (np.expm1(p) if log else p)

MLPK = ["C", "C+", "logC", "logC+"]
res = Parallel(n_jobs=-1)(delayed(fit_mlp)(k, s) for k in MLPK for s in range(5))
MLP = {k: np.vstack([r[3] for r in sorted([r for r in res if r[0] == k], key=lambda r: r[1])]) for k in MLPK}
epochs = {k: [r[2] for r in sorted([r for r in res if r[0] == k], key=lambda r: r[1])] for k in MLPK}

# Frozen rule: clip at zero
neg = {k: float((v < 0).mean()) for k, v in {**P, **MLP}.items()}
P = {k: np.maximum(v, 0) for k, v in P.items()}; MLP = {k: np.maximum(v, 0) for k, v in MLP.items()}
np.savez(f"{out}/test_preds.npz", y=yte, dteday=te.dteday.values, hr=te.hr.values, **{k.replace("+", "p"): v for k, v in {**P, **MLP}.items()})

det = list(P); star = "logC+"
pooled = {k: float(np.abs(yte - P[k]).mean()) for k in det}
seed_mae = {k: [float(np.abs(yte - MLP[k][s]).mean()) for s in range(5)] for k in MLPK}
for k in MLPK: pooled[k] = float(np.mean(seed_mae[k]))

DIFFS = [("B", "A"), ("B+", "B"), ("logB+", "B+"), ("C+", "C"), ("logC", "C"), ("logC+", "C+"), ("logC+", "logC"),
         ("B", "C"), ("B+", "C"), ("B+", "C+"), ("logB+", "C+"), ("logB+", "logC+"), ("B+", "logC+"), ("A", "HourMean"), ("B", "HourMean"),
         ("B+", "HourMean")]
dates = pd.to_datetime(te.dteday.values)

def boot(block_days, R=5000, seed=11):
    rng = np.random.default_rng(seed)
    blk = (dates - dates.min()).days // block_days
    groups = [np.where(blk == b)[0] for b in np.unique(blk)]
    keys = list(pooled) + [f"{a}-{b}" for a, b in DIFFS] + ["A-MLP*", "G_B", "G_B+", "G_logB+", "share_enc", "share_int", "share_log", "share_rest_log"]
    o = {k: np.empty(R) for k in keys}
    for r in range(R):
        rows = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        m = {k: np.abs(yte[rows] - P[k][rows]).mean() for k in det}
        for k in MLPK: m[k] = np.abs(yte[rows] - MLP[k][rng.integers(0, 5)][rows]).mean()
        for k in m: o[k][r] = m[k]
        for a, b in DIFFS: o[f"{a}-{b}"][r] = m[a] - m[b]
        g = m["A"] - m[star]; o["A-MLP*"][r] = g
        o["G_B"][r], o["G_B+"][r], o["G_logB+"][r] = [(m["A"] - m[x]) / g for x in ("B", "B+", "logB+")]
        o["share_enc"][r], o["share_int"][r] = (m["A"] - m["B"]) / g, (m["B"] - m["B+"]) / g
        o["share_log"][r], o["share_rest_log"][r] = (m["B+"] - m["logB+"]) / g, (m["logB+"] - m[star]) / g
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in o.items()}

pt = dict(pooled)
for a, b in DIFFS: pt[f"{a}-{b}"] = pooled[a] - pooled[b]
g = pooled["A"] - pooled[star]; pt["A-MLP*"] = g
for x, k in (("B", "G_B"), ("B+", "G_B+"), ("logB+", "G_logB+")): pt[k] = (pooled["A"] - pooled[x]) / g
pt.update(share_enc=(pooled["A"] - pooled["B"]) / g, share_int=(pooled["B"] - pooled["B+"]) / g,
          share_log=(pooled["B+"] - pooled["logB+"]) / g, share_rest_log=(pooled["logB+"] - pooled[star]) / g)
c1, c7 = boot(1), boot(7)

mon = dates.to_period("M").astype(str)
resid = {k: pd.Series(yte - P[k]).groupby(mon).mean() for k in ["A", "B", "B+", "logB+"]}
for k in MLPK: resid[k] = pd.Series(yte - MLP[k].mean(0)).groupby(mon).mean()
mon_mae = {k: pd.Series(np.abs(yte - P[k])).groupby(mon).mean() for k in ["A", "B", "B+", "logB+"]}
for k in MLPK: mon_mae[k] = pd.Series(np.mean([np.abs(yte - MLP[k][s]) for s in range(5)], 0)).groupby(mon).mean()
hourly = {k: pd.Series(np.abs(yte - P[k])).groupby(te.hr.values).mean() for k in ["A", "B", "B+", "logB+"]}
for k in MLPK: hourly[k] = pd.Series(np.mean([np.abs(yte - MLP[k][s]) for s in range(5)], 0)).groupby(te.hr.values).mean()
monthly_actual = pd.Series(yte).groupby(mon).mean()

json.dump({"point": pt, "ci_day": c1, "ci_week": c7, "seed_mae": seed_mae, "epochs": epochs, "neg_frac_before_clip": neg,
           "resid_by_month": {k: v.round(1).to_dict() for k, v in resid.items()},
           "mae_by_month": {k: v.round(1).to_dict() for k, v in mon_mae.items()},
           "mean_actual_by_month": monthly_actual.round(1).to_dict(),
           "hourly": {k: v.round(1).tolist() for k, v in hourly.items()}}, open(f"{out}/test_results.json", "w"), indent=1)
for k in pt:
    print(f"{k:16s} {pt[k]:8.3f}  day [{c1[k][0]:8.3f}, {c1[k][1]:8.3f}]  week [{c7[k][0]:8.3f}, {c7[k][1]:8.3f}]")
print("seed MAE", {k: [round(x, 1) for x in v] for k, v in seed_mae.items()}); print("epochs", epochs); print("neg", neg)
print(pd.DataFrame(resid).round(1)); print(pd.DataFrame(mon_mae).round(1)); print(monthly_actual.round(1))

# Figures
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(5.0, 3.0))
xs = {"numbers": 0, "one-hot": 1}
lin = [("A", 0), ("B", 1)]; mlpl = [("C", 0), ("C+", 1)]; mlpl_log = [("logC", 0), ("logC+", 1)]
def err(k): return [[pt[k] - c1[k][0]], [c1[k][1] - pt[k]]]
for series, col, mk, lab, dx in [(lin, "#1f5fa8", "s", "Linear (A, B)", -0.06), (mlpl, "#2a8a57", "D", "MLP (C, C+)", 0.0),
                                 (mlpl_log, "#7b3fa0", "v", "MLP, log target (log-C, log-C+)", 0.06)]:
    xv = [x + dx for _, x in series]; yv = [pt[k] for k, _ in series]
    ax.plot(xv, yv, color=col, lw=1.3, marker=mk, ms=4, label=lab)
    for (k, x) in series: ax.errorbar(x + dx, pt[k], yerr=err(k), color=col, capsize=2, lw=1)
for k, col, mk, lab, dx in [("B+", "#c2571a", "^", "B+ (one-hot + hour$\\times$working day)", 0.12), ("logB+", "#b8860b", "P", "log-B+", 0.18)]:
    ax.errorbar(1 + dx, pt[k], yerr=err(k), color=col, marker=mk, ms=5, capsize=2, lw=1, ls="none", label=lab)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Standardized numbers", "One-hot categories"]); ax.set_xlim(-0.35, 1.45)
ax.set_ylabel("Test MAE (bikes/hour)"); ax.grid(alpha=0.25, lw=0.5, axis="y"); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=7, loc="upper right")
fig.tight_layout(); fig.savefig(f"{out}/test_main.pdf"); fig.savefig(f"{out}/test_main.png", dpi=150)

fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6))
sty = {"A": ("#9a9a9a", "o", "-"), "B": ("#1f5fa8", "s", "-"), "B+": ("#c2571a", "^", "-"), "logB+": ("#b8860b", "P", "-"),
       "C": ("#2a8a57", "D", "--"), "C+": ("#7b3fa0", "v", "--"), "logC+": ("#d6336c", "x", "--")}
for k, (c, mk, ls) in sty.items():
    lab = k.replace("logB+", "log-B+").replace("logC+", "log-C+")
    axs[0].plot(hourly[k].index, hourly[k].values, color=c, marker=mk, ms=2.5, lw=1.1, ls=ls, label=lab)
    axs[1].plot(range(len(resid[k])), resid[k].values, color=c, marker=mk, ms=3, lw=1.1, ls=ls, label=lab)
axs[0].set_xlabel("Hour of day"); axs[0].set_ylabel("Test MAE (bikes/hour)"); axs[0].set_xticks(range(0, 24, 3))
axs[1].axhline(0, color="k", lw=0.6); axs[1].set_xticks(range(len(resid["A"]))); axs[1].set_xticklabels(["Aug", "Sep", "Oct", "Nov", "Dec"])
axs[1].set_ylabel("Mean residual (actual $-$ pred.)")
for a in axs: a.grid(alpha=0.25, lw=0.5); a.spines[["top", "right"]].set_visible(False)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=7, ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f"{out}/test_hour_month.pdf"); fig.savefig(f"{out}/test_hour_month.png", dpi=150)
