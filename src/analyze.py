"""Combine A, B, B+ (refit here) with C, C+ (from mlp.py): pooled MAE, floors, paired bootstrap, gap shares."""
import json, sys
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

train_path, out = sys.argv[1], sys.argv[2]
FEATURES = "season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed".split()
CAT = ["hr", "weekday", "mnth", "season", "weathersit"]
CAT_PLUS = ["hr_wd", "weekday", "mnth", "season", "weathersit"]
NUM = [f for f in FEATURES if f not in CAT]

d = pd.read_csv(train_path)
d["date"] = pd.to_datetime(d.dteday)
d = d.sort_values(["date", "hr"]).reset_index(drop=True)
d["hr_wd"] = d.hr.astype(str) + "_" + d.workingday.astype(str)
y = d.cnt.values.astype(float)
days = pd.date_range("2012-02-01", d.date.max()); w = len(days) // 5
folds = []
for k in range(5):
    s = days[k * w]; e = days[(k + 1) * w - 1] if k < 4 else days[-1]
    folds.append((np.where(d.date < s)[0], np.where((d.date >= s) & (d.date <= e))[0]))
va = np.concatenate([f[1] for f in folds])
fold_of = np.concatenate([[i] * len(f[1]) for i, f in enumerate(folds)])

def ridge(cat, a):
    pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                             ("sc", StandardScaler(), NUM)])
    return Pipeline([("p", pre), ("m", Ridge(alpha=a, solver="svd"))])

def oof(make, cols, log=False):
    p = np.full(len(d), np.nan)
    for tr, v in folds:
        if log:
            p[v] = np.expm1(make().fit(d.iloc[tr][cols], np.log1p(y[tr])).predict(d.iloc[v][cols]))
        else:
            p[v] = make().fit(d.iloc[tr][cols], y[tr]).predict(d.iloc[v][cols])
    return p[va]

P = {}
# Floors
p = np.full(len(d), np.nan); q = np.full(len(d), np.nan)
for tr, v in folds:
    p[v] = y[tr].mean()
    q[v] = d.iloc[v].hr.map(d.iloc[tr].groupby("hr").cnt.mean()).values
P["Mean"], P["HourMean"] = p[va], q[va]
P["A"] = oof(lambda: Pipeline([("s", StandardScaler()), ("m", LinearRegression())]), FEATURES)
P["B"] = oof(lambda: ridge(CAT, 1e-4), FEATURES + ["hr_wd"])
P["B+"] = oof(lambda: ridge(CAT_PLUS, 1e-4), FEATURES + ["hr_wd"])
# log-B+: ridge on log(1+count), lambda tuned by validation MAE on the count scale
yv_ = y[va]
log_grid = {}
for a in np.logspace(-4, 4, 25):
    pp = oof(lambda a=a: ridge(CAT_PLUS, a), FEATURES + ["hr_wd"], log=True)
    log_grid[float(a)] = (float(np.mean([np.abs(yv_[fold_of == f] - pp[fold_of == f]).mean() for f in range(5)])), pp)
a_log = min(log_grid, key=lambda a: log_grid[a][0])
P["logB+"] = log_grid[a_log][1]
print("logB+ lambda", a_log, {round(a, 4): round(v[0], 1) for a, v in log_grid.items()})

# Frozen MLP choices (alpha grid 1e-5..10): C a=0.1, C+ a=0.01, logC a=0.1, logC+ a=1
L = lambda f: np.load(f"{out}/{f}", allow_pickle=True)
zC, zCp, zlC, zlCp = L("mlp_val_preds_a0.1.npz"), L("mlp_val_preds.npz"), L("mlp_val_preds_log_a0.1.npz"), L("mlp_val_preds_log_a1.0.npz")
for zz in (zC, zCp, zlC, zlCp): assert (zz["va_idx"] == va).all()
MLP = {"C": zC["C"], "C+": zCp["Cplus"], "logC": zlC["C"], "logC+": zlCp["Cplus"]}   # shape (5 seeds, n_val)
# Frozen rule: clip every prediction at 0
MLP = {k: np.maximum(v, 0) for k, v in MLP.items()}
for k in list(P): P[k] = np.maximum(P[k], 0)
yv = y[va]

def mae_rows(pred, rows): return np.abs(yv[rows] - pred[rows]).mean()

det = ["Mean", "HourMean", "A", "B", "B+", "logB+"]
pooled = {k: float(np.abs(yv - P[k]).mean()) for k in det}
for k in MLP:
    pooled[k] = float(np.mean([np.abs(yv - MLP[k][s]).mean() for s in range(5)]))
fold_mae = {k: [float(np.abs(yv[fold_of == f] - P[k][fold_of == f]).mean()) for f in range(5)] for k in det}

# Better MLP chosen on validation (pooled mean over seeds)
best_mlp = min(MLP, key=lambda k: pooled[k])

dates = pd.to_datetime(d.dteday.values[va])
def blocks(block_days):
    gs = []
    for f in range(5):
        idx = np.where(fold_of == f)[0]
        dd = (dates[idx] - dates[idx].min()).days // block_days
        gs.append([idx[dd == b] for b in np.unique(dd)])
    return gs

DIFFS = [("B", "A"), ("B+", "B"), ("B+", "A"), ("C+", "C"), ("B", "C"), ("B+", "C"), ("B", "C+"), ("B+", "C+"),
         ("A", "HourMean"), ("B", "HourMean"),
         ("logB+", "B+"), ("logB+", "C+"), ("logB+", "C"), ("logB+", "logC+"), ("logB+", "logC"),
         ("logC+", "C+"), ("logC", "C"), ("logC+", "logC"), ("B+", "logC+"), ("B", "logC+"), ("logB+", "logC")]

def boot(block_days, R=5000, seed=7):
    rng = np.random.default_rng(seed); gs = blocks(block_days)
    keys = list(pooled) + [f"{a}-{b}" for a, b in DIFFS] + ["G_B", "G_B+", "G_logB+", "share_enc", "share_int", "share_rest", "share_log", "share_rest_log", "A-MLP*"]
    out_ = {k: np.empty(R) for k in keys}
    for r in range(R):
        rows = np.concatenate([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for g in gs])
        m = {k: mae_rows(P[k], rows) for k in det}
        for k in MLP:
            m[k] = mae_rows(MLP[k][rng.integers(0, 5)], rows)   # one seed drawn per replicate
        for k in m: out_[k][r] = m[k]
        for a, b in DIFFS: out_[f"{a}-{b}"][r] = m[a] - m[b]
        gap = m["A"] - m[best_mlp]
        out_["G_B"][r] = (m["A"] - m["B"]) / gap
        out_["G_B+"][r] = (m["A"] - m["B+"]) / gap
        out_["G_logB+"][r] = (m["A"] - m["logB+"]) / gap
        tot = m["A"] - m[best_mlp]
        out_["share_enc"][r] = (m["A"] - m["B"]) / tot
        out_["share_int"][r] = (m["B"] - m["B+"]) / tot
        out_["share_rest"][r] = (m["B+"] - m[best_mlp]) / tot
        out_["share_log"][r] = (m["B+"] - m["logB+"]) / tot
        out_["share_rest_log"][r] = (m["logB+"] - m[best_mlp]) / tot
        out_["A-MLP*"][r] = tot
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out_.items()}

point = dict(pooled)
for a, b in DIFFS: point[f"{a}-{b}"] = pooled[a] - pooled[b]
gap = pooled["A"] - pooled[best_mlp]
point["G_B"] = (pooled["A"] - pooled["B"]) / gap
point["G_B+"] = (pooled["A"] - pooled["B+"]) / gap
point["G_logB+"] = (pooled["A"] - pooled["logB+"]) / gap
point["gap_denominator"] = gap
tot = pooled["A"] - pooled[best_mlp]
point.update(share_enc=(pooled["A"] - pooled["B"]) / tot, share_int=(pooled["B"] - pooled["B+"]) / tot,
             share_rest=(pooled["B+"] - pooled[best_mlp]) / tot, share_log=(pooled["B+"] - pooled["logB+"]) / tot,
             share_rest_log=(pooled["logB+"] - pooled[best_mlp]) / tot)
point["A-MLP*"] = tot

ci1, ci7 = boot(1), boot(7)
ci1["gap_denominator"] = ci1["A-MLP*"]; ci7["gap_denominator"] = ci7["A-MLP*"]
res = {"logB+_lambda": a_log, "neg_frac": {k: float((P[k] < 0).mean()) for k in det if k not in ("Mean", "HourMean")} | {k: float((MLP[k] < 0).mean()) for k in MLP}, "best_mlp": best_mlp, "point": point, "ci_day": ci1, "ci_week": ci7, "fold_mae": fold_mae}
json.dump(res, open(f"{out}/combined.json", "w"), indent=2)
for k in point:
    print(f"{k:12s} {point[k]:8.3f}   day [{ci1[k][0]:8.3f}, {ci1[k][1]:8.3f}]   week [{ci7[k][0]:8.3f}, {ci7[k][1]:8.3f}]")
print("best MLP:", best_mlp)

# Monthly residuals and hourly MAE for all models (MLP: mean over seeds of per-seed values)
vm = dates.to_period("M").astype(str)
resid = {k: pd.Series(yv - P[k]).groupby(vm).mean() for k in ["A", "B", "B+", "logB+"]}
for k in MLP: resid[k] = pd.Series(yv - MLP[k].mean(0)).groupby(vm).mean()
print(pd.DataFrame(resid).round(1))
json.dump({k: v.round(1).to_dict() for k, v in resid.items()}, open(f"{out}/resid_by_month.json", "w"), indent=1)
hr = d.hr.values[va]
hourly = {k: pd.Series(np.abs(yv - P[k])).groupby(hr).mean() for k in ["A", "B", "B+", "logB+"]}
for k in MLP: hourly[k] = pd.Series(np.mean([np.abs(yv - MLP[k][s]) for s in range(5)], 0)).groupby(hr).mean()

plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(5.5, 3.0))
sty = {"A": ("#9a9a9a", "o", "-"), "B": ("#1f5fa8", "s", "-"), "B+": ("#c2571a", "^", "-"), "log-B+": ("#b8860b", "P", "-"),
       "C": ("#2a8a57", "D", "--"), "C+": ("#7b3fa0", "v", "--")}
hourly["log-B+"] = hourly.pop("logB+")
for k, (c, mk, ls) in sty.items():
    ax.plot(hourly[k].index, hourly[k].values, color=c, marker=mk, ms=2.8, lw=1.2, ls=ls, label=k)
ax.set_xlabel("Hour of day"); ax.set_ylabel("Validation MAE (bikes/hour)")
ax.set_xticks(range(0, 24, 3)); ax.grid(alpha=0.25, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6)
fig.tight_layout(); fig.savefig(f"{out}/mae_by_hour_all.pdf"); fig.savefig(f"{out}/mae_by_hour_all.png", dpi=150)
