"""Preliminary results: A, B, B+ on revised 2012 expanding-window folds, paired day bootstrap."""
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
NUM = [f for f in FEATURES if f not in CAT]

d = pd.read_csv(train_path)
assert len(d) == 13891 and d.weathersit.max() == 3
d["date"] = pd.to_datetime(d.dteday)
d["hr_wd"] = d.hr.astype(str) + "_" + d.workingday.astype(str)

# Revised folds: initial window = 2011 + Jan 2012; 5 expanding blocks Feb 1 - Aug 6 2012.
days = pd.date_range("2012-02-01", d.date.max())
w = len(days) // 5
folds = []
for k in range(5):
    s = days[k * w]; e = days[(k + 1) * w - 1] if k < 4 else days[-1]
    tr = np.where(d.date < s)[0]; va = np.where((d.date >= s) & (d.date <= e))[0]
    folds.append((tr, va, str(s.date()), str(e.date())))

def pipe_A(_=None):
    return Pipeline([("s", StandardScaler()), ("m", LinearRegression())])

def pipe_B(alpha, cat=CAT):
    pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                             ("sc", StandardScaler(), NUM)])
    return Pipeline([("p", pre), ("m", Ridge(alpha=alpha, solver="svd"))])

CAT_PLUS = ["hr_wd", "weekday", "mnth", "season", "weathersit"]
X_cols = FEATURES + ["hr_wd"]
y = d.cnt.values

def cv(make, cols):
    pred = np.full(len(d), np.nan); maes = []
    for tr, va, *_ in folds:
        m = make().fit(d.iloc[tr][cols], y[tr])
        p = m.predict(d.iloc[va][cols]); pred[va] = p
        maes.append(np.mean(np.abs(y[va] - p)))
    return np.array(maes), pred

ALPHAS = np.logspace(-4, 4, 25)
res, tuning = {}, {}
res["A"] = cv(pipe_A, FEATURES)
for name, cat in [("B", CAT), ("B+", CAT_PLUS)]:
    grid = [(a, cv(lambda a=a: pipe_B(a, cat), X_cols)) for a in ALPHAS]
    tuning[name] = [(float(a), float(r[0].mean())) for a, r in grid]
    best = min(grid, key=lambda g: g[1][0].mean())
    res[name] = best[1]; tuning[name + "_alpha"] = float(best[0])

va_all = np.concatenate([f[1] for f in folds])
vd = d.iloc[va_all].copy()
for k in res: vd["p_" + k] = res[k][1][va_all]
vd["fold"] = np.concatenate([[i + 1] * len(f[1]) for i, f in enumerate(folds)])

# Paired, fold-stratified whole-day bootstrap.
rng = np.random.default_rng(42)
R = 5000
groups = []
for f in range(1, 6):
    sub = vd[vd.fold == f]
    groups.append([g.index.values for _, g in sub.groupby("dteday")])
err = {k: (vd["p_" + k] - vd.cnt).abs() for k in res}
boot = {k: np.empty(R) for k in list(res) + ["B-A", "B+-A", "B+-B"]}
for r in range(R):
    idx = np.concatenate([np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for g in groups])
    m = {k: err[k].loc[idx].mean() for k in res}
    for k in res: boot[k][r] = m[k]
    boot["B-A"][r] = m["B"] - m["A"]; boot["B+-A"][r] = m["B+"] - m["A"]; boot["B+-B"][r] = m["B+"] - m["B"]

summary = {"folds": [{"fold": i + 1, "train_rows": len(f[0]), "val_rows": len(f[1]), "val_start": f[2], "val_end": f[3]} for i, f in enumerate(folds)]}
for k in boot:
    point = (err[k[:k.index("-")]].mean() - err[k[k.index("-") + 1:]].mean()) if "-" in k else err[k].mean()
    summary[k] = {"pooled_mae": float(point), "ci": [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]}
    if k in res:
        summary[k].update({"fold_mae": [float(x) for x in res[k][0]], "mean_fold": float(res[k][0].mean()), "sd_fold": float(res[k][0].std(ddof=1))})
summary["tuning"] = tuning
vd["month"] = vd.date.dt.to_period("M").astype(str)
summary["resid_by_month"] = {k: (vd.cnt - vd["p_" + k]).groupby(vd.month).mean().round(1).to_dict() for k in res}
summary["neg_pred_frac"] = {k: float((vd["p_" + k] < 0).mean()) for k in res}
json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)

# Figure: validation MAE by hour of day.
hourly = {k: err[k].groupby(vd.hr).mean() for k in res}
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(5.5, 2.9))
style = {"A": ("#7a7a7a", "o", "A: linear, hour as number"), "B": ("#1f5fa8", "s", "B: ridge, one-hot"),
         "B+": ("#c2571a", "^", "B+: ridge, one-hot + hour$\\times$working day")}
for k in res:
    c, mk, lab = style[k]
    ax.plot(hourly[k].index, hourly[k].values, color=c, marker=mk, ms=3, lw=1.3, label=lab)
ax.set_xlabel("Hour of day"); ax.set_ylabel("Validation MAE (bikes/hour)")
ax.set_xticks(range(0, 24, 3)); ax.grid(alpha=0.25, lw=0.5)
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.5, columnspacing=1.0)
fig.tight_layout(); fig.savefig(f"{out}/mae_by_hour.pdf"); fig.savefig(f"{out}/mae_by_hour.png", dpi=150)
print(json.dumps({k: v for k, v in summary.items() if k not in ("tuning",)}, indent=1))
print("alphas", tuning["B_alpha"], tuning["B+_alpha"])
