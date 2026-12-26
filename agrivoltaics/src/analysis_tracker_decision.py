#!/usr/bin/env python3
"""Tracker validation: error metrics, safety-decision errors, leave-one-trial-out
checks and endpoint-group errors for the five yield predictors.

Reads  results/tracker_validation.csv (or AV_TRACKER_IN)
Writes results/tracker_metrics.csv, results/tracker_decision.csv,
       results/tracker_loo.csv, results/tracker_endpoints.csv
       (suffix AV_TRACKER_SUFFIX, e.g. _swap, inserted before .csv)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"
IN = Path(os.environ.get("AV_TRACKER_IN", RES / "tracker_validation.csv"))
SUF = os.environ.get("AV_TRACKER_SUFFIX", "")

PREDS = ["proportional", "conservative", "calibrated", "E2_mean", "E3_mean"]
THRESHOLDS = [0.80, 0.85, 0.90, 0.95]
N_BOOT = 5000
SEED = 0
ENDPOINTS = {
    "grain": ["maize", "soybean"],
    "whole-crop dry biomass": ["wheat"],
    "fresh tuber": ["potato"],
}

df = pd.read_csv(IN)
df["group"] = df["trial"] + " " + df["crop"]
GROUPS = list(dict.fromkeys(df["group"]))
assert len(GROUPS) == 4, f"expected 4 trial-crop groups, found {len(GROUPS)}"
assert len(df) == 20, f"expected 20 rows, found {len(df)}"
print("Trial-crop groups (4):")
for g in GROUPS:
    print(f"  {g}: {int((df['group'] == g).sum())} rows")
print()

obs = df["observed"].to_numpy(dtype=float)
shade = df["shade"].to_numpy(dtype=float)


def err_of(values):
    return values - obs


def summarise(sub_idx, values_all, pred):
    """n, bias, MAE, RMSE over the rows in sub_idx, plus trial-weighted stats."""
    e = err_of(values_all[pred])[sub_idx]
    n = len(e)
    out = {
        "n": n,
        "bias": float(np.mean(e)),
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
    }
    g_mse, g_bias = [], []
    for g in GROUPS:
        m = df.loc[sub_idx, "group"].to_numpy() == g
        if not m.any():
            continue
        eg = e[m]
        g_mse.append(np.mean(eg ** 2))
        g_bias.append(np.mean(eg))
    out["tw_RMSE"] = float(np.sqrt(np.mean(g_mse)))
    out["tw_bias"] = float(np.mean(g_bias))
    return out


ALL_IDX = np.arange(len(df))
values = {p: df[p].to_numpy(dtype=float) for p in PREDS}

# ---------------------------------------------------------------- 1. metrics
metric_rows = []
for p in PREDS:
    row = {"predictor": p, **summarise(ALL_IDX, values, p)}
    metric_rows.append(row)
metrics = pd.DataFrame(metric_rows).set_index("predictor")

# Cluster bootstrap over the four trial-crop groups (rows kept together).
rng = np.random.default_rng(SEED)
group_rows = {g: np.where(df["group"].to_numpy() == g)[0] for g in GROUPS}
boot = {p: {"rmse": [], "bias": []} for p in PREDS}
boot_diff = {p: [] for p in PREDS}
errs = {p: err_of(values[p]) for p in PREDS}
for _ in range(N_BOOT):
    picked = rng.integers(0, len(GROUPS), size=len(GROUPS))
    idx = np.concatenate([group_rows[GROUPS[k]] for k in picked])
    rmse_by_p = {}
    for p in PREDS:
        e = errs[p][idx]
        r = float(np.sqrt(np.mean(e ** 2)))
        boot[p]["rmse"].append(r)
        boot[p]["bias"].append(float(np.mean(e)))
        rmse_by_p[p] = r
    for p in PREDS:
        boot_diff[p].append(rmse_by_p[p] - rmse_by_p["proportional"])

for p in PREDS:
    lo, hi = np.percentile(boot[p]["rmse"], [2.5, 97.5])
    metrics.loc[p, "boot_RMSE_lo"] = lo
    metrics.loc[p, "boot_RMSE_hi"] = hi
    lo, hi = np.percentile(boot[p]["bias"], [2.5, 97.5])
    metrics.loc[p, "boot_bias_lo"] = lo
    metrics.loc[p, "boot_bias_hi"] = hi
    lo, hi = np.percentile(boot_diff[p], [2.5, 97.5])
    metrics.loc[p, "boot_RMSEdiff_vs_prop_lo"] = lo
    metrics.loc[p, "boot_RMSEdiff_vs_prop_hi"] = hi
metrics["n"] = metrics["n"].astype(int)
metrics.to_csv(RES / f"tracker_metrics{SUF}.csv")


# ------------------------------------------------------------ 2. decisions
def safe_div(a, b):
    return float(a) / float(b) if b != 0 else np.nan


decision_rows = []
for p in PREDS:
    for t in THRESHOLDS:
        pred_safe = df[p].to_numpy(dtype=float) >= t
        obs_safe = obs >= t
        tp = int(np.sum(pred_safe & obs_safe))
        fp = int(np.sum(pred_safe & ~obs_safe))
        fn = int(np.sum(~pred_safe & obs_safe))
        tn = int(np.sum(~pred_safe & ~obs_safe))
        sens = safe_div(tp, tp + fn)
        spec = safe_div(tn, tn + fp)
        bal = (sens + spec) / 2 if not (np.isnan(sens) or np.isnan(spec)) else np.nan
        decision_rows.append({
            "predictor": p,
            "threshold": t,
            "n_obs_safe": int(obs_safe.sum()),
            "n_pred_safe": int(pred_safe.sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "false_safe_share": safe_div(fp, tp + fp),
            "false_safe_rate": safe_div(fp, fp + tn),
            "false_unsafe_rate": safe_div(fn, fn + tp),
            "sensitivity": sens,
            "specificity": spec,
            "balanced_accuracy": bal,
        })
decision = pd.DataFrame(decision_rows)
decision.to_csv(RES / f"tracker_decision{SUF}.csv", index=False)

# --------------------------------------------------------------- 3. LOO
loo_rows = []
for g in GROUPS:
    keep = np.where(df["group"].to_numpy() != g)[0]
    for p in PREDS:
        s = summarise(keep, values, p)
        loo_rows.append({
            "row_type": "drop_one",
            "dropped_trial": g,
            "predictor": p,
            "n": s["n"],
            "rmse": s["RMSE"],
            "bias": s["bias"],
            "slope_b": np.nan,
        })

recal_pred = np.full(len(df), np.nan)
const_pred = np.full(len(df), np.nan)
for g in GROUPS:
    held = df["group"].to_numpy() == g
    train = ~held
    x = shade[train]
    y = 1.0 - obs[train]
    b = float(np.sum(x * y) / np.sum(x * x))
    recal_pred[held] = 1.0 - b * shade[held]
    const_pred[held] = float(np.mean(obs[train]))
    loo_rows.append({
        "row_type": "slope b",
        "dropped_trial": g,
        "predictor": "",
        "n": int(held.sum()),
        "rmse": np.nan,
        "bias": np.nan,
        "slope_b": b,
    })

for label, pred in [("recalibrated slope", recal_pred), ("mean of other trials", const_pred)]:
    e = pred - obs
    loo_rows.append({
        "row_type": label,
        "dropped_trial": "pooled over 4 held-out trials",
        "predictor": label,
        "n": len(e),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "bias": float(np.mean(e)),
        "slope_b": np.nan,
    })

# The same with whole locations left out: the wheat and the potato trial share the plant near Mantova.
loc = df["trial"].to_numpy()
pred_s, pred_m = np.full(len(df), np.nan), np.full(len(df), np.nan)
for place in dict.fromkeys(loc):
    held, train = loc == place, loc != place
    b = float(np.sum(shade[train] * (1 - obs[train])) / np.sum(shade[train] ** 2))
    pred_s[held], pred_m[held] = 1 - b * shade[held], float(np.mean(obs[train]))
    loo_rows.append({"row_type": "slope b, location out", "dropped_trial": place, "predictor": "", "n": int(held.sum()), "rmse": np.nan, "bias": np.nan, "slope_b": b})
for label, pred in [("recalibrated slope, location out", pred_s), ("mean of other locations", pred_m)]:
    e = pred - obs
    loo_rows.append({"row_type": label, "dropped_trial": f"pooled over {len(set(loc))} held-out locations", "predictor": label, "n": len(e), "rmse": float(np.sqrt(np.mean(e ** 2))), "bias": float(np.mean(e)), "slope_b": np.nan})

loo = pd.DataFrame(loo_rows)
loo.to_csv(RES / f"tracker_loo{SUF}.csv", index=False)

# ----------------------------------------------------------- 4. endpoints
endpoint_rows = []
for name, crops in ENDPOINTS.items():
    idx = np.where(df["crop"].isin(crops).to_numpy())[0]
    for p in PREDS:
        s = summarise(idx, values, p)
        endpoint_rows.append({
            "endpoint": name,
            "predictor": p,
            "n": s["n"],
            "RMSE": s["RMSE"],
            "MAE": s["MAE"],
            "bias": s["bias"],
        })
endpoints = pd.DataFrame(endpoint_rows)
endpoints.to_csv(RES / f"tracker_endpoints{SUF}.csv", index=False)


# ------------------------------------------------------------- printing
def show(title, table):
    print(title)
    print(table.round(3).to_string(float_format=lambda v: f"{v:.3f}"))
    print()


show("TABLE 1: tracker_metrics.csv", metrics.reset_index())
show("TABLE 2: tracker_decision.csv", decision)
show("TABLE 3: tracker_loo.csv", loo)
show("TABLE 4: tracker_endpoints.csv", endpoints)
