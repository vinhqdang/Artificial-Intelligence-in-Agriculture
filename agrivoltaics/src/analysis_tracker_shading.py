"""Sensitivity of the comparison with the field trials to the shading of the checkerboard treatment of maize, which the article gives as 0-20% (0.12 is used).
Usage: python analysis_tracker_shading.py (after validate_tracker.py). Output: results/tracker_shading.csv"""
import os
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"); n = pd.read_csv(f"{R}/tracker_validation.csv"); h, m = n.config.eq("Half"), n.crop.eq("maize"); rows = []
rm = lambda e: float(np.sqrt((e ** 2).mean()))
for q, c in ((0.0, "cons_at_low_shade"), (0.12, "conservative"), (0.20, "cons_at_high_shade")):
    s, p = n.conservative.where(~h, n[c]), n.proportional.where(~h, 1 - q)
    rows.append(dict(half_shade=q, rmse_simulator=rm(s - n.observed), rmse_proportional=rm(p - n.observed), bias_simulator=(s - n.observed).mean(), bias_maize=(s - n.observed)[m].mean(), called_safe=int((s >= .9).sum()), unsafe_among_safe=int(((s >= .9) & (n.observed < .9)).sum())))
d = pd.DataFrame(rows); d.round(4).to_csv(f"{R}/tracker_shading.csv", index=False); print(d.round(4).to_string())
