"""Figure and tables of the comparison with field trials under trackers (results/tracker_validation.csv)."""
import os
import pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.join(os.path.dirname(__file__), ".."); M = f"{ROOT}/manuscript"
o = pd.read_csv(f"{ROOT}/results/tracker_validation.csv")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
ST = {"maize": ("#d97706", "o", "Maize, Purdue"), "wheat": ("#1d4ed8", "s", "Durum wheat, Mantova"),
      "potato": ("#7c3aed", "^", "Potato, Mantova"), "soybean": ("#15803d", "D", "Soybean, Monticelli")}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
for ax, col, title in ((axs[0], "conservative", "(a) Simulator, main analysis"), (axs[1], "E2_mean", "(b) Ensemble E2, mean and range")):
    ax.plot([0.45, 1.2], [0.45, 1.2], color="#6b7280", lw=0.8)
    ax.axhline(0.9, color="#9ca3af", lw=0.7, ls=":"); ax.axvline(0.9, color="#9ca3af", lw=0.7, ls=":")
    for c, (k, mk, lab) in ST.items():
        z = o[o.crop == c]; lo, hi = ("cons_at_high_shade", "cons_at_low_shade") if col == "conservative" else ("E2_min", "E2_max")
        z = z.assign(**{lo: z[lo].fillna(z[col]), hi: z[hi].fillna(z[col])})
        if (z[hi] - z[lo]).abs().max() > 0:
            ax.errorbar(z.observed, z[col], yerr=[z[col] - z[lo], z[hi] - z[col]], fmt="none", ecolor=k, elinewidth=0.6, alpha=0.6)
        ax.scatter(z.observed, z[col], color=k, marker=mk, s=20, lw=0, label=lab, zorder=3)
    ax.set_title(title, fontsize=8); ax.set_xlim(0.5, 1.12); ax.set_ylim(0.45, 1.2); ax.set_xlabel("Measured relative yield")
axs[0].set_ylabel("Simulated relative yield")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{M}/figures/tracker_trials.pdf"); fig.savefig(f"{M}/figures/tracker_trials.png", dpi=200)

COL = ["shade", "observed", "proportional", "conservative", "calibrated", "E2_mean", "E3_mean"]
CITE = {"maize": r"Maize, Indiana \citep{sanchez2026}", "wheat": r"Durum wheat, Mantova \citep{dalpra2024}",
        "potato": r"Potato, Mantova \citep{colauzzi2026}", "soybean": r"Soybean, Monticelli \citep{potenza2022}"}
YR = {"maize": "2019--2022", "wheat": "2022--2023", "potato": "2021--2024", "soybean": "2021"}
L = [r"\begin{table}[t]", r"\centering\small",
     r"\caption{Measured and simulated relative yield (agrivoltaic over open field) in field trials under solar trackers; none was used to fit the simulator. Values are means over the $n$ treatment--year comparisons of each trial at the reported seasonal shading. Proportional: $1-$shading; simulator: response of the main analysis; E2, E3: means of the ensembles. For durum wheat the variable is whole-crop dry biomass. RMSE and bias are over the 20 comparisons.}\label{tab:m-tracker}",
     r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{\begin{tabular}{llcccccccc}", r"\toprule",
     r"Trial & Seasons & $n$ & Shading & Measured & Proportional & Simulator & Calibrated & E2 & E3\\", r"\midrule"]
for c in ST:
    z = o[o.crop == c]; L.append(f"{CITE[c]} & {YR[c]} & {len(z)} & " + " & ".join(f"{z[k].mean():.2f}" for k in COL) + r"\\")
e = {k: o[k] - o.observed for k in COL[2:]}
L += [r"\midrule", "RMSE & & 20 & & & " + " & ".join(f"{(v**2).mean()**.5:.3f}" for v in e.values()) + r"\\",
      "Bias & & 20 & & & " + " & ".join(f"${v.mean():+.3f}$" for v in e.values()) + r"\\", r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(f"{M}/tables/m_tracker.tex", "w").write("\n".join(L) + "\n")

S = [r"\begin{table}[p]", r"\centering\footnotesize",
     r"\caption{Field trials under trackers: all comparisons (one treatment in one season; durum wheat: means over two seasons). Full and Half: below contiguous modules (shading 0.20--0.25, the middle is used) and below modules in a checkerboard pattern (0.12). ST, ST1: standard array; EX, ST2: extended or enlarged modules; AT: anti-tracking in May; AV1--AV4: zones of one plant. E2 and E3: mean (range) of the 12 members.}\label{tab:suptracker}",
     r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{\begin{tabular}{lllccccccc}", r"\toprule",
     r"Crop & Season & Treatment & Shading & Measured & Proportional & Simulator & Calibrated & E2 & E3\\", r"\midrule"]
for _, r in o.iterrows():
    y = "2022--23" if r.crop == "wheat" else str(r.year)
    S.append(f"{r.crop.capitalize()} & {y} & {r.config} & " + " & ".join(f"{r[k]:.3f}" for k in COL[:5]) +
             "".join(f" & {r[e+'_mean']:.2f} ({r[e+'_min']:.2f}--{r[e+'_max']:.2f})" for e in ("E2", "E3")) + r"\\")
S += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(f"{M}/tables/suptracker.tex", "w").write("\n".join(S) + "\n")
