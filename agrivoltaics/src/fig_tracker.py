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
        full = z.config != "Half"
        ax.scatter(z.observed[full], z[col][full], color=k, marker=mk, s=20, lw=0, label=lab + (", contiguous" if c == "maize" else ""), zorder=3)
        if (~full).any(): ax.scatter(z.observed[~full], z[col][~full], facecolor="white", edgecolor=k, marker=mk, s=18, lw=1, label="Maize, checkerboard", zorder=3)
    ax.set_title(title, fontsize=8); ax.set_xlim(0.5, 1.12); ax.set_ylim(0.45, 1.2); ax.set_xlabel("Measured relative yield")
axs[0].set_ylabel("Simulated relative yield")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.5, columnspacing=1.2, handletextpad=0.3, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{M}/figures/tracker_trials.pdf"); fig.savefig(f"{M}/figures/tracker_trials.png", dpi=200)

COL = ["shade", "observed", "proportional", "conservative", "calibrated", "E2_mean", "E3_mean"]
S = [r"\begin{table}[p]", r"\centering\footnotesize",
     r"\caption{Field trials under trackers: all comparisons (one treatment in one season; durum wheat: mean over the seasons 2022 and 2023, no value for a single season). Full and Half: below contiguous modules (shading 0.20--0.25, the middle is used) and below modules in a checkerboard pattern (0.12, reported range 0--0.20). ST, ST1: standard array; EX, ST2: extended or enlarged modules; AT: anti-tracking in May; AV1--AV4: zones of one plant. E2 and E3: mean (range) of the 12 members.}\label{tab:suptracker}",
     r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{\begin{tabular}{lllccccccc}", r"\toprule",
     r"Crop & Season & Treatment & Shading & Measured & Proportional & Simulator & Calibrated & E2 & E3\\", r"\midrule"]
for _, r in o.iterrows():
    y = "2022--23 (mean)" if r.crop == "wheat" else str(r.year)
    S.append(f"{r.crop.capitalize()} & {y} & {r.config} & " + " & ".join(f"{r[k]:.3f}" for k in COL[:5]) +
             "".join(f" & {r[e+'_mean']:.2f} ({r[e+'_min']:.2f}--{r[e+'_max']:.2f})" for e in ("E2", "E3")) + r"\\")
S += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
open(f"{M}/tables/suptracker.tex", "w").write("\n".join(S) + "\n")
