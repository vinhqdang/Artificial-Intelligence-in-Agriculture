"""Figures of the revised analysis: frontier, ranking, design, trajectory, graphical abstract. Usage: python figures_revision.py [name ...]; AV_FIG overrides the output folder."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pooled as Q
FIG = os.environ.get("AV_FIG", f"{Q.ROOT}/manuscript/figures"); INK, SEC, GRID = "#191919", "#666666", "#dddddd"
COL = {"Standard tracking": "#666666", "Phenology rule": "#eda100", "CMA-ES schedule": "#2a78d6", "Crop-specific window": "#1baf7a", "SALS": "#4a3aa7"}; MK = {"Standard tracking": "s", "Phenology rule": "^", "CMA-ES schedule": "o", "Crop-specific window": "v", "SALS": "D"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SEC, "axes.labelcolor": INK, "xtick.color": SEC, "ytick.color": SEC, "legend.frameon": False})


def save(fig, n):
    fig.savefig(f"{FIG}/{n}.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/{n}.png", dpi=200, bbox_inches="tight"); plt.close(fig); print(n)


def frontier():
    """Mean over the held-out pairs (test seasons) at equal density for all pairs: (a) electricity against retention, (b) LER against density."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9)); u = pd.read_parquet(f"{Q.RES}/rev_units.parquet"); D = Q.by_pair(u).groupby("method")[["g", "r", "e", "ler"]].mean()
    for m in COL:
        acc = {}
        for _, sp, name, tag in Q.controllers([m]):
            t = Q.Grid(tag, name).restrict(Q.held(sp)); r, e = Q.mean(t.r[:, Q.TE]), Q.mean(t.e[:, Q.TE])
            for i, s in enumerate(t.sites): acc.setdefault(s, []).append(np.stack([r[i], e[i]]))
        z = np.nanmean([np.nanmean(v, 0) for v in acc.values()], 0); kw = dict(color=COL[m], lw=1.6, marker=MK[m], ms=3, markevery=2)
        ax[0].plot(z[0], z[1], label=m, **kw); ax[1].plot(t.g, z.sum(0), **kw); q = D.loc[m]
        ax[0].plot(q.r, q.e, MK[m], color=COL[m], ms=8, mec="white", mew=1.2, zorder=5); ax[1].plot(q.g, q.ler, MK[m], color=COL[m], ms=8, mec="white", mew=1.2, zorder=5)
    ax[0].axvline(0.9, color=SEC, lw=0.8, ls=":"); ax[0].text(0.902, 0.02, "floor", color=SEC, fontsize=7, transform=ax[0].get_xaxis_transform()); ax[0].invert_xaxis()
    ax[0].set(xlabel="Mean yield retention", ylabel="Relative electricity $e$"); ax[1].set(xlabel="Ground coverage ratio", ylabel="Land-equivalent ratio")
    for a, l in zip(ax, "ab"): a.set_title(f"({l})", loc="left", fontsize=8); a.grid(color=GRID, lw=0.4)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, loc="lower center", fontsize=7); fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, "frontier")


def ranking():
    """Differences in LER for every response; single responses with 95 % intervals."""
    from make_tables import RN
    d = pd.read_csv(f"{Q.RES}/rev_ranking.csv"); d = d[d.how == "designed"]; C = [("CMA-ES schedule", "Phenology rule"), ("SALS", "CMA-ES schedule"), ("SALS", "Crop-specific window")]
    R = [(k, r) for k in ("fixed", "window") for r in d[d.kind == k].response.unique()]; fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.2), sharey=True, sharex=True)
    for x, (a, b), c in zip(ax, C, ("#2a78d6", "#4a3aa7", "#4a3aa7")):
        z = d[(d.a == a) & (d.b == b)].set_index(["kind", "response"]); x.axvspan(-0.01, 0.01, color="#efefef", lw=0); x.axvline(0, color=SEC, lw=0.8)
        for i, k in enumerate(R): q = z.loc[k]; x.plot([q.lo95, q.hi95], [i, i], color=c, lw=1.6); x.plot(q["diff"], i, "o", color=c, ms=6, mec="white", mew=1)
        for j, e in enumerate(("E2", "E3")): v = np.sort(z.loc[e]["diff"].values); x.plot(v, len(R) + j + np.linspace(-0.25, 0.25, len(v)), "o", color=c, ms=3.5, alpha=0.75, mew=0)
        x.set_xlabel("Difference in LER"); x.set_title(f"{a} $-$ {b[0].lower() + b[1:] if b[1] != 'M' else b}".replace("CMA-ES schedule", "CMA-ES"), loc="left", fontsize=7); x.grid(axis="x", color=GRID, lw=0.4)
    ax[0].set_yticks(range(len(R) + 2)); ax[0].set_yticklabels([RN.get(r, r.replace("-0", "–0").replace("window", "critical period").capitalize()) for _, r in R] + ["Members of E2", "Members of E3"], color=INK); ax[0].invert_yaxis()
    fig.tight_layout(); save(fig, "ranking")


def design():
    """LER against the share of pairs at the floor for truths inside the ensemble (left) and fixed responses (right)."""
    fr = pd.read_csv(f"{Q.RES}/rev_frontier_E2.csv"); fr = fr[fr.rule != "response known"].astype({"rule": float}); t = pd.read_csv(f"{Q.RES}/rev_design_E2.csv"); c = pd.read_csv(f"{Q.RES}/rev_conformal.csv"); c = c[(~c.envelope) & (c.unit == "pair")]; n = pd.read_csv(f"{Q.RES}/rev_network.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for x, k, nk, ti in ((ax[0], "held-out member", "in", "(a) Truth: a held-out member of E2"), (ax[1], "fixed response", "out", "(b) Truth: a fixed response")):
        z = fr[fr.kind == k].sort_values("rule"); x.plot(z.compliance, z.LER, color="#2a78d6", lw=1.8, label="margin (floor 0.90 to 0.99)")
        for r in (0.9, 0.92, 0.94, 0.96): q = z[np.isclose(z.rule, r)].iloc[0]; x.plot(q.compliance, q.LER, "o", color="#2a78d6", ms=5, mec="white"); x.annotate(f"{r:.2f}", (q.compliance, q.LER), xytext=(5, 5), textcoords="offset points", fontsize=6.5, color=SEC)
        q = c[c.kind == k]; x.plot(q.compliance, q.LER, "D", color="#1baf7a", ms=6.5, mec="white", label="conformal margin (targets 80, 85, 90%)", zorder=4)
        q = n[n.kind == nk]; x.plot(q.net_compliance, q.net_LER, "^", color="#eda100", ms=7, mec="white", label="design network", zorder=4)
        q = t[(t.kind == k) & (t.rule == "response known")].iloc[0]; x.plot(q.compliance, q.LER, "*", color=INK, ms=11, mec="white", label="true response known", zorder=5)
        x.set_title(ti, loc="left", fontsize=8); x.set_xlabel("Pairs at the floor (%)"); x.grid(color=GRID, lw=0.4)
    ax[0].set_ylabel("Land-equivalent ratio"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=4, loc="lower center", fontsize=7); fig.tight_layout(rect=(0, 0.08, 1, 1)); save(fig, "design_frontier")


def retention_cdf():
    """Distribution of the retention of single seasons in the test seasons and in the new seasons (weights: rev_severity*)."""
    d = {lab: pd.read_parquet(f"{Q.RES}/rev_severity{x}_seasons.parquet") for lab, x in (("2015–2019", ""), ("2020–2024", "_recent"))}; fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True, sharex=True)
    for x, m, l in zip(ax, ("Standard tracking", "Crop-specific window", "SALS"), "abc"):
        for lab, ls, c in (("2015–2019", "-", COL[m]), ("2020–2024", "--", INK)): z = d[lab][d[lab].method == m].sort_values("r"); x.plot(z.r, z.w.cumsum() * 100, ls=ls, color=c, lw=1.6, label=lab)
        x.axvline(0.9, color=SEC, lw=0.8, ls=":"); x.set_title(f"({l}) {m}", loc="left", fontsize=8); x.set_xlabel("Yield retention of a season"); x.grid(color=GRID, lw=0.4); x.set(xlim=(0.80, 1.0), ylim=(0, 100)); x.legend(fontsize=7, loc="upper left")
    ax[0].set_ylabel("Seasons at or below (%)"); fig.tight_layout(); save(fig, "retention_cdf")


def trajectory():
    """Average daily schedule of SALS against relative thermal time (test seasons of the pairs of split 0, three networks, density 0.15) and the tuned schedules."""
    import torch, sals as A, simulate as S, components as C
    torch.set_num_threads(2); D = A.load_all()["baseline"]; yo, _ = Q.refs("baseline"); s, y = D["site"].numpy().astype(int), D["year"].numpy().astype(int); m = np.isin(s, Q.held(0)) & np.isin(y, A.TEST_YEARS) & (yo[s, y - 2001] >= Q.MIN_OPEN)
    d = S._sel(D, torch.where(torch.tensor(m))[0]); n = len(d["site"]); g = torch.full((n,), 0.15); irr = (d["irr_frac"] > 0.5).float(); B = np.linspace(0, 1.15, 47); X = 0.5 * (B[1:] + B[:-1]); out = {}
    for lab, specs in (("SALS", [f"net:sals_s0_seed{i}" for i in range(3)]), ("CMA-ES schedule", [Q.spec("ramp", 0)]), ("Crop-specific window", [Q.spec("cropwindow", 0)]), ("Phenology rule", ["phenology"])):
        U = []
        for sp in specs:
            c, TT = C.method(sp), []      # thermal time is read from the controller input
            def f(x, c=c, TT=TT): TT.append(x[:, 0]); return c(x)
            f.needs_calendar = getattr(c, "needs_calendar", False)
            with torch.no_grad(): _, _, rec = S.rollout(d, g, controller=f, irrigated=irr, record=True)
            rel = torch.stack(TT, 1).numpy(); a = d["active"].numpy() > 0; k = np.digitize(rel[a], B) - 1; U.append((rel[a], rec["u"].numpy()[a], k))
        q = np.concatenate([u for _, u, _ in U]); k = np.concatenate([k for *_, k in U]); out[lab] = np.array([[q[k == i].mean(), *np.quantile(q[k == i], [.1, .9])] if (k == i).sum() > 30 else [np.nan] * 3 for i in range(len(X))])
    fig, ax = plt.subplots(figsize=(4.6, 2.7)); ax.axvspan(0.45, 0.65, color="#efefef", lw=0); ax.text(0.55, 1.04, "critical period", ha="center", fontsize=7, color=SEC); ax.fill_between(X, out["SALS"][:, 1], out["SALS"][:, 2], color=COL["SALS"], alpha=0.18, lw=0)
    for lab in ("Phenology rule", "CMA-ES schedule", "Crop-specific window", "SALS"): ax.plot(X, out[lab][:, 0], color=COL[lab], lw=1.8, label=lab, ls={"Phenology rule": "--", "Crop-specific window": "-."}.get(lab, "-"))
    ax.set(xlabel="Thermal time relative to the requirement for maturity", ylabel="Light-sharing level $u$", ylim=(-0.02, 1.1), xlim=(0, 1.1)); ax.grid(color=GRID, lw=0.4); ax.legend(loc="lower center", fontsize=7); fig.tight_layout(); save(fig, "trajectory")
    pd.DataFrame({"tt": X, **{f"{k}_{c}": v[:, i] for k, v in out.items() for i, c in enumerate(("mean", "q10", "q90"))}}).to_csv(f"{Q.RES}/rev_trajectory.csv", index=False)


if __name__ == "__main__":
    for n in sys.argv[1:] or ["frontier", "ranking", "design", "retention_cdf", "trajectory"]: globals()[n]()
