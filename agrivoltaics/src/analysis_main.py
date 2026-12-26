"""Main comparison of the controllers on all held-out crop-site pairs (protocol: pooled.py). Usage: python analysis_main.py [part ...]
Outputs results/rev_*.csv"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pooled as Q
from pooled import RES, evaluate, by_pair, contrast, matched, SITES, CROP, RHO
from components import CROPS
from analysis import region

pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
RULES = ["Standard tracking", "Seasonal, extended window", "Seasonal, calendar maturity", "Seasonal, simulated maturity", "Stress rule", "Light-budget rule", "Light-budget rule with memory",
         "Phenology rule", "Tuned window", "CMA-ES schedule", "Crop-specific window"]
ALL = RULES + ["SALS"]; CW = "Crop-specific window"; CORE = ["Phenology rule", "CMA-ES schedule", CW, "SALS"]
AREA = pd.read_csv(f"{Q.ROOT}/data/phys_area_by_crop.csv", index_col=0).iloc[:, 0]
A = np.array([AREA[k] for k in ("whea", "rice", "maiz", "soyb", "pota")])
save = lambda d, n: (d.to_csv(f"{RES}/rev_{n}.csv", index=False), print(f"\n== {n}\n", d.round(4).to_string()))


def weights(sites, kind, yo=None):
    """Weight of each pair: 'pairs' equal; 'crop' every crop 1/5; 'area' crops by physical area; 'production' by area times mean open-field yield."""
    c = CROP[sites]; n = np.bincount(c, minlength=5)
    if kind == "pairs": return np.full(len(sites), 1 / len(sites))
    a = np.ones(5) if kind == "crop" else A.copy()
    if kind == "production": a = a * np.bincount(c, yo, 5) / n
    w = (a / n)[c]; return w / w.sum()


def table(d, kinds=("pairs",)):
    rows = []
    for m, x in d.groupby("method", sort=False):
        for k in kinds:
            w = weights(x.site.values, k, x.yo.values); f = lambda c: float((w * x[c]).sum())
            rows.append(dict(method=m, weighting=k, pairs=len(x), GCR=f("g"), E=f("elec"), e=f("e"), retention=f("r"), retention_prod=float((w * x.y).sum() / (w * x.yo).sum()),
                             seasons_ok=f("season_ok") * 100, pairs_ok=f("ok") * 100, no_array=f("none") * 100, LER=f("ler")))
    return pd.DataFrame(rows)


def order(t, names=ALL):
    return t.assign(_o=t.method.map({m: i for i, m in enumerate(names)})).sort_values("_o", kind="stable").drop(columns="_o")


PAIRS = [("SALS", "Crop-specific window"), ("Crop-specific window", "CMA-ES schedule"), ("Crop-specific window", "Phenology rule"), ("SALS", "CMA-ES schedule"), ("SALS", "Tuned window"), ("SALS", "Phenology rule"), ("CMA-ES schedule", "Phenology rule"), ("CMA-ES schedule", "Tuned window"),
         ("Tuned window", "Phenology rule"), ("Light-budget rule", "Tuned window"), ("Light-budget rule with memory", "Tuned window"), ("SALS", "Light-budget rule with memory"), ("CMA-ES schedule", "Light-budget rule"), ("SALS", "Seasonal, simulated maturity"), ("CMA-ES schedule", "Seasonal, simulated maturity"),
         ("CMA-ES schedule", "Seasonal, calendar maturity"), ("CMA-ES schedule", "Seasonal, extended window"), ("Phenology rule", "Seasonal, simulated maturity"),
         ("Phenology rule", "Standard tracking"), ("CMA-ES schedule", "Standard tracking"), ("SALS", "Standard tracking")]


def main():
    x = evaluate(ALL); x.to_parquet(f"{RES}/rev_units.parquet"); d = by_pair(x)
    save(order(table(d, ("pairs", "crop", "area", "production"))), "main")
    save(pd.DataFrame([contrast(d, a, b, c, z) for a, b in PAIRS for c in ("ler", "e", "r") for z in ((0, 5, 10, 15) if c == "ler" else (10,))]), "contrasts")
    d["area"] = weights(d.site.values, "pairs")
    # weighted contrast of SALS and the optimised schedule
    p = d.pivot(index="site", columns="method", values="ler"); yo = d[d.method == "SALS"].set_index("site").yo.loc[p.index].values
    save(pd.DataFrame([dict(a="SALS", b=b, weighting=k, diff=float((weights(p.index.values, k, yo) * (p["SALS"] - p[b]).values).sum())) for b in ("CMA-ES schedule", "Crop-specific window") for k in ("pairs", "crop", "area", "production")]), "contrast_weighted")
    m = matched(ALL); dm = m.groupby(["method", "split", "site"]).ler.mean().groupby(["method", "site"]).mean().reset_index(); dm.to_csv(f"{RES}/rev_matched_pairs.csv", index=False)
    save(pd.DataFrame([contrast(dm, a, b, "ler", z) for a, b in PAIRS for z in (0, 5, 10, 15)]), "matched")
    # by split and by training seed
    rows = []
    for name, xs, ms in [(f"split {s}", x[x.split == s], m[m.split == s]) for s in Q.SPLITS] + \
                        [(f"seed {s}", x[(x.method != "SALS") | x.run.str.endswith(f"seed{s}")], m[(m.method != "SALS") | m.run.str.endswith(f"seed{s}")]) for s in (0, 1, 2)]:
        for how, q in (("designed", by_pair(xs)), ("matched", ms.groupby(["method", "split", "site"]).ler.mean().groupby(["method", "site"]).mean().reset_index())):
            rows += [dict(subset=name, how=how, **contrast(q, "SALS", b, "ler", 10)) for b in ("CMA-ES schedule", "Crop-specific window")]
    save(pd.DataFrame(rows), "split_seed")
    # equivalence (two one-sided tests at 5 %: 90 % interval inside the margin)
    rows = []
    for how, q in (("designed", d), ("matched", dm)):
        for a, b in (("SALS", "CMA-ES schedule"), ("SALS", "Crop-specific window"), ("SALS", "Tuned window"), ("CMA-ES schedule", "Tuned window")):
            pv = q.pivot(index="site", columns="method", values="ler")[[a, b]].dropna(); v = (pv[a] - pv[b]).values
            for z in (0, 10, 15):
                B = Q.boot(v, Q.blocks(pv.index.values, z), 10000)
                for dl in (0.0025, 0.005, 0.01, 0.02):
                    rows.append(dict(how=how, a=a, b=b, block=z, margin=dl, diff=v.mean(), lo90=np.quantile(B, .05), hi90=np.quantile(B, .95), p_tost=max((B >= dl).mean(), (B <= -dl).mean()),
                                     equivalent=bool(np.quantile(B, .05) > -dl and np.quantile(B, .95) < dl), noninferior_b=bool(np.quantile(B, .95) < dl)))
    save(pd.DataFrame(rows), "equivalence")
    # crops and regions
    d["crop"] = [CROPS[c] for c in CROP[d.site]]; d["region"] = [region(la, lo) for la, lo in zip(SITES.lat[d.site], SITES.lon[d.site])]; rows = []
    for by in ("crop", "region"):
        for (k, meth), z in d[d.method.isin(CORE + ["Standard tracking"])].groupby([by, "method"]):
            lo, hi = np.quantile(Q.boot(z.r.values, Q.blocks(z.site.values, 10)), [.025, .975]); rows.append(dict(by=by, group=k, method=meth, pairs=len(z), GCR=z.g.mean(), E=z.elec.mean(), e=z.e.mean(), r=z.r.mean(), r_lo=lo, r_hi=hi,
                             r_prod=z.y.sum() / z.yo.sum(), pairs_ok=z.ok.mean() * 100, seasons_ok=z.season_ok.mean() * 100, LER=z.ler.mean()))
    save(pd.DataFrame(rows), "groups")
    save(pd.DataFrame([dict(crop=k, **contrast(z, a, b)) for k, z in d.groupby("crop") for a, b in (("SALS", "CMA-ES schedule"), ("SALS", "Crop-specific window"), ("Crop-specific window", "CMA-ES schedule"), ("CMA-ES schedule", "Phenology rule"))]), "crop_contrasts")


def resolution():
    """Density step: direct simulation at 0.005 (all steps are subsets of it) and the interpolation of the 0.025 grid used elsewhere."""
    rows = []; gs = Q.FINE
    for lab, st, step in [("simulated", s, 0.005) for s in (0.05, 0.025, 0.01, 0.005)] + [("interpolated from 0.025", 0.005, 0.025)]:
        g = np.round(np.arange(0.05, 0.5001, st), 3); d = by_pair(evaluate(CORE, gs=g, step=step)); t = table(d).set_index("method")
        for a, b in (("SALS", "CMA-ES schedule"), ("SALS", CW), ("CMA-ES schedule", "Phenology rule")):
            c = contrast(d, a, b); rows.append(dict(source=lab, step=st, a=a, b=b, LER_a=t.LER[a], LER_b=t.LER[b], diff=c["diff"], lo95=c["lo95"], hi95=c["hi95"], GCR_a=t.GCR[a], GCR_b=t.GCR[b],
                                                    retention_a=t.retention[a], retention_b=t.retention[b], seasons_a=t.seasons_ok[a], seasons_b=t.seasons_ok[b], pairs_a=t.pairs_ok[a], pairs_b=t.pairs_ok[b]))
    save(pd.DataFrame(rows), "resolution")
    rows = []
    for m, sp, name, tag in Q.controllers(CORE, seeds=(0,)):        # is the history retention monotone in density?
        t = Q.Grid(tag, name, step=0.005).restrict(Q.held(sp)); h = Q.mean(t.r[:, Q.HI]); up = np.diff(h, axis=1)
        ok = h >= RHO; first = np.where(ok.all(1), h.shape[1] - 1, np.argmin(ok, 1) - 1); last = Q.design(t, gs=np.round(t.g, 3))
        rows.append(dict(method=m, split=sp, pairs=len(h), pairs_with_increase=int((up > 1e-4).any(1).sum()), largest_increase=float(up.max()), pairs_where_first_and_last_crossing_differ=int((first != last).sum())))
    save(pd.DataFrame(rows), "monotone_density")


def climates():
    rows, con = [], []
    for sc in ("baseline", "+1.5C", "+2C", "+3C"):
        d = by_pair(evaluate(["Standard tracking", "Seasonal, simulated maturity", "Stress rule", "Phenology rule", "CMA-ES schedule", CW, "SALS"], scen=sc)); t = table(d); t.insert(0, "scenario", sc); rows.append(order(t))
        con += [dict(scenario=sc, **contrast(d, a, b)) for a, b in (("SALS", "CMA-ES schedule"), ("SALS", CW), ("CMA-ES schedule", "Phenology rule"), ("CMA-ES schedule", "Standard tracking"))]
    save(pd.concat(rows), "climates"); save(pd.DataFrame(con), "climates_contrasts")


def settings():
    """Floors, canopy cooling, forecast error, rotation limit, fixed arrays, threshold of open-field yield, preprocessing, ablations."""
    rows = []
    def add(group, value, d, pairs=(("SALS", "CMA-ES schedule"), ("SALS", CW), ("CMA-ES schedule", "Phenology rule"))):
        t = table(d).set_index("method"); have = set(d.method)
        for m in t.index: rows.append(dict(group=group, value=value, method=m, GCR=t.GCR[m], e=t.e[m], retention=t.retention[m], seasons_ok=t.seasons_ok[m], pairs_ok=t.pairs_ok[m], LER=t.LER[m], pairs=t.pairs[m]))
        for a, b in pairs:
            if a in have and b in have:
                c = contrast(d, a, b); rows.append(dict(group=group, value=value, method=f"{a} - {b}", LER=c["diff"], lo95=c["lo95"], hi95=c["hi95"], pairs=c["pairs"]))
    for f in (0.8, 0.85, 0.9, 0.95): add("floor", f, by_pair(evaluate(CORE + ["Standard tracking"], floor=f)))
    for k in (0.0, 1.0, 2.0): add("canopy cooling", k, by_pair(evaluate(CORE + ["Standard tracking"], kappa=k)))
    for n in (0.0, 1.0, 2.0, 3.0):
        x = pd.concat([evaluate(["CMA-ES schedule", CW]), pd.concat([Q.outcome(t, Q.design(t)).assign(method=m, split=sp, run=nm) for m, sp, nm, tag in Q.controllers(["SALS", "Light-budget rule"], seeds=(0,))
                       for t in [Q.Grid(tag, nm, noise=n).restrict(Q.held(sp))]])]); add("forecast error", n, by_pair(x), (("SALS", "CMA-ES schedule"), ("SALS", CW), ("Light-budget rule", "CMA-ES schedule")))
    for r in ("45", "60", "80"):
        x = pd.concat([Q.outcome(t, Q.design(t)).assign(method=m, split=sp, run=nm) for m, sp, nm, tag in Q.controllers(CORE + ["Standard tracking"], seeds=(0,))
                       for t in [Q.Grid(tag, nm, **({} if r == "60" else dict(suffix=f"_rot{r}"))).restrict(Q.held(sp))]]); add("rotation limit", float(r), by_pair(x))
    for r in ("60", "30"):      # limit of the rotation between two hours (degrees per hour), density designed again
        x = pd.concat([Q.outcome(t, Q.design(t)).assign(method=m, split=sp, run=nm) for m, sp, nm, tag in Q.controllers(CORE + ["Standard tracking"], seeds=(0,)) for t in [Q.Grid(tag, nm, suffix=f"_rate{r}").restrict(Q.held(sp))]]); add("rotation rate", float(r), by_pair(x))
    add("fixed array", 0, by_pair(evaluate(["fixed:0"]))); add("fixed array", 30, by_pair(evaluate(["fixed:30"])))
    for t in (0.05, 0.1, 0.2, 0.5, 1.0): add("minimum open-field yield", t, by_pair(evaluate(CORE + ["Standard tracking"], min_open=t)))
    add("preprocessing: 2001-2014", 0, by_pair(evaluate(CORE))); add("preprocessing: 2001-2019", 1, by_pair(evaluate(CORE, full=True)))
    for lab, nm in (("all inputs, all climates", "net:sals_s0_seed0"), ("no soil-water, aridity, forecast inputs", "net:abl_nostress"), ("trained on baseline climate only", "net:abl_baseonly")):
        for sc in ("baseline",):
            t = Q.Grid(0, nm, scen=sc); add("ablation (split 0, seed 0)", lab, by_pair(Q.outcome(t, Q.design(t)).assign(method="SALS", split=0, run=nm)))
    save(pd.DataFrame(rows), "settings")


def severity(new=False):
    """How far below the floor? Season-level retention at the designed densities; every pair has the same weight (its seasons, splits and seeds share it). new: seasons 2020-2024."""
    from analysis_replication import recent
    rows, dist = [], []
    for m in ["Standard tracking"] + CORE:
        z = []
        for _, sp, nm, tag in Q.controllers([m]):
            t = Q.Grid(tag, nm).restrict(Q.held(sp)); ix = Q.design(t); t = recent(tag, nm).restrict(Q.held(sp)) if new else t; r = Q.at(t.r, t.g, ix, Q.FINE, 1.0)[:, slice(None) if new else Q.TE]; k = ~np.isnan(r); z.append(pd.DataFrame(dict(site=np.repeat(t.sites, r.shape[1])[k.ravel()], r=r.ravel()[k.ravel()])))
        z = pd.concat(z); z["w"] = 1 / z.groupby("site").r.transform("size"); z["w"] /= z.w.sum(); z = z.sort_values("r"); cw = z.w.cumsum().values; dist.append(z.assign(method=m)); r, w = z.r.values, z.w.values
        q = lambda p: float(r[np.searchsorted(cw, p)]); tail = lambda p: float((r * np.clip(np.minimum(cw, p) - (cw - w), 0, None)).sum() / p); b = r < RHO - 1e-9
        pr = z.assign(p=z.r * z.w).groupby("site")[["p", "w"]].sum(); pr = (pr.p / pr.w).values
        rows.append(dict(method=m, seasons=len(z), median=q(.5), p5=q(.05), p10=q(.10), below_90=w[b].sum() * 100, below_80=w[r < .8].sum() * 100, below_70=w[r < .7].sum() * 100, shortfall_if_missed=float((w * (RHO - r))[b].sum() / w[b].sum()), worst10=tail(.10), pair_p5=np.quantile(pr, .05), pairs_below_80=(pr < .8).mean() * 100, pairs_below_85=(pr < .85).mean() * 100))
    n = "severity" + ("_recent" if new else ""); save(pd.DataFrame(rows), n); pd.concat(dist).to_parquet(f"{RES}/rev_{n}_seasons.parquet", index=False)


def severity_recent(): severity(True)


def failures():
    """Seasons left out by the open-field threshold, and absolute yield differences in them (controllers at the designed density)."""
    rows = []; u = Q.held("u")
    for sc in ("baseline", "+1.5C", "+2C", "+3C"):
        yo = Q.refs(sc)[0][u]
        for c in range(5):
            y = yo[CROP[u] == c]; rows.append(dict(scenario=sc, crop=CROPS[c], seasons=y.size, **{f"below_{t:g}": int((y < t).sum()) for t in (0.05, 0.1, 0.2, 0.5)}, test_below_02=int((y[:, Q.TE] < 0.2).sum()), pairs_all_left_out=int((y[:, Q.TE] < 0.2).all(1).sum())))
    save(pd.DataFrame(rows), "failures"); rows = []
    for m, sp, nm, tag in Q.controllers(["Standard tracking"] + CORE, seeds=(0,)):
        t = Q.Grid(tag, nm).restrict(Q.held(sp)); ix = Q.design(t); y = Q.at(t.y, t.g, ix, Q.FINE, np.nan); y = np.where((ix < 0)[:, None], t.yo, y); dy = (y - t.yo)[:, Q.TE]; yo = t.yo[:, Q.TE]
        for lab, k in (("left out (< 0.2)", yo < 0.2), ("0.2-1", (yo >= 0.2) & (yo < 1)), ("1-3", (yo >= 1) & (yo < 3)), (">= 3", yo >= 3)):
            if k.any(): rows.append(dict(method=m, split=sp, open_yield=lab, n=int(k.sum()), dY=dy[k].sum(), gain=int((dy[k] > 0).sum()), yo=yo[k].sum()))
    z = pd.DataFrame(rows).groupby(["method", "open_yield"]).sum(numeric_only=True).reset_index(); z["mean_dY"] = z.dY / z.n; z["share_gain"] = z.gain / z.n * 100; z["mean_open"] = z.yo / z.n
    save(z.drop(columns=["split", "dY", "yo", "gain"]), "failures_dY")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["main", "resolution", "climates", "settings", "severity", "severity_recent", "failures"]:
        globals()[part]()
