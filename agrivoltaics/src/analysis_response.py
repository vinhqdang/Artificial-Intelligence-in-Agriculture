"""Dependence of controller ranking and of the density design on the shade response (protocol: pooled.py).
Usage: python analysis_response.py [ranking] [rank_protocols] [margins] [same_array] [design] [design_window] [conformal] [network]. Outputs: results/rev_*.csv

Responses: the main response (proportional growth, c = 0, with the harvest-index penalty), the 12 members of ensembles E2 and E3, three further fixed responses
(calibrated, field-fitted, harsh) and variants of the critical window. The controllers were trained or tuned under the main response only."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import components as C, pooled as Q
from pooled import RES, ROOT, FINE, RHO, SITES, CROP
from analysis import region
from analysis_main import save, table

H = C.H_MAIN; J = lambda f: json.load(open(f"{ROOT}/data/{f}.json")); vec = lambda d: np.array([d[c] for c in C.CROPS])
ENS = {e: [(np.array(c), H * np.array(h), "main") for c, h in zip(d["c"], d["h"])] for e, d in (("E2", J("shade_posterior_ml")), ("E3", J("shade_posterior_ml3")))}
hf = H.copy(); hf[C.CROPS.index("maize")] = 0.0
FIXED = {"proportional growth (main)": (np.zeros(5), H, "main"), "calibrated": (vec(J("rue_comp")), H, "main"), "field-fitted": (vec(J("rue_comp_field")), hf, "main"), "harsh": (np.zeros(5), 1.5 * H, "main")}
WINDOWS = {"no harvest-index penalty": (np.zeros(5), 0 * H, "main"), "early window 0.30-0.50": (np.zeros(5), H, "early"), "late window 0.60-0.80": (np.zeros(5), H, "late"), "broad window 0.30-0.80": (np.zeros(5), H, "broad")}
mean_resp = lambda R: (np.mean([r[0] for r in R], 0), np.mean([r[1] for r in R], 0), "main")
key = lambda r: (tuple(np.round(r[0], 9)), tuple(np.round(r[1], 9)), r[2])
CW = "Crop-specific window"; CTRL = "CMA-ES schedule"          # controller of the design analyses
MARGINS = np.round(np.arange(0.90, 0.9901, 0.005), 3)
# Calibration never sees the test seasons: on the calibration pairs the density is designed from 2001-2009 and judged on 2010-2014, as the test pairs are designed from 2001-2014 and judged on 2015-2019.
CAL = (Q.YEARS <= 2009, (Q.YEARS >= 2010) & (Q.YEARS <= 2014)); EVAL = (Q.HI, Q.TE)


def rank_protocols():
    """SALS minus the crop-specific window (and minus the CMA-ES schedule) under all 32 responses in five ways: density designed under the true response (all pairs, and only
    the pairs that can be compared at matched retention), matched retention, density designed under the main response, and one array for both controllers
    (the density of the simple schedule under the main response)."""
    main, rows, ex = FIXED["proportional growth (main)"], [], []; allr = [("fixed", k, r) for k, r in FIXED.items()] + [("window", k, r) for k, r in WINDOWS.items()] + [(e, f"member {i}", r) for e in ENS for i, r in enumerate(ENS[e])]
    pm = lambda x: x.groupby(["method", "split", "site"]).ler.mean().groupby(["method", "site"]).mean().reset_index()
    runs = list(Q.controllers([CTRL, CW, "SALS"])); base = {(m, sp, n): Q.design(Q.Grid(t, n, resp=main).restrict(Q.held(sp))) for m, sp, n, t in runs}; one = {(b, sp): v for (b, sp, n), v in base.items() if b != "SALS"}
    for kind, name, r in allr:
        T = {(m, sp, n): Q.Grid(t, n, resp=r).restrict(Q.held(sp)) for m, sp, n, t in runs}; ev = lambda ix: Q.by_pair(pd.concat([Q.outcome(T[k], ix(k)).assign(method=k[0], split=k[1], run=k[2]) for k in T if ix(k) is not None]))
        D, Fz, M = ev(lambda k: Q.design(T[k])), ev(lambda k: base[k]), pm(Q.matched([CTRL, CW, "SALS"], resp=r))
        for b in (CW, CTRL):
            same = ev(lambda k: one[b, k[1]] if k[0] in ("SALS", b) else None); el = M.pivot(index="site", columns="method", values="ler")[["SALS", b]].dropna().index
            for how, d in (("designed", D), ("designed, matched pairs", D[D.site.isin(el)]), ("matched", M), ("density of the main response", Fz), ("same array", same)):
                c = Q.contrast(d, "SALS", b); rows.append(dict(kind=kind, response=name, how=how, equivalent=bool(c["lo90"] > -0.01 and c["hi90"] < 0.01), **c))
            for c in ("r", "e"): q = Q.contrast(same, "SALS", b, c); rows[-1].update({f"d_{c}": q["diff"], f"d_{c}_lo": q["lo95"], f"d_{c}_hi": q["hi95"]})
            z = D[D.method == b].set_index("site"); inn = z.index.isin(el)
            for lab, k in (("comparable", inn), ("excluded", ~inn)):
                q = z[k]; ex.append(dict(kind=kind, response=name, b=b, group=lab, pairs=len(q), g=q.g.mean(), at_max=(q.g >= FINE[-1] - 1e-9).mean() * 100, no_array=q.none.mean() * 100, r=q.r.mean(), yo=q.yo.mean(), **{c: int((CROP[q.index.values] == i).sum()) for i, c in enumerate(C.CROPS)}))
        print(kind, name, flush=True)
    save(pd.DataFrame(rows), "protocols"); save(pd.DataFrame(ex), "protocols_excluded")


def margins():
    """Number of the 32 responses under which the 90 % interval of rank_protocols lies within +-delta, for several margins delta."""
    d = pd.read_csv(f"{RES}/rev_protocols.csv"); w = np.maximum(-d.lo90, d.hi90)
    save(pd.concat([d.assign(margin=m, equivalent=w < m).groupby(["b", "how", "margin"]).agg(equivalent=("equivalent", "sum"), responses=("equivalent", "size")).reset_index() for m in (0.0025, 0.005, 0.01, 0.02)]), "protocols_margins")


def same_array():
    """What changes for the operator when the crop-specific window is replaced by SALS on the same array (density designed for the window under the main response)?
    Season by season; every pair has the same weight (its seasons, splits and training seeds share it). Main response in both periods, and all 32 responses in 2015-2019."""
    from analysis_replication import recent
    main = FIXED["proportional growth (main)"]; allr = [(k, r) for k, r in FIXED.items()] + [(k, r) for k, r in WINDOWS.items()] + [(f"{e} member {i}", r) for e in ENS for i, r in enumerate(ENS[e])]
    runs = [(sp, s, f"net:sals_s{sp}_seed{s}") for sp in Q.SPLITS for s in range(3)]; ix = {sp: Q.design(Q.Grid(sp, Q.spec("cropwindow", sp), resp=main).restrict(Q.held(sp))) for sp in Q.SPLITS}
    def seasons(get, cols):
        out = []
        for sp, s, n in runs:
            w, t = get(sp, Q.spec("cropwindow", sp)).restrict(Q.held(sp)), get(sp, n).restrict(Q.held(sp)); v = {f"{k}{i}": Q.at(getattr(x, k), x.g, ix[sp], FINE, 1.0 if k == "r" else 0.0)[:, cols] for i, x in ((0, w), (1, t)) for k in ("r", "e", "elec")}
            ny = v["r0"].shape[1]; out.append(pd.DataFrame(dict(site=np.repeat(w.sites, ny), split=sp, seed=s, year=np.tile(np.arange(ny), len(w.sites)), **{k: x.ravel() for k, x in v.items()})))
        return pd.concat(out).dropna(subset=["r0", "r1"])
    def pairs(z):
        g = z.groupby(["site", "split", "seed"]); m = g[["r0", "r1", "e0", "e1", "elec0", "elec1"]].mean(); a, b = z.r0 >= RHO, z.r1 >= RHO
        for k, v in (("s0", a), ("s1", b), ("lost", a & ~b), ("won", ~a & b), ("low0", z.r0 < .8), ("low1", z.r1 < .8)): m[k] = (v * 100.0).groupby([z.site, z.split, z.seed]).mean()
        A, B = m.r0 >= RHO, m.r1 >= RHO
        for k, v in (("p0", A), ("p1", B), ("plost", A & ~B), ("pwon", ~A & B)): m[k] = v * 100.0
        for i in "01": m["ler" + i] = m["r" + i] + m["e" + i]
        return m.groupby(["site", "split"]).mean().groupby("site").mean()
    def tails(z, w):
        """Mean shortfall of the seasons that miss the floor, and mean of the worst 10 % of seasons, for season weights w."""
        o = []
        for c in ("r0", "r1"):
            r = z[c].values; b = r < RHO - 1e-9; o.append((w * (RHO - r))[b].sum() / w[b].sum()); j = np.argsort(r); cw = np.cumsum(w[j]) / w.sum(); o.append((r[j] * np.clip(np.minimum(cw, .1) - (cw - w[j] / w.sum()), 0, None)).sum() / .1)
        return np.array([o[0], o[2], o[1], o[3]])
    rows, al = [], []
    base = seasons(lambda t, n: Q.Grid(t, n, resp=main), Q.TE)
    for lab, z in (("2015-2019", base), ("2020-2024", seasons(recent, slice(None)))):
        p = pairs(z); cl = Q.blocks(p.index.values, 10)
        for k, n in (("ler", "LER"), ("elec", "electricity"), ("r", "retention"), ("s", "seasons at the floor"), ("p", "pairs at the floor"), ("low", "seasons below 0.80")):
            d = p[k + "1"] - p[k + "0"]; q = np.quantile(Q.boot(d.values, cl), [.025, .975]); rows.append(dict(seasons=lab, metric=n, window=p[k + "0"].mean(), sals=p[k + "1"].mean(), diff=d.mean(), lo95=q[0], hi95=q[1], pairs=len(p)))
        for k, n in (("lost", "seasons: window keeps the floor, SALS misses it"), ("won", "seasons: window misses the floor, SALS keeps it"), ("plost", "pairs: window keeps the floor, SALS misses it"), ("pwon", "pairs: window misses the floor, SALS keeps it")):
            q = np.quantile(Q.boot(p[k].values, cl), [.025, .975]); rows.append(dict(seasons=lab, metric=n, diff=p[k].mean(), lo95=q[0], hi95=q[1], pairs=len(p)))
        w = 1 / z.groupby("site").r0.transform("size").values; t = tails(z, w); u, kk = np.unique(Q.blocks(z.site.values, 10), return_inverse=True); rng = np.random.default_rng(0); B = np.array([tails(z, w * np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[kk]) for _ in range(1000)])
        for n, i in (("mean shortfall when missed", 0), ("mean of the worst 10 % of seasons", 2)): q = np.quantile(B[:, i + 1] - B[:, i], [.025, .975]); rows.append(dict(seasons=lab, metric=n, window=t[i], sals=t[i + 1], diff=t[i + 1] - t[i], lo95=q[0], hi95=q[1], pairs=len(p)))
    save(pd.DataFrame(rows), "same_array")
    for n, r in allr:
        p = pairs(seasons(lambda t, k: Q.Grid(t, k, resp=r), Q.TE)); m = p.mean(); al.append(dict(response=n, **{f"d_{k}": m[k + "1"] - m[k + "0"] for k in ("ler", "e", "r", "s", "p", "low")}, lost=m.lost, won=m.won, plost=m.plost, pwon=m.pwon))
    save(pd.DataFrame(al), "same_array_responses")


def ranking():
    """SALS against the optimised schedule and the written rule when the crop follows another response, with the density designed under that response."""
    rows, pr = [], []
    allr = [("fixed", k, r) for k, r in FIXED.items()] + [("window", k, r) for k, r in WINDOWS.items()] + [(e, f"member {i}", r) for e in ENS for i, r in enumerate(ENS[e])]
    for kind, name, r in allr:
        d = Q.by_pair(Q.evaluate(["Standard tracking", "Seasonal, simulated maturity", "Phenology rule", "Tuned window", CTRL, CW, "SALS"], resp=r))
        dm = Q.matched([CTRL, CW, "SALS"], resp=r); dm = dm.groupby(["method", "split", "site"]).ler.mean().groupby(["method", "site"]).mean().reset_index()
        t = table(d).set_index("method").LER
        for how, q, ab in [("designed", d, [("SALS", CTRL), ("SALS", CW), (CW, CTRL), (CTRL, "Phenology rule"), (CTRL, "Seasonal, simulated maturity"), (CTRL, "Standard tracking")]), ("matched", dm, [("SALS", CTRL), ("SALS", CW)])]:
            for a, b in ab: rows.append(dict(kind=kind, response=name, how=how, **Q.contrast(q, a, b)))
        pr.append(dict(kind=kind, response=name, **t.to_dict())); print(kind, name, flush=True)
    R = pd.DataFrame(rows); save(pd.DataFrame(pr), "ranking_ler"); save(R, "ranking")
    z = R.groupby(["kind", "how", "a", "b"]).agg(responses=("diff", "size"), share_positive=("diff", lambda v: (v > 0).mean()), mean=("diff", "mean"), lo=("diff", "min"), hi=("diff", "max"), above_001=("diff", lambda v: (v > 0.01).mean())).reset_index()
    save(z, "ranking_summary")
    # controller trained on ensemble E2 (split 0, one seed) against the one trained on the main response, and the schedule
    rows = []
    for kind, name, r in allr:
        x = []
        for m, nm in (("SALS", "net:sals_s0_seed0"), ("SALS trained on E2", "net:rob2_s0"), (CTRL, Q.spec("ramp", 0))):
            t = Q.Grid(0, nm, resp=r); x.append(Q.outcome(t, Q.design(t)).assign(method=m, split=0, run=nm))
        d = Q.by_pair(pd.concat(x)); rows += [dict(kind=kind, response=name, **Q.contrast(d, a, b)) for a, b in (("SALS trained on E2", "SALS"), ("SALS trained on E2", CTRL))]
    save(pd.DataFrame(rows), "trained_on_ensemble")


# ------------------------------------------------------------------------------------------------- design under response uncertainty
class Unit:
    """Retention tables of the design controller on the held-out pairs of one split, for any response. years: masks of the design and of the judged seasons."""
    def __init__(self, sp, years=EVAL, ctrl="ramp"):
        self.sp, self.name, self.c, self.years = sp, Q.spec(ctrl, sp), {}, years
    def belief(self, R, by="prediction"):
        """History retention expected by a designer who holds the members R equally likely: the mean of their predicted retention curves; by="parameter": the
        prediction with the mean parameters (sensitivity). The two differ because the yield contains the product of c and h."""
        return self(mean_resp(R))[0] if by == "parameter" else np.mean([self(m)[0] for m in R], 0)
    def __call__(self, r):
        k = key(r)
        if k not in self.c:
            t = Q.Grid(self.sp, self.name, resp=r); self.sites = t.sites
            h, j = self.years; self.c[k] = (Q.mean(Q.fine(t.r[:, h], t.g)), Q.mean(Q.fine(t.r[:, j], t.g)), Q.mean(Q.fine((t.r + t.e)[:, j], t.g)))
        return self.c[k]


def choose(hist, floor):
    ok = hist >= floor; return np.where(ok.any(1), hist.shape[1] - 1 - ok[:, ::-1].argmax(1), -1)


def result(truth, ix):
    i = np.maximum(ix, 0)[:, None]; r = np.where(ix < 0, 1.0, np.take_along_axis(truth[1], i, 1)[:, 0]); l = np.where(ix < 0, 1.0, np.take_along_axis(truth[2], i, 1)[:, 0])
    return r, l, np.where(ix < 0, 0.0, FINE[np.maximum(ix, 0)])


def units(ens="E2", years=EVAL, by="prediction", ctrl="ramp"):
    """One row per (split, pair, true response, design): in-ensemble truths are held-out members, the belief is the mean prediction of the other 11; for the fixed responses that of all 12."""
    out = []; M = ENS[ens]
    for sp in Q.SPLITS:
        U = Unit(sp, years, ctrl); cases = [("held-out member", str(k), M[k], [m for j, m in enumerate(M) if j != k]) for k in range(12)] + [("fixed response", n, r, M) for n, r in FIXED.items()]
        for kind, name, true, bel in cases:
            T, B = U(true), U.belief(bel, by)
            for lab, ix in [(f"{d:.3f}", choose(B, d)) for d in MARGINS] + [("response known", choose(T[0], RHO))]:
                r, l, g = result(T, ix); out.append(pd.DataFrame(dict(split=sp, site=U.sites, kind=kind, truth=name, rule=lab, r=r, ler=l, g=g)))
    X = pd.concat(out, ignore_index=True).dropna(subset=["r"]); X["ok"] = (X.r >= RHO).astype(float); X["crop"] = np.array(C.CROPS)[CROP[X.site]]
    return X


def summary(X, by=()):
    by = list(by); p = X.groupby(by + ["rule", "split", "site"])[["ok", "ler", "g", "r"]].mean().groupby(by + ["rule", "site"]).mean().reset_index(); rows = []
    for k, z in p.groupby(by + ["rule"]):
        cl = Q.blocks(z.site.values, 10); b, l = Q.boot(z.ok.values, cl, 3000), Q.boot(z.ler.values, cl, 3000)
        rows.append(dict(zip(by + ["rule"], k), pairs=len(z), compliance=z.ok.mean() * 100, c_lo=np.quantile(b, .025) * 100, c_hi=np.quantile(b, .975) * 100, LER=z.ler.mean(), l_lo=np.quantile(l, .025), l_hi=np.quantile(l, .975), GCR=z.g.mean()))
    return pd.DataFrame(rows)


def in_range():
    """Is each fixed response inside the range of the ensemble? Relative yield at uniform shade q: (1 + c q)(1 - q)(1 - h q)."""
    rows = []
    f = lambda r, q: (1 + r[0] * q) * (1 - q) * (1 - r[1] * q)
    for e in ENS:
        for n, r in FIXED.items():
            for q in (0.1, 0.2, 0.3, 0.4):
                m = np.array([f(x, q) for x in ENS[e]]); v = f(r, q)
                for i, c in enumerate(C.CROPS): rows.append(dict(ensemble=e, response=n, crop=c, shade=q, value=v[i], lo=m[:, i].min(), hi=m[:, i].max(), inside=bool(m[:, i].min() - 1e-9 <= v[i] <= m[:, i].max() + 1e-9)))
    return pd.DataFrame(rows)


def design():
    for e in ENS:
        X = units(e); X.to_parquet(f"{RES}/rev_design_units_{e}.parquet"); keep = X.rule.isin(["0.900", "0.920", "0.940", "0.960", "0.980", "response known"])
        save(summary(X[keep], ["kind"]), f"design_{e}"); save(summary(X[keep], ["kind", "crop"]), f"design_crop_{e}"); save(summary(X[keep & (X.kind == "fixed response")], ["truth"]), f"design_fixed_{e}")
        save(summary(X, ["kind"]), f"frontier_{e}")
        P = units(e, by="parameter"); save(summary(P[P.rule.isin(["0.900", "0.920", "0.940", "0.960", "0.980"])], ["kind"]), f"design_parameter_{e}")
        a, b = (Z[Z.rule == "0.900"].set_index(["split", "site", "kind", "truth"]).g for Z in (X, P)); save(pd.DataFrame([dict(ensemble=e, mean_change_g=(b - a).mean(), largest_change_g=(b - a).abs().max(), share_changed=((b - a).abs() > 1e-9).mean() * 100)]), f"design_belief_{e}")
    save(in_range(), "in_range")


def design_window():
    """The design rules with the crop-specific window instead of the CMA-ES schedule (belief E2): margins, and the conformal margin for a target of 90 %."""
    X = units("E2", ctrl="cropwindow"); keep = X.rule.isin(["0.900", "0.920", "0.940", "0.960", "0.980", "response known"]); S = [summary(X[keep], ["kind"])]
    C0 = units("E2", CAL, ctrl="cropwindow"); C0 = C0[(C0.rule != "response known") & (C0.kind == "held-out member")]; C0 = C0.assign(d=C0.rule.astype(float), loss=1 - C0.ok); pool, rows = [], []
    for te in Q.SPLITS:
        cal = C0[(C0.split != te) & ~C0.site.isin(set(X[X.split == te].site))].groupby(["site", "d"]).loss.mean().unstack()
        for al in (.10, .15, .20): d, n = crc(cal, al, False, cal.index.values); rows.append(dict(split=te, alpha=al, margin=d, n=n)); pool.append(X[(X.split == te) & (X.rule == f"{d:.3f}")].assign(rule=f"conformal {100 - al * 100:.0f}"))
    save(pd.concat(S + [summary(pd.concat(pool), ["kind"])]), "design_window"); save(pd.DataFrame(rows), "design_window_margins"); save(summary(X[keep & (X.kind == "fixed response")], ["truth"]), "design_window_fixed")


def crc(L, alpha, env, unit):
    """Conformal risk control on a table L (pairs x margins) of losses in [0, 1]: smallest margin with n/(n+1) R + 1/(n+1) <= alpha. env: replace each loss by its
    monotone envelope max over larger margins; unit: cluster of each pair (losses are averaged within a cluster, n = number of clusters)."""
    V = L.values; V = np.maximum.accumulate(V[:, ::-1], 1)[:, ::-1] if env else V
    u, k = np.unique(unit, return_inverse=True); V = np.stack([V[k == i].mean(0) for i in range(len(u))]); n = len(u); R = (n * V.mean(0) + 1) / (n + 1)
    ok = R <= alpha + 1e-12; return (float(L.columns[np.argmax(ok)]) if ok.any() else np.nan), n


def monotone(I, years):
    """Violations of the monotonicity of the loss in the margin, per pair and member, and of the loss averaged over the members."""
    w = I.pivot_table(index=["split", "site", "truth"], columns="d", values="ok"); up = np.diff(1 - w.values, axis=1) > 0
    dr = np.minimum(np.diff(I.pivot_table(index=["split", "site", "truth"], columns="d", values="r").values, axis=1), 0)
    L = I.assign(loss=1 - I.ok).groupby(["split", "site", "d"]).loss.mean().unstack(); upL = np.diff(L.values, axis=1)
    return [dict(years=years, level="pair x member", units=len(w), units_with_violation=int(up.any(1).sum()), share=up.any(1).mean() * 100, steps_violating=up.mean() * 100, largest_fall_in_retention=-dr.min(), retention_falls=(dr < -1e-4).any(1).mean() * 100),
            dict(years=years, level="pair (mean over members)", units=len(L), units_with_violation=int((upL > 1e-9).any(1).sum()), share=(upL > 1e-9).any(1).mean() * 100, steps_violating=(upL > 1e-9).mean() * 100, largest_rise_in_loss=upL.max())]


def conformal():
    X = pd.read_parquet(f"{RES}/rev_design_units_E2.parquet"); X = X[X.rule != "response known"].copy(); X["d"] = X.rule.astype(float)
    I, O = X[X.kind == "held-out member"], X[X.kind == "fixed response"]
    C0 = units("E2", CAL); C0 = C0[(C0.rule != "response known") & (C0.kind == "held-out member")].copy(); C0["d"] = C0.rule.astype(float)      # calibration losses
    mono = []
    for yrs, Z in (("calibration (2010-2014)", C0), ("test (2015-2019)", I)): mono += monotone(Z, yrs)
    save(pd.DataFrame(mono), "conformal_monotone")
    ev = lambda Z, d: Z[np.isclose(Z.d, d)]; rows, pool = [], []
    held = {s: set(I[I.split == s].site) for s in Q.SPLITS}; loss = lambda Z: Z.assign(loss=1 - Z.ok).groupby(["site", "d"]).loss.mean().unstack()
    for env, unit in ((False, "pair"), (True, "pair"), (True, "block")):
        for alpha in (0.10, 0.15, 0.20):
            for te in Q.SPLITS:
                cal = loss(C0[(C0.split != te) & ~C0.site.isin(held[te])]); d, n = crc(cal, alpha, env, Q.blocks(cal.index.values, 10 if unit == "block" else 0))
                for kind, Z in (("held-out member", I[I.split == te]), ("fixed response", O[O.split == te])):
                    if np.isnan(d): continue
                    z = ev(Z, d); rows.append(dict(envelope=env, unit=unit, alpha=alpha, test_split=te, margin=d, n=n, kind=kind, compliance=z.groupby("site").ok.mean().mean() * 100)); pool.append(z.assign(envelope=env, unit=unit, alpha=alpha))
    R = pd.DataFrame(rows); save(R, "conformal_splits"); P = pd.concat(pool)
    for c in ("envelope", "alpha"): P[c] = P[c].astype(str)
    P["rule"] = "conformal"; save(summary(P, ["kind", "envelope", "unit", "alpha"]), "conformal"); save(summary(P[(P.envelope == "True") & (P.unit == "pair")], ["kind", "alpha", "crop"]), "conformal_crop")
    # leave one region out: every pair once (first split in which it is held out), calibrated on the other regions
    reg = pd.Series([region(a, b) for a, b in zip(SITES.lat, SITES.lon)]).replace({"Oceania": "Latin America & Oceania"}); rows = []
    pl = lambda Z: (1 - Z.groupby(["site", "d", "truth", "split"]).ok.mean().groupby(["site", "d"]).mean()).unstack(); LC, LL = pl(C0), pl(I); G, GC = reg.loc[LL.index].values, reg.loc[LC.index].values
    for g in np.unique(G):
        for alpha in (0.10, 0.20):
            d, n = crc(LC[GC != g], alpha, True, LC.index.values[GC != g]); z = 1 - LL.loc[G == g, d]; rows.append(dict(region=g, alpha=alpha, margin=d, calibration_pairs=n, test_pairs=len(z), compliance=z.mean() * 100))
    save(pd.DataFrame(rows), "conformal_region")


# ------------------------------------------------------------------------------------------------- learned design network, nested evaluation
def network():
    """Three disjoint sets per test split: 10-degree blocks outside the test split are divided 60/40 into training (network weights) and calibration (choice of the
    penalty lambda and of the margin). Network and margin choose among the same densities (0.025 apart, or no array)."""
    import torch
    torch.set_num_threads(int(os.environ.get("AV_THREADS", "2"))); K = np.arange(0, len(FINE), 5); GS = FINE[K]; NG = len(K); M = ENS["E2"]; tabs = {}
    for sp, yr in [(s, y) for s in Q.SPLITS for y in ("cal", "eval")]:
        U = Unit(sp, CAL if yr == "cal" else EVAL); T = [tuple(a[:, K] for a in U(m)) for m in M]; F = {n: tuple(a[:, K] for a in U(r)) for n, r in FIXED.items()}; bel = [U.belief([m for j, m in enumerate(M) if j != k])[:, K] for k in range(12)]
        tabs[sp, yr] = (U.sites, T, F, bel, U.belief(M)[:, K])
    lat = np.abs(SITES.lat.values) / 60
    def feat(sites, curves): st = np.stack(curves); return np.concatenate([st.mean(0), st.min(0), st.max(0), np.eye(5)[CROP[sites]], lat[sites][:, None]], 1)
    def make(sp, k, yr="eval"):
        s, T, F, bel, mb = tabs[sp, yr]; t, cur, b = (T[k], [T[j][0] for j in range(12) if j != k], bel[k]) if isinstance(k, int) else (F[k], [x[0] for x in T], mb)
        good = ~(np.isnan(t[1]).any(1) | np.isnan(b).any(1)); ok = np.concatenate([t[1] >= RHO, np.ones((len(s), 1))], 1); ler = np.concatenate([t[2], np.ones((len(s), 1))], 1)
        return s[good], feat(s, cur)[good], ok[good].astype(float), ler[good], b[good]
    def cat(parts): return [np.concatenate(z) for z in zip(*parts)]
    def pick(b, d): ok = b >= d; return np.where(ok.any(1), NG - 1 - ok[:, ::-1].argmax(1), NG)
    def comp(site, ok): return pd.Series(ok).groupby(site).mean().mean()
    LAM = [0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5, 2.5, 4.0, 8.0]; DS = MARGINS; rows, units_, front = [], [], []
    for te in Q.SPLITS:
        test = set(tabs[te, "eval"][0]); oth = [s for s in Q.SPLITS if s != te]; site_all = np.unique(np.concatenate([[x for x in tabs[s, "eval"][0] if x not in test] for s in oth])).astype(int)
        for rep in range(3):
            bl = Q.blocks(site_all, 10); ub = np.unique(bl); rng = np.random.default_rng(100 * te + rep); tr_b = set(rng.permutation(ub)[:int(round(0.6 * len(ub)))]); trs = set(site_all[[b in tr_b for b in bl]]); cas = set(site_all) - trs
            sub = lambda S: cat([[a[np.isin(z[0], list(S))] for a in z] for s in oth for k in range(12) for z in [make(s, k, "cal")]]); TR, CA = sub(trs), sub(cas)
            TI, TO = cat([make(te, k) for k in range(12)]), cat([make(te, n) for n in FIXED]); X = torch.tensor(TR[1], dtype=torch.float32); mu, sd = X.mean(0), X.std(0) + 1e-3; act = {}
            for lam in LAM:
                torch.manual_seed(rep); net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, NG + 1)); opt = torch.optim.Adam(net.parameters(), 1e-2, weight_decay=1e-3); cost = torch.tensor(-TR[3] + lam * (1 - TR[2]), dtype=torch.float32)
                for _ in range(400): loss = (torch.softmax(net((X - mu) / sd), 1) * cost).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad(): act[lam] = {n: net((torch.tensor(Z[1], dtype=torch.float32) - mu) / sd).argmax(1).numpy() for n, Z in (("cal", CA), ("in", TI), ("out", TO))}
            for d in DS: act[f"m{d}"] = {n: pick(Z[4], d) for n, Z in (("cal", CA), ("in", TI), ("out", TO))}
            val = lambda Z, a: (Z[2][np.arange(len(a)), a], Z[3][np.arange(len(a)), a])
            for nm in act:
                for n, Z in (("in", TI), ("out", TO)):
                    o, l = val(Z, act[nm][n]); front.append(dict(test_split=te, rep=rep, setting=str(nm), kind=n, compliance=comp(Z[0], o) * 100, LER=comp(Z[0], l)))
            for target in (0.80, 0.85, 0.90, 0.95):
                for fam, names in (("network", LAM), ("margin", [f"m{d}" for d in DS])):
                    c = {n: tuple(comp(CA[0], v) for v in val(CA, act[n]["cal"])) for n in names}; good = [n for n in names if c[n][0] >= target]; n0 = max(good, key=lambda n: c[n][1]) if good else max(names, key=lambda n: c[n][0])
                    for n, Z in (("in", TI), ("out", TO)):
                        o, l = val(Z, act[n0][n]); units_.append(pd.DataFrame(dict(split=te, rep=rep, target=target, rule=fam, kind=n, site=Z[0], ok=o, ler=l, setting=str(n0))))
    Y = pd.concat(units_); Y.to_parquet(f"{RES}/rev_network_units.parquet"); p = Y.groupby(["target", "rule", "kind", "split", "site"])[["ok", "ler"]].mean().groupby(["target", "rule", "kind", "site"]).mean().reset_index()
    for (t, k), z in p.groupby(["target", "kind"]):
        a, b = (z[z.rule == n].set_index("site") for n in ("network", "margin")); b = b.loc[a.index]; cl = Q.blocks(a.index.values, 10); D1, D2 = (Q.boot((a[c] - b[c]).values, cl) for c in ("ok", "ler"))
        rows.append(dict(target=t * 100, kind=k, pairs=len(a), net_compliance=a.ok.mean() * 100, margin_compliance=b.ok.mean() * 100, d_compliance=(a.ok - b.ok).mean() * 100, dc_lo=np.quantile(D1, .025) * 100, dc_hi=np.quantile(D1, .975) * 100,
                         net_LER=a.ler.mean(), margin_LER=b.ler.mean(), d_LER=(a.ler - b.ler).mean(), dl_lo=np.quantile(D2, .025), dl_hi=np.quantile(D2, .975)))
    save(pd.DataFrame(rows), "network"); save(pd.DataFrame(front).groupby(["kind", "setting"])[["compliance", "LER"]].mean().reset_index(), "network_frontier"); save(Y.groupby(["rule", "target", "split", "rep"]).setting.first().unstack("rep").reset_index(), "network_settings")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["ranking", "rank_protocols", "margins", "same_array", "design", "design_window", "conformal", "network"]:
        globals()[part]()
