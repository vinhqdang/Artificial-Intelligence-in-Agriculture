"""Secondary analyses on the common protocol (pooled.py): cost, propagation of the PV-model bias, warming and scale, all from the main comparison.
Usage: python analysis_secondary.py [cost] [pvbias] [scale]. Outputs results/rev_{cost,cost_sens,breakeven,pvbias,scale,warming}.csv"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pooled as Q, cost as K
from pooled import RES, CROP
from components import CROPS
from analysis_main import save, A, ALL

PRICE = np.array([K.BASE["price"][c] for c in CROPS]); COST = ["Standard tracking", "Phenology rule", "CMA-ES schedule", "Crop-specific window", "SALS"]


def econ(d):
    """Pair-level economic components from the pair means of the main comparison (yields t ha-1, electricity MWh ha-1)."""
    p = PRICE[CROP[d.site]]; return d.assign(E=d.elec, closs=p * (d.yo - d.y), copen=p * d.yo, epv=d.elec / d.e.where(d.e > 0))


def units():
    return Q.by_pair(pd.read_parquet(f"{RES}/rev_units.parquet"))


def conventional():
    """Mean electricity of the conventional plant in the test seasons and open-field revenue, per pair."""
    u = Q.held("u"); yo, ep = Q.refs("baseline"); ok = yo[u][:, Q.TE] >= Q.MIN_OPEN
    e, y = np.where(ok, ep[u][:, Q.TE], np.nan), np.where(ok, yo[u][:, Q.TE], np.nan); return pd.DataFrame(dict(site=u, epv=Q.mean(e), copen=PRICE[CROP[u]] * Q.mean(y))).dropna()


def cost():
    d = econ(units()); P = K.BASE; V = conventional(); rows = []
    cap = lambda x, p=P: K.annual_capex(x.g.values, p["capex_av"], p)
    for m in ALL:
        x = d[d.method == m]; rows.append(dict(method=m, pairs=len(x), E=x.E.mean(), capex=cap(x).mean() / 1e3, crop_loss=x.closs.mean() / 1e3, **{f"net{q}": K.net_av(x.E, x.g, x.closs, dict(P, p_e=q)).mean() / 1e3 for q in (60, 90, 120)},
                                                breakeven=(cap(x).mean() + x.closs.mean()) / x.E.mean()))
    kp = K.annual_capex(0.4, P["capex_pv"], P); rows.append(dict(method="Conventional plant", pairs=len(V), E=V.epv.mean(), capex=kp / 1e3, crop_loss=V.copen.mean() / 1e3, **{f"net{q}": (q * V.epv - kp - V.copen).mean() / 1e3 for q in (60, 90, 120)}, breakeven=(kp + V.copen.mean()) / V.epv.mean()))
    save(pd.DataFrame(rows), "cost")
    rows = []; base = dict(P, p_e=90.0)
    S = [("Base", "", {})] + [("AV capex (USD/Wp)", v, dict(capex_av=v, capex_pv=0.75 * v)) for v in (0.7, 1.5)] + [("Equal capex of both plants", 1.0, dict(capex_pv=1.0))] + [("Discount rate", v, dict(rate=v)) for v in (0.04, 0.08)] + [("Crop prices", v, dict(crop_mult=v)) for v in (0.5, 2.0)] + [("Electricity price", v, dict(p_e=float(v))) for v in (60, 120)]
    for n, v, ch in S:
        p = dict(base, **ch); r = {m: K.net_av(x.E, x.g, x.closs, p).mean() / 1e3 for m in COST for x in [d[d.method == m]]}
        k = K.annual_capex(0.4, p["capex_pv"], p); rows.append(dict(parameter=n, value=v, **r, plant=(p["p_e"] * V.epv - k - p["crop_mult"] * V.copen).mean() / 1e3, plant_breakeven=(k + p["crop_mult"] * V.copen.mean()) / V.epv.mean()))
    save(pd.DataFrame(rows), "cost_sens")
    # break-even prices with spatial-block bootstrap (sampling of pairs only)
    W = {m: d[d.method == m].set_index("site") for m in COST}; s = np.array(sorted(set.intersection(*[set(w.index) for w in W.values()]))); bl = Q.blocks(s, 10); u, k = np.unique(bl, return_inverse=True)
    i = np.random.default_rng(0).integers(0, len(u), (5000, len(u))); tot = lambda v: np.bincount(k, v)[i].sum(1); B, E0 = {}, {}
    for m in COST:
        w = W[m].loc[s]; num = cap(w) + w.closs.values; B[m], E0[m] = tot(num) / tot(w.E.values), num.sum() / w.E.sum()
    rows = [dict(quantity=m, value=E0[m], lo=np.quantile(B[m], .025), hi=np.quantile(B[m], .975)) for m in COST]
    for a, b in (("SALS", "CMA-ES schedule"), ("SALS", "Crop-specific window"), ("CMA-ES schedule", "Standard tracking"), ("SALS", "Standard tracking"), ("CMA-ES schedule", "Phenology rule")): rows.append(dict(quantity=f"{a} - {b}", value=E0[a] - E0[b], lo=np.quantile(B[a] - B[b], .025), hi=np.quantile(B[a] - B[b], .975)))
    n90 = {m: K.net_av(W[m].loc[s].E, W[m].loc[s].g, W[m].loc[s].closs, base).values / 1e3 for m in COST}
    for a, b in (("SALS", "Standard tracking"), ("CMA-ES schedule", "Standard tracking"), ("SALS", "CMA-ES schedule")):
        v = n90[a] - n90[b]; z = Q.boot(v, bl); rows.append(dict(quantity=f"net value at 90: {a} - {b}", value=v.mean(), lo=np.quantile(z, .025), hi=np.quantile(z, .975)))
    save(pd.DataFrame(rows), "breakeven"); rows = []
    # paired net value of the network against the simple schedules: the largest extra annual cost of the network that would leave it even
    for a, b in (("SALS", "Crop-specific window"), ("SALS", "CMA-ES schedule"), ("Crop-specific window", "Standard tracking")):
        for q in (60, 90, 120):
            v = np.subtract(*[K.net_av(W[m].loc[s].E, W[m].loc[s].g, W[m].loc[s].closs, dict(P, p_e=float(q))).values for m in (a, b)]); z = Q.boot(v, bl); rows.append(dict(a=a, b=b, price=q, diff=v.mean(), lo=np.quantile(z, .025), hi=np.quantile(z, .975), share_positive=(v > 0).mean() * 100, dE=(W[a].loc[s].E - W[b].loc[s].E).mean(), dg=(W[a].loc[s].g - W[b].loc[s].g).mean(), dcrop=(W[a].loc[s].closs - W[b].loc[s].closs).mean()))
    save(pd.DataFrame(rows), "cost_paired")


def pvbias():
    """Electricity of every array and of the reference plant multiplied by c(g) = pvlib / simulator irradiance (or its square); the designs do not change."""
    v = pd.read_csv(f"{RES}/pv_validation_gcr.csv"); m = v.groupby("gcr")[["rel_sim", "rel_pvlib"]].mean(); cg = m.rel_pvlib / m.rel_sim; f = lambda g: np.interp(g, cg.index.values, cg.values); x = pd.read_parquet(f"{RES}/rev_units.parquet"); rows = []
    for lab, k in (("main analysis", 0), ("corrected", 1), ("squared", 2)):
        z = x.copy(); z["e"] = z.e * (f(z.g) / f(0.4)) ** k; z["ler"] = z.r + z.e; d = Q.by_pair(z)
        for q in COST: rows.append(dict(correction=lab, quantity=q, value=d[d.method == q].ler.mean()))
        for a, b in (("SALS", "CMA-ES schedule"), ("SALS", "Crop-specific window"), ("CMA-ES schedule", "Phenology rule"), ("CMA-ES schedule", "Standard tracking")):
            c = Q.contrast(d, a, b); rows.append(dict(correction=lab, quantity=f"{a} - {b}", value=c["diff"], lo=c["lo95"], hi=c["hi95"]))
    save(pd.DataFrame(rows), "pvbias")


def scale():
    """Electricity from 5 % of the physical area of each crop: crop means weighted by area (crop and region weights are not global design weights)."""
    rows, W = [], []
    for sc in ("baseline", "+1.5C", "+2C", "+3C"):
        d = Q.by_pair(Q.evaluate(["Standard tracking", "CMA-ES schedule", "Crop-specific window", "SALS"], scen=sc)); d["crop"] = CROP[d.site]
        for m, x in d.groupby("method"):
            g = x.groupby("crop")[["elec", "g", "r", "y", "yo"]].mean(); twh = 0.05 * A * g.elec.values / 1e6; tw = 0.05 * A * 2.1 * g.g.values / 1e6
            rows.append(dict(scenario=sc, method=m, PWh=twh.sum() / 1e3, TWp=tw.sum(), Mha=0.05 * A.sum() / 1e6, **{f"share_{c}": twh[i] / twh.sum() * 100 for i, c in enumerate(CROPS)}))
            W += [dict(scenario=sc, method=m, crop=CROPS[i], open=g.yo[i], av=g.y[i], retention=g.y[i] / g.yo[i]) for i in range(5)]
    save(pd.DataFrame(rows), "scale"); W = pd.DataFrame(W); b = W[W.scenario == "baseline"].set_index(["method", "crop"]).open; W["open_change"] = [r.open / b[(r.method, r.crop)] * 100 - 100 for r in W.itertuples()]
    save(W, "warming")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["cost", "pvbias", "scale"]: globals()[part]()
