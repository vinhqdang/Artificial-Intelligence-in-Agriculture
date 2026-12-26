"""Common protocol of the revised analysis, shared by all tables.

Pairs: every crop-site pair held out in at least one of the three spatial splits, evaluated by the controllers of the split(s) in which it is held out;
values of a pair held out in several splits, and of the training seeds of SALS, are averaged before any test.
Density: for a pair, the largest ground coverage ratio in [0.05, 0.50] (step 0.005) whose mean retention over the 2001-2014 seasons meets the floor;
yields and electricity are interpolated linearly between simulated densities (0.025 apart; checked against direct simulation at 0.005 in analysis_main.py).
Performance: 2015-2019 seasons. Seasons with an open-field yield below MIN_OPEN are left out."""
import os, sys, glob, json, functools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import components as C

ROOT, RES = C.ROOT, f"{C.ROOT}/results"
YEARS = np.arange(2001, 2020); HI = YEARS <= 2014; TE = ~HI
FINE = np.round(np.arange(0.05, 0.5001, 0.005), 3)
RHO, MIN_OPEN = 0.9, 0.2
SPLITS = (0, 1, 2)
SITES = pd.read_csv(f"{ROOT}/data/sites.csv")
CROP = np.array([C.CROPS.index(c) for c in SITES.crop])


@functools.lru_cache(None)
def refs(scen, full=False):
    """Open-field yield and electricity of the conventional plant, arrays (400, 19)."""
    import torch
    r = torch.load(f"{RES}/refs{'_full' if full else ''}.pt")[scen]
    return r[0].numpy().reshape(400, 19).astype(float), r[1].numpy().reshape(400, 19).astype(float)


def spec(kind, split):
    """Component file name part of the tuned controllers of a split."""
    b = "" if split == 0 else f"_split{split}"
    if kind == "ramp":
        p = max((json.load(open(f"{RES}/ramp_tuning{b}_s{s}.json")) for s in (1, 2, 3)), key=lambda d: d["e_at_floor"])["params"]
        return "ramp:" + ",".join(f"{x:.6g}" for x in p)
    if kind == "window":
        d = pd.read_csv(f"{RES}/phenology_tuning{b}.csv"); r = d.loc[d.e_at_floor.idxmax()]; return f"window:{r.a:g},{r.b:g}"
    if kind == "budget":
        d = json.load(open(f"{RES}/budget_tuning_split{split}.json")); return "budget:" + ",".join(f"{x:g}" for x in d["window"] + d["target"])
    if kind == "cumbudget":
        d = json.load(open(f"{RES}/cumulative_tuning_split{split}.json")); return "cumbudget:" + ",".join(f"{x:g}" for x in d["window"] + d["target"] + d["lam"])
    if kind == "cropwindow":
        d = json.load(open(f"{RES}/crop_window_split{split}.json")); return "cropwindow:" + ",".join(f"{x:g}" for x in d["a"] + d["b"])
    return kind


class Grid:
    """Retention r, relative electricity e (sites x years x densities) of one controller for one shade response."""

    def __init__(self, split, name, scen="baseline", resp=(0.0, None, "main"), min_open=MIN_OPEN, full=False, step=0.025, **kw):
        out, C.OUT = C.OUT, f"{RES}/comp" + ("_full" if full else "")
        fn = C.fname(split, name, scen, step=step, **kw); C.OUT = out
        self.sites, self.g, self.a = _load(fn)
        c, h, w = resp; h = C.H_MAIN if h is None else np.asarray(h, float)
        k = CROP[self.sites][:, None, None]; cc, hh = np.broadcast_to(np.asarray(c, float), 5)[k], np.broadcast_to(h, 5)[k]
        irr = SITES.irr_frac.values[self.sites][:, None, None]; a = self.a
        y = sum(f * (a[f"A{j}"] + cc * a[f"B{j}"]) * (1 - hh * a[f"D_{w}{j}"]) for j, f in ((0, 1 - irr), (1, irr)))
        yo, ep = (v[self.sites] for v in refs(scen, full))
        self.yo, self.ep = yo, ep; bad = yo < min_open
        self.y, self.elec = y, a["e"]
        with np.errstate(divide="ignore", invalid="ignore"):
            self.r = np.where(bad[..., None], np.nan, y / yo[..., None])
        self.e = np.where(bad[..., None], np.nan, a["e"] / ep[..., None])

    def restrict(self, sites):
        o = object.__new__(Grid); m = np.isin(self.sites, sites); o.sites, o.g = self.sites[m], self.g
        for k in ("yo", "ep", "y", "elec", "r", "e"):
            setattr(o, k, getattr(self, k)[m])
        return o


@functools.lru_cache(64)
def _load(fn):
    x = pd.read_parquet(fn).sort_values(["site", "year", "g"])
    s, g = np.sort(x.site.unique()), np.sort(x.g.unique()); sh = (len(s), 19, len(g)); assert len(x) == np.prod(sh), fn
    return s, g, {k: x[k].values.reshape(sh).astype(np.float32) for k in x.columns if k not in ("site", "year", "g", "crop", "irr")}


def fine(a, g, gs=FINE):
    """Linear interpolation of a (..., len(g)) to densities gs."""
    j = np.clip(np.searchsorted(g, gs - 1e-9, side="right") - 1, 0, len(g) - 2); j = np.where(np.isclose(gs, g[-1]), len(g) - 2, j)
    w = (gs - g[j]) / (g[j + 1] - g[j]); return a[..., j] * (1 - w) + a[..., j + 1] * w


def mean(a, axis=1):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning); return np.nanmean(a, axis)


def design(gr, floor=RHO, gs=FINE):
    """Index of the largest density in gs whose mean history retention meets the floor; -1: no array."""
    ok = mean(fine(gr.r[:, HI], gr.g, gs)) >= floor
    return np.where(ok.any(1), len(gs) - 1 - ok[:, ::-1].argmax(1), -1)


def at(a, g, ix, gs, none):
    """Values of a (sites, years, densities) at the chosen density index of each site; `none` where no array is built."""
    f = fine(a, g, gs); v = np.take_along_axis(f, np.maximum(ix, 0)[:, None, None], 2)[:, :, 0]
    return np.where((ix < 0)[:, None] & ~np.isnan(v), none, v)


def outcome(truth, ix, gs=FINE, floor=RHO):
    """Test-season results of the densities ix under the response of `truth`, one row per site."""
    r, e = at(truth.r, truth.g, ix, gs, 1.0)[:, TE], at(truth.e, truth.g, ix, gs, 0.0)[:, TE]
    y, el = at(truth.y, truth.g, ix, gs, np.nan)[:, TE], at(truth.elec, truth.g, ix, gs, 0.0)[:, TE]
    ok = ~np.isnan(r); y = np.where((ix < 0)[:, None], truth.yo[:, TE], y)
    d = pd.DataFrame(dict(site=truth.sites, g=np.where(ix < 0, 0.0, gs[np.maximum(ix, 0)]), r=mean(r), e=mean(e), elec=mean(np.where(ok, el, np.nan)),
                          season_ok=mean(np.where(ok, r >= floor, np.nan)), y=mean(np.where(ok, y, np.nan)), yo=mean(np.where(ok, truth.yo[:, TE], np.nan)), n=ok.sum(1)))
    d["ler"] = d.r + d.e; d["ok"] = np.where(d.n > 0, d.r >= floor, np.nan); d["none"] = ix < 0
    return d[d.n > 0]


def controllers(which, seeds=(0, 1, 2)):
    """Yields (label, split, component name, split tag of the file) for the labels in `which`."""
    U = {"Standard tracking": "static", "Seasonal, extended window": "seasonal", "Seasonal, calendar maturity": "seasonal_calendar",
         "Seasonal, simulated maturity": "seasonal_physio", "Stress rule": "stress", "Phenology rule": "phenology"}
    T = {"Tuned window": "window", "CMA-ES schedule": "ramp", "Light-budget rule": "budget", "Light-budget rule with memory": "cumbudget", "Crop-specific window": "cropwindow"}
    for m in which:
        for sp in SPLITS:
            if m in U: yield m, sp, U[m], "u"
            elif m in T: yield m, sp, spec(T[m], sp), sp
            elif m == "SALS":
                for s in seeds: yield m, sp, f"net:sals_s{sp}_seed{s}", sp
            elif m.startswith("fixed"): yield m, sp, m, "u"


def held(sp):
    return np.where(C.heldout(sp))[0]


def evaluate(which, floor=RHO, gs=FINE, design_kw=None, **kw):
    """Outcomes per (method, split, seed, site) under the common protocol. design_kw: response used for the design if it differs from the truth."""
    rows = []
    for m, sp, name, tag in controllers(which):
        t = Grid(tag, name, **kw).restrict(held(sp))
        b = t if design_kw is None else Grid(tag, name, **{**kw, **design_kw}).restrict(held(sp))
        o = outcome(t, design(b, floor, gs), gs, floor); o["method"], o["split"], o["run"] = m, sp, name; rows.append(o)
    return pd.concat(rows, ignore_index=True)


NUM = ["g", "r", "e", "elec", "season_ok", "y", "yo", "ler", "ok", "none"]


def by_pair(x, cols=NUM):
    """Mean over seeds, then over splits: one row per method and distinct pair."""
    x = x.assign(none=x.none.astype(float)) if "none" in x else x
    cols = [c for c in cols if c in x]
    return x.groupby(["method", "split", "site"])[cols].mean().groupby(["method", "site"])[cols].mean().reset_index()


def matched(which, level=RHO, **kw):
    """LER of every pair at a test-season retention of exactly `level` (linear interpolation in density); pairs whose curve does not cross it are left out."""
    rows = []
    for m, sp, name, tag in controllers(which):
        t = Grid(tag, name, **kw).restrict(held(sp)); r, l = mean(t.r[:, TE]), mean((t.r + t.e)[:, TE])
        for i, s in enumerate(t.sites):
            if not (np.nanmin(r[i]) < level < np.nanmax(r[i])): continue
            j = np.where((r[i][:-1] >= level) & (r[i][1:] < level))[0]
            if len(j) == 0: continue
            j = j[-1]; w = (r[i][j] - level) / (r[i][j] - r[i][j + 1]); rows.append(dict(method=m, split=sp, run=name, site=s, ler=l[i][j] * (1 - w) + l[i][j + 1] * w))
    return pd.DataFrame(rows)


def blocks(sites, size):
    """Spatial cluster of each site: size-degree cell; size 0: the crop-site pair itself."""
    if not size: return np.asarray(sites)
    s = SITES.loc[sites]; return (np.floor(s.lat / size) * 1000 + np.floor(s.lon / size)).astype(int).values


def boot(v, cl, n=5000, seed=0):
    """Cluster bootstrap draws of the mean of v (ratio of sums over resampled clusters)."""
    u, k = np.unique(cl, return_inverse=True); S, N = np.bincount(k, v), np.bincount(k).astype(float)
    i = np.random.default_rng(seed).integers(0, len(u), (n, len(u))); return S[i].sum(1) / N[i].sum(1)


def contrast(d, a, b, col="ler", size=10, n=5000):
    """Paired mean difference a - b over common pairs with 90 and 95 % spatial-block bootstrap intervals."""
    p = d.pivot(index="site", columns="method", values=col)[[a, b]].dropna(); v = (p[a] - p[b]).values
    B = boot(v, blocks(p.index.values, size), n); q = np.quantile(B, [.025, .05, .95, .975])
    return dict(a=a, b=b, metric=col, block=size, diff=v.mean(), lo95=q[0], lo90=q[1], hi90=q[2], hi95=q[3], pairs=len(v),
                clusters=len(np.unique(blocks(p.index.values, size))), share_better=(v > 0).mean() * 100, median=np.median(v))
