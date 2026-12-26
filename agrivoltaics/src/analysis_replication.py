"""Out-of-time replication on the seasons sown in 2020-2024 with everything frozen (REPLICATION_PROTOCOL_2020_2024.md).
Usage: python analysis_replication.py. Outputs results/rev_replication.csv, rev_replication_contrasts.csv, rev_replication_crops.csv"""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pooled as Q, components as C
from analysis_main import save, table
from components import CROPS

FIVE = ["Standard tracking", "Phenology rule", "CMA-ES schedule", "Crop-specific window", "SALS"]; NY = 5


def recent(split, name):
    """Retention, relative electricity etc. (sites x 5 seasons x densities) of one controller in the new seasons, main response."""
    x = pd.read_parquet(C.fname(split, name, "recent")).sort_values(["site", "year", "g"]); s, g = np.sort(x.site.unique()), np.sort(x.g.unique()); sh = (len(s), NY, len(g)); assert len(x) == np.prod(sh)
    t = object.__new__(Q.Grid); t.sites, t.g = s, g; yo, ep = (v.numpy().reshape(400, NY).astype(float)[s] for v in torch.load(f"{Q.RES}/refs_recent.pt")); bad = yo < Q.MIN_OPEN
    t.yo, t.ep, t.y, t.elec = yo, ep, C.yields(x).reshape(sh), x.e.values.reshape(sh)
    with np.errstate(divide="ignore", invalid="ignore"): t.r = np.where(bad[..., None], np.nan, t.y / yo[..., None])
    t.e = np.where(bad[..., None], np.nan, t.elec / ep[..., None]); return t


def outcome(t, ix):
    """pooled.outcome judges the columns in Q.TE; here every column is a judged season."""
    old, Q.TE = Q.TE, np.ones(NY, bool)
    try: return Q.outcome(t, ix)
    finally: Q.TE = old


def units():
    rows = []
    for m, sp, name, tag in Q.controllers(FIVE):
        h, t = Q.Grid(tag, name).restrict(Q.held(sp)), recent(tag, name).restrict(Q.held(sp)); assert (h.sites == t.sites).all()
        ix = Q.design(h); rows.append(outcome(t, ix).assign(method=m, split=sp, run=name))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    x = units(); x.to_parquet(f"{Q.RES}/rev_replication_units.parquet"); d = Q.by_pair(x); old = Q.by_pair(pd.read_parquet(f"{Q.RES}/rev_units.parquet")); old = old[old.method.isin(FIVE)]
    save(pd.concat([table(z).assign(seasons=lab) for lab, z in (("2015-2019", old), ("2020-2024", d))]), "replication"); rows, cr = [], []
    for a, b in (("SALS", "Crop-specific window"), ("Phenology rule", "Standard tracking"), ("CMA-ES schedule", "Phenology rule"), ("SALS", "CMA-ES schedule"), ("Crop-specific window", "CMA-ES schedule"), ("CMA-ES schedule", "Standard tracking")):
        for lab, z in (("2015-2019", old), ("2020-2024", d)):
            c = Q.contrast(z, a, b); rows.append(dict(seasons=lab, equivalent_001=bool(c["lo90"] > -.01 and c["hi90"] < .01), **c))
            for i, k in enumerate(CROPS): cr.append(dict(seasons=lab, crop=k, **Q.contrast(z[Q.CROP[z.site.values] == i], a, b)))
    save(pd.DataFrame(rows), "replication_contrasts"); save(pd.DataFrame(cr), "replication_crops")
