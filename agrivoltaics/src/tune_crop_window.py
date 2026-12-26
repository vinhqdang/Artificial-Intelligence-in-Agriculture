"""Tune the phenology window separately for each crop on training seasons (baseline climate, main response): share light between thermal times
a and b, with a and b chosen per crop. Stage 1 scans a common grid of windows over all crops; stage 2 evaluates the 8 neighbours at +-0.025 of
each crop's best window, one rollout per neighbour serving all crops. Objective as in the other rules: electricity at the density where the mean
retention equals the floor. Usage: tune_crop_window.py SPLIT"""
import os, sys, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sals as A, components as C
from run_train import get_refs, train_mask
torch.set_num_threads(int(os.environ.get("AV_THREADS", "1")))
SPLIT = int(sys.argv[1]); ROOT = A.ROOT
D = A.load_all(); refs = get_refs(D)
idx = torch.where(train_mask(D, refs, A.site_split(SPLIT))["baseline"])[0]
d = D["baseline"]
g = torch.Generator().manual_seed(1)
idx = torch.cat([idx[d["crop"][idx] == c][torch.randperm(int((d["crop"][idx] == c).sum()), generator=g)[:200]] for c in range(5)])
yo, ep = refs["baseline"][0].numpy(), refs["baseline"][1].numpy()
key = pd.Series(np.arange(len(yo)), index=pd.MultiIndex.from_arrays([d["site"].numpy().astype(int), d["year"].numpy().astype(int)]))
G = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


def score(x):
    """Electricity at the density where the mean retention of each crop equals 0.9 (NaN if 0.9 is not bracketed)."""
    k = key.loc[list(zip(x.site, x.year))].values; x["r"] = C.yields(x) / yo[k]; x["er"] = x.e / ep[k]
    m = x.groupby(["crop", "g"])[["r", "er"]].mean().reset_index(); out = {}
    for c, z in m.groupby("crop"):
        ok = z.r.min() < 0.9 < z.r.max()
        out[int(c)] = float(np.interp(0.9, z.r.values[::-1], z.er.values[::-1])) if ok else np.nan
    return out


def best(R):
    return {c: R[R.crop == c].loc[R[R.crop == c].e_at_floor.idxmax()] for c in range(5)}


rows = []
A_GRID = np.round(np.arange(0.05, 0.40 + 1e-9, 0.05), 4); B_GRID = np.round(np.arange(0.65, 1.05 + 1e-9, 0.05), 4)
for a in A_GRID:
    for b in B_GRID:
        t0 = time.time()
        x = C.run(d, idx, A.make_window(a, b), G, chunk=500)
        rows += [dict(a=a, b=b, crop=c, e_at_floor=e, stage=1) for c, e in score(x).items()]
        print(f"stage 1 a={a:.2f} b={b:.2f} {time.time() - t0:.1f}s", flush=True)
R = pd.DataFrame(rows); bs = best(R)
print("stage 1 best", {c: (round(float(r.a), 3), round(float(r.b), 3), round(float(r.e_at_floor), 4)) for c, r in bs.items()}, flush=True)
ba = np.array([bs[c].a for c in range(5)]); bb = np.array([bs[c].b for c in range(5)])
for da in (-0.025, 0.0, 0.025):
    for db in (-0.025, 0.0, 0.025):
        if da == 0 and db == 0:
            continue
        t0 = time.time()
        a, b = np.round(ba + da, 4), np.round(bb + db, 4)
        x = C.run(d, idx, A.make_crop_window(a, b), G, chunk=500)
        rows += [dict(a=float(a[c]), b=float(b[c]), crop=c, e_at_floor=e, stage=2) for c, e in score(x).items()]
        print(f"stage 2 da={da:+.3f} db={db:+.3f} {time.time() - t0:.1f}s", flush=True)
R = pd.DataFrame(rows); R["split"] = SPLIT
R = R[["a", "b", "crop", "e_at_floor", "stage", "split"]]
R.to_csv(f"{ROOT}/results/crop_window_split{SPLIT}.csv", index=False)
bs = best(R)
json.dump(dict(a=[float(bs[c].a) for c in range(5)], b=[float(bs[c].b) for c in range(5)], e_at_floor=[float(bs[c].e_at_floor) for c in range(5)]),
          open(f"{ROOT}/results/crop_window_split{SPLIT}.json", "w"))
print(R.pivot_table(index=["a", "b"], columns="crop", values="e_at_floor").round(4).sort_values(0, ascending=False).head(10), flush=True)
for c in range(5):
    print("best crop", c, "a", round(float(bs[c].a), 3), "b", round(float(bs[c].b), 3), "e_at_floor", round(float(bs[c].e_at_floor), 4), flush=True)
