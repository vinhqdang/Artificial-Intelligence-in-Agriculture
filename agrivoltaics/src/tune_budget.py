"""Tune the daily light target of the forecast light-budget rule per crop on training seasons (baseline climate, main response), inside the grid-tuned
window of the split, with the objective of the other rules: electricity at the density where the mean retention equals the floor.
The largest target always asks for full sharing, so the rule contains the tuned window as a special case. Usage: tune_budget.py SPLIT"""
import os, sys, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sals as A, components as C, simulate as S
from run_train import get_refs, train_mask
torch.set_num_threads(int(os.environ.get("AV_THREADS", "1")))
SPLIT = int(sys.argv[1]); ROOT = A.ROOT
D = A.load_all(); refs = get_refs(D)
idx = torch.where(train_mask(D, refs, A.site_split(SPLIT))["baseline"])[0]
idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(1))[:500]]
w = pd.read_csv(f"{ROOT}/results/phenology_tuning{'' if SPLIT == 0 else f'_split{SPLIT}'}.csv"); w = w.loc[w.e_at_floor.idxmax()]
yo, ep = refs["baseline"][0].numpy(), refs["baseline"][1].numpy(); d = D["baseline"]
key = pd.Series(np.arange(len(yo)), index=pd.MultiIndex.from_arrays([d["site"].numpy().astype(int), d["year"].numpy().astype(int)]))
T = [4, 7, 10, 13, 16, 19, 22, 25, 60]; G = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]; rows = []
for t in T:
    x = C.run(d, idx, A.make_budget(w.a, w.b, float(t)), G, chunk=500)
    k = key.loc[list(zip(x.site, x.year))].values; x["r"] = C.yields(x) / yo[k]; x["er"] = x.e / ep[k]
    m = x.groupby(["crop", "g"])[["r", "er"]].mean().reset_index()
    for c, z in m.groupby("crop"):
        ok = z.r.min() < 0.9 < z.r.max()
        rows.append(dict(target=t, crop=int(c), e_at_floor=float(np.interp(0.9, z.r.values[::-1], z.er.values[::-1])) if ok else np.nan))
    print(t, flush=True)
R = pd.DataFrame(rows); R["split"] = SPLIT; R.to_csv(f"{ROOT}/results/budget_tuning_split{SPLIT}.csv", index=False)
best = R.loc[R.groupby("crop").e_at_floor.idxmax()].sort_values("crop")
json.dump(dict(window=[float(w.a), float(w.b)], target=[float(v) for v in best.target]), open(f"{ROOT}/results/budget_tuning_split{SPLIT}.json", "w"))
print(R.pivot(index="target", columns="crop", values="e_at_floor").round(4)); print(best)
