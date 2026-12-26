"""Tune the light-budget rule with memory (sals.make_cumulative_budget): daily target and share lam of the balance carried over, per crop, on the training
seasons, with the objective, window, seasons and densities of tune_budget.py. The best combination is chosen together with the daily rule (lam = 0, budget_tuning_split*.csv).
Usage: tune_cumulative.py SPLIT [select]; "select" repeats only the choice from the saved table."""
import os, sys, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sals as A, components as C, simulate as S
from run_train import get_refs, train_mask
torch.set_num_threads(int(os.environ.get("AV_THREADS", "1")))
SPLIT = int(sys.argv[1]); ROOT = A.ROOT


def tune():
    D = A.load_all(); refs = get_refs(D)
    idx = torch.where(train_mask(D, refs, A.site_split(SPLIT))["baseline"])[0]
    idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(1))[:500]]
    w = pd.read_csv(f"{ROOT}/results/phenology_tuning{'' if SPLIT == 0 else f'_split{SPLIT}'}.csv"); w = w.loc[w.e_at_floor.idxmax()]
    yo, ep = refs["baseline"][0].numpy(), refs["baseline"][1].numpy(); d = D["baseline"]
    key = pd.Series(np.arange(len(yo)), index=pd.MultiIndex.from_arrays([d["site"].numpy().astype(int), d["year"].numpy().astype(int)]))
    T = [7, 10, 13, 16, 19, 22, 25]; LAM = [0.05, 0.2, 0.5, 1.0]; G = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]; rows = []
    for t, lam in [(t, l) for t in T for l in LAM]:
        x = C.run(d, idx, A.make_cumulative_budget(w.a, w.b, [float(t)] * 5, [lam] * 5), G, chunk=500)
        k = key.loc[list(zip(x.site, x.year))].values; x["r"] = C.yields(x) / yo[k]; x["er"] = x.e / ep[k]
        m = x.groupby(["crop", "g"])[["r", "er"]].mean().reset_index()
        for c, z in m.groupby("crop"):
            ok = z.r.min() < 0.9 < z.r.max()
            rows.append(dict(target=t, lam=lam, crop=int(c), e_at_floor=float(np.interp(0.9, z.r.values[::-1], z.er.values[::-1])) if ok else np.nan))
        print(t, lam, flush=True)
    R = pd.DataFrame(rows); R["split"] = SPLIT; R.to_csv(f"{ROOT}/results/cumulative_tuning_split{SPLIT}.csv", index=False)


if __name__ == "__main__":
    if sys.argv[2:] != ["select"]: tune()
    R = pd.read_csv(f"{ROOT}/results/cumulative_tuning_split{SPLIT}.csv"); daily = pd.read_csv(f"{ROOT}/results/budget_tuning_split{SPLIT}.csv").assign(lam=0.0)
    window = json.load(open(f"{ROOT}/results/budget_tuning_split{SPLIT}.json"))["window"]; best = {}
    for lab, x in (("memory", R), ("all", pd.concat([daily, R], ignore_index=True))):
        b = x.loc[x.groupby("crop").e_at_floor.idxmax()].sort_values("crop"); best[lab] = dict(target=b.target.tolist(), lam=b.lam.tolist(), e_at_floor=b.e_at_floor.tolist())
    json.dump(dict(window=window, daily=daily.groupby("crop").e_at_floor.max().tolist(), **best["all"], memory_only=best["memory"]), open(f"{ROOT}/results/cumulative_tuning_split{SPLIT}.json", "w"), indent=1)
