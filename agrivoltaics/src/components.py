"""Evaluate one controller on a grid of ground coverage ratios and store the parts of the yield that do not depend on the shade response.

In the simulator the shade response (compensation c, harvest-index sensitivity h) acts on biomass and harvest index only; the light, the water
balance, the canopy and therefore all inputs of the controllers do not depend on it. The yield under any response is therefore
    Y(c, h, window) = (A + c B) (1 - h D_window),
with A the biomass-based yield without compensation, B its shade-weighted part and D the mean shade deficit in the critical window, and one rollout
serves every response (`yields` below). Rainfed and irrigated rows are stored separately (suffix 0 and 1) and combined by irrigated area.

Usage: python components.py SPLIT METHOD [scen=baseline] [kappa=1.0] [step=0.025] [noise=1.0] [years=all|test] [suffix=]
SPLIT 0, 1, 2: held-out sites of that split; u: sites held out in at least one split; trN: training sites and 2001-2014 seasons of split N, thinned.
METHOD: static | seasonal | seasonal_calendar | seasonal_physio | phenology | stress | window:a,b | ramp:a,b,w1,w2,level |
budget:a,b,t[,t,t,t,t] | cumbudget:a,b,t1,..,t5,lam1,..,lam5 | cropwindow:a1,..,a5,b1,..,b5 | fixed:deg | net:NAME. Output: results/comp/*.parquet (restartable)."""
import os, sys, time, json
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import physics as P, simulate as S, sals as A

ROOT = A.ROOT
OUT = f"{ROOT}/results/comp" + ("_full" if os.environ.get("AV_CALIB") == "full" else "")
CROPS = list(P.CROP_PARAMS)
H_MAIN = np.array([0.4, 0.5, 0.6, 0.5, 0.2])      # harvest-index sensitivities of the main response (wheat, rice, maize, soybean, potato)


def method(spec):
    k, _, arg = spec.partition(":")
    x = [float(v) for v in arg.split(",")] if arg and k != "net" else None
    if k == "net":
        m = torch.load(f"{ROOT}/results/models/{arg}.pt"); c = A.Controller(n_in=len(m["mask"])); c.load_state_dict(m["ctrl"]); c.mask = m["mask"]; c.eval()
        return A.wrap(c)
    return {"static": lambda: None, "seasonal": lambda: A.u_season, "seasonal_calendar": lambda: A.u_season_calendar,
            "seasonal_physio": lambda: A.u_season_physio, "phenology": lambda: A.u_phenology, "stress": lambda: A.u_stress,
            "window": lambda: A.make_window(*x), "ramp": lambda: A.make_ramp(*x), "fixed": lambda: A.FixedAngle(x[0]),
            "budget": lambda: A.make_budget(x[0], x[1], x[2] if len(x) == 3 else x[2:]),
            "cumbudget": lambda: A.make_cumulative_budget(x[0], x[1], x[2:7], x[7:]),
            "cropwindow": lambda: A.make_crop_window(x[:5], x[5:])}[k]()


def heldout(split):
    if split == "u":
        return np.any([A.site_split(s) for s in (0, 1, 2)], 0)
    if split == "all":
        return np.ones(400, bool)
    return A.site_split(int(split))


@torch.no_grad()
def run(d, idx, ctrl, grid, kappa=1.0, noise=1.0, chunk=760):
    """Rows (season x density) with electricity and yield components for the seasons idx of the season set d."""
    out = []
    for i in range(0, len(idx), chunk):
        dt = S._sel(d, idx[i:i + chunk]); n = len(dt["lat"])
        dd, irr, _ = A.expand_irrigation(dt)
        base = dict(site=dt["site"].numpy().astype(int), year=dt["year"].numpy().astype(int), crop=dt["crop"].numpy().astype(int), irr=dt["irr_frac"].numpy())
        for g in grid:
            pf = getattr(ctrl, "phi_fixed", None)
            _, e, c = S.rollout(dd, torch.full((2 * n,), float(g)), controller=None if pf is not None else ctrl, irrigated=irr, kappa=kappa,
                                noise_scale=noise, noise_seed=i, phi_fixed=pf, components=True)
            w = dt["irr_frac"]; r = dict(base, g=round(float(g), 4), e=(e[:n] * (1 - w) + e[n:] * w).numpy())
            for k, v in c.items():
                r[k + "0"], r[k + "1"] = v[:n].numpy(), v[n:].numpy()
            out.append(pd.DataFrame(r))
    return pd.concat(out, ignore_index=True)


def yields(x, c=0.0, h=H_MAIN, window="main"):
    """Yield (t ha-1) of the rows x under the response (c, h, window); c and h are numbers or one number per crop."""
    cc, hh = (np.broadcast_to(np.asarray(v, float), 5)[x.crop.values] for v in (c, h))
    y = [(x[f"A{j}"].values + cc * x[f"B{j}"].values) * (1 - hh * x[f"D_{window}{j}"].values) for j in (0, 1)]
    return y[0] * (1 - x.irr.values) + y[1] * x.irr.values


def fname(split, spec, scen="baseline", kappa=1.0, step=0.025, noise=1.0, suffix=""):
    k = spec.replace(":", "_").replace(",", "_")
    return f"{OUT}/{split}__{k}__{scen}__k{kappa:g}__s{step:g}__n{noise:g}{suffix}.parquet"


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("AV_THREADS", "1")))
    split, spec = sys.argv[1], sys.argv[2]
    kw = dict(a.split("=") for a in sys.argv[3:])
    scen, kappa, step, noise = kw.get("scen", "baseline"), float(kw.get("kappa", 1)), float(kw.get("step", 0.025)), float(kw.get("noise", 1))
    fn = fname(split, spec, scen, kappa, step, noise, kw.get("suffix", ""))
    if os.path.exists(fn):
        sys.exit()
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    d = torch.load(f"{ROOT}/data/{A.CACHE}/seasons_{scen}.pt", mmap=True)
    ok = heldout(split)[d["site"].numpy().astype(int)]
    if kw.get("years") == "test":
        ok &= d["year"].numpy() >= 2015
    grid = np.round(np.arange(0.05, 0.5 + 1e-9, step), 4)
    x = run(d, torch.where(torch.tensor(ok))[0], method(spec), grid, kappa, noise)
    x.to_parquet(fn + ".tmp", index=False); os.replace(fn + ".tmp", fn)
    print(os.path.basename(fn), len(x), f"{time.time() - t0:.0f}s", flush=True)
