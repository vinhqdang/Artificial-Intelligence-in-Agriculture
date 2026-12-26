"""Site-informed counterfactual simulations at two trial sites with reported array geometry: what would standard tracking, the optimised schedule, the crop-specific window and SALS have done there?
Dual-axis geometry is not reproduced: the simulator is single-axis. Measured values are the published retentions under the trackers that were built; everything else is simulated and marked as such.
Also tracker travel, switching, and the computing cost of a decision. Output: results/rev_deployment.csv, rev_runtime.csv"""
import os, sys, json, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import physics as P, simulate as S, sals as A, components as C, pooled as Q
import validate_tracker as V
torch.set_num_threads(1); ROOT = Q.ROOT
SCHED, NETS = Q.spec("ramp", 0), [f"net:sals_s0_seed{s}" for s in range(3)]


def travel(psi, gg, u, sun):
    """Rotation (degrees per day) between hourly positions while the sun is up, and the largest hourly step."""
    phi = (1 - u[:, None]) * P.backtracking_angle(psi, gg) + u[:, None] * P.light_sharing_angle(psi)
    d = torch.abs(phi[:, 1:] - phi[:, :-1]) * (sun[:, 1:] & sun[:, :-1]); return (d.sum(1) * 180 / np.pi).numpy(), (d.max(1).values * 180 / np.pi).numpy()


def travel_24h(psi, gg, u, sun):
    """Rotation (degrees per day) over all 24 hours, night position 0 rad, including the return from the last to the first hour."""
    phi = (1 - u[:, None]) * P.backtracking_angle(psi, gg) + u[:, None] * P.light_sharing_angle(psi)
    phi = torch.where(sun, phi, torch.zeros_like(phi))
    d = torch.cat([phi[:, 1:] - phi[:, :-1], phi[:, :1] - phi[:, -1:]], 1).abs()
    return (d.sum(1) * 180 / np.pi).numpy()


@torch.no_grad()
def run():
    T = pd.read_csv(f"{ROOT}/data/tracker_trials.csv"); T = T[T.gcr.notna() & (T.config != "ST1AT") & ~((T.crop == "maize") & (T.config == "Half"))]; rows = []
    for (trial, crop, year, gcr), z in T.groupby(["trial", "crop", "year", "gcr"]):
        r = z.iloc[0]
        for y, sow, mat in V.calendars(r):
            d, glen, _ = V.season(r.lat, r.lon, r.crop, y, sow, mat); g = torch.tensor([float(gcr)]); irr = torch.tensor([float(r.irrigated)])
            y0, _, r0 = S.rollout(d, g, panels=False, irrigated=irr, record=True)
            psi, gg, sun = d["psi"][0].float(), torch.tensor([[float(gcr)]]), d["ghi_h"][0].float() > 1
            for lab, specs in (("Standard tracking", ["static"]), ("CMA-ES schedule", [SCHED]), ("Crop-specific window", [Q.spec("cropwindow", 0)]), ("SALS", NETS)):
                o = []
                for sp in specs:
                    c = C.method(sp); yy, e, rec = S.rollout(d, g, controller=c, irrigated=irr, record=True); u = rec["u"][0] if c is not None else torch.zeros(365)
                    q = yy / y0; q = q * r0["hif"] / rec["hif"] if r.metric == "biomass" else q
                    tr, mx = travel(psi, gg, u, sun); tr24 = travel_24h(psi, gg, u, sun); gh = d["ghi"][0, :glen]
                    o.append(dict(retention=float(q), E=float(e), shade=float(1 - (rec["shade"][0, :glen] * gh).sum() / gh.sum()), sharing_days=float((u > 0.5).sum()), partial_days=float(((u > 0.05) & (u < 0.95)).sum()),
                                  switches=float((torch.diff((u > 0.5).float()) != 0).sum()), travel=tr.sum() / 1e3, travel_day=tr.mean(), travel_24h=tr24.mean(), largest_hourly=mx.max()))
                rows.append(dict(trial=trial, crop=crop, year=y, gcr=float(gcr), measured=float((z.mean_av / z.mean_open).mean()), measured_shade=float(np.nanmean(z.shade.fillna((z.shade_lo + z.shade_hi) / 2))), controller=lab, **pd.DataFrame(o).mean().to_dict()))
    R = pd.DataFrame(rows); R.to_csv(f"{Q.RES}/rev_deployment.csv", index=False); print(R.round(3).to_string())
    print(R.groupby(["trial", "crop", "gcr", "controller"])[["measured", "retention", "E", "shade", "sharing_days", "partial_days", "switches", "travel_day", "travel_24h", "largest_hourly"]].mean().round(3).to_string())


def runtime(n=3000):
    """Time of one daily decision on one CPU core, including the state estimate that the network needs (one day of crop and water balance)."""
    f = torch.rand(1, 18); out = []
    with torch.no_grad():
        for lab, sp in (("CMA-ES schedule", SCHED), ("SALS", NETS[0])):
            c = C.method(sp); c(f); t = time.perf_counter()
            for _ in range(n): c(f)
            out.append(dict(controller=lab, decision_us=(time.perf_counter() - t) / n * 1e6, parameters=5 if lab != "SALS" else sum(p.numel() for p in A.Controller().parameters())))
    pd.DataFrame(out).to_csv(f"{Q.RES}/rev_runtime.csv", index=False); print(pd.DataFrame(out))


if __name__ == "__main__":
    run(); runtime()
