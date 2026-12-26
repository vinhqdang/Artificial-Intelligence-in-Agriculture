"""Compare the simulator with published field trials of five-crop species under solar trackers.

No parameter is fitted here. For every trial-year the reported seasonal shading is imposed on the
crop model (constant fraction) with NASA POWER weather of that season, and the simulated yield
ratio (or biomass ratio, for the whole-crop wheat trial) is compared with the measured one.
Separately, the seasonal shading of the simulated single-axis tracker (full tracking) at the
reported ground-coverage ratio is compared with the reported shading.
Input: data/tracker_trials.csv. Output: results/tracker_validation*.csv
"""
import os, sys, json, argparse, urllib.request
import multiprocessing as mp
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import physics as P, simulate as S
ROOT = os.path.join(os.path.dirname(__file__), "..")
W = os.environ.get("WEATHER_DIR", "/tmp/power_trials"); os.makedirs(W, exist_ok=True)
CR = list(P.CROP_PARAMS); L = 365
VARS = "ALLSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DIFF,T2M,T2M_MAX,T2M_MIN,T2MDEW,PRECTOTCORR,RH2M,WS2M"


def weather(lat, lon):
    fn = f"{W}/{lat:+.2f}_{lon:+.2f}.csv"
    if not os.path.exists(fn):
        u = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters=" + VARS + f"&community=AG&longitude={lon}"
             f"&latitude={lat}&start=20090101&end=20251231&format=JSON")
        j = json.load(urllib.request.urlopen(u, timeout=180))
        df = pd.DataFrame({k: pd.Series(v) for k, v in j["properties"]["parameter"].items()})
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df = df.replace(-999.0, np.nan).interpolate(limit_direction="both")
        df["elevation"] = j["geometry"]["coordinates"][2]; df.to_csv(fn)
    return pd.read_csv(fn, index_col=0, parse_dates=True)


def season(lat, lon, crop, year, sow, mat):
    """One season; thermal requirement from the nine seasons before the trial season (no weather of the trial season is used)."""
    df = weather(lat, lon); glen = (mat - sow) % 365; p = dict(zip(P.PARAM_NAMES, P.CROP_PARAMS[crop]))
    first = lambda y: pd.Timestamp(y - (mat < sow), 1, 1) + pd.Timedelta(days=sow - 1)
    tt = [np.clip(((df.T2M_MAX + df.T2M_MIN) / 2).loc[first(y):first(y) + pd.Timedelta(days=glen - 1)] - p["Tbase"], 0, None).sum()
          for y in range(year - 9, year)]
    tsum = float(np.mean(tt)); sc = tsum / p["Tsum"]
    p.update(Tsum=tsum, I50A=p["I50A"] * sc, I50B=p["I50B"] * sc, root=min(p["root"], 1000.0))
    w = df.loc[first(year):first(year) + pd.Timedelta(days=L - 1)]; assert len(w) == L
    t = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))[None]
    d = dict(ghi=t(w.ALLSKY_SFC_SW_DWN), dhi=t(np.minimum(w.ALLSKY_SFC_SW_DIFF, w.ALLSKY_SFC_SW_DWN)), tmax=t(w.T2M_MAX),
             tmin=t(w.T2M_MIN), tdew=t(w.T2MDEW), rain=t(w.PRECTOTCORR), u2=t(w.WS2M), doy=t(w.index.dayofyear),
             active=t(np.arange(L) < min(glen + 45, L)))
    d.update({k: torch.tensor([float(v)]) for k, v in p.items()})
    d.update(lat=torch.tensor([float(lat)]), elev=torch.tensor([float(w.elevation.iloc[0])]),
             crop=torch.tensor([float(CR.index(crop))]), co2=torch.tensor([415.0]))
    return S.precompute(d), glen, w.index


def ratios(d, cases, irr, biomass):
    """cases: list of (transmission (1, L), theta_c, theta_h), simulated in one batch."""
    n = len(cases)
    d = {k: v.repeat((n,) + (1,) * (v.dim() - 1)) for k, v in d.items()}
    d["theta_c"] = torch.tensor([float(c[1]) for c in cases]); d["theta_h"] = torch.tensor([float(c[2]) for c in cases])
    kw = dict(irrigated=torch.full((n,), float(irr)), record=True)
    y0, _, r0 = S.rollout(d, torch.zeros(n), panels=False, **kw)
    y, _, r = S.rollout(d, torch.zeros(n), shade_override=torch.cat([c[0] for c in cases]), **kw)
    q = y / y0
    return (q * r0["hif"] / r["hif"] if biomass else q).numpy()


def trial(args):
    r, shift, comp, ens = args
    torch.set_num_threads(1)
    with torch.no_grad():
        return _trial(r, shift, comp, ens)


def calendars(r):
    """Seasons of a trial row as (harvest year, sowing doy, maturity doy). season_dates ("2022:40-147;2023:293-139") gives several seasons, otherwise the row's own dates."""
    s = r.season_dates
    if isinstance(s, str) and s.strip():
        out = []
        for part in s.split(";"):
            y, dates = part.split(":"); a, b = dates.split("-")
            out.append((int(y), int(a), int(b)))
        return out
    return [(int(r.year), int(r.sow_doy), int(r.mat_doy))]


def _trial(r, shift, comp, ens):
    ci = CR.index(r.crop)
    has_shade, has_range = r.shade == r.shade, r.shade_lo == r.shade_lo and r.shade_hi == r.shade_hi
    if has_shade and has_range:
        shades = [r.shade_lo, r.shade, r.shade_hi]
    elif has_shade:
        shades = [r.shade]
    else:
        shades = [r.shade_lo, (r.shade_lo + r.shade_hi) / 2, r.shade_hi]
    out = dict(trial=r.trial, crop=r.crop, year=r.year, config=r.config, shade=float(shades[len(shades) // 2]),
               observed=r.mean_av / r.mean_open)
    acc = {}
    for y, sow, mat in calendars(r):
        d, glen, idx = season(r.lat, r.lon, r.crop, y, sow + shift, mat + shift)
        def tr(s):
            x = torch.full((1, L), 1 - s)
            if r.config == "ST1AT":      # anti-tracking in May only: base shading as ST1 (0.204), May lowered to match the seasonal mean
                g = d["ghi"][0, :glen]; may = torch.tensor(np.asarray(idx.month[:glen] == 5))
                sm = 0.204 - (0.204 - s) * float(g.sum() / g[may].sum())
                x[0] = 1 - 0.204; x[0, :glen][may] = 1 - max(sm, 0.0)
            return x
        mid = shades[len(shades) // 2]
        names, cases = ["conservative", "calibrated"], [(tr(mid), 0, 1), (tr(mid), comp[r.crop], 1)]
        if len(shades) > 1:
            names += ["cons_at_low_shade", "cons_at_high_shade"]; cases += [(tr(shades[0]), 0, 1), (tr(shades[-1]), 0, 1)]
        for e, q in ens.items():
            for k in range(len(q["c"])):
                names.append(e); cases.append((tr(mid), q["c"][k][ci], q["h"][k][ci]))
        v = ratios(d, cases, r.irrigated, r.metric == "biomass"); names = np.array(names)
        res = {k: v[names == k][0] for k in names if k not in ens}
        for e in ens:
            m = v[names == e]; res.update({e + "_mean": m.mean(), e + "_min": m.min(), e + "_max": m.max()})
        if r.gcr == r.gcr:               # simulated single-axis tracker: full tracking and full light sharing
            g = d["ghi"][0, :glen]
            for k, u in (("sim_track_shade", None), ("sim_lightshare_shade", torch.ones(1, L))):
                _, _, rec = S.rollout(d, torch.tensor([float(r.gcr)]), u_seq=u, record=True)
                res[k] = float(1 - (rec["shade"][0, :glen] * g).sum() / g.sum())
        for k, x in res.items(): acc.setdefault(k, []).append(float(x))
    out.update({k: float(np.mean(v)) for k, v in acc.items()})
    return out


def swap_maize_shading(T):
    """Exchange shade, shade_lo and shade_hi of Full and Half for maize, season by season."""
    T = T.copy()
    for y in T.loc[T.crop.eq("maize"), "year"].unique():
        f = T.index[T.crop.eq("maize") & T.config.eq("Full") & T.year.eq(y)]
        h = T.index[T.crop.eq("maize") & T.config.eq("Half") & T.year.eq(y)]
        assert len(f) == 1 and len(h) == 1, f"maize {y}: expected one Full and one Half row"
        for c in ("shade", "shade_lo", "shade_hi"):
            a, b = T.at[f[0], c], T.at[h[0], c]
            T.at[f[0], c], T.at[h[0], c] = b, a
    return T


def make_jobs(shift=0, swap=False):
    T = pd.read_csv(f"{ROOT}/data/tracker_trials.csv")
    if swap:
        T = swap_maize_shading(T)
    comp = json.load(open(f"{ROOT}/data/rue_comp.json"))
    ens = {k: json.load(open(f"{ROOT}/data/{f}.json")) for k, f in
           (("E2", "shade_posterior_ml"), ("E3", "shade_posterior_ml3"))}
    return [(r, shift, comp, ens) for _, r in T.iterrows()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--swap", action="store_true", help="exchange Full and Half shading for maize; writes results/tracker_validation_swap.csv only")
    args = ap.parse_args()
    shifts = (0, -15, 15); jobs = [j for s in shifts for j in make_jobs(s, swap=args.swap)]
    for la, lo in {(j[0].lat, j[0].lon) for j in jobs}: weather(la, lo)
    torch.set_num_threads(1); S.get_svf()
    with mp.get_context("fork").Pool(2) as pool:
        out = pool.map(trial, jobs, chunksize=2)
    n = len(jobs) // 3; res = {}
    for i, s in enumerate(shifts):
        res[s] = pd.DataFrame(out[i * n:(i + 1) * n]); res[s]["proportional"] = 1 - res[s].shade
    o = res[0]
    if args.swap:
        o.round(4).to_csv(f"{ROOT}/results/tracker_validation_swap.csv", index=False)
        pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); print(o.round(3).to_string())
        sys.exit(0)
    o.round(4).to_csv(f"{ROOT}/results/tracker_validation.csv", index=False)
    M = ["proportional", "conservative", "calibrated", "E2_mean", "E3_mean"]
    # one value per trial-crop-configuration group first, so that Purdue's eight values do not dominate
    st = []
    for s, q in res.items():
        a = q.groupby(["trial", "crop", "config"])[["observed"] + M].mean()
        b = a.groupby(["trial", "crop"]).mean()
        for m in M:
            st.append(dict(date_shift=s, model=m, n=len(q), bias=(q[m] - q.observed).mean(), rmse=((q[m] - q.observed) ** 2).mean() ** .5,
                           bias_4trials=(b[m] - b.observed).mean(), rmse_4trials=((b[m] - b.observed) ** 2).mean() ** .5))
    st = pd.DataFrame(st); st.round(4).to_csv(f"{ROOT}/results/tracker_validation_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(o.round(3).to_string()); print(st.round(3).to_string())
    for e in ("E2", "E3"):
        print(e, "observed inside member range:", int(((o.observed >= o[e + "_min"]) & (o.observed <= o[e + "_max"])).sum()), "of", len(o))
