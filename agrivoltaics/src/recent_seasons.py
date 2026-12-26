"""Season tensors for five recent sowing seasons (sowing years 2020-2024) of the 400 crop-site pairs.

Every preprocessing choice is frozen from the existing pipeline: NASA POWER parameters, community and
cleaning (download_weather.py), season window and sowing day (data.py), static parameters (copied from the
2019 row of the baseline cache, so no weather of the new seasons enters the calibration), and the baseline
climate (dT = 0, co2 as in the cache).

Stages, each restartable: download (includes the raw-data report), build, refs, check.
Usage: python3 src/recent_seasons.py [download|build|refs|check|all]
"""
import os, sys, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import physics as P
import simulate as S
import sals as A

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.environ.get("RECENT_WEATHER_DIR", "/home/user/data/power_recent")
OLD = os.environ.get("WEATHER_DIR", "/home/user/data/power")          # weather of the baseline cache
BASE = f"{ROOT}/data/cache/seasons_baseline.pt"
SEASONS = f"{ROOT}/data/cache/seasons_recent.pt"
REFS = f"{ROOT}/results/refs_recent.pt"
PARAMS = "ALLSKY_SFC_SW_DWN,ALLSKY_SFC_SW_DIFF,T2M,T2M_MAX,T2M_MIN,T2MDEW,PRECTOTCORR,RH2M,WS2M"
URL = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters={p}&community=AG"
       "&longitude={lon}&latitude={lat}&start=20200101&end=20251231&format=JSON")
DAYS = pd.date_range("2020-01-01", "2025-12-31")
YEARS = [2020, 2021, 2022, 2023, 2024]
L = 365
DT = 0.0                                                             # baseline climate, as in data.py
USED = ["ALLSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DIFF", "T2M_MAX", "T2M_MIN", "T2MDEW", "PRECTOTCORR", "WS2M"]
MAX_GAP = 5
SEQ_KEYS = ["ghi", "dhi", "tmax", "tmin", "tdew", "rain", "u2", "doy", "active"]


def cells():
    s = pd.read_csv(f"{ROOT}/data/sites.csv")
    return [tuple(c) for c in s[["lat", "lon"]].drop_duplicates().values.tolist()]


def fname(lat, lon, root=OUT):
    return f"{root}/{lat:+.2f}_{lon:+.2f}.csv"


def read_raw(lat, lon, root=OUT):
    """Raw POWER values: -999 and absent days are kept as they are (NaN for absent days)."""
    return pd.read_csv(fname(lat, lon, root), index_col=0, parse_dates=True)


def clean(raw):
    """Cleaning of download_weather.py: -999 is missing, gaps are interpolated linearly (both ends too)."""
    return raw.replace(-999.0, np.nan).interpolate(limit_direction="both")


def missing(s):
    return s.isna() | (s == -999.0)


def longest_run(b):
    best = cur = 0
    for x in b:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def fetch(cell):
    lat, lon = cell
    fn = fname(lat, lon)
    if os.path.exists(fn):
        return "cached"
    err = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL.format(p=PARAMS, lat=lat, lon=lon), timeout=180) as r:
                j = json.load(r)
            p = j["properties"]["parameter"]
            df = pd.DataFrame({k: pd.Series(p[k]) for k in PARAMS.split(",")})
            df.index = pd.to_datetime(df.index, format="%Y%m%d")
            df = df.reindex(DAYS)                                    # absent days become missing
            df["elevation"] = j["geometry"]["coordinates"][2]
            tmp = fn + ".tmp"
            df.to_csv(tmp)
            os.replace(tmp, fn)
            return "ok"
        except Exception as e:  # rate limiting or transient errors
            err = repr(e)
            time.sleep(5 * (attempt + 1))
    return f"failed: {err}"


def stage_download():
    os.makedirs(OUT, exist_ok=True)
    cl = cells()
    print(f"distinct cells: {len(cl)}", flush=True)
    t, res, done = time.time(), {}, 0
    with ThreadPoolExecutor(3) as ex:
        futs = {ex.submit(fetch, c): c for c in cl}
        for f in as_completed(futs):
            res[futs[f]] = f.result()
            done += 1
            if done % 25 == 0 or done == len(cl):
                print(f"  {done}/{len(cl)} ({time.time() - t:.0f}s)", flush=True)
    cnt = {k: sum(v == k for v in res.values()) for k in ["ok", "cached"]}
    failed = [(c, v) for c, v in res.items() if v.startswith("failed")]
    print(f"downloaded {cnt['ok']}, already present {cnt['cached']}, failed {len(failed)} of {len(cl)} cells", flush=True)
    for c, v in failed:
        print("  FAILED", c, v, flush=True)
    print(f"download time {time.time() - t:.0f}s", flush=True)


def stage_report():
    cl = cells()
    raw = {c: read_raw(*c) for c in cl if os.path.exists(fname(*c))}
    print(f"\n== raw data report: {len(raw)} cells, {DAYS[0].date()}..{DAYS[-1].date()} ({len(DAYS)} days) ==")
    print(f"{'variable':18s} {'missing share':>13s} {'cells w/ gaps':>13s} {'last valid: min':>16s} {'median':>12s} {'max':>12s} {'cells ending early':>18s}")
    for v in PARAMS.split(","):
        miss_tot, n_tot, cells_gap, last = 0, 0, 0, []
        for c, df in raw.items():
            m = missing(df[v].reindex(DAYS))
            miss_tot += int(m.sum()); n_tot += len(m); cells_gap += int(m.any())
            valid = DAYS[~m.values]
            last.append(valid.max() if len(valid) else pd.NaT)
        last = pd.Series(last)
        early = int((last < DAYS[-1]).sum())
        print(f"{v:18s} {100 * miss_tot / n_tot:12.3f}% {cells_gap:13d} {str(last.min().date()):>16s} "
              f"{str(last.median().date()):>12s} {str(last.max().date()):>12s} {early:18d}")
        if early:
            print(f"  WARNING: {v} has no valid data after {last.min().date()} in the worst cell; "
                  f"{early} cells end before {DAYS[-1].date()}", flush=True)
    # newest months: share of missing days per variable in the last 12 months
    last12 = DAYS[DAYS >= DAYS[-1] - pd.Timedelta(days=365)]
    for v in USED:
        m = sum(int(missing(df[v].reindex(last12)).sum()) for df in raw.values())
        print(f"  {v}: missing share in the last 12 months {100 * m / (len(last12) * len(raw)):.3f}%")
    # season check on the raw data, same windows as data.py
    base = torch.load(BASE, mmap=True)
    sites = pd.read_csv(f"{ROOT}/data/sites.csv")
    year = base["year"].numpy().astype(int)
    r19 = np.where(year == 2019)[0]
    sow = base["doy"][r19, 0].numpy().astype(int)
    fails, longest = [], {}
    for si, s in sites.iterrows():
        if not os.path.exists(fname(s.lat, s.lon)):
            fails += [(si, y, "no file") for y in YEARS]; continue
        raw_c = raw[(s.lat, s.lon)]
        for y in YEARS:
            start = pd.Timestamp(y, 1, 1) + pd.Timedelta(days=int(sow[si]) - 1)
            sub = raw_c.reindex(pd.date_range(start, periods=L))
            runs = {v: longest_run(missing(sub[v]).values) for v in USED}
            longest[(si, y)] = max(runs.values())
            bad = [v for v, r in runs.items() if r > MAX_GAP]
            if bad:
                fails.append((si, y, ",".join(f"{v}:{runs[v]}d" for v in bad)))
    print(f"\nseason check (raw, {L}-day window, gaps <= {MAX_GAP} days, {len(USED)} variables used): "
          f"{len(sites) * len(YEARS) - len(fails)} of {len(sites) * len(YEARS)} seasons pass")
    if fails:
        print("FAILING SEASONS (site_row, sowing_year, variable:longest_gap):")
        for f in fails:
            print("  ", f)
    else:
        print("no failing season")
    return fails


def season_seq(df, sow, glen, y, dT=DT):
    """Sequences of one season, exactly as data.py builds them (warming dT added to temperatures)."""
    start = pd.Timestamp(y, 1, 1) + pd.Timedelta(days=sow - 1)
    w = df.loc[start:start + pd.Timedelta(days=L - 1)]
    if len(w) < L:
        raise RuntimeError(f"window of {y} sowing day {sow} is incomplete ({len(w)} days)")
    idx = w.index
    return {
        "ghi": w.ALLSKY_SFC_SW_DWN.values,
        "dhi": np.minimum(w.ALLSKY_SFC_SW_DIFF.values, w.ALLSKY_SFC_SW_DWN.values),
        "tmax": (df.T2M_MAX + dT).loc[idx].values,
        "tmin": (df.T2M_MIN + dT).loc[idx].values,
        "tdew": (df.T2MDEW + dT).loc[idx].values,
        "rain": w.PRECTOTCORR.values,
        "u2": w.WS2M.values,
        "doy": idx.dayofyear.values,
        "active": (np.arange(L) < min(glen + 45, L)).astype(np.float32),
    }


def stage_build():
    t = time.time()
    sites = pd.read_csv(f"{ROOT}/data/sites.csv")
    base = torch.load(BASE, mmap=True)
    year = base["year"].numpy().astype(int); site = base["site"].numpy().astype(int)
    r19 = np.where(year == 2019)[0]
    assert np.array_equal(site[r19], np.arange(len(sites))), "baseline rows are not one 2019 row per site"
    sow = base["doy"][r19, 0].numpy().astype(int)
    k = len(YEARS)
    stat_keys = ["lat", "elev", "crop", "irr_frac", "glen"] + P.PARAM_NAMES
    stat = {key: base[key][r19].repeat_interleave(k) for key in stat_keys}
    glen_site = base["glen"][r19].numpy().astype(int)
    seq = {key: [] for key in SEQ_KEYS}
    for si, s in sites.iterrows():
        df = clean(read_raw(s.lat, s.lon))
        for y in YEARS:
            q = season_seq(df, int(sow[si]), int(glen_site[si]), y)
            for key in SEQ_KEYS:
                seq[key].append(q[key])
    out = {key: torch.tensor(np.stack(v), dtype=torch.float32) for key, v in seq.items()}
    out.update({"site": torch.arange(len(sites)).repeat_interleave(k).float(),
                "year": torch.tensor(YEARS * len(sites), dtype=torch.float32)})
    for key in ["lat", "elev", "crop", "irr_frac", "glen"] + P.PARAM_NAMES:
        out[key] = stat[key]
    out["co2"] = base["co2"][r19].repeat_interleave(k)
    out["dT"] = float(base["dT"])
    print(f"sequences built ({time.time() - t:.0f}s); precomputing", flush=True)
    out = S.precompute(out)
    tmp = SEASONS + ".tmp"
    torch.save(out, tmp); os.replace(tmp, SEASONS)
    print(f"saved {SEASONS} ({time.time() - t:.0f}s)", flush=True)
    for key, v in out.items():
        if torch.is_tensor(v):
            print(f"  {key:10s} {str(tuple(v.shape)):24s} {str(v.dtype)}")
        else:
            print(f"  {key:10s} {type(v).__name__} {v}")
    # the same keys, dtypes and row layout as the baseline file
    bkeys = list(base.keys())
    print("keys identical to baseline:", list(out.keys()) == bkeys)
    print("dtypes identical to baseline:", all(out[key].dtype == base[key].dtype for key in bkeys if torch.is_tensor(base[key])))


def stage_refs():
    t = time.time()
    torch.set_num_threads(int(os.environ.get("AV_THREADS", "1")))
    d = torch.load(SEASONS, mmap=True)
    y_open, e_pv = A.references(d)
    tmp = REFS + ".tmp"
    torch.save((y_open, e_pv), tmp); os.replace(tmp, REFS)
    print(f"saved {REFS} ({time.time() - t:.0f}s); shapes {tuple(y_open.shape)} {tuple(e_pv.shape)}", flush=True)


def stage_check():
    base = torch.load(BASE, mmap=True)
    sites = pd.read_csv(f"{ROOT}/data/sites.csv")
    year = base["year"].numpy().astype(int)
    r19 = np.where(year == 2019)[0]
    sow = base["doy"][r19, 0].numpy().astype(int)
    glen = base["glen"][r19].numpy().astype(int)
    # ten cells spread over the site list, one site each
    picked, seen = [], set()
    for si in np.linspace(0, len(sites) - 1, 60).astype(int):
        c = (sites.lat[si], sites.lon[si])
        if c not in seen:
            seen.add(c); picked.append(si)
        if len(picked) == 10:
            break
    rows = []
    for si in picked:
        s = sites.iloc[si]
        cache_row = r19[si]
        cache = {key: base[key][cache_row].numpy().astype(np.float64) for key in SEQ_KEYS}
        # builder check: rebuild the 2019 season from the baseline weather, compare with the cache
        old = clean(read_raw(s.lat, s.lon, OLD))
        rb = season_seq(old, int(sow[si]), int(glen[si]), 2019)
        rebuild_diff = max(float(np.max(np.abs(rb[key] - cache[key]))) for key in ["ghi", "dhi", "tmax", "tmin", "tdew", "rain", "u2", "doy", "active"])
        # the days of the 2019 season that fall in 2020
        start = pd.Timestamp(2019, 1, 1) + pd.Timedelta(days=int(sow[si]) - 1)
        dates = pd.date_range(start, periods=L)
        m = dates.year == 2020
        new = clean(read_raw(s.lat, s.lon))
        raw_valid = ~missing(read_raw(s.lat, s.lon).reindex(dates[m])[["ALLSKY_SFC_SW_DWN", "T2M_MAX", "T2M_MIN", "PRECTOTCORR"]]).any(axis=1).values
        rec = {"cell": f"{s.lat:+.2f}_{s.lon:+.2f}", "days_2020": int(m.sum()), "raw_valid_days": int(raw_valid.sum())}
        for key, col in [("ghi", "ALLSKY_SFC_SW_DWN"), ("tmax", "T2M_MAX"), ("tmin", "T2M_MIN"), ("rain", "PRECTOTCORR")]:
            a = new.reindex(dates[m])[col].values
            b = cache[key][m]
            dif = np.abs(a - b)
            rec[key + "_max"] = float(dif.max()); rec[key + "_mean"] = float(dif.mean())
        rec["rebuild_max_diff"] = rebuild_diff
        rows.append(rec)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("\nrebuild of 2019 seasons from baseline weather, max abs diff over all sequences:", df.rebuild_max_diff.max())
    print("pooled over 10 cells (new download vs baseline cache, 2020 days inside the 2019 season):")
    for key in ["ghi", "tmax", "tmin", "rain"]:
        print(f"  {key:5s} max abs {df[key + '_max'].max():.4g}  mean abs {np.average(df[key + '_mean'], weights=df.days_2020):.4g}")


if __name__ == "__main__":
    stages = sys.argv[1:] or ["all"]
    if "all" in stages:
        stages = ["download", "build", "refs", "check"]
    for st in stages:
        {"download": lambda: (stage_download(), stage_report()), "build": stage_build,
         "refs": stage_refs, "check": stage_check}[st]()
