"""SALS: Stress-Aware Light Sharing for agrivoltaics.

A density-conditioned control network maps the daily crop and soil state, the
array's ground coverage ratio and a noisy same-day weather forecast to the
light-sharing level of the trackers. It is trained end-to-end through the
differentiable simulator over randomly sampled array densities, sites, years and
warming scenarios, to maximise electricity subject to a yield-retention floor
(penalty method). At deployment, the array density of a site is chosen from the
site's historical seasons only (see evaluate.py), exactly as for the baselines.
"""
import os, sys, time, json
import numpy as np, pandas as pd, torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
import physics as P
import simulate as S

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCEN = ["baseline", "+1.5C", "+2C", "+3C"]
CACHE = "cache_full" if os.environ.get("AV_CALIB") == "full" else "cache"   # see data.py
G_MIN, G_MAX = 0.05, 0.50   # 0.50 keeps >= 2 m between rows for 2-m-wide modules
TRAIN_YEARS = list(range(2001, 2015))
TEST_YEARS = list(range(2015, 2020))


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def load_all():
    return {s: torch.load(f"{ROOT}/data/{CACHE}/seasons_{s}.pt", mmap=True) for s in SCEN}


def site_split(seed=0, test_frac=0.3):
    """Spatial split by 10-degree blocks so that test sites are geographically
    separated from training sites."""
    sites = pd.read_csv(f"{ROOT}/data/sites.csv")
    block = (np.floor(sites.lat / 10)).astype(int).astype(str) + "_" + (np.floor(sites.lon / 10)).astype(int).astype(str)
    ub = sorted(block.unique())
    rng = np.random.default_rng(seed)
    test_blocks = set(rng.choice(ub, int(round(test_frac * len(ub))), replace=False))
    return np.array([b in test_blocks for b in block])


def expand_irrigation(d):
    """Duplicate every season into a rainfed and an irrigated row."""
    B = d["lat"].shape[0]
    out = {k: (torch.cat([v, v]) if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B else v) for k, v in d.items()}
    irr = torch.cat([torch.zeros(B), torch.ones(B)])
    w = torch.cat([1 - d["irr_frac"], d["irr_frac"]])
    return out, irr, w


def combine(x, w):
    """Area-weighted combination of the rainfed and irrigated rows."""
    B = x.shape[0] // 2
    return x[:B] * w[:B] + x[B:] * w[B:]


# ----------------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------------
class Controller(nn.Module):
    def __init__(self, n_in=18, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, f):
        # bounded logit keeps a non-vanishing gradient at the extremes (u in [0.007, 0.993])
        return torch.sigmoid(5.0 * torch.tanh(self.net(f)[:, 0] / 5.0))


# ----------------------------------------------------------------------------
# References
# ----------------------------------------------------------------------------
@torch.no_grad()
def references(d, chunk=4000):
    """Open-field yield (area-weighted rainfed/irrigated) and the electricity of a
    conventional PV plant (GCR 0.4, backtracking, no crop) for every season."""
    B = d["lat"].shape[0]
    y_open, e_pv = torch.zeros(B), torch.zeros(B)
    for i in range(0, B, chunk):
        idx = torch.arange(i, min(i + chunk, B))
        dd, irr, w = expand_irrigation(S._sel(d, idx))
        y, _ = S.rollout(dd, torch.full((len(irr),), 0.4), panels=False, irrigated=irr)
        y_open[idx] = combine(y, w)
        _, e = S.rollout(S._sel(d, idx), torch.full((len(idx),), 0.4))
        e_pv[idx] = e
    return y_open, e_pv


def evaluate(d, g, controller=None, u_rule=None, chunk=3000, kappa=None, rho=None, noise_scale=1.0, track_ref=False, phi_fixed=None):
    """Area-weighted yield and electricity for a design g (B,) and controller."""
    B = d["lat"].shape[0]
    y_out, e_out = torch.zeros(B), torch.zeros(B)
    with torch.no_grad():
        for i in range(0, B, chunk):
            idx = torch.arange(i, min(i + chunk, B))
            dd, irr, w = expand_irrigation(S._sel(d, idx))
            gg = torch.cat([g[idx], g[idx]])
            ctrl = controller if controller is not None else u_rule
            y, e = S.rollout(dd, gg, controller=ctrl, irrigated=irr, kappa=S.KAPPA if kappa is None else kappa,
                             rho=rho, noise_scale=noise_scale, track_ref=track_ref, phi_fixed=phi_fixed)
            # rainfed and irrigated sub-fields each carry their own array:
            # both yield and electricity are area-weighted
            y_out[idx] = combine(y, w); e_out[idx] = combine(e, w)
    return y_out, e_out


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def loss_fn(ret, eratio, rho, mu, mu1=5.0, chance=None):
    """Exact-penalty (hinge) plus quadratic penalty for the retention floor.
    chance=(share, mu_c): additionally penalise a batch share of seasons below the
    floor that exceeds 1 - share (smooth indicator, temperature 0.01)."""
    short = torch.relu(rho - ret)
    loss = (-eratio + mu1 * short + mu * short ** 2).mean()
    if chance is not None:
        viol = torch.sigmoid((rho - ret) / 0.01).mean()
        loss = loss + chance[1] * torch.relu(viol - (1 - chance[0]))
    return loss


def attach_theta(d, theta, gen=None):
    """Draw one member of a shade-response ensemble per season (theta: dict of (M,5) tensors c, h)."""
    if theta is None:
        return d
    B = d["lat"].shape[0]
    m = torch.randint(theta["c"].shape[0], (B,), generator=gen)
    crop = d["crop"].long()
    d = dict(d); d["theta_c"] = theta["c"][m, crop]; d["theta_h"] = theta["h"][m, crop]
    return d


def train(D, refs, train_mask, rho=0.9, mu=30.0, steps=300, batch=512, lr=3e-3, seed=0,
          scenarios=SCEN, stress_features=True, log=None, g_site=None, jitter=(-0.05, 0.10),
          warm_start=True, bc_batches=2, bc_steps=1500, rho_levels=None, g_site_by_rho=None, chance=None,
          theta=None, track_ref=False):
    """Train the density-conditioned controller. Each training season is simulated
    with a GCR close to the density that is sustainable at its site: g_site[s] is a
    (B,) tensor per scenario (from calibrate_training_gcr), perturbed by a uniform
    jitter so that the network learns to control a range of densities."""
    torch.manual_seed(seed); np.random.seed(seed)
    n_in = 18 + int(bool(rho_levels)) + int(track_ref)   # optional inputs: floor, measured biomass ratio
    ctrl = Controller(n_in=n_in)
    params = list(ctrl.parameters())
    pools = {s: torch.where(train_mask[s])[0] for s in scenarios}
    mask_stress = torch.ones(n_in)
    if not stress_features:  # keep only phenology/time/design/crop information
        mask_stress[[2, 3, 4, 5, 9, 10]] = 0.0
    if warm_start:
        behaviour_clone(ctrl, D, pools, g_site, jitter, mask_stress, scenarios, batch, bc_batches, bc_steps, seed, log,
                        rho_levels=rho_levels, g_site_by_rho=g_site_by_rho, theta=theta, track_ref=track_ref)
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    n_skipped = 0
    for step in range(steps):
        s = scenarios[step % len(scenarios)]
        idx = pools[s][torch.randint(len(pools[s]), (batch,))]
        d = attach_theta(S._sel(D[s], idx), theta)
        if rho_levels:
            lev = torch.randint(len(rho_levels), (batch,))
            rho_b = torch.tensor(rho_levels)[lev]
            base = torch.stack([g_site_by_rho[r][s][idx] for r in rho_levels])[lev, torch.arange(batch)]
            rho_in = torch.cat([rho_b, rho_b])
        else:
            rho_b, base, rho_in = rho, g_site[s][idx], None
        g = (base + jitter[0] + (jitter[1] - jitter[0]) * torch.rand(batch)).clamp(G_MIN, G_MAX)
        dd, irr, w = expand_irrigation(d)
        y, e = S.rollout(dd, torch.cat([g, g]), controller=lambda f: ctrl(f * mask_stress), irrigated=irr,
                         noise_seed=seed * 100000 + step, rho=rho_in, track_ref=track_ref)
        ret = combine(y, w) / refs[s][0][idx].clamp(min=0.05)
        eratio = combine(e, w) / refs[s][1][idx]
        loss = loss_fn(ret, eratio, rho_b, mu, chance=chance)
        opt.zero_grad(); loss.backward()
        finite = torch.isfinite(loss) and all(torch.isfinite(q.grad).all() for q in params if q.grad is not None)
        if finite:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        else:
            n_skipped += 1
        sched.step()
        if log is not None and step % 10 == 0:
            msg = dict(step=step, scen=s, loss=float(loss.detach()), ret=float(ret.detach().mean()),
                       comply=float((ret >= rho_b).float().mean()), eratio=float(eratio.detach().mean()),
                       skipped=n_skipped, t=round(time.time() - t0))
            print(json.dumps(msg), flush=True, file=log)
    ctrl.mask = mask_stress
    return ctrl


def behaviour_clone(ctrl, D, pools, g_site, jitter, mask_stress, scenarios, batch, n_batches, steps, seed, log,
                    rho_levels=None, g_site_by_rho=None, theta=None, track_ref=False):
    """Warm start: imitate the phenology rule (soft targets 0.95 / 0.05) on the
    states visited by that rule, before fine-tuning through the simulator."""
    feats, targets = [], []
    gen = torch.Generator().manual_seed(seed)

    def recorder(f):
        u = u_phenology(f)
        keep = f[:, 8] > 0
        feats.append((f * mask_stress)[keep]); targets.append(u[keep])
        return u
    with torch.no_grad():
        for s in scenarios:
            for b in range(n_batches):
                idx = pools[s][torch.randint(len(pools[s]), (batch,), generator=gen)]
                d = attach_theta(S._sel(D[s], idx), theta, gen)
                if rho_levels:
                    lev = torch.randint(len(rho_levels), (batch,), generator=gen)
                    rho_b = torch.tensor(rho_levels)[lev]
                    base = torch.stack([g_site_by_rho[r][s][idx] for r in rho_levels])[lev, torch.arange(batch)]
                    rho_in = torch.cat([rho_b, rho_b])
                else:
                    base, rho_in = g_site[s][idx], None
                g = (base + jitter[0] + (jitter[1] - jitter[0]) * torch.rand(batch, generator=gen)).clamp(G_MIN, G_MAX)
                dd, irr, w = expand_irrigation(d)
                S.rollout(dd, torch.cat([g, g]), controller=recorder, irrigated=irr, noise_seed=seed * 7 + b, rho=rho_in, track_ref=track_ref)
    X, Y = torch.cat(feats), torch.cat(targets) * 0.9 + 0.05
    opt = torch.optim.Adam(ctrl.parameters(), lr=3e-3)
    for it in range(steps):
        j = torch.randint(len(X), (8192,), generator=gen)
        loss = nn.functional.binary_cross_entropy(ctrl(X[j]), Y[j])
        opt.zero_grad(); loss.backward(); opt.step()
    if log is not None:
        print(json.dumps(dict(warm_start="phenology rule", samples=len(X), bce=float(loss.detach()))), file=log, flush=True)


def wrap(ctrl):
    return lambda f: ctrl(f * ctrl.mask)


def u_season(f):
    """Seasonal sharing: light-sharing rotation during the whole cropping window."""
    return f[:, 8]


def u_phenology(f):
    """Phenology rule: share light only while the crop is growing (from canopy
    onset to physiological maturity)."""
    tt, active = f[:, 0], f[:, 8]
    return active * ((tt > 0.05) & (tt < 1.0)).float()


def u_season_calendar(f):
    """Seasonal sharing that ends at the calendar maturity date (feature `cal`, appended by the rollout)."""
    return f[:, 8] * f[:, -1]


u_season_calendar.needs_calendar = True


def u_season_physio(f):
    """Seasonal sharing from sowing to simulated physiological maturity."""
    return f[:, 8] * (f[:, 0] < 1.0).float()


def make_budget(a, b, target, k_track=1.2, k_share=0.45):
    """Daily light-budget rule on the forecast: inside the window (a, b) the trackers move away from the sun only as far as
    needed for the crop to receive `target` MJ m-2 d-1 (a number, or one number per crop) on a day with the forecast irradiation.
    Under standard tracking the crop is assumed to lose a fraction k_track * g of the irradiation, under full sharing k_share * g."""
    tg = torch.as_tensor(target, dtype=torch.float32).expand(5) if torch.as_tensor(target).dim() == 0 else torch.as_tensor(target, dtype=torch.float32)

    def u_budget(f):
        ghi, g = 30.0 * f[:, 5], f[:, 7]
        need = (f[:, 13:18] * tg).sum(1) - ghi * (1 - k_track * g)
        gate = f[:, 8] * ((f[:, 0] > a) & (f[:, 0] < b)).float()
        return gate * (need / (ghi * (k_track - k_share) * g + 1e-6)).clamp(0, 1)
    return u_budget


def make_cumulative_budget(a, b, target, lam, k_track=1.2, k_share=0.45):
    """Light-budget rule with memory: the balance B of the days since the start of the window, target minus estimated light, is carried over,
    B_t = B_{t-1} + D - R_t, and the target of the day becomes D + lam * B. R_t is the operator's own estimate (forecast and array geometry).
    target and lam hold one number per crop."""
    tg, lm = torch.as_tensor(target, dtype=torch.float32), torch.as_tensor(lam, dtype=torch.float32); mem = {}

    def u_cumulative(f):
        if "B" not in mem or f[0, 12] == 0: mem["B"] = torch.zeros(f.shape[0])
        ghi, g, c = 30.0 * f[:, 5], f[:, 7], f[:, 13:18]; D = (c * tg).sum(1)
        gate = f[:, 8] * ((f[:, 0] > a) & (f[:, 0] < b)).float(); need = D + (c * lm).sum(1) * mem["B"] - ghi * (1 - k_track * g)
        u = gate * (need / (ghi * (k_track - k_share) * g + 1e-6)).clamp(0, 1)
        mem["B"] = mem["B"] + gate * (D - ghi * (1 - (k_track - (k_track - k_share) * u) * g)); return u
    return u_cumulative


def make_window(a, b):
    """Tunable phenology rule: share light while thermal time is between a and b of the season requirement."""
    def u_window(f):
        return f[:, 8] * ((f[:, 0] > a) & (f[:, 0] < b)).float()
    return u_window


def make_crop_window(a, b):
    """Phenology window with crop-specific bounds: a and b hold one number per crop (wheat, rice, maize, soybean, potato)."""
    ta, tb = torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32)

    def u_crop_window(f):
        lo, hi = (f[:, 13:18] * ta).sum(1), (f[:, 13:18] * tb).sum(1)
        return f[:, 8] * ((f[:, 0] > lo) & (f[:, 0] < hi)).float()
    return u_crop_window


class FixedAngle:
    """Non-tracking array held at a constant rotation angle (degrees; 0 = flat)."""
    def __init__(self, deg):
        self.phi_fixed = float(deg) * 3.141592653589793 / 180.0

    def __call__(self, f):
        return torch.zeros(f.shape[0])


def make_ramp(a, b, w1, w2, level):
    """Parametric schedule: light sharing level rises around thermal time a (width w1), falls around b (width w2), plateau `level`."""
    def u_ramp(f):
        tt = f[:, 0]
        return f[:, 8] * level * torch.sigmoid((tt - a) / w1) * torch.sigmoid((b - tt) / w2)
    return u_ramp


def make_feedback(r_star, width=0.03):
    """Feedback rule: share light during the growing season whenever the crop's measured biomass relative
    to an open reference plot (feature 18) is below the target r_star, otherwise follow the sun."""
    def u_feedback(f):
        gate = f[:, 8] * ((f[:, 0] > 0.05) & (f[:, 0] < 1.0)).float()
        return gate * torch.sigmoid((r_star - f[:, 18]) / width)
    return u_feedback


def u_stress(f):
    """Expert stress rule: share light in the main growth phase, except on days
    with a heat-stress forecast or drought, when the trackers shade the crop."""
    tt, arid, heat, active = f[:, 0], f[:, 3], f[:, 4], f[:, 8]
    return active * ((tt > 0.1) & (tt < 0.9) & (heat < 0) & (arid < 0.5)).float()


@torch.no_grad()
def calibrate_training_gcr(D, refs, train_mask, rho=0.9, grid=None):
    """Per training site and climate: largest GCR at which seasonal sharing keeps
    the mean retention of the site's training seasons >= rho (0.05 if none)."""
    grid = grid or [0.05 + 0.05 * i for i in range(10)]
    out = {}
    for s, d in D.items():
        idx = torch.where(train_mask[s])[0]
        dt = _sel_local(d, idx)
        site = dt["site"].long()
        best = torch.full((int(d["site"].max()) + 1,), 0.05)
        for g in grid:
            y, _ = evaluate(dt, torch.full((len(idx),), g), u_rule=u_season)
            r = y / refs[s][0][idx].clamp(min=0.05)
            sums = torch.zeros_like(best).index_add_(0, site, r)
            cnt = torch.zeros_like(best).index_add_(0, site, torch.ones_like(r))
            ok = (sums / cnt.clamp(min=1) >= rho) & (cnt > 0)
            best = torch.where(ok, torch.full_like(best, g), best)
        out[s] = best[d["site"].long()]            # per season row of the full set
    return out


def _sel_local(d, idx):
    return S._sel(d, idx)
