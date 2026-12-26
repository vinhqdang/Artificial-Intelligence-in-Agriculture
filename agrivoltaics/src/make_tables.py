"""LaTeX tables of the paper from results/rev_*.csv (written by analysis_main, analysis_response, analysis_secondary, analysis_tracker_decision, deployment).
No number is typed by hand here. Usage: python make_tables.py [name ...]; AV_RES and AV_TAB override the input and output folders."""
import os, sys, json
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); RES = os.environ.get("AV_RES", f"{ROOT}/results"); TAB = os.environ.get("AV_TAB", f"{ROOT}/manuscript/tables")
rd = lambda n: pd.read_csv(f"{RES}/{n}.csv"); T = {}
ORDER = ["Standard tracking", "Seasonal, extended window", "Seasonal, calendar maturity", "Seasonal, simulated maturity", "Stress rule", "Light-budget rule", "Light-budget rule with memory", "Phenology rule", "Tuned window", "CMA-ES schedule", "Crop-specific window", "SALS"]
FOUR = ["Standard tracking", "Phenology rule", "CMA-ES schedule", "SALS"]; CW = "Crop-specific window"; FIVE = FOUR[:3] + [CW, "SALS"]; SC = {"baseline": "Baseline", "+1.5C": r"$+1.5$\,\textdegree C", "+2C": r"$+2$\,\textdegree C", "+3C": r"$+3$\,\textdegree C"}


def f(x, d=3, s=False):
    if pd.isna(x): return "--"
    v = f"{x:{'+' if s else ''}.{d}f}"
    if float(v) == 0: v = v.replace("-", "").replace("+", "")
    return v.replace("-", "$-$").replace("+", "$+$")


ci = lambda r, lo="lo95", hi="hi95", d=3, k=1, s=True: f"{f(r[lo] * k, d, s)} to {f(r[hi] * k, d, s)}"


def table(fn):
    T[fn.__name__] = fn; return fn


def put(name, cap, lab, cols, head, rows, size=r"\footnotesize", pos="t", star=False):
    """rows: lists of cells, or a string for a full line of LaTeX."""
    body = [r if isinstance(r, str) else " & ".join(map(str, r)) + r"\\" for r in rows]; head = [head] if isinstance(head, str) else head
    L = [rf"\begin{{table}}[{pos}]", rf"\centering{size}", rf"\caption{{{cap}}}\label{{{lab}}}", r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{" + rf"\begin{{tabular}}{{{cols}}}", r"\toprule", *[h + r"\\" if not h.startswith("\\cmid") else h for h in head], r"\midrule", *body, r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    open(f"{TAB}/{name}.tex", "w").write("\n".join(L) + "\n")


def sub(t, n): return rf"\multicolumn{{{n}}}{{l}}{{\emph{{{t}}}}}\\"


@table
def r_main():
    d = rd("rev_main"); p = d[d.weighting == "pairs"].set_index("method"); w = d.pivot(index="method", columns="weighting", values="LER")
    rows = [[m, f(p.GCR[m]), f(p.E[m], 0), f(p.e[m]), f(p.retention[m]), f(p.seasons_ok[m], 0), f(p.pairs_ok[m], 0), f(p.LER[m]), f(w.area[m]), f(w.production[m])] for m in ORDER]
    put("r_main", f"Controllers after the density of each pair has been chosen from its 2001--2014 seasons with the same rule (mean retention of at least 0.9), evaluated on the 2015--2019 seasons of the {int(p.pairs.max())} held-out pairs. $E$: electricity (MWh\\,ha$^{{-1}}$\\,yr$^{{-1}}$); $e$: electricity relative to the conventional plant; the columns `at floor' give the share of seasons and of pairs with a retention of at least 0.9. The last two columns weight the crops by physical area and by area times open-field yield. SALS: mean of three networks per split.", "tab:r-main", "lccccccccc",
        [r" & & & & & \multicolumn{2}{c}{At floor (\%)} & \multicolumn{3}{c}{LER}", r"\cmidrule(lr){6-7}\cmidrule(lr){8-10}", "Controller & GCR & $E$ & $e$ & Retention & Seasons & Pairs & Mean over pairs & Area & Production"], rows)


PAIRS = [("SALS", "Crop-specific window"), ("SALS", "CMA-ES schedule"), ("SALS", "Tuned window"), ("SALS", "Phenology rule"), ("Crop-specific window", "CMA-ES schedule"), ("CMA-ES schedule", "Tuned window"), ("CMA-ES schedule", "Phenology rule"), ("CMA-ES schedule", "Seasonal, simulated maturity"), ("CMA-ES schedule", "Seasonal, calendar maturity"), ("CMA-ES schedule", "Seasonal, extended window"), ("CMA-ES schedule", "Standard tracking")]


@table
def r_contrasts():
    c, m = rd("rev_contrasts"), rd("rev_matched"); rows = []
    for a, b in PAIRS:
        x = c[(c.a == a) & (c.b == b) & (c.block == 10) & (c.metric == "ler")]; y = m[(m.a == a) & (m.b == b) & (m.block == 10)]
        if len(x) == 0: continue
        x, y = x.iloc[0], y.iloc[0]; rows.append([f"{a} $-$ {b[0].lower() + b[1:] if b[:3] not in ('CMA',) else b}", f(x["diff"], 3, True), ci(x), f(x.share_better, 0), f(y["diff"], 3, True), ci(y), int(y.pairs)])
    put("r_contrasts", "Paired differences in LER between controllers, at the designed densities and at a matched test retention of 0.90, with 95\\% intervals from a bootstrap over 10\\textdegree{} blocks. Better: share of pairs with a positive difference.", "tab:r-contrasts", "lcccccc",
        [r" & \multicolumn{3}{c}{Designed density} & \multicolumn{3}{c}{Matched retention}", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Contrast & Difference & 95\% interval & Better (\%) & Difference & 95\% interval & Pairs"], rows)


@table
def s_equivalence():
    d = rd("rev_equivalence"); rows = []
    for h in ("designed", "matched"):
        rows.append(sub("At the designed density" if h == "designed" else "At a matched retention of 0.90", 8))
        for a, b in (("SALS", "CMA-ES schedule"), ("SALS", "Crop-specific window")):
            for bl in (0, 10, 15):
                x = d[(d.how == h) & (d.a == a) & (d.b == b) & (d.block == bl)].set_index("margin"); q = x.iloc[0]; rows.append([f"{a} $-$ {b}", "pair" if bl == 0 else f"{bl}\\textdegree", f(q["diff"], 4, True), ci(q, "lo90", "hi90", 4), *[f(x.p_tost[k], 3) if x.p_tost[k] >= .0005 else "$<0.001$" for k in (.0025, .005, .01, .02)]])
    put("s_equivalence", "Equivalence tests (two one-sided bootstrap tests) for margins $\\delta$ in LER. $p<0.05$ means that a difference as large as $\\delta$ in either direction is rejected.", "tab:s-equivalence", "llcccccc", [r" & & & & \multicolumn{4}{c}{$p$ for $\delta=$}", r"\cmidrule(lr){5-8}", r"Contrast & Unit & Difference & 90\% interval & 0.0025 & 0.005 & 0.01 & 0.02"], rows)


@table
def s_blocks():
    d = rd("rev_contrasts"); d = d[d.metric == "ler"]; rows = []
    for a, b in PAIRS:
        x = d[(d.a == a) & (d.b == b)].set_index("block")
        if len(x): rows.append([f"{a} $-$ {b}", f(x["diff"].iloc[0], 3, True), *[ci(x.loc[k]) for k in (0, 5, 10, 15)]])
    n = d.groupby("block").clusters.max(); put("s_blocks", "Differences in LER at the designed density: 95\\% intervals for four units of resampling (number of units in brackets).", "tab:s-blocks", "lccccc", f"Contrast & Difference & Pair ({n[0]}) & 5\\textdegree{{}} ({n[5]}) & 10\\textdegree{{}} ({n[10]}) & 15\\textdegree{{}} ({n[15]})", rows)


@table
def s_splits():
    d = rd("rev_split_seed"); rows = []
    for b in ("CMA-ES schedule", "Crop-specific window"):
      rows.append(sub(f"SALS minus {b[0].lower() + b[1:] if b[1] == 'r' else 'the ' + b}", 7))
      for s in d.subset.unique():
        x = d[(d.subset == s) & (d.b == b)].set_index("how"); rows.append([s.replace("split ", "Split ").replace("seed ", "Seed "), *[v for h in ("designed", "matched") for v in (int(x.pairs[h]), f(x["diff"][h], 4, True), ci(x.loc[h], d=4))]])
    put("s_splits", "SALS minus the two optimised schedules in LER by spatial split (mean of three seeds) and by training seed (pooled over splits).", "tab:s-splits", "lcccccc", [r" & \multicolumn{3}{c}{Designed density} & \multicolumn{3}{c}{Matched retention}", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Subset & Pairs & Difference & 95\% interval & Pairs & Difference & 95\% interval"], rows)


RN = {"proportional growth (main)": "Proportional growth (main analysis)", "calibrated": "Calibrated to the meta-analysis", "field-fitted": "Fitted to field trials", "harsh": "Harsh", "no harvest-index penalty": "No harvest-index penalty"}


@table
def r_ranking():
    d = rd("rev_ranking"); d = d[d.how == "designed"]; L = rd("rev_ranking_ler").set_index(["kind", "response"]); C = [("CMA-ES schedule", "Standard tracking"), ("CMA-ES schedule", "Phenology rule"), ("SALS", "CMA-ES schedule"), ("SALS", "Crop-specific window")]; rows = []
    def line(k, r, name):
        z = d[(d.kind == k) & (d.response == r)]; o = [name, f(L.loc[(k, r), "CMA-ES schedule"])]
        for a, b in C: q = z[(z.a == a) & (z.b == b)].iloc[0]; o.append(f"{f(q['diff'], 3, True)} ({ci(q)})")
        return o
    for k, t in (("fixed", "Fixed responses"), ("window", "Critical period of the harvest index")):
        rows.append(sub(t, 6)); rows += [line(k, r, RN.get(r, r.replace("-0", "--0").replace("window ", "period ").capitalize())) for r in d[d.kind == k].response.unique()]
    rows.append(sub("Ensembles: mean (smallest to largest) over the 12 members", 6))
    for k in ("E2", "E3"):
        z = d[d.kind == k]; l = L.loc[k]["CMA-ES schedule"]; o = [k, f"{f(l.mean())} ({f(l.min())}--{f(l.max())})"]
        for a, b in C: q = z[(z.a == a) & (z.b == b)]["diff"]; o.append(f"{f(q.mean(), 3, True)} ({f(q.min(), 3, True)} to {f(q.max(), 3, True)})")
        rows.append(o)
    rows = [r if isinstance(r, str) else r[:1] + [c.replace("$+$", "").replace(" to ", ", ") for c in r[1:]] for r in rows]          # compact cells
    put("r_ranking", "Ranking of the controllers when the shade response changes. The controllers are those trained and tuned under the main response; the density is designed again under each response. LER of the CMA-ES schedule and differences in LER, with 95\\% block-bootstrap intervals for the single responses.", "tab:r-ranking", "lccccc",
        [r" & & \multicolumn{2}{c}{CMA-ES schedule minus} & \multicolumn{2}{c}{SALS minus}", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", "Shade response & LER & Standard tracking & Phenology rule & CMA-ES schedule & Crop-specific window"], rows, size=r"\scriptsize")


def rule_name(r): return {"0.900": "Mean response, floor 0.90", "response known": "True response known"}.get(r, f"Margin: floor {r[:4]}")


@table
def r_design():
    rows = []; get = lambda t, k: t[t.kind == k].set_index("rule"); IN, OUT = "held-out member", "fixed response"
    a = {e: rd(f"rev_design_{e}") for e in ("E2", "E3")}
    def cells(x): return [f"{f(x.compliance, 0)} ({f(x.c_lo, 0)}--{f(x.c_hi, 0)})", f(x.LER)]
    for r in get(a["E2"], IN).index: rows.append([rule_name(r), *cells(get(a["E2"], IN).loc[r]), *cells(get(a["E2"], OUT).loc[r]), *cells(get(a["E3"], IN).loc[r])])
    c = rd("rev_conformal"); c = c[(~c.envelope) & (c.unit == "pair")]
    for al in (.1, .15, .2): q = c[np.isclose(c.alpha, al)].set_index("kind"); rows.append([f"Conformal margin, target {100 - al * 100:.0f}\\%", *cells(q.loc[IN]), *cells(q.loc[OUT]), "--", "--"])
    put("r_design", "Density design with the CMA-ES schedule when the shade response is uncertain. Belief: mean of the other members of the ensemble. Share of held-out pairs whose mean test retention is at least 0.9 (95\\% block-bootstrap interval) and LER. Fixed responses: mean over the four fixed responses, which lie partly outside the ensemble (Table~\\ref{tab:r-stress}).", "tab:r-design", "lcccccc",
        [r" & \multicolumn{2}{c}{Truth: member of E2} & \multicolumn{2}{c}{Truth: fixed response, belief E2} & \multicolumn{2}{c}{Truth: member of E3}", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Design rule & At floor (\%) & LER & At floor (\%) & LER & At floor (\%) & LER"], rows)


@table
def r_stress():
    d = rd("rev_design_fixed_E2"); i = rd("rev_in_range"); i = i[i.ensemble == "E2"].groupby(["response", "crop"]).inside.mean().unstack(); R = [r for r in RN if r in d.truth.unique()]; rows = []
    for r in R:
        x = d[d.truth == r].set_index("rule"); ins = [c for c in ("wheat", "rice", "maize", "soybean", "potato") if i.loc[r, c] == 1]; part = [c for c in ("wheat", "rice", "maize", "soybean", "potato") if 0 < i.loc[r, c] < 1]
        rows.append([RN[r], ", ".join(ins) or "none", ", ".join(part) or "none", *[f(x.compliance[k], 0) for k in ("0.900", "0.920", "0.940", "0.960", "0.980", "response known")]])
    put("r_stress", "Stress tests with fixed shade responses: share of pairs at the floor (\\%) by design rule, with ensemble E2 as the belief. Inside: crops for which the relative yield under the response lies within the range of E2 at all of 10, 20, 30 and 40\\% shade; partly: at some of them.", "tab:r-stress", "lllcccccc",
        [r" & \multicolumn{2}{c}{Within the range of E2} & Mean & \multicolumn{4}{c}{Margin: design floor} & Response", r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-8}\cmidrule(lr){9-9}", "True response & Inside & Partly & response & 0.92 & 0.94 & 0.96 & 0.98 & known"], rows)


@table
def s_inrange():
    d = rd("rev_in_range"); CR = ["wheat", "rice", "maize", "soybean", "potato"]; rows = []
    for e in ("E2", "E3"):
        rows.append(sub(f"Ensemble {e}: range of the 12 members", 11)); z = d[d.ensemble == e]
        w = z.drop_duplicates(["crop", "shade"]).set_index(["crop", "shade"]); rows.append(["Range", *[f"{f(w.lo[(c, s)], 2)}--{f(w.hi[(c, s)], 2)}" for c in CR for s in (.2, .4)]])
        for r in RN:
            if r in z.response.unique(): q = z[z.response == r].set_index(["crop", "shade"]); rows.append([RN[r], *[f(q.value[(c, s)], 2) + ("" if q.inside[(c, s)] else r"$^{*}$") for c in CR for s in (.2, .4)]])
    put("s_inrange", "Relative yield under the four fixed responses at constant shade of 0.2 and 0.4, compared with the range of the ensembles. $^{*}$: outside the range.", "tab:s-inrange", "l" + "c" * 10, [" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c.capitalize()}}}" for c in CR), "Response" + " & 0.2 & 0.4" * 5], rows, size=r"\scriptsize")


@table
def s_designcrop():
    CR = ["wheat", "rice", "maize", "soybean", "potato"]; rows = []
    for e in ("E2", "E3"):
        d = rd(f"rev_design_crop_{e}")
        for k, t in (("held-out member", f"Truth: member of {e}"), ("fixed response", f"Truth: fixed response, belief {e}")):
            rows.append(sub(t, 6)); z = d[d.kind == k]; rows += [[rule_name(r), *[f"{f(q.compliance[c], 0)} ({f(q.c_lo[c], 0)}--{f(q.c_hi[c], 0)})" for c in CR]] for r in z.rule.unique() for q in [z[z.rule == r].set_index("crop")]]
    n = d.groupby("crop").pairs.max(); put("s_designcrop", "Share of pairs at the floor (\\%, 95\\% block-bootstrap interval) by crop and design rule (number of pairs in brackets).", "tab:s-designcrop", "lccccc", "Design rule & " + " & ".join(f"{c.capitalize()} ({int(n[c])})" for c in CR), rows, pos="p")


@table
def s_conformal():
    d = rd("rev_conformal_splits"); rows = []
    for (env, u), t in {(False, "pair"): "Pairs as calibration units", (True, "pair"): "Pairs, loss made monotone", (True, "block"): "10\\textdegree{} blocks as calibration units"}.items():
        rows.append(sub(t, 10)); z = d[(d.envelope == env) & (d.unit == u)]
        for al in (.1, .15, .2):
            q = z[np.isclose(z.alpha, al)]; g = q.pivot(index="test_split", columns="kind", values="compliance"); m = q.drop_duplicates("test_split").set_index("test_split").margin; rows.append([f"{100 - al * 100:.0f}", *[f(m[s], 3) for s in range(3)], *[f(g["held-out member"][s], 0) for s in range(3)], *[f(g["fixed response"][s], 0) for s in range(3)]])
    put("s_conformal", "Conformal margins by test split. Compliance: share of the pairs of the test split at the floor (\\%), averaged over the held-out members of E2 or over the four fixed responses.", "tab:s-conformal", "l" + "c" * 9, [r" & \multicolumn{3}{c}{Margin} & \multicolumn{3}{c}{Held-out members} & \multicolumn{3}{c}{Fixed responses}", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}", r"Target (\%)" + " & Split 0 & Split 1 & Split 2" * 3], rows)


@table
def s_conformalregion():
    d = rd("rev_conformal_region"); a = d.pivot(index="region", columns="alpha", values=["margin", "compliance"]); n = d.drop_duplicates("region").set_index("region")
    put("s_conformalregion", "Conformal margins calibrated on all pairs outside a region and applied to the region (targets of 90 and 80\\%).", "tab:s-conformalregion", "lcccccc", [r" & \multicolumn{2}{c}{Pairs} & \multicolumn{2}{c}{Target 90\%} & \multicolumn{2}{c}{Target 80\%}", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Region & Calibration & Test & Margin & At floor (\%) & Margin & At floor (\%)"],
        [[r.replace("&", r"\&"), int(n.calibration_pairs[r]), int(n.test_pairs[r]), *[f(a[(q, al)][r], 3 if q == "margin" else 0) for al in (.1, .2) for q in ("margin", "compliance")]] for r in a.index])


@table
def s_network():
    d = rd("rev_network"); rows = []
    for k, t in (("in", "Truth: member of E2"), ("out", "Truth: fixed response")):
        rows.append(sub(t, 7)); rows += [[f(r.target, 0), f(r.net_compliance, 0), f(r.margin_compliance, 0), f"{f(r.d_compliance, 1, True)} ({ci(r, 'dc_lo', 'dc_hi', 1)})", f(r.net_LER), f(r.margin_LER), f"{f(r.d_LER, 3, True)} ({ci(r, 'dl_lo', 'dl_hi')})"] for r in d[d.kind == k].itertuples(index=False) for r in [pd.Series(r._asdict())]]
    put("s_network", "Design network against a single margin, both selected on the same calibration blocks for a target share of pairs at the floor and used once on the test split (mean of three divisions of the blocks per split; 95\\% block-bootstrap intervals).", "tab:s-network", "lcccccc", [r" & \multicolumn{3}{c}{At floor (\%)} & \multicolumn{3}{c}{LER}", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Target (\%) & Network & Margin & Difference & Network & Margin & Difference"], rows)


@table
def s_ensemblecontrol():
    d = rd("rev_trained_on_ensemble"); g = d.groupby(["kind", "b"])["diff"].agg(["mean", "min", "max", "count"]); K = {"E2": "Members of E2 (its training responses)", "E3": "Members of E3", "fixed": "Fixed responses", "window": "Shifted critical periods"}
    put("s_ensemblecontrol", "SALS trained on the 12 responses of E2 minus SALS trained on the main response, and minus the CMA-ES schedule (LER, split 0, one training seed): mean (smallest to largest) over the responses.", "tab:s-ensemblecontrol", "lccc", "Response in the test & Number & Minus SALS & Minus CMA-ES schedule", [[v, int(g.loc[(k, "SALS"), "count"]), *[f"{f(q['mean'], 3, True)} ({f(q['min'], 3, True)} to {f(q['max'], 3, True)})" for b in ("SALS", "CMA-ES schedule") for q in [g.loc[(k, b)]]]] for k, v in K.items()])


@table
def s_climates():
    d = rd("rev_climates"); d = d[d.weighting == "pairs"]; c = rd("rev_climates_contrasts"); rows = []
    for s, n in SC.items():
        rows.append(sub(n, 7)); z = d[d.scenario == s].set_index("method"); rows += [[m, f(z.GCR[m]), f(z.E[m], 0), f(z.retention[m]), f(z.seasons_ok[m], 0), f(z.pairs_ok[m], 0), f(z.LER[m])] for m in ORDER if m in z.index]
        rows += [[f"SALS $-$ {b if b[1] == 'M' else b.lower()}", *[""] * 5, f"{f(q['diff'], 3, True)} ({ci(q)})"] for b in ("CMA-ES schedule", CW) for q in [c[c.scenario == s].set_index(["a", "b"]).loc[("SALS", b)]]]
    put("s_climates", "Controllers under warming (density designed again in each climate; seasons with an open-field yield below 0.2\\,t\\,ha$^{-1}$ in that climate left out).", "tab:s-climates", "lcccccc", r"Controller & GCR & $E$ & Retention & Seasons at floor (\%) & Pairs at floor (\%) & LER", rows, pos="p")


GN = {"floor": "Floor $\\rho$", "canopy cooling": "Canopy cooling $\\kappa$ (\\textdegree C)", "forecast error": "Forecast error (multiple)", "rotation limit": "Rotation limit (\\textdegree)", "rotation rate": "Largest rotation (\\textdegree\\,h$^{-1}$)", "minimum open-field yield": "Minimum open yield (t\\,ha$^{-1}$)"}


@table
def s_settings():
    d = rd("rev_settings"); d["value"] = d.value.astype(str); rows = []; H = FOUR[:1] + ["Light-budget rule"] + FIVE[1:]; dc = lambda q: [f"{f(r.LER, 3, True)} ({ci(r)})" if r is not None else "--" for b in ("CMA-ES schedule", CW) for r in [q.loc[f"SALS - {b}"] if f"SALS - {b}" in q.index else None]]
    for g, n in GN.items():
        z = d[d.group == g]
        for i, v in enumerate(z.value.unique()):
            q = z[z.value == v].set_index("method"); rows.append([n if i == 0 else "", f"{float(v):g}", *[f(q.LER[m]) if m in q.index else "--" for m in H], *dc(q)])
        rows.append(r"\addlinespace")
    z = d[d.group == "fixed array"]
    for r in z.itertuples(): rows.append(f"Fixed array, tilt {float(r.value):.0f}\\textdegree & & \\multicolumn{{6}}{{c}}{{{f(r.LER)} (no tracking)}} & -- & --\\\\")
    for g, n in (("preprocessing: 2001-2014", "2001--2014 (main)"), ("preprocessing: 2001-2019", "2001--2019")):
        q = d[d.group == g].set_index("method"); rows.append(["Crop calibration", n, *[f(q.LER[m]) if m in q.index else "--" for m in H], *dc(q)])
    put("s_settings", "Sensitivity of the LER to the floor, canopy cooling, forecast errors, rotation limit, rotation rate, layout, the minimum open-field yield of a season, and the seasons used to calibrate the crop to the calendar. The controllers are not trained again. All held-out pairs; 95\\% block-bootstrap intervals.", "tab:s-settings", "llcccccccc", [r" & & \multicolumn{6}{c}{LER} & \multicolumn{2}{c}{SALS minus}", r"\cmidrule(lr){3-8}\cmidrule(lr){9-10}", "Setting & Value & Standard tracking & Light-budget & Phenology & CMA-ES & Crop-specific & SALS & CMA-ES schedule & Crop-specific window"], rows, size=r"\scriptsize", pos="p")


@table
def s_ablation():
    d = rd("rev_settings"); z = d[d.group.str.startswith("ablation")]; put("s_ablation", "Ablation of SALS (split 0, one training seed).", "tab:s-ablation", "lccccc", r"Network & GCR & $e$ & Retention & Pairs at floor (\%) & LER", [[r.value.capitalize(), f(r.GCR), f(r.e), f(r.retention), f(r.pairs_ok, 0), f(r.LER)] for r in z.itertuples()])


@table
def s_resolution():
    d = rd("rev_resolution"); rows = []
    for s in d.source.unique():
        rows.append(sub("Every density simulated" if s == "simulated" else "Interpolated from densities 0.025 apart", 10))
        for st in d[d.source == s].step.unique():
            q = d[(d.source == s) & (d.step == st)].set_index(["a", "b"]); x, w, y = q.loc[("SALS", "CMA-ES schedule")], q.loc[("SALS", CW)], q.loc[("CMA-ES schedule", "Phenology rule")]
            rows.append([f"{st:g}", f(x.LER_a), f(w.LER_b), f(x.LER_b), f(y.LER_b), f(x.GCR_b), f(x.retention_b), *[f"{f(v['diff'], 4, True)} ({ci(v, d=4)})" for v in (x, w)], f"{f(y['diff'], 4, True)} ({ci(y, d=4)})"])
    put("s_resolution", "Effect of the step of the density grid. GCR and retention are those of the CMA-ES schedule.", "tab:s-resolution", "lccccccccc", [r" & \multicolumn{4}{c}{LER} & & & \multicolumn{3}{c}{Difference in LER (95\% interval)}", r"\cmidrule(lr){2-5}\cmidrule(lr){8-10}", r"Step & SALS & Crop-specific & CMA-ES & Phenology & GCR & Retention & SALS $-$ CMA-ES & SALS $-$ crop-specific & CMA-ES $-$ phenology"], rows, size=r"\scriptsize")


@table
def s_groups():
    d = rd("rev_groups"); rows = []
    for by in ("crop", "region"):
        rows.append(sub("By crop" if by == "crop" else "By region", 8)); z = d[d.by == by]
        for g in z.group.unique(): q = z[z.group == g].set_index("method"); x = q.loc["CMA-ES schedule"]; rows.append([g.capitalize() if by == "crop" else g.replace("&", r"\&"), int(x.pairs), f(x.GCR), f(x.E, 0), f"{f(x.r)} ({f(x.r_lo)}--{f(x.r_hi)})", f(x.r_prod), f(x.pairs_ok, 0), " / ".join(f(q.LER[m]) for m in FOUR[:3] + ["Crop-specific window", "SALS"])])
    put("s_groups", "Crops and regions: CMA-ES schedule at the designed density, and LER of standard tracking / phenology rule / CMA-ES schedule / crop-specific window / SALS. Retention with its 95\\% block-bootstrap interval; production-weighted retention: sum of yields over sum of open-field yields.", "tab:s-groups", "lccccccc", r"Group & Pairs & GCR & $E$ & Retention & Production-weighted & Pairs at floor (\%) & LER", rows, size=r"\scriptsize")


@table
def s_failures():
    d = rd("rev_failures"); rows = [[SC[s] if i == 0 else "", r.crop.capitalize(), int(r.seasons), *r.iloc[3:7], int(r.test_below_02), int(r.pairs_all_left_out)] for s in SC for i, r in enumerate(d[d.scenario == s].iloc)]
    put("s_failures", "Seasons (2001--2019) of the held-out pairs with a low open-field yield. Test: seasons 2015--2019 left out of retention; pairs: pairs without any test season left.", "tab:s-failures", "llccccccc", [r" & & & \multicolumn{4}{c}{Open-field yield below (t\,ha$^{-1}$)} & Test seasons & Pairs", r"\cmidrule(lr){4-7}", "Climate & Crop & Seasons & 0.05 & 0.1 & 0.2 & 0.5 & left out & without season"], [[c if isinstance(c, str) else int(c) for c in r] for r in rows])


@table
def s_cost():
    d = rd("rev_cost"); b = rd("rev_breakeven").set_index("quantity"); rows = [[r.method, f(r.E, 0), f(r.capex, 1), f(r.crop_loss, 2), *[f(r[k], 1) for k in ("net60", "net90", "net120")], f(r.breakeven, 1) + (f" ({f(b.lo[r.method], 1)}--{f(b.hi[r.method], 1)})" if r.method in b.index else "")] for r in d.iloc]
    put("s_cost", "Illustrative economics (kUSD\\,ha$^{-1}$\\,yr$^{-1}$): annualised capital and operating cost, loss of crop revenue, net value relative to the open field at three electricity prices, and break-even price (USD\\,MWh$^{-1}$; 95\\% interval from the bootstrap over blocks, which covers the sampling of pairs only).", "tab:s-cost", "lccccccc", [r" & & & & \multicolumn{3}{c}{Net value at (USD\,MWh$^{-1}$)} & ", r"\cmidrule(lr){5-7}", "Option & $E$ & Capital & Crop loss & 60 & 90 & 120 & Break-even price"], rows)


@table
def s_costsens():
    d = rd("rev_cost_sens"); put("s_costsens", "Sensitivity of the net value (kUSD\\,ha$^{-1}$\\,yr$^{-1}$, 90 USD\\,MWh$^{-1}$ unless stated) to single cost parameters.", "tab:s-costsens", "llccccccc", "Parameter & Value & Standard tracking & Phenology rule & CMA-ES schedule & Crop-specific window & SALS & Conventional plant & Plant break-even", [[r.parameter, "" if pd.isna(r.value) else f"{r.value:g}", *[f(r[m], 1) for m in FIVE], f(r.plant, 1), f(r.plant_breakeven, 1)] for r in d.iloc])


@table
def s_pvbias():
    d = rd("rev_pvbias"); C = ["main analysis", "corrected", "squared"]; q = d.set_index(["quantity", "correction"]); put("s_pvbias", "LER with the electricity of arrays and reference plant corrected by the ratio of the pvlib to the simulated irradiance, and by its square.", "tab:s-pvbias", "lccc", "Quantity & Main analysis & Corrected & Squared ratio", [[n.replace(" - ", " $-$ "), *[f(q.value[(n, c)]) if pd.isna(q.lo[(n, c)]) else f"{f(q.value[(n, c)], 4, True)} ({ci(q.loc[(n, c)], 'lo', 'hi', 4)})" for c in C]] for n in d.quantity.unique()])


@table
def s_warming():
    d = rd("rev_warming"); z = d[d.method == "CMA-ES schedule"].set_index(["crop", "scenario"]); S = list(SC); put("s_warming", "Open-field yield (t\\,ha$^{-1}$; change from the baseline climate in brackets) and yield under the arrays with the CMA-ES schedule relative to the open field of the same climate.", "tab:s-warming", "l" + "c" * 8, [r" & \multicolumn{4}{c}{Open-field yield} & \multicolumn{4}{c}{Retention}", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", "Crop" + (" & " + " & ".join(SC.values())) * 2], [[c.capitalize(), *[f(z.open[(c, s)], 2) + ("" if s == "baseline" else f" ({f(z.open_change[(c, s)], 0, True)}\\%)") for s in S], *[f(z.retention[(c, s)]) for s in S]] for c in ("wheat", "rice", "maize", "soybean", "potato")], size=r"\scriptsize")


@table
def s_mlcurves():
    L = rd("shade_ml_curves").set_index(["ctype", "s"]); CT = {"wheat": "C3 cereals", "rice": "C3 cereals", "maize": "maize", "soybean": "grain legumes", "potato": "tubers/root crops"}; rows = []
    E = pd.concat([rd(f"spread_E2_m{m}").assign(m=m) for m in range(12)]); low = {str(k).lower(): k for k in L.index.get_level_values(0).unique()}
    for c in CT:
        for q in (0.2, 0.4):
            l = L.loc[(low[CT[c].lower()], q)]; v = np.array([np.interp(q, z.shading, z.rel_yield) for _, z in E[E.crop == c].sort_values("shading").groupby("m")]); rows.append([c.capitalize() if q == 0.2 else "", f"{q * 100:.0f}", f"{f(l['median'], 2)} ({f(l.lo, 2)}--{f(l.hi, 2)})", f"{f(v.mean(), 2)} ({f(v.min(), 2)}--{f(v.max(), 2)})", f(1 - q, 2)])
    put("s_mlcurves", "Relative yield at 20 and 40\\% shade: curve learned from the meta-analysis (median and 80\\% bootstrap interval over studies; rice: curve of C3 cereals) and season simulations with ensemble E2 (mean and range of the 12 members; standard tracking, rainfed crops).", "tab:s-mlcurves", "lcccc", r"Crop & Shade (\%) & Learned curve & Simulator, E2 & Proportional loss", rows)


@table
def s_scale():
    d = rd("rev_scale"); put("s_scale", "Electricity and module capacity if 5\\% of the physical area of each crop were equipped at the densities designed for the floor, and the share of the crops in the electricity.", "tab:s-scale", "llccccccc", [r" & & & & \multicolumn{5}{c}{Share of electricity (\%)}", r"\cmidrule(lr){5-9}", r"Climate & Controller & PWh\,yr$^{-1}$ & TWp & Wheat & Rice & Maize & Soybean & Potato"], [[SC[r.scenario] if r.method == "Standard tracking" else "", r.method, f(r.PWh, 1), f(r.TWp, 1), *[f(r[f"share_{c}"], 0) for c in ("wheat", "rice", "maize", "soybean", "potato")]] for k in SC for m in ("Standard tracking", "CMA-ES schedule", CW, "SALS") for r in d[(d.scenario == k) & (d.method == m)].iloc])


@table
def s_tuned():
    rows = []
    for sp in range(3):
        b = f"{RES}/ramp_tuning{'' if sp == 0 else f'_split{sp}'}_s"; w = rd("phenology_tuning" + ("" if sp == 0 else f"_split{sp}")); w = w.loc[w.e_at_floor.idxmax()]; rows.append([sp, "Tuned window", f(w.a, 3), f(w.b, 3), "--", "--", "1", f(w.e_at_floor, 4)]); best = max(range(1, 4), key=lambda s: json.load(open(f"{b}{s}.json"))["e_at_floor"])
        for s in (1, 2, 3): j = json.load(open(f"{b}{s}.json")); rows.append(["", f"CMA-ES run {s}" + (" (used)" if s == best else ""), *[f(v, 3) for v in j["params"]], f(j["e_at_floor"], 4)])
        j = json.load(open(f"{RES}/crop_window_split{sp}.json")); rows += [["", f"Crop-specific window, {c}", f(j["a"][i], 3), f(j["b"][i], 3), "--", "--", "1", f(j["e_at_floor"][i], 4)] for i, c in enumerate(("wheat", "rice", "maize", "soybean", "potato"))]
        j = json.load(open(f"{RES}/budget_tuning_split{sp}.json")); rows.append(["", "Light-budget rule: targets " + ", ".join(f"{t:g}" for t in j["target"]), f(j["window"][0], 3), f(j["window"][1], 3), *["--"] * 4])
        j = json.load(open(f"{RES}/cumulative_tuning_split{sp}.json")); rows.append(["", "With memory: targets " + ", ".join(f"{t:g}" for t in j["target"]) + r"; $\lambda$ " + ", ".join(f"{t:g}" for t in j["lam"]), f(j["window"][0], 3), f(j["window"][1], 3), *["--"] * 4])
    put("s_tuned", "Tuned schedules by split. Start and end as shares of the thermal requirement; $e$ at the floor is the objective on the training seasons; it is not comparable between rules, because their samples of training seasons differ (500, 300 and 200 for each crop). Light-budget targets (MJ\\,m$^{-2}$\\,d$^{-1}$) in the order wheat, rice, maize, soybean, potato.", "tab:s-tuned", "llcccccc", "Split & Rule & Start & End & Ramp in & Ramp out & Level & $e$ at the floor", rows)


@table
def r_tracker():
    m = rd("tracker_metrics").set_index("predictor"); d = rd("tracker_decision"); d = d[np.isclose(d.threshold, 0.9)].set_index("predictor"); N = {"proportional": "Proportional loss", "conservative": "Simulator, main response", "calibrated": "Simulator, calibrated", "E2_mean": "Ensemble E2, mean", "E3_mean": "Ensemble E3, mean"}
    rows = [[n, f(m.RMSE[k]), f"{f(m.boot_RMSE_lo[k])}--{f(m.boot_RMSE_hi[k])}", f(m.MAE[k]), f(m.bias[k], 3, True), f(m.tw_RMSE[k]), int(d.n_pred_safe[k]), int(d.tp[k]), int(d.fp[k]), f(d.balanced_accuracy[k], 2)] for k, n in N.items()]
    put("r_tracker", f"Skill against 20 measurements of relative yield under solar trackers. Interval: bootstrap over trials. Trial-weighted: each trial has the same weight. The last columns treat the comparison as the decision `retention of at least 0.9'; {int(d.n_obs_safe.iloc[0])} of the 20 measurements meet it.", "tab:r-tracker", "lccccccccc", [r" & \multicolumn{5}{c}{Prediction error} & \multicolumn{4}{c}{Decision at 0.90}", r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}", r"Predictor & RMSE & 95\% interval & MAE & Bias & RMSE, trial-weighted & Predicted safe & Correct & Wrong & Balanced accuracy"], rows)


@table
def s_decision():
    d = rd("tracker_decision"); N = {"proportional": "Proportional loss", "conservative": "Simulator, main response", "calibrated": "Simulator, calibrated", "E2_mean": "Ensemble E2, mean", "E3_mean": "Ensemble E3, mean"}; rows = []
    for t in (.80, .85, .90, .95):
        z = d[np.isclose(d.threshold, t)].set_index("predictor"); rows.append(sub(f"Threshold {t:.2f}: {int(z.n_obs_safe.iloc[0])} of 20 measurements at or above it", 9)); rows += [[n, *[int(z[c][k]) for c in ("tp", "fp", "fn", "tn")], *[f(z[c][k], 2) for c in ("false_safe_share", "sensitivity", "specificity", "balanced_accuracy")]] for k, n in N.items()]
    put("s_decision", "Classification of the 20 measurements as at or above a threshold of retention. `Predicted above': the model gives at least the threshold. False-safe share: measured below among those predicted above (--: none predicted above).", "tab:s-decision", "lcccccccc", [r" & \multicolumn{2}{c}{Predicted above} & \multicolumn{2}{c}{Predicted below} & & & & ", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", "Predictor & Measured above & Measured below & Measured above & Measured below & False-safe share & Sensitivity & Specificity & Balanced accuracy"], rows)


@table
def r_replication():
    d = rd("rev_replication"); c = rd("rev_replication_contrasts"); rows = []; S = ("2015-2019", "2020-2024"); g = d.set_index(["seasons", "method"])
    for m in FIVE: rows.append([m, *[(f"{f(g.seasons_ok[(s, m)], 0)} / {f(g.pairs_ok[(s, m)], 0)}" if k == "ok" else f(g[k][(s, m)], n)) for s in S for k, n in (("E", 0), ("retention", 3), ("ok", 0), ("LER", 3))]])
    rows.append(r"\midrule")
    for a, b in (("SALS", CW), ("SALS", "CMA-ES schedule"), (CW, "CMA-ES schedule"), ("CMA-ES schedule", "Phenology rule"), ("Phenology rule", "Standard tracking")):
        q = c[(c.a == a) & (c.b == b)].set_index("seasons"); rows.append(f"{a} $-$ {b if b[1] == 'M' else b.lower()} & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{f(q['diff'][s], 4, True)} ({ci(q.loc[s], d=4)})}}" for s in S) + r"\\")
    n = d.groupby("seasons").pairs.max(); put("r_replication", f"Out-of-time replication with networks, schedules and densities frozen. Test seasons 2015--2019 ({int(n[S[0]])} pairs) and new seasons 2020--2024 ({int(n[S[1]])} pairs). $E$: electricity (MWh\\,ha$^{{-1}}$\\,yr$^{{-1}}$). At floor: share of seasons and of pairs (\\%). Lower part: differences in LER with 95\\% block-bootstrap intervals.", "tab:r-replication", "lcccccccc", [r" & \multicolumn{4}{c}{2015--2019} & \multicolumn{4}{c}{2020--2024}", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", r"Controller & $E$ & Retention & At floor & LER & $E$ & Retention & At floor & LER"], rows)


@table
def r_crops():
    d = rd("rev_replication_crops"); P = [(b, s) for b in (CW, "CMA-ES schedule") for s in ("2015-2019", "2020-2024")]; g = d[d.a == "SALS"].set_index(["b", "seasons", "crop"])
    rows = [[c.capitalize(), *[f"{f(q['diff'], 3, True)} ({ci(q)})" for b, s in P for q in [g.loc[(b, s, c)]]]] for c in ("wheat", "rice", "maize", "soybean", "potato")]
    put("r_crops", "Differences in LER between SALS and the two optimised schedules by crop, in the test seasons and in the replication seasons (95\\% block-bootstrap intervals; descriptive).", "tab:r-crops", "lcccc", [r" & \multicolumn{2}{c}{SALS minus crop-specific window} & \multicolumn{2}{c}{SALS minus CMA-ES schedule}", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", "Crop & 2015--2019 & 2020--2024 & 2015--2019 & 2020--2024"], rows)


HOW = {"designed": "Designed, true response", "designed, matched pairs": "\\quad only comparable pairs", "matched": "Matched retention", "density of the main response": "Designed, main response", "same array": "One array for both"}


@table
def r_protocols():
    d = rd("rev_protocols"); mg = rd("rev_protocols_margins").set_index(["b", "how", "margin"]).equivalent; rows = []
    for b in (CW, "CMA-ES schedule"):
        rows.append(sub(f"SALS minus {b if b[1] == 'M' else b.lower()}", 10))
        for h, n in HOW.items():
            z = d[(d.b == b) & (d.how == h)]; e = z[z.kind.isin(["E2", "E3"])]["diff"]; o = z[z.kind.isin(["fixed", "window"])]["diff"]; p = (int(z.pairs.min()), int(z.pairs.max())); rows.append([n, f"{p[0]}" if p[0] == p[1] else f"{p[0]}--{p[1]}", f"{f(e.mean(), 3, True)} ({f(e.min(), 3, True)} to {f(e.max(), 3, True)})", f"{f(o.mean(), 3, True)} ({f(o.min(), 3, True)} to {f(o.max(), 3, True)})", int((z.lo95 > 0).sum()), int((z.hi95 < 0).sum()), *[int(mg[(b, h, m)]) for m in (.0025, .005, .01, .02)]])
    put("r_protocols", "SALS against the two optimised schedules under all 32 shade responses, for five ways of setting the density (designed under the true or the main response, matched retention of 0.90, or the density of the simple schedule for both). Mean (smallest to largest) difference in LER over the 24 ensemble members and the 8 other responses; number of responses for which the 95\\% interval lies above or below zero, and for which the two are equivalent for four margins $\\delta$. Comparable pairs: those whose retention crosses 0.90 within the range of densities for both controllers.", "tab:r-protocols", "lccccccccc", [r" & & \multicolumn{2}{c}{Difference in LER} & \multicolumn{2}{c}{Interval} & \multicolumn{4}{c}{Equivalent for $\delta$}", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-10}", "Density & Pairs & 24 members & 8 others & Above 0 & Below 0 & 0.0025 & 0.005 & 0.01 & 0.02"], rows)


@table
def s_protocols():
    d = rd("rev_protocols"); d = d[d.b == CW]; x = rd("rev_protocols_excluded"); x = x[x.b == CW]; rows = []; H = ["designed", "designed, matched pairs", "matched", "same array"]
    for k, t in (("fixed", "Fixed responses"), ("window", "Critical period"), ("E2", "Ensemble E2"), ("E3", "Ensemble E3")):
        rows.append(sub(t, 8))
        for r in d[d.kind == k].response.unique():
            z = d[(d.kind == k) & (d.response == r)].set_index("how"); e = x[(x.kind == k) & (x.response == r)].set_index("group"); q = lambda h: f"{f(z['diff'][h], 3, True)} ({ci(z.loc[h], 'lo90', 'hi90')})" + (r"$^{\ast}$" if z.equivalent[h] else "")
            rows.append([RN.get(r, r.replace("-0", "--0").replace("window ", "period ").capitalize()), *[q(h) for h in H], int(e.pairs["comparable"]), f(e.at_max["excluded"], 0), f"{f(e.g['comparable'], 2)} / {f(e.g['excluded'], 2)}"])
    put("s_protocols", "SALS minus crop-specific window in LER under each of the 32 responses, with 90\\% block-bootstrap intervals ($^{\\ast}$: equivalent for a margin of 0.01). Comparable: pairs whose retention crosses 0.90 within the range of densities for both controllers; the others mostly reach the largest density of 0.50 before the yield falls to the floor. Coverage: mean designed density of the schedule at the comparable / the excluded pairs.", "tab:s-protocols", "lccccccc", [r" & \multicolumn{4}{c}{Difference in LER} & \multicolumn{3}{c}{Pairs}", r"\cmidrule(lr){2-5}\cmidrule(lr){6-8}", r"Response & Designed & Designed, comparable pairs & Matched retention & One array & Comparable & Excluded at 0.50 (\%) & Coverage"], rows, size=r"\scriptsize", pos="p")


@table
def r_samearray():
    d = rd("rev_same_array"); S = ("2015-2019", "2020-2024"); g = d.set_index(["seasons", "metric"]); rows = []
    for s in S:
      rows.append(sub({"2015-2019": "Test seasons 2015--2019", "2020-2024": "Replication seasons 2020--2024"}[s], 4))
      for m, n, k, u in (("LER", "LER", 3, ""), ("electricity", r"Electricity (MWh\,ha$^{-1}$\,yr$^{-1}$)", 0, ""), ("retention", "Mean retention", 3, ""), ("seasons at the floor", r"Seasons with $r\ge0.90$ (\%)", 1, ""), ("pairs at the floor", r"Pairs with mean $r\ge0.90$ (\%)", 1, ""), ("seasons below 0.80", r"Seasons with $r<0.80$ (\%)", 1, ""), ("mean shortfall when missed", "Mean shortfall of missed seasons", 3, ""), ("mean of the worst 10 % of seasons", r"Mean $r$ of the worst 10\% of seasons", 3, "")):
          kd = 1 if m == "electricity" else 4 if k == 3 else k; rows.append([n, *[c for q in [g.loc[(s, m)]] for c in (f(q.window, k), f(q.sals, k), f"{f(q['diff'], kd, True)} ({ci(q, d=kd)})")]])
      for m, n in (("seasons: window keeps the floor, SALS misses it", r"Seasons: window $\ge0.90$, SALS $<0.90$ (\%)"), ("seasons: window misses the floor, SALS keeps it", r"Seasons: window $<0.90$, SALS $\ge0.90$ (\%)"), ("pairs: window keeps the floor, SALS misses it", r"Pairs: window $\ge0.90$, SALS $<0.90$ (\%)"), ("pairs: window misses the floor, SALS keeps it", r"Pairs: window $<0.90$, SALS $\ge0.90$ (\%)")):
          rows.append([n, *[c for q in [g.loc[(s, m)]] for c in ("--", "--", f"{f(q['diff'], 1)} ({ci(q, d=1, s=False)})")]])
    put("r_samearray", "The crop-specific window and SALS on the same array (density designed for the window from 2001--2014), main response. Differences with 95\\% block-bootstrap intervals; last four rows of each part: shares of seasons and pairs that change sides when the window is replaced by SALS (mean over the training seeds).", "tab:r-samearray", "lccc", "Metric & Crop-specific window & SALS & Difference or share (95\\% interval)", rows)


@table
def s_samearray():
    d = rd("rev_same_array_responses").set_index("response"); K = [("d_ler", 4), ("d_e", 4), ("d_r", 4), ("d_s", 1), ("lost", 1), ("won", 1), ("d_p", 1), ("plost", 1), ("pwon", 1)]; rows = []; sg = lambda k: k.startswith("d_")
    for r in [x for x in d.index if "member" not in x]: rows.append([RN.get(r, r.replace("-0", "--0").replace("window ", "period ").capitalize()), *[f(d[k][r], n, sg(k)) for k, n in K]])
    for e in ("E2", "E3"): z = d[d.index.str.startswith(e)]; rows.append([f"Members of {e}: mean", *[f(z[k].mean(), n, sg(k)) for k, n in K]]); rows.append(["\\quad smallest to largest", *[f"{f(z[k].min(), n, sg(k))} to {f(z[k].max(), n, sg(k))}" for k, n in K]])
    put("s_samearray", "SALS minus the crop-specific window on the same array under the 32 responses, 2015--2019. Seasons and pairs: change in the share with a retention of at least 0.90 (percentage points), and shares that fall below it (lost) and rise to it (won) when the window is replaced by SALS. Relative electricity does not depend on the response.", "tab:s-samearray", "lccccccccc", [r" & \multicolumn{3}{c}{Difference} & \multicolumn{3}{c}{Seasons} & \multicolumn{3}{c}{Pairs}", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}", "Response & LER & $e$ & $r$ & Change & Lost & Won & Change & Lost & Won"], rows, size=r"\scriptsize")


@table
def s_designwindow():
    a, b, c = rd("rev_design_E2"), rd("rev_design_window"), rd("rev_conformal"); c = c[(~c.envelope) & (c.unit == "pair")]; rows = []; cells = lambda q: [f"{f(q.compliance, 0)} ({f(q.c_lo, 0)}--{f(q.c_hi, 0)})", f(q.LER)]; K = ("held-out member", "fixed response")
    g = lambda t, k, r: t[(t.kind == k) & (t.rule == r)].iloc[0]
    for r in ("0.900", "0.920", "0.940", "0.960", "0.980", "response known"): rows.append([rule_name(r), *[x for k in K for t in (a, b) for x in cells(g(t, k, r))]])
    for al in (90, 85, 80): rows.append([f"Conformal margin, target {al}\\%", *[x for k in K for q in (c[np.isclose(c.alpha, 1 - al / 100) & (c.kind == k)].iloc[0], g(b, k, f"conformal {al}")) for x in cells(q)]])
    put("s_designwindow", "The design rules with the crop-specific window instead of the CMA-ES schedule (belief: ensemble E2). Share of held-out pairs whose mean test retention is at least 0.9 (95\\% block-bootstrap interval) and LER.", "tab:s-designwindow", "lcccccccc", [r" & \multicolumn{4}{c}{Truth: member of E2} & \multicolumn{4}{c}{Truth: fixed response}", r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}", r" & \multicolumn{2}{c}{CMA-ES schedule} & \multicolumn{2}{c}{Crop-specific} & \multicolumn{2}{c}{CMA-ES schedule} & \multicolumn{2}{c}{Crop-specific}", r"Design rule & At floor (\%) & LER & At floor (\%) & LER & At floor (\%) & LER & At floor (\%) & LER"], rows, size=r"\scriptsize")


@table
def r_severity():
    rows = []
    for lab, n in (("Test seasons 2015--2019", "rev_severity"), ("Replication seasons 2020--2024", "rev_severity_recent")):
        d = rd(n).set_index("method"); rows += [sub(lab, 9)] + [[m, *[f(d[c][m], 1) for c in ("below_90", "below_80", "below_70")], *[f(d[c][m]) for c in ("p5", "shortfall_if_missed", "worst10")], *[f(d[c][m], 1) for c in ("pairs_below_85", "pairs_below_80")]] for m in FIVE]
    put("r_severity", "How far the yield falls below the floor at the designed densities. Shares of seasons and of pairs (mean over the five seasons) with a retention below a level; 5th percentile of the retention of a season; mean shortfall below 0.90 in the seasons that miss it; mean retention of the worst 10\\% of seasons. Every pair has the same weight.", "tab:r-severity", "lcccccccc", [r" & \multicolumn{3}{c}{Seasons below (\%)} & 5th & Mean & Worst & \multicolumn{2}{c}{Pairs below (\%)}", r"\cmidrule(lr){2-4}\cmidrule(lr){8-9}", r"Controller & 0.90 & 0.80 & 0.70 & percentile & shortfall & 10\% & 0.85 & 0.80"], rows)


@table
def s_costpaired():
    d = rd("rev_cost_paired"); rows = [[f"{r.a} $-$ {r.b if r.b[1] == 'M' else r.b.lower()}" if i % 3 == 0 else "", int(r.price), f"{f(r['diff'], 0, True)} ({ci(r, 'lo', 'hi', 0)})", f(r.share_positive, 0), f(r.dE, 1, True) if i % 3 == 0 else "", f(r.dg, 4, True) if i % 3 == 0 else ""] for i, r in enumerate(d.iloc)]
    put("s_costpaired", "Paired differences in net value (USD\\,ha$^{-1}$\\,yr$^{-1}$) between controllers at three electricity prices, with 95\\% block-bootstrap intervals (sampling of pairs only). For SALS a positive difference is the largest extra annual cost of sensing, computing and maintenance at which it would still earn as much as the schedule.", "tab:s-costpaired", "lccccc", r"Contrast & Price (USD\,MWh$^{-1}$) & Difference in net value & Pairs with a gain (\%) & Difference in $E$ & Difference in GCR", rows)


@table
def s_belief():
    rows = []
    for e in ("E2", "E3"):
        a, b, c = rd(f"rev_design_{e}"), rd(f"rev_design_parameter_{e}"), rd(f"rev_design_belief_{e}").iloc[0]
        for k, t in (("held-out member", f"Truth: member of {e}"), ("fixed response", f"Truth: fixed response, belief {e}")):
            rows.append(sub(t, 5)); x, y = (z[z.kind == k].set_index("rule") for z in (a, b)); rows += [[rule_name(f"{float(r):.3f}").replace("Mean response, floor", "Floor").replace("Margin: floor", "Floor"), f(x.compliance[i], 1), f(x.LER[i]), f(y.compliance[r], 1), f(y.LER[r])] for i, r in zip([i for i in x.index if i != "response known"], y.index)]
    put("s_belief", "Two ways of designing for the mean of an ensemble with the CMA-ES schedule: with the mean of the retention predicted by the members (used in the main text) and with the retention predicted for the mean parameters.", "tab:s-belief", "lcccc", [r" & \multicolumn{2}{c}{Mean of the predictions} & \multicolumn{2}{c}{Mean parameters}", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Design floor & At floor (\%) & LER & At floor (\%) & LER"], rows)


@table
def r_deploy():
    d = rd("rev_deployment"); rows = []; first = None
    for (t, c, g), z in d.groupby(["trial", "crop", "gcr"], sort=False):
        q = z.groupby("controller")[["measured", "measured_shade", "retention", "E", "shade", "sharing_days", "switches", "travel_day", "largest_hourly"]].mean()
        for i, m in enumerate(["Standard tracking", "CMA-ES schedule", CW, "SALS"]): r = q.loc[m]; rows.append([f"{c.capitalize()}, GCR {g:.2f}" if i == 0 else "", m, f"{f(r.measured, 2)} ({f(r.measured_shade, 2)})" if i == 0 else "--", f(r.retention, 2), f(r.shade, 2), f(r.E, 0), f(r.sharing_days, 0), f(r.travel_day, 0)])
    put("r_deploy", "Site-informed counterfactual simulations for trial sites with a reported ground coverage: means over the trial seasons. Only the first number column is measured (relative yield, with the reported shade in brackets); everything else is simulated with a single-axis tracker, also for the Italian plant, which has dual-axis trackers. Travel: mean rotation of the tracker per day over the year, during daylight.", "tab:r-deploy", "llcccccc", [r" & & Measured & \multicolumn{5}{c}{Simulated}", r"\cmidrule(lr){3-3}\cmidrule(lr){4-8}", r"Trial & Controller & Retention (shade) & Retention & Shade & $E$ (MWh\,ha$^{-1}$) & Days with $u>0.5$ & Travel (\textdegree\,d$^{-1}$)"], rows)


if __name__ == "__main__":
    for n in sys.argv[1:] or T:
        try: T[n](); print("ok  ", n)
        except FileNotFoundError as e: print("MISS", n, e.filename)
