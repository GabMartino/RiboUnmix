#!/usr/bin/env python3
"""Render Docs/RiboUnmix_recovery_vs_pooling_and_unity.html from the recovery tables.

Run from the repository root after analyses/analyze_ribounmix_recovery_vs_baselines.py:
  .venv/bin/python analyses/render_ribounmix_recovery_vs_baselines.py

Numbers come from Docs/assets/ribounmix_recovery_vs_baselines_20261109/. Hand-entered
content is limited to the claims quoted from the documents and the run-provenance counts in
PROVENANCE (read from execution records on 2026-11-09).
"""
from __future__ import annotations

import hashlib
import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "Docs/assets/ribounmix_recovery_vs_baselines_20261109"
TARGET = ROOT / "Docs/RiboUnmix_recovery_vs_pooling_and_unity.html"
PANELS = ["all_sixteen", "proposal1_end_motifs", "proposal2_variable_fragments", "proposal3_length_gc_pair", "proposal4_protocol_families"]
A16, P4 = "all_sixteen", "proposal4_protocol_families"
SHORT = {"all_sixteen": "All 16", "proposal1_end_motifs": "P1", "proposal2_variable_fragments": "P2",
         "proposal3_length_gc_pair": "P3", "proposal4_protocol_families": "P4"}
COL = {**SHORT, "all_sixteen": "All"}
LONG = {"all_sixteen": "All 16 libraries", "proposal1_end_motifs": "P1 · end motifs", "proposal2_variable_fragments": "P2 · variable fragments",
        "proposal3_length_gc_pair": "P3 · length & GC", "proposal4_protocol_families": "P4 · protocol families"}
LEVELS = {"balanced": [0.25, 2.0, 20.0], "mixed": [1.0, 2.0, 3.0]}
SCHEDULE = {1.0: "balanced", 2.0: "sparse-heavy", 3.0: "deep-heavy"}
MODEL = {"bal_fixed": "fixed α, predicted amplitude", "bal_v1amp": "learned α, v1 amplitude", "bal_dnso": "learned α + DNSO β=0.4",
         "mix_prod": "production-like", "mix_simple": "fixed α, equal weights", "imb_prod": "production-like",
         "imb_simple": "fixed α, score weights"}
DESIGN = {"bal": "Balanced depths", "mix": "Mixed depths", "imb": "Imbalanced replicas"}
REF = {"pool_equal": "Average pooling", "pool_score": "Weighted pooling", "unity": "γ=1"}
MINUS = "−"
# read from runs/*/execution_status.json (config_sha256 vs config.yaml) on 2026-11-09
PROVENANCE = dict(imb_d4_fits_rewritten=72, imb_d4_fits=96, imb_pool_rewritten=30, mix_pool_rewritten=30, imb_all16_retrained=18)

V = pd.read_csv(A / "cell_verdicts.csv"); V["sig"] = V.sig.astype(str)
RV = pd.read_csv(A / "regime_views.csv")
SH = pd.read_csv(A / "queue_share_breakeven.csv")
CAP = pd.read_csv(A / "captured_depth.csv")
DC = pd.read_csv(A / "depth_curves.csv")
CR = pd.read_csv(A / "depth_crossings.csv")
GR = pd.read_csv(A / "gene_driver_regression.csv")
GB = pd.read_csv(A / "gene_driver_bins.csv")
MU = pd.read_csv(A / "matched_gamma_vs_unity.csv"); MU["sig"] = MU.sig.astype(str)
PI = pd.read_csv(A / "panel_info.csv")
TG = pd.read_csv(A / "test_genes.csv")
CM_PATH = A / "computation_manifest.json"
CM = json.loads(CM_PATH.read_text())


# ---------------------------------------------------------------- formatting helpers
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def num(x, nd=3) -> str:
    return f"{x:.{nd}f}".replace("-", MINUS)


def sgn(x, nd=3) -> str:
    if abs(x) < 0.5 * 10 ** -nd:
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}".replace("-", MINUS)


def pct(x, nd=0) -> str:
    return f"{100 * x:.{nd}f}%"


def lvl(depth: float, design: str) -> str:
    if design == "mix":
        return f"{SCHEDULE[depth]} schedule"
    return {0.25: "E=0.25", 2.0: "E=2", 20.0: "E=20"}[depth]


def cellname(panel: str, depth: float, design: str = "bal") -> str:
    return f"{SHORT[panel]} @ {lvl(depth, design)}"


def verdict_row(model, ref, panel, depth, metric="pcc_L_K"):
    q = V[(V.model == model) & (V.ref == ref) & (V.panel == panel) & (V.depth == depth) & (V.metric == metric)]
    if len(q) != 1:
        raise KeyError((model, ref, panel, depth, metric, len(q)))
    return q.iloc[0]


def wtl(sub: pd.DataFrame) -> tuple[int, int, int]:
    return int((sub.sig == "+").sum()), int((sub.sig == "0").sum()), int((sub.sig == "-").sum())


def tt(title, value="", note="", rows=None) -> str:
    out = f' data-tt="1" data-title="{esc(title)}"'
    if rows is not None:
        return out + f' data-rows="{esc(json.dumps(rows))}"'
    return out + f' data-value="{esc(value)}" data-note="{esc(note)}"'


def td_delta(r, nd=3) -> str:
    note = f"95% CI [{sgn(r.lo, 4)}, {sgn(r.hi, 4)}]; model better in {pct(r.win)} of genes"
    if r.sig == "0":
        return f'<td class="num ns" title="{esc(note)}">{sgn(r.med_diff, nd)} <span class="nsmark">ns</span></td>'
    return f'<td class="num" title="{esc(note)}">{sgn(r.med_diff, nd)}</td>'


# ---------------------------------------------------------------- color: OKLab interpolation for the diverging scale
def _lin(c):
    c = c / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c):
    c = min(1.0, max(0.0, c))
    v = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return round(min(1.0, max(0.0, v)) * 255)


def _oklab(h):
    r, g, b = (_lin(int(h[i:i + 2], 16)) for i in (1, 3, 5))
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _hex(L, a, b):
    l, m, s = ((L + 0.3963377774 * a + 0.2158037573 * b) ** 3, (L - 0.1055613458 * a - 0.0638541728 * b) ** 3,
               (L - 0.0894841775 * a - 1.2914855480 * b) ** 3)
    return "#%02x%02x%02x" % (_gam(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
                              _gam(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
                              _gam(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s))


def mix(c1, c2, t):
    a, b = _oklab(c1), _oklab(c2)
    return _hex(*(x + (y - x) * t for x, y in zip(a, b)))


POLES = {"light": ("#256abf", "#e34948", "#e7e8e6"), "dark": ("#6da7ec", "#e66767", "#383835")}
VMAX = 0.03


def heat(v: float) -> str:
    out = []
    for mode, (pos, neg, mid) in POLES.items():
        t = max(-1.0, min(1.0, v / VMAX))
        out.append(mix(mid, pos if t > 0 else neg, abs(t)))
    return f"--hl:{out[0]};--hd:{out[1]}"


# ---------------------------------------------------------------- facts used in the prose
def facts() -> dict:
    f = {}
    k = V[V.metric == "pcc_L_K"]
    f["totals"] = {ref: wtl(k[k.ref == ref]) for ref in REF}
    f["n_cells"] = int(len(k[k.ref == "pool_equal"]))
    cr = CR[(CR.view == "all") & CR.model.isin(["bal_dnso", "bal_fixed", "bal_v1amp", "imb_prod", "imb_simple"])]
    f["cross_lo"], f["cross_hi"] = float(cr.crossing_captured_per_codon.min()), float(cr.crossing_captured_per_codon.max())
    crd = CR[(CR.view == "dilute") & CR.model.isin(["bal_dnso", "bal_fixed", "bal_v1amp", "imb_prod", "imb_simple"])]
    f["cross_dil_lo"], f["cross_dil_hi"] = float(crd.crossing_captured_per_codon.min()), float(crd.crossing_captured_per_codon.max())
    crm = CR[(CR.view == "moderate_traffic") & (CR.panel == A16) & CR.model.isin(["bal_dnso", "bal_fixed", "imb_prod"])]
    f["cross_mod_lo"], f["cross_mod_hi"] = float(crm.crossing_captured_per_codon.min()), float(crm.crossing_captured_per_codon.max())
    f["cross_a16"] = float(CR[(CR.view == "all") & (CR.model == "bal_dnso") & (CR.panel == A16)].crossing_captured_per_codon.iloc[0])
    capb = CAP[CAP.campaign == "nb_fixed"].set_index(["panel", "depth"]).captured_per_codon
    f["cap"] = capb
    f["cap_max"] = float(capb.max())
    # pooling, balanced DNSO arm
    for ref in ("pool_equal", "pool_score"):
        for d in (0.25, 2.0, 20.0):
            sub = k[(k.model == "bal_dnso") & (k.ref == ref) & (k.depth == d)]
            f[f"dnso_{ref}_{d}"] = (wtl(sub), float(sub.med_diff.min()), float(sub.med_diff.max()))
    # share of the E=0.25 margin over pooling that gamma=1 already has (fixed-alpha matched pair)
    share = []
    for p in PANELS:
        pool, uni = verdict_row("bal_fixed", "pool_equal", p, 0.25), verdict_row("bal_fixed", "unity", p, 0.25)
        share.append((uni.med_ref - pool.med_ref) / (pool.med_model - pool.med_ref))
    f["share_lo"], f["share_hi"] = min(share), max(share)
    # model and pooling medians by depth (DNSO arm, all 16)
    f["trend"] = {d: (verdict_row("bal_dnso", "pool_equal", A16, d).med_model, verdict_row("bal_dnso", "pool_equal", A16, d).med_ref)
                  for d in (0.25, 2.0, 20.0)}
    f["trend_p4"] = {d: (verdict_row("bal_dnso", "pool_equal", P4, d).med_model, verdict_row("bal_dnso", "pool_equal", P4, d).med_ref)
                     for d in (0.25, 2.0, 20.0)}
    # gamma=1 matched
    mu = MU[MU.metric == "pcc_L_K"].copy()
    mu["design"] = mu.campaign.map({"nb_fixed": "bal", "nb_learned": "bal", "composite": "bal", "mixed_depth": "mix", "replica_imbalance": "imb"})
    cur = mu[mu.campaign != "composite"]
    f["mu_a16_bal"] = wtl(cur[(cur.design == "bal") & (cur.panel == A16)])
    f["mu_a16_bal20"] = wtl(cur[(cur.design == "bal") & (cur.panel == A16) & (cur.depth == 20.0)])
    f["mu_a16_bal2"] = wtl(cur[(cur.design == "bal") & (cur.panel == A16) & (cur.depth == 2.0)])
    f["mu_mix"] = wtl(cur[cur.design == "mix"]) + (float(cur[cur.design == "mix"].med_diff.min()), float(cur[cur.design == "mix"].med_diff.max()))
    f["mu_p1"] = wtl(cur[(cur.design == "bal") & (cur.panel == "proposal1_end_motifs")])
    f["mu_p1_med"] = float(cur[(cur.design == "bal") & (cur.panel == "proposal1_end_motifs")].med_diff.median())
    f["mu_p23_med"] = float(cur[(cur.design == "bal") & cur.panel.isin(["proposal2_variable_fragments", "proposal3_length_gc_pair"])].med_diff.median())
    f["mu_bal_n"] = int(len(cur[cur.design == "bal"]))
    f["mu_bal"] = wtl(cur[cur.design == "bal"])
    g = GR[(GR.ref == "unity")]
    f["unity_r2_max"] = float(g.r2.max())
    # gene drivers (fixed-alpha arm, all 16, E=20)
    gb = GB[(GB.panel == A16) & (GB.depth == 20.0) & (GB.ref == "pool_equal")].set_index(["feature", "quintile"])
    f["gb"] = gb
    gp = GR[(GR.ref == "pool_equal") & (GR.depth >= 2.0)]
    f["r2_lo"], f["r2_hi"] = float(gp.r2.min()), float(gp.r2.max())
    f["coef"] = GR[(GR.ref == "pool_equal") & (GR.panel == A16)].set_index("depth")
    q = {}
    for feat, col in (("traffic_distortion", None), ("unpredictable_residual", "epi_std"), ("sequence_predictability", "pcc_K_seq_oracle"),
                      ("log_length", "n_codons")):
        values = (1 - TG.pcc_K_qbar) if feat == "traffic_distortion" else TG[col]
        q[feat] = np.quantile(values, [0.2, 0.4, 0.6, 0.8])
    f["q"] = q
    # regimes and gene mix
    rv = RV.set_index(["model", "ref", "panel", "depth", "view"])
    f["rv"] = rv
    imb = {view: rv.loc[("imb_prod", "pool_equal", A16, 20.0, view)] for view in ("dilute", "moderate_traffic", "high_queueing", "macro", "micro")}
    f["imb20"] = imb
    f["gemini_macro"] = (float(np.mean([imb[r].med_model for r in ("dilute", "moderate_traffic", "high_queueing")])),
                         float(np.mean([imb[r].med_ref for r in ("dilute", "moderate_traffic", "high_queueing")])))
    f["equal_weight_winrate"] = float(np.mean([imb[r].win for r in ("dilute", "moderate_traffic", "high_queueing")]))
    sh = SH[(SH.ref == "pool_equal")].set_index(["model", "panel", "depth"])
    f["sh"] = sh
    s20 = sh.loc[[(m, p, 20.0) for m in ("bal_dnso", "imb_prod") for p in PANELS]].f_star
    f["fstar20_lo"], f["fstar20_hi"] = float(s20.min()), float(s20.max())
    f["sim_share"] = float(SH.sim_share.iloc[0])
    # model's own traffic sensitivity (fixed-alpha arm, all 16, E=20)
    f["traffic_model"] = (float(gb.loc[("traffic_distortion", 1), "med_model"]), float(gb.loc[("traffic_distortion", 5), "med_model"]))
    f["traffic_pool"] = (float(gb.loc[("traffic_distortion", 1), "med_ref"]), float(gb.loc[("traffic_distortion", 5), "med_ref"]))
    # replica resilience like for like (fixed alpha, score weights, predicted amplitude)
    f["resil"] = [(verdict_row("imb_simple", "unity", A16, d).med_ref, verdict_row("bal_fixed", "unity", A16, d).med_ref)
                  for d in (0.25, 2.0, 20.0)]
    pi = PI.set_index(["panel", "depth"])
    f["pi"] = pi
    f["q_bal20"] = wtl(V[(V.model == "bal_dnso") & (V.ref == "pool_equal") & (V.depth == 20.0) & (V.metric == "pcc_L_qhat")])
    f["q_mix"] = wtl(V[(V.model == "mix_prod") & (V.ref == "pool_equal") & (V.metric == "pcc_L_qhat")])
    pos20 = s20[s20 > 0]
    f["fstar20_lo"], f["fstar20_hi"] = float(pos20.min()), float(pos20.max())
    f["fstar20_zero"] = [f"{DESIGN[m[:3]].lower()} {SHORT[p]}" for (m, p, d), v in s20.items() if v == 0]
    return f


F = facts()


# ---------------------------------------------------------------- the verdict table
def chip(kind: str, label: str) -> str:
    icon = {"good": "✓", "serious": "!", "crit": "✕", "warn": "?"}[kind]
    return f'<span class="chip"><span class="chip-icon chip-{kind}" aria-hidden="true">{icon}</span>{esc(label)}</span>'


def verdict_cell(model: str, ref: str, depth: float, design: str) -> str:
    sub = V[(V.model == model) & (V.ref == ref) & (V.depth == depth) & (V.metric == "pcc_L_K")]
    w, t, l = wtl(sub)
    kind = "good" if w == 5 else ("crit" if l >= 3 else ("serious" if l else "warn"))
    parts = [f"{w} better"] + ([f"{t} no difference"] if t else []) + ([f"{l} worse"] if l else [])
    rng = f"{sgn(sub.med_diff.min())} to {sgn(sub.med_diff.max())}"
    rows = [["none", COL[r.panel], sgn(r.med_diff) + ("" if r.sig != "0" else " (ns)")] for r in sub.sort_values("panel").itertuples()]
    title = f"{DESIGN[design]} · {MODEL[model]} vs {REF[ref]} · {lvl(depth, design)} · paired ΔK-PCC per panel"
    return (f'<td class="vcell" tabindex="0"{tt(title, rows=rows)}>{chip(kind, " · ".join(parts))}'
            f'<span class="vrange">{rng}</span></td>')


def verdict_table() -> str:
    body = []
    for design, model in (("bal", "bal_dnso"), ("mix", "mix_prod"), ("imb", "imb_prod")):
        levels = LEVELS["mixed" if design == "mix" else "balanced"]
        heads = "".join(f"<th scope='col'>{esc(lvl(d, design))}</th>" for d in levels)
        body.append(f"<tr class='group'><th scope='rowgroup'>{esc(DESIGN[design])} · {esc(MODEL[model])} arm</th>{heads}</tr>")
        for ref in REF:
            cells = "".join(verdict_cell(model, ref, d, design) for d in levels)
            body.append(f"<tr><th scope='row'>{esc(REF[ref])}</th>{cells}</tr>")
    return f"<table class='verdict'><tbody>{''.join(body)}</tbody></table>"


def all_arms_table() -> str:
    rows = []
    for model in MODEL:
        design = model.split("_")[0]
        levels = LEVELS["mixed" if design == "mix" else "balanced"]
        for ref in REF:
            cells = "".join(f"<td class='num'>{'/'.join(map(str, wtl(V[(V.model == model) & (V.ref == ref) & (V.depth == d) & (V.metric == 'pcc_L_K')])))}</td>"
                            for d in levels)
            rows.append(f"<tr><th scope='row'>{esc(DESIGN[design])} · {esc(MODEL[model])}</th><td>{esc(REF[ref])}</td>{cells}</tr>")
    return ("<table><thead><tr><th>Arm</th><th>Compared with</th><th class='num'>Level 1</th><th class='num'>Level 2</th>"
            f"<th class='num'>Level 3</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
            "<p class='caption'>Panels better / no difference / worse out of 5. Levels are E = 0.25, 2, 20 for balanced and imbalanced data "
            "and the balanced, sparse-heavy and deep-heavy schedules for mixed depths.</p>")


# ---------------------------------------------------------------- figure 1: K-PCC against captured depth
XLO, XHI = -1.1, 2.45


def xlog(v, left, width):
    return left + (math.log10(v) - XLO) / (XHI - XLO) * width


def depth_multiple(panel: str) -> str:
    left, width, top, bottom = 40.0, 192.0, 12.0, 160.0
    lo, hi = 0.2, 0.95

    def y(v):
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    out = []
    for tick in (0.2, 0.4, 0.6, 0.8):
        out.append(f'<line class="grid" x1="{left}" x2="{left + width}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        out.append(f'<text class="t-axis" x="{left - 6}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:.1f}</text>')
    for tick, label in ((0.1, "0.1"), (1, "1"), (10, "10"), (100, "100")):
        xv = xlog(tick, left, width)
        out.append(f'<line class="grid" x1="{xv:.1f}" x2="{xv:.1f}" y1="{top}" y2="{bottom}"/>')
        out.append(f'<text class="t-axis" x="{xv:.1f}" y="{bottom + 16}" text-anchor="middle">{label}</text>')
    cross = CR[(CR.model == "bal_dnso") & (CR.panel == panel) & (CR.view == "all")].crossing_captured_per_codon.iloc[0]
    if np.isfinite(cross):
        xc = xlog(cross, left, width)
        out.append(f'<line class="mark-rule" x1="{xc:.1f}" x2="{xc:.1f}" y1="{top}" y2="{bottom}"/>')
        out.append(f'<text class="t-note" x="{xc - 4:.1f}" y="{y(0.33):.1f}" text-anchor="end">pooling</text>')
        out.append(f'<text class="t-note" x="{xc - 4:.1f}" y="{y(0.24):.1f}" text-anchor="end">ahead ≥ {cross:.0f}</text>')
    series = []
    for key, label in (("s2", "Average pooling"), ("s3", "γ=1"), ("s1", "Model (DNSO)")):
        pts = []
        for d in (0.25, 2.0, 20.0):
            pool = verdict_row("bal_dnso", "pool_equal", panel, d)
            unity = verdict_row("bal_dnso", "unity", panel, d)
            val = {"s1": pool.med_model, "s2": pool.med_ref, "s3": unity.med_ref}[key]
            pts.append((xlog(F["cap"].loc[(panel, d)], left, width), y(val), val))
        series.append((key, label, pts))
        out.append(f'<polyline class="line line-{key}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _ in pts)}"/>')
        out.extend(f'<circle class="dot dot-{key}" cx="{a:.1f}" cy="{b:.1f}" r="4"/>' for a, b, _ in pts)
    for i, d in enumerate((0.25, 2.0, 20.0)):
        xv = xlog(F["cap"].loc[(panel, d)], left, width)
        rows = [[key, label, num(pts[i][2], 4)] for key, label, pts in series]
        out.append(f'<rect class="hit" x="{xv - 16:.1f}" y="{top - 6}" width="32" height="{bottom - top + 12}" tabindex="0"'
                   f'{tt(f"{LONG[panel]} · E={d:g} · {F["cap"].loc[(panel, d)]:.1f} captured reads per codon", rows=rows)}/>')
    return f'<svg class="chart" viewBox="0 0 240 186" role="img" aria-label="{esc(LONG[panel])}: median K-PCC against captured depth">{"".join(out)}</svg>'


def depth_table() -> str:
    body = []
    for p in PANELS:
        for d in (0.25, 2.0, 20.0):
            pool = verdict_row("bal_dnso", "pool_equal", p, d)
            unity = verdict_row("bal_dnso", "unity", p, d)
            score = verdict_row("bal_dnso", "pool_score", p, d)
            body.append(f"<tr><th scope='row'>{esc(cellname(p, d))}</th><td class='num'>{F['cap'].loc[(p, d)]:.2f}</td>"
                        f"<td class='num'>{num(pool.med_model, 4)}</td><td class='num'>{num(unity.med_ref, 4)}</td>"
                        f"<td class='num'>{num(pool.med_ref, 4)}</td><td class='num'>{num(score.med_ref, 4)}</td></tr>")
    return ("<table><thead><tr><th>Cell</th><th class='num'>Captured reads / codon</th><th class='num'>Model (DNSO)</th><th class='num'>γ=1</th>"
            f"<th class='num'>Average pooling</th><th class='num'>Weighted pooling</th></tr></thead><tbody>{''.join(body)}</tbody></table>")


def pool_delta_table() -> str:
    body = []
    for ref in ("pool_equal", "pool_score"):
        for d in (0.25, 2.0, 20.0):
            tds = "".join(td_delta(verdict_row("bal_dnso", ref, p, d)) for p in PANELS)
            body.append(f"<tr><th scope='row'>{esc(REF[ref])}</th><td class='num'>{d:g}</td>{tds}</tr>")
    head = "".join(f"<th class='num'>{SHORT[p]}</th>" for p in PANELS)
    return (f"<thead><tr><th>Compared with</th><th class='num'>E</th>{head}</tr></thead><tbody>{''.join(body)}</tbody>")


def metric_matrix() -> str:
    metrics = [("pcc_L_K", "Pearson with K"), ("spearman_L_K", "Spearman with K"), ("rmse_L_K", "RMSE to K"),
               ("local_peak_recall_L_K", "Peak recall (K)"), ("top10_site_recall_L_K", "Top-10% site recall (K)"),
               ("pcc_L_qhat", "Pearson with occupancy q̄")]
    body = []
    for model, design in (("bal_dnso", "bal"), ("mix_prod", "mix"), ("imb_prod", "imb")):
        levels = LEVELS["mixed" if design == "mix" else "balanced"]
        heads = "".join(f"<th class='num' scope='col'>{esc(lvl(d, design))}</th>" for d in levels)
        body.append(f"<tr class='group'><th scope='rowgroup'>{esc(DESIGN[design])} · vs average pooling</th>{heads}</tr>")
        for metric, label in metrics:
            tds = []
            for d in levels:
                w, t, l = wtl(V[(V.model == model) & (V.ref == "pool_equal") & (V.depth == d) & (V.metric == metric)])
                cls = "m-good" if w == 5 else ("m-bad" if l >= 3 else "m-mid")
                tds.append(f"<td class='num {cls}'>{w} · {t} · {l}</td>")
            body.append(f"<tr><th scope='row'>{esc(label)}</th>{''.join(tds)}</tr>")
    return f"<table class='compact matrix'><tbody>{''.join(body)}</tbody></table>"


# ---------------------------------------------------------------- figure 2: matched gamma vs gamma=1
UNITY_ROWS = [("nb_fixed", "predicted_gamma_score", "Score weights · τ=2"), ("nb_fixed", "predicted_gamma_equal", "Equal weights · τ=2"),
              ("nb_fixed", "predicted_gamma_score_tau1", "Score weights · τ=1"), ("nb_fixed", "predicted_gamma_score_tau3", "Score weights · τ=3"),
              ("nb_fixed", "normalized_gamma_equal", "v1 amplitude · equal"),
              ("nb_learned", "predicted_gamma_score", "Score weights · τ=2"), ("nb_learned", "predicted_gamma_equal", "Equal weights · τ=2"),
              ("nb_learned", "predicted_gamma_score_tau1", "Score weights · τ=1"), ("nb_learned", "predicted_gamma_score_tau3", "Score weights · τ=3"),
              ("nb_learned", "normalized_gamma_equal", "v1 amplitude · equal"),
              ("mixed_depth", "predicted_gamma_score", "Score weights · τ=2"), ("mixed_depth", "predicted_gamma_equal", "Equal weights · τ=2"),
              ("replica_imbalance", "predicted_gamma_score", "Score weights · τ=2")]
UNITY_GROUP = {"nb_fixed": "Balanced depths · NB only, fixed α", "nb_learned": "Balanced depths · NB only, learned α",
               "mixed_depth": "Mixed depths · fixed α", "replica_imbalance": "Imbalanced replicas · fixed α"}


def unity_heatmap() -> str:
    label_w, cw, ch, gap, gg = 196, 32, 20, 2, 12

    def x(j):
        return label_w + j * (cw + gap) + (j // 5) * gg

    out, y, last = [], 4, None
    mu = MU[MU.metric == "pcc_L_K"].set_index(["campaign", "arm", "panel", "depth"])
    for campaign, arm, label in UNITY_ROWS:
        design = "mix" if campaign == "mixed_depth" else "bal"
        levels = LEVELS["mixed" if design == "mix" else "balanced"]
        if campaign != last:
            y += 6 if last else 0
            out.append(f'<text class="t-camp" x="0" y="{y + 12}">{esc(UNITY_GROUP[campaign])}</text>')
            for g, d in enumerate(levels):
                x0, x1 = x(g * 5), x(g * 5 + 4) + cw
                out.append(f'<text class="t-group" x="{(x0 + x1) / 2:.1f}" y="{y + 12}" text-anchor="middle">{esc(lvl(d, design))}</text>')
            y += 18
            for j in range(15):
                out.append(f'<text class="t-axis" x="{x(j) + cw / 2:.1f}" y="{y + 10}" text-anchor="middle">{COL[PANELS[j % 5]]}</text>')
            y += 16
            last = campaign
        out.append(f'<text class="t-row" x="{label_w - 10}" y="{y + 14}" text-anchor="end">{esc(label)}</text>')
        for j in range(15):
            d, p = levels[j // 5], PANELS[j % 5]
            r = mu.loc[(campaign, arm, p, d)]
            note = f"95% CI [{sgn(r.lo, 4)}, {sgn(r.hi, 4)}] · γ better in {pct(r.win)} of genes"
            title = f"{UNITY_GROUP[campaign]} · {label} vs γ=1 · {cellname(p, d, design)}"
            out.append(f'<rect class="hm-cell" x="{x(j)}" y="{y}" width="{cw}" height="{ch}" rx="2" style="{heat(r.med_diff)}"'
                       f'{tt(title, sgn(r.med_diff, 4), note)}/>')
            if r.sig == "0":
                out.append(f'<circle class="ns-dot" cx="{x(j) + cw / 2}" cy="{y + ch / 2}" r="2.4"/>')
        y += ch + gap
    width = x(14) + cw + 2
    return f'<svg class="chart" viewBox="0 0 {width} {y + 4}" role="img" aria-labelledby="fig2-title">{"".join(out)}</svg>'


def legend_scale() -> str:
    out = []
    for i, v in enumerate(np.linspace(-VMAX, VMAX, 9)):
        out.append(f'<rect class="hm-cell" x="{78 + i * 26}" y="2" width="24" height="12" rx="2" style="{heat(v)}"/>')
    out.append('<text class="t-axis" x="72" y="12" text-anchor="end">γ=1 better</text>')
    out.append(f'<text class="t-axis" x="{78 + 9 * 26 + 6}" y="12">γ better</text>')
    for i, label in ((0, f"{MINUS}0.03"), (4, "0"), (8, "+0.03")):
        out.append(f'<text class="t-axis" x="{78 + i * 26 + 12}" y="28" text-anchor="middle">{label}</text>')
    out.append('<circle class="ns-dot" cx="392" cy="8" r="2.4"/><text class="t-axis" x="400" y="12">interval includes 0</text>')
    return f'<svg class="legend-scale" viewBox="0 0 540 32" aria-hidden="true">{"".join(out)}</svg>'


def unity_table() -> str:
    mu = MU[MU.metric == "pcc_L_K"].set_index(["campaign", "arm", "panel", "depth"])
    body = []
    for campaign, arm, label in UNITY_ROWS:
        design = "mix" if campaign == "mixed_depth" else "bal"
        levels = LEVELS["mixed" if design == "mix" else "balanced"]
        tds = "".join(td_delta(mu.loc[(campaign, arm, p, d)], 4) for d in levels for p in PANELS)
        body.append(f"<tr><th scope='row'>{esc(UNITY_GROUP[campaign])} · {esc(label)}</th>{tds}</tr>")
    head = "".join(f"<th class='num'>{COL[p]} · level {i + 1}</th>" for i in range(3) for p in PANELS)
    return f"<table><thead><tr><th>Matched pair</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


# ---------------------------------------------------------------- figure 3: per-regime advantage against captured depth
REGIMES = [("dilute", "Dilute", "r1"), ("moderate_traffic", "Moderate traffic", "r2"), ("high_queueing", "Heavy queueing", "r3")]


def regime_multiple(panel: str) -> str:
    left, width, top, bottom = 40.0, 192.0, 12.0, 160.0
    lo, hi = -0.15, 0.6

    def y(v):
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    out = []
    for tick in (-0.1, 0.0, 0.2, 0.4, 0.6):
        cls = "axis" if tick == 0 else "grid"
        out.append(f'<line class="{cls}" x1="{left}" x2="{left + width}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        out.append(f'<text class="t-axis" x="{left - 6}" y="{y(tick) + 4:.1f}" text-anchor="end">{sgn(tick, 1) if tick else "0"}</text>')
    for tick, label in ((0.1, "0.1"), (1, "1"), (10, "10"), (100, "100")):
        xv = xlog(tick, left, width)
        out.append(f'<line class="grid" x1="{xv:.1f}" x2="{xv:.1f}" y1="{top}" y2="{bottom}"/>')
        out.append(f'<text class="t-axis" x="{xv:.1f}" y="{bottom + 16}" text-anchor="middle">{label}</text>')
    sub = DC[(DC.model == "bal_dnso") & (DC.panel == panel)]
    pts_all = {}
    for view, label, key in REGIMES:
        s = sub[sub.view == view].sort_values("depth")
        pts = [(xlog(r.captured_per_codon, left, width), y(r.med_diff), r) for r in s.itertuples()]
        pts_all[view] = pts
        out.append(f'<polyline class="line line-{key}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b, _ in pts)}"/>')
        out.extend(f'<circle class="dot dot-{key}" cx="{a:.1f}" cy="{b:.1f}" r="4"/>' for a, b, _ in pts)
    for i, d in enumerate((0.25, 2.0, 20.0)):
        xv = pts_all["dilute"][i][0]
        rows = [[key, label, f"{sgn(pts_all[view][i][2].med_diff)} · wins {pct(pts_all[view][i][2].win)}"] for view, label, key in REGIMES]
        out.append(f'<rect class="hit" x="{xv - 16:.1f}" y="{top - 6}" width="32" height="{bottom - top + 12}" tabindex="0"'
                   f'{tt(f"{LONG[panel]} · E={d:g} · model − average pooling", rows=rows)}/>')
    return f'<svg class="chart" viewBox="0 0 240 186" role="img" aria-label="{esc(LONG[panel])}: advantage over pooling by traffic regime">{"".join(out)}</svg>'


def crossing_table() -> str:
    body = []
    for model in ("bal_dnso", "imb_prod"):
        for p in PANELS:
            cells = []
            for view in ("all", "dilute", "moderate_traffic", "high_queueing"):
                r = CR[(CR.model == model) & (CR.panel == p) & (CR.view == view)].iloc[0]
                if r.state == "crosses":
                    cells.append(f"<td class='num'>{r.crossing_captured_per_codon:.1f}</td>")
                elif r.state == "never loses":
                    cells.append(f"<td class='num ns'>never (≤ {F['cap'].loc[(p, 20.0)]:.0f})</td>")
                else:
                    cells.append(f"<td class='num'>{esc(r.state)}</td>")
            body.append(f"<tr><th scope='row'>{esc(DESIGN[model[:3]])} · {esc(SHORT[p])}</th>{''.join(cells)}</tr>")
    return ("<thead><tr><th>Arm · panel</th><th class='num'>All genes</th><th class='num'>Dilute</th><th class='num'>Moderate traffic</th>"
            f"<th class='num'>Heavy queueing</th></tr></thead><tbody>{''.join(body)}</tbody>")


# ---------------------------------------------------------------- figure 4: queued-gene share needed to break even
def share_dots() -> str:
    left, width = 168.0, 420.0
    hi = 0.5

    def x(v):
        return left + min(v, hi) / hi * width

    out, y = [], 26.0
    for tick in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        out.append(f'<line class="grid" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="20" y2="__B__"/>')
        out.append(f'<text class="t-axis" x="{x(tick):.1f}" y="14" text-anchor="middle">{tick * 100:.0f}%</text>')
    for share, label in ((F["sim_share"], "simulated transcriptome"), (1 / 3, "equal regime weights")):
        out.append(f'<line class="mark-rule" x1="{x(share):.1f}" x2="{x(share):.1f}" y1="20" y2="__B__"/>')
        out.append(f'<text class="t-note" x="{x(share) + 4:.1f}" y="__L__">{esc(label)} ({share * 100:.1f}%)</text>')
    for d in (2.0, 20.0):
        out.append(f'<text class="t-camp" x="0" y="{y + 12}">E = {d:g}</text>')
        y += 20
        for p in PANELS:
            out.append(f'<text class="t-row" x="{left - 12}" y="{y + 9}" text-anchor="end">{esc(LONG[p])}</text>')
            for model, key, off in (("bal_dnso", "s1", -4), ("imb_prod", "s2", 4)):
                r = F["sh"].loc[(model, p, d)]
                if not np.isfinite(r.f_star):
                    continue
                note = (f"Δ with no queued genes {sgn(r.delta_f0)}; at the simulated share {sgn(r.delta_sim)}; "
                        f"at equal regime weights {sgn(r.delta_third)}")
                text = "wins with no queued genes" if r.f_star == 0 else f"{r.f_star * 100:.1f}% queued genes"
                out.append(f'<circle class="dot dot-{key}" cx="{x(r.f_star):.1f}" cy="{y + 5 + off}" r="5" tabindex="0"'
                           f'{tt(f"{DESIGN[model[:3]]} · {LONG[p]} · E={d:g}", text, note)}/>')
            y += 24
        y += 6
    svg = "".join(out).replace("__B__", f"{y - 6:.0f}").replace("__L__", f"{y + 10:.0f}")
    return f'<svg class="chart" viewBox="0 0 640 {y + 18:.0f}" role="img" aria-labelledby="fig4-title">{svg}</svg>'


def share_table() -> str:
    body = []
    for d in (0.25, 2.0, 20.0):
        for p in PANELS:
            tds = []
            for model in ("bal_dnso", "bal_fixed", "imb_prod", "imb_simple"):
                r = F["sh"].loc[(model, p, d)]
                tds.append(f"<td class='num'>{'—' if not np.isfinite(r.f_star) else f'{r.f_star * 100:.1f}%'}</td>")
            body.append(f"<tr><th scope='row'>{esc(cellname(p, d))}</th>{''.join(tds)}</tr>")
    return ("<table><thead><tr><th>Cell</th><th class='num'>Balanced · DNSO</th><th class='num'>Balanced · fixed α</th>"
            f"<th class='num'>Imbalanced · production</th><th class='num'>Imbalanced · fixed α</th></tr></thead><tbody>{''.join(body)}</tbody></table>"
            "<p class='caption'>0% means the model already wins with no heavily queued genes; — means it never wins.</p>")


# ---------------------------------------------------------------- figure 5: which genes the model loses on
FEATURES = {"unpredictable_residual": ("Unpredictable residual (epi_std)", "Size of the per-gene, sequence-independent part of K"),
            "traffic_distortion": ("Traffic distortion (1 − PCC(K, q̄))", "How far queueing pushes occupancy away from K"),
            "log_length": ("Gene length", "CDS length in codons"),
            "sequence_predictability": ("Sequence predictability (PCC(K_seq, K))", "How much of K the sequence explains")}


def driver_multiple(feature: str) -> str:
    left, width, top, bottom = 40.0, 196.0, 12.0, 150.0
    lo, hi = 0.5, 0.95

    def y(v):
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    gb = F["gb"].loc[feature]
    xs = {q: left + 14 + (q - 1) * (width - 28) / 4 for q in range(1, 6)}
    out = []
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9):
        out.append(f'<line class="grid" x1="{left}" x2="{left + width}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        out.append(f'<text class="t-axis" x="{left - 6}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:.1f}</text>')
    for q, xv in xs.items():
        out.append(f'<text class="t-axis" x="{xv:.1f}" y="{bottom + 16}" text-anchor="middle">Q{q}</text>')
    for col, key in (("med_ref", "s2"), ("med_model", "s1")):
        pts = [(xs[q], y(gb.loc[q, col])) for q in range(1, 6)]
        out.append(f'<polyline class="line line-{key}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
        out.extend(f'<circle class="dot dot-{key}" cx="{a:.1f}" cy="{b:.1f}" r="4"/>' for a, b in pts)
    for q, xv in xs.items():
        r = gb.loc[q]
        shown = 10 ** r.feature_median if feature == "log_length" else r.feature_median
        rows = [["s1", "Model", num(r.med_model, 3)], ["s2", "Average pooling", num(r.med_ref, 3)], ["s3", "Paired Δ", sgn(r.med_diff, 3)]]
        out.append(f'<rect class="hit" x="{xv - 18:.1f}" y="{top - 6}" width="36" height="{bottom - top + 12}" tabindex="0"'
                   f'{tt(f"{FEATURES[feature][0]} · Q{q} (median {shown:.3g}) · All 16 @ E=20", rows=rows)}/>')
    return f'<svg class="chart" viewBox="0 0 244 176" role="img" aria-label="K-PCC by {esc(FEATURES[feature][0])} quintile">{"".join(out)}</svg>'


def driver_table() -> str:
    body = []
    gb_all = GB[(GB.panel == A16) & (GB.ref == "pool_equal")]
    for feature, (name, _) in FEATURES.items():
        for q in range(1, 6):
            tds = []
            for d in (0.25, 2.0, 20.0):
                r = gb_all[(gb_all.feature == feature) & (gb_all.quintile == q) & (gb_all.depth == d)].iloc[0]
                tds.append(f"<td class='num'>{num(r.med_model)}</td><td class='num'>{num(r.med_ref)}</td><td class='num'>{sgn(r.med_diff)}</td>")
            body.append(f"<tr><th scope='row'>{esc(name)} · Q{q}</th>{''.join(tds)}</tr>")
    head = "".join(f"<th class='num'>Model E={d:g}</th><th class='num'>Pool E={d:g}</th><th class='num'>Δ E={d:g}</th>" for d in (0.25, 2.0, 20.0))
    return f"<table><thead><tr><th>Feature · quintile</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def regression_table() -> str:
    body = []
    for ref in ("pool_equal", "unity"):
        for d in (0.25, 2.0, 20.0):
            r = GR[(GR.panel == A16) & (GR.ref == ref) & (GR.depth == d)].iloc[0]
            body.append(f"<tr><th scope='row'>{esc(REF[ref])}</th><td class='num'>{d:g}</td><td class='num'>{sgn(r.intercept)}</td>"
                        f"<td class='num'>{sgn(r.traffic_distortion)}</td><td class='num'>{sgn(r.unpredictable_residual)}</td>"
                        f"<td class='num'>{sgn(r.log_length)}</td><td class='num'>{num(r.r2, 2)}</td></tr>")
    return ("<thead><tr><th>Model − …</th><th class='num'>E</th><th class='num'>Typical gene</th><th class='num'>Traffic distortion</th>"
            "<th class='num'>Unpredictable residual</th><th class='num'>Length</th><th class='num'>R²</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody>")


# ---------------------------------------------------------------- claims
def claims() -> str:
    f = F
    imb = f["imb20"]
    gm, gr = f["gemini_macro"]
    rows = [
        ("Imbalance & mixed depth §8; Quick recap; Index",
         "RiboUnmix v2 beats average and weighted pooling at every depth on the 3-regime balanced macro-average.", "serious",
         f"That macro-average averages each method's per-regime medians and gives heavily queued genes a third of the weight; they are "
         f"{pct(f['sim_share'], 1)} of the simulated genes. It shows {num(gm, 4)} vs {num(gr, 4)} on all 16 @ E=20 (imbalanced replicas). "
         f"Comparing gene by gene with the same equal regime weights, the model still loses there ({sgn(imb['macro'].med_diff)}, 95% CI "
         f"[{sgn(imb['macro'].lo)}, {sgn(imb['macro'].hi)}]) and wins on {pct(f['equal_weight_winrate'])} of genes."),
        ("Imbalance & mixed depth §8", "The sequence readout L_t is completely invariant to traffic congestion.", "serious",
         f"It is far less sensitive than pooling but not invariant: from the lowest to the highest traffic-distortion quintile its K-PCC goes "
         f"{num(f['traffic_model'][0])} → {num(f['traffic_model'][1])}, pooling's {num(f['traffic_pool'][0])} → {num(f['traffic_pool'][1])} "
         f"(fixed-α arm, all 16 @ E=20)."),
        ("Realistic TASEP results", "Learned γ beats γ=1 on K-PCC in 14 of 15 cells.", "serious",
         f"The count takes the best γ arm per cell, chosen on the test genes. Matched arms lose to γ=1 on all 16 libraries in "
         f"{f['mu_a16_bal'][2]} of {sum(f['mu_a16_bal'])} balanced comparisons, including {f['mu_a16_bal20'][2]} of {sum(f['mu_a16_bal20'])} at E=20."),
        ("Identifiability & NB loss", "v2 beats the averages by +0.19 to +0.52 at E=0.25 because it unmixes technical bias.", "serious",
         f"γ=1, which does no unmixing, already holds {pct(f['share_lo'])}–{pct(f['share_hi'])} of that margin. It comes from predicting from sequence."),
        ("Quick recap", "Each dataset has 10 replicates; the imbalance data split them 2 × 2.20E, 5 × 1.04E, 3 × 0.10E (22×); "
         "the 16 profiles are p5_only, p3_only, joint_5p3p and cds_end_3p.", "crit",
         "The count tables hold two replicates (rep1, rep2), each from its own TASEP trajectory; the occupancy file has two trajectories per gene. "
         "Imbalance is a per-library ratio of 1.15–9× with the two-replica sum preserved. The mechanisms are end motifs, variable fragments, "
         "length & GC and protocol families, each in libraries A1, A2, B1, B2."),
        ("Imbalance & mixed depth §7", "The model is completely resilient to replica imbalance.", "good",
         "Holds like for like (the γ=1 arms: fixed α, predicted amplitude, all 16): " +
         ", ".join(f"{num(a, 4)} vs {num(b, 4)}" for a, b in f["resil"]) + " (imbalanced vs balanced at E = 0.25, 2, 20)."),
    ]
    body = []
    labels = {"crit": "Contradicted", "serious": "Needs correction", "good": "Holds"}
    for source, claim, kind, evidence in rows:
        body.append(f"<tr><td><p class='claim'>“{esc(claim)}”</p><p class='src'>{esc(source)}</p></td><td>{chip(kind, labels[kind])}</td>"
                    f"<td>{evidence}</td></tr>")
    return f"<table class='claims'><thead><tr><th>Claim</th><th>Verdict</th><th>What the results show</th></tr></thead><tbody>{''.join(body)}</tbody></table>"


# ---------------------------------------------------------------- page
def build() -> str:
    f = F
    w, t, l = f["totals"]["pool_equal"]
    ws, ts, ls = f["totals"]["pool_score"]
    wu, tu, lu = f["totals"]["unity"]
    n = f["n_cells"]
    tr = f["trend"]
    q = f["q"]
    gb = f["gb"]
    imb = f["imb20"]
    c20 = f["coef"].loc[20.0]
    pe = {d: f[f"dnso_pool_equal_{d}"] for d in (0.25, 2.0, 20.0)}
    ps = {d: f[f"dnso_pool_score_{d}"] for d in (0.25, 2.0, 20.0)}
    pi = f["pi"]
    sh_a16 = f["sh"].loc[("bal_dnso", A16, 20.0)]
    manifest_sha = hashlib.sha256(CM_PATH.read_bytes()).hexdigest()
    body = f"""
<header class="masthead">
  <p class="eyebrow">Recovery audit · RiboUnmix v2 · realistic TASEP benchmark</p>
  <h1>Does RiboUnmix v2 Beat Pooling and γ=1?</h1>
  <p class="lede">Not in all cases. Where the true dwell profile K is known, the model beats average and weighted pooling when counts are sparse, on heavily queued genes, and when library depths are mixed. Pooling wins once a gene has more than roughly {f['cross_lo']:.0f}–{f['cross_hi']:.0f} captured reads per codon, and on genes whose dwell profile has a large part that the sequence can't predict. Against γ=1 the gain is small and the same for every kind of gene. On the 16-library panel it turns into a loss at E=20 and often at E=2, and it is large only when library depths are mixed.</p>
  <dl class="meta">
    <div><dt>Date</dt><dd>9 November 2026</dd></div>
    <div><dt>Data</dt><dd>6 saved campaigns · 1,920 held-out genes</dd></div>
    <div><dt>Truth</dt><dd>K (dwell) · q̄ (occupancy)</dd></div>
    <div><dt>Intervals</dt><dd>1,000 gene-bootstrap resamples</dd></div>
    <div><dt>New training</dt><dd>none</dd></div>
  </dl>
  <nav class="toc" aria-label="Sections">
    <a href="#answer">The answer</a><a href="#terms">Terms</a><a href="#pooling">Against pooling</a><a href="#unity">Against γ=1</a>
    <a href="#mix">Gene mix and depth</a><a href="#genes">Which genes</a><a href="#why">Why</a><a href="#claims">Document claims</a>
    <a href="#limits">What limits this answer</a><a href="#next">What would change it</a>
  </nav>
</header>

<section id="answer">
  <h2>The answer</h2>
  <p class="prose">Each cell counts the five panels where the model's per-gene K-PCC is significantly better than the reference (paired median, 95% gene-bootstrap interval), shows no clear difference, or is significantly worse. Hover a cell for the per-panel values.</p>
  <div class="scroll">{verdict_table()}</div>
  <p class="prose">Over all seven model arms and {n} panel × depth cells, the model is better than average pooling in {w}, no different in {t} and worse in {l}. Against weighted pooling the counts are {ws} / {ts} / {ls}, and against γ=1 {wu} / {tu} / {lu}.</p>
  <details class="tableview"><summary>All seven arms</summary><div class="scroll">{all_arms_table()}</div></details>
  <ul class="prose points">
    <li><strong>Sparse counts (E=0.25): the model wins everywhere.</strong> It beats both poolings by {sgn(pe[0.25][1], 2)} to {sgn(pe[0.25][2], 2)} in every panel.</li>
    <li><strong>E=2: it still wins the four-library panels, but not all 16 libraries</strong> (average pooling {sgn(verdict_row('bal_dnso', 'pool_equal', A16, 2.0).med_diff)}).</li>
    <li><strong>Deep counts (E=20): pooling wins</strong> in {pe[20.0][0][2]} of 5 panels for the balanced DNSO arm ({sgn(pe[20.0][1])} to {sgn(pe[20.0][2])}); the v1-amplitude arms keep only P4.</li>
    <li><strong>Mixed depths are the model's best case.</strong> It wins most panels against both poolings and every panel against γ=1.</li>
    <li><strong>Against γ=1 the margin is a few thousandths</strong> except in mixed-depth data. On all 16 libraries γ=1 wins every matched comparison at E=20 and {f['mu_a16_bal2'][2]} of {sum(f['mu_a16_bal2'])} at E=2.</li>
  </ul>
</section>

<section id="terms">
  <h2>Terms used here</h2>
  <dl class="defs">
    <div><dt>Real biology</dt><dd>Two simulated targets. <strong>K</strong> is the intrinsic codon dwell profile, which the model is built to recover. <strong>q̄</strong> is the realized ribosome occupancy after traffic, which is what Ribo-seq counts measure. Most numbers here are for K.</dd></div>
    <div><dt>K-PCC</dt><dd>Pearson correlation between a gene's estimated profile and K over all CDS codons. Comparisons are paired by gene; the summary is the median per-gene difference.</dd></div>
    <div><dt>The model now</dt><dd>The production config is learned α, v1 observed-mean amplitude, DNSO β=0.4, τ=2 gauge with QC weights, λ<sub>γ</sub>=10<sup>−4</sup>. It was trained exactly only for the 16-library panel of the imbalance campaign (retrained 3 Nov). Elsewhere the closest arm is used. For mixed depths that is <code>normalized_gamma_score_beta0p4</code> (λ<sub>γ</sub>=0, rank weights). The same arm covers the four-library imbalance panels, with λ<sub>γ</sub>=0 and rank weights according to the 1 November manifest; their configs on disk were rewritten after the runs. For balanced depths it is DNSO β=0.4 with predicted amplitude.</dd></div>
    <div><dt>Average pooling</dt><dd><code>pool_equal</code>: the gene's raw counts averaged over all libraries and both replicates. It reads the test gene's counts, which the model never does.</dd></div>
    <div><dt>Weighted pooling</dt><dd><code>pool_score</code>: the same average weighted by library QC score. The weights are rank-based in the balanced and mixed campaigns and continuous (<code>quality_score_01</code>) for the 16-library panel of the imbalance campaign.</dd></div>
    <div><dt>γ=1</dt><dd>The same network with the per-library bias correction switched off. “Matched” means it was trained with the same α, loss, amplitude and selection settings as the γ arm.</dd></div>
    <div><dt>Captured depth</dt><dd>Reads per codon per gene after capture, summed over a panel's libraries and both replicates. Panels differ a lot at the same nominal E: at E=20, P4 keeps {f['cap'].loc[(P4, 20.0)]:.1f} and all 16 libraries {f['cap'].loc[(A16, 20.0)]:.0f}.</dd></div>
    <div><dt>Traffic regimes</dt><dd>Dilute (966 test genes), moderate traffic (783) and heavy queueing (171), set per gene by its initiation interval.</dd></div>
  </dl>
</section>

<section id="pooling">
  <h2><span class="sec-num">1</span>Against average and weighted pooling</h2>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 1</span><span>Median K-PCC against captured depth, balanced data</span></figcaption>
    <ul class="legend"><li><span class="key key-s1"></span>Model (learned α + DNSO β=0.4)</li><li><span class="key key-s3"></span>γ=1</li><li><span class="key key-s2"></span>Average pooling</li></ul>
    <div class="multiples">{''.join(f'<div class="multiple"><p class="multiple-title">{esc(LONG[p])}</p>{depth_multiple(p)}</div>' for p in PANELS)}</div>
    <p class="caption">Horizontal axis: captured reads per codon (log scale; the three points are E = 0.25, 2, 20). The vertical rule marks where pooling's median overtakes the model's. γ=1 is the learned-α run without β weighting, the closest one available.</p>
    <details class="tableview"><summary>Table view</summary><div class="scroll">{depth_table()}</div></details>
  </figure>
  <p class="prose">The model's median K-PCC stays almost flat as reads increase ({num(tr[0.25][0])}, {num(tr[2.0][0])}, {num(tr[20.0][0])} on all 16 libraries), while average pooling climbs ({num(tr[0.25][1])}, {num(tr[2.0][1])}, {num(tr[20.0][1])}). Pooling therefore overtakes the model at a fixed amount of data per gene: about {f['cross_a16']:.0f} captured reads per codon on all 16 libraries and {f['cross_lo']:.0f}–{f['cross_hi']:.0f} across panels and arms.</p>
  <div class="scroll"><table class="compact">
    <caption>Paired ΔK-PCC, DNSO arm minus pooling (positive = model better)</caption>
    {pool_delta_table()}
  </table></div>
  <p class="prose">Weighted pooling helps the model's record only at low depth, where rank-based weights concentrate on a few libraries and lose information. At E=2 the model then also wins all 16 libraries ({sgn(verdict_row('bal_dnso', 'pool_score', A16, 2.0).med_diff)}). At E=20 the two poolings give the same verdict.</p>
  <h3>The metric changes the answer</h3>
  <p class="prose">Counts are panels better · no clear difference · worse, out of 5, against average pooling.</p>
  <div class="scroll">{metric_matrix()}</div>
  <p class="prose">At E=2 the model wins on rank correlation and RMSE in every panel, even where it loses on Pearson. Peak recall is mostly a tie. On occupancy q̄, the quantity Ribo-seq actually measures, pooling wins all {f['q_bal20'][2]} panels at E=20 and {f['q_mix'][2]} of {sum(f['q_mix'])} mixed-depth cells.</p>
</section>

<section id="unity">
  <h2><span class="sec-num">2</span>Against γ=1</h2>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 2</span><span id="fig2-title">Paired ΔK-PCC, γ arm minus matched γ=1</span></figcaption>
    {legend_scale()}
    <div class="scroll wide">{unity_heatmap()}</div>
    <p class="caption">Color saturates at ±0.03; mixed-depth gains reach {sgn(f['mu_mix'][4])}. Hover a cell for its interval; the table view lists every value.</p>
    <details class="tableview"><summary>Table view</summary><div class="scroll">{unity_table()}</div></details>
  </figure>
  <ul class="prose points">
    <li><strong>Balanced depths: small and inconsistent.</strong> Matched γ arms beat γ=1 in {f['mu_bal'][0]} of {f['mu_bal_n']} comparisons, by a median of {sgn(f['mu_p23_med'])} on P2 and P3 and {sgn(f['mu_p1_med'])} on P1 (end motifs).</li>
    <li><strong>All 16 libraries: γ=1 wins at E=20 and often at E=2.</strong> γ loses all {f['mu_a16_bal20'][2]} matched comparisons at E=20 and {f['mu_a16_bal2'][2]} of {sum(f['mu_a16_bal2'])} at E=2.</li>
    <li><strong>Mixed depths: γ wins every comparison</strong> ({f['mu_mix'][0]} of {sum(f['mu_mix'][:3])}, {sgn(f['mu_mix'][3])} to {sgn(f['mu_mix'][4])}). Without γ the shared profile seems to follow the deepest library in each family and inherit its bias; that explanation is likely but untested.</li>
    <li><strong>The gain doesn't depend on the gene.</strong> Traffic, residual size and length explain at most {pct(f['unity_r2_max'])} of the per-gene γ − γ=1 differences. The effect is a near-constant technical shift, not better biology on some genes.</li>
    <li><strong>The production-like arms have no matched γ=1.</strong> Against the closest one they win every mixed-depth cell but lose all 16 libraries at E≥2 in the other two designs.</li>
  </ul>
</section>

<section id="mix">
  <h2><span class="sec-num">3</span>How gene mix and depth decide the verdict</h2>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 3</span><span>Model minus average pooling, by traffic regime and captured depth</span></figcaption>
    <ul class="legend"><li><span class="key key-r1"></span>Dilute (966)</li><li><span class="key key-r2"></span>Moderate traffic (783)</li><li><span class="key key-r3"></span>Heavy queueing (171)</li></ul>
    <div class="multiples">{''.join(f'<div class="multiple"><p class="multiple-title">{esc(LONG[p])}</p>{regime_multiple(p)}</div>' for p in PANELS)}</div>
    <p class="caption">Paired median ΔK-PCC within each regime; above 0 the model is better. Balanced data, DNSO arm. Hover a column for the three values and win rates.</p>
  </figure>
  <div class="scroll"><table class="compact">
    <caption>Captured reads per codon at which pooling overtakes the model</caption>
    {crossing_table()}
  </table></div>
  <p class="prose">On dilute genes, where occupancy is close to K, pooling takes over at {f['cross_dil_lo']:.0f}–{f['cross_dil_hi']:.0f} captured reads per codon. On moderate-traffic genes it takes over only on all 16 libraries ({f['cross_mod_lo']:.0f}–{f['cross_mod_hi']:.0f}). On heavily queued genes it never does in the tested range, because pooling measures the queue rather than the dwell profile.</p>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 4</span><span id="fig4-title">Share of heavily queued genes the model needs to beat average pooling</span></figcaption>
    <ul class="legend"><li><span class="swatch sw-s1"></span>Balanced · DNSO arm</li><li><span class="swatch sw-s2"></span>Imbalanced · production-like</li></ul>
    <div class="scroll mid">{share_dots()}</div>
    <p class="caption">Genes are reweighted so heavy queueing makes up the given share, keeping the dilute-to-moderate ratio; the dot marks where the weighted median of the paired difference reaches 0. At E=0.25 the model wins with no queued genes in every panel.</p>
    <details class="tableview"><summary>Table view</summary><div class="scroll">{share_table()}</div></details>
  </figure>
  <p class="prose">At E=20 the model needs {f['fstar20_lo'] * 100:.0f}–{f['fstar20_hi'] * 100:.0f}% heavily queued genes to beat pooling{(' (' + ', '.join(f['fstar20_zero']) + ' already wins without them)') if f['fstar20_zero'] else ''}; the simulated transcriptome has {pct(f['sim_share'], 1)}. On all 16 libraries it needs {sh_a16.f_star * 100:.0f}%.</p>
  <p class="prose">The “3-regime balanced macro-average” in the imbalance document averages each method's median per regime and gives every regime a third of the weight. On all 16 libraries at E=20 that gives the model {num(f['gemini_macro'][0], 4)} against {num(f['gemini_macro'][1], 4)}. With the same equal weights, comparing gene by gene, the model loses ({sgn(imb['macro'].med_diff)}, [{sgn(imb['macro'].lo)}, {sgn(imb['macro'].hi)}]) and is better on {pct(f['equal_weight_winrate'])} of genes. Neither view is wrong, but only the stratified results, reported next to the plain average, answer the question.</p>
</section>

<section id="genes">
  <h2><span class="sec-num">4</span>Which genes the model loses on</h2>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 5</span><span>K-PCC by gene quintile, all 16 libraries at E=20</span></figcaption>
    <ul class="legend"><li><span class="key key-s1"></span>Model (fixed α, score weights)</li><li><span class="key key-s2"></span>Average pooling</li></ul>
    <div class="multiples two">
      <div class="multiple"><p class="multiple-title">{esc(FEATURES['unpredictable_residual'][0])}</p>{driver_multiple('unpredictable_residual')}</div>
      <div class="multiple"><p class="multiple-title">{esc(FEATURES['traffic_distortion'][0])}</p>{driver_multiple('traffic_distortion')}</div>
    </div>
    <p class="caption">Q1 = smallest fifth of genes. The model falls with the residual and barely moves with traffic; pooling does the opposite. Hover a column for the values.</p>
    <details class="tableview"><summary>Table view, all four features and depths</summary><div class="scroll">{driver_table()}</div></details>
  </figure>
  <div class="scroll"><table class="compact">
    <caption>Per-gene difference regressed on standardized gene features (all 16 libraries, fixed-α arm)</caption>
    {regression_table()}
  </table></div>
  <ul class="prose points">
    <li><strong>A large unpredictable residual makes the model lose.</strong> In the top fifth (epi_std above {q['unpredictable_residual'][3]:.3f}) the model's K-PCC drops to {num(gb.loc[('unpredictable_residual', 5), 'med_model'])} while pooling keeps {num(gb.loc[('unpredictable_residual', 5), 'med_ref'])}. The same holds for low sequence predictability (PCC(K_seq, K) below {q['sequence_predictability'][0]:.2f}: {sgn(gb.loc[('sequence_predictability', 1), 'med_diff'])}).</li>
    <li><strong>Traffic makes the model win.</strong> In the top fifth of traffic distortion (PCC(K, q̄) below {1 - q['traffic_distortion'][3]:.2f}) pooling falls to {num(gb.loc[('traffic_distortion', 5), 'med_ref'])} and the model wins by {sgn(gb.loc[('traffic_distortion', 5), 'med_diff'])}.</li>
    <li><strong>Long genes favour pooling a little more</strong>: {sgn(gb.loc[('log_length', 1), 'med_diff'])} in the shortest fifth, {sgn(gb.loc[('log_length', 5), 'med_diff'])} in the longest (above about {q['log_length'][3]:.0f} codons). The model's own K-PCC falls with length.</li>
    <li><strong>These three properties explain {pct(f['r2_lo'])}–{pct(f['r2_hi'])} of the per-gene difference at E≥2.</strong> One standard deviation of traffic distortion is worth {sgn(c20.traffic_distortion)} for the model at E=20, one of residual {sgn(c20.unpredictable_residual)}.</li>
  </ul>
</section>

<section id="why">
  <h2><span class="sec-num">5</span>Why</h2>
  <h3>The model never reads the test gene's counts</h3>
  <p class="prose">At inference the biological profile is a function of sequence alone. In the simulator, each gene's K includes a residual that is seeded by its transcript ID (a smooth random field with σ = 0.18 plus sparse RBP-like pauses), so no sequence model can predict it. Pooled counts contain it, and with enough reads they measure it. That is why pooling keeps improving with depth while the model stays flat, and why genes with a large residual are where the model loses.</p>
  <h3>Pooling estimates occupancy, not dwell time</h3>
  <p class="prose">Averaged counts converge on q̄, which includes traffic. On dilute genes q̄ ≈ K, so pooling is an almost unbiased estimate of K once reads are plentiful. On queued genes q̄ departs from K and pooling faithfully copies the queue. The model learns average sequence effects across all genes and is much less affected. This is the model's real advantage, and its size depends on how many genes are queued.</p>
  <h3>The shared capture bias limits both, and γ only removes the part pooling already averages</h3>
  <p class="prose">The spread of the bias shared by a panel's libraries ranges from {pi.loc[('proposal3_length_gc_pair', 20.0), 'std_log_C_tau']:.2f} (P3) to {pi.loc[(P4, 20.0), 'std_log_C_tau']:.2f} (P4) in log scale. Neither method can remove it, so it caps the model's sequence-only target at PCC(H<sub>seq</sub>, K) = {pi.loc[(P4, 20.0), 'pcc_H_tau_seq_K']:.2f}–{pi.loc[('proposal3_length_gc_pair', 20.0), 'pcc_H_tau_seq_K']:.2f}. Learned γ removes only the library-specific part, which averaging over many libraries also cancels. With 16 libraries little is left for γ to fix, so γ ≈ γ=1. When depths are mixed, averaging is dominated by the deepest libraries and γ's correction matters.</p>
  <h3>More data improves γ, not the biology</h3>
  <p class="prose">From E=0.25 to E=20 the model's median K-PCC on all 16 libraries moves {num(tr[0.25][0])} → {num(tr[20.0][0])} (P4: {num(f['trend_p4'][0.25][0])} → {num(f['trend_p4'][20.0][0])}), while the γ error falls sharply (see the weak-spot audit). The sequence-only profile is saturated by E≈0.25–2. Extra depth helps pooling and the bias estimate, not the biological readout.</p>
</section>

<section id="claims">
  <h2><span class="sec-num">6</span>Claims in the documents that bear on this question</h2>
  <div class="scroll">{claims()}</div>
</section>

<section id="limits">
  <h2><span class="sec-num">7</span>What limits this answer</h2>
  <ul class="prose points">
    <li><strong>Simulation only.</strong> K is known only in the synthetic benchmark. The share of heavily queued genes and the size of sequence-independent pauses in real cells are unknown, and both decide the verdict.</li>
    <li><strong>One training seed.</strong> The intervals cover gene sampling, not retraining; differences below about 0.01, including most γ − γ=1 gaps, have no seed-to-seed estimate.</li>
    <li><strong>The exact production config exists for one panel.</strong> It was trained only for the 16-library imbalance panel. Those {PROVENANCE['imb_all16_retrained']} retrained score-weighted fits use continuous QC weights; the other cells use the closest arms listed under Terms.</li>
    <li><strong>Some run configs on disk no longer match what ran.</strong> In the imbalance campaign {PROVENANCE['imb_d4_fits_rewritten']} of {PROVENANCE['imb_d4_fits']} four-library fits and {PROVENANCE['imb_pool_rewritten']} pooling runs, and in the mixed-depth campaign {PROVENANCE['mix_pool_rewritten']} pooling runs, have configs whose hash differs from the one recorded at execution. The result tables still match the runs.</li>
    <li><strong>No γ=1 matched to the production settings exists.</strong> The γ comparisons for production-like arms are against the closest γ=1 runs.</li>
  </ul>
</section>

<section id="next">
  <h2><span class="sec-num">8</span>What would change the answer</h2>
  <ul class="prose points">
    <li>Use the measured counts once they are informative: a count-conditioned readout, tuned on validation genes, for genes above about {f['cross_lo']:.0f} captured reads per codon, keeping the sequence readout for sparse genes and as the de-queued estimate.</li>
    <li>Report results stratified by regime next to the plain average, with the break-even queued share, rather than a single re-weighted macro-average.</li>
    <li>Train a γ=1 control with the production settings (learned α, DNSO, v1 amplitude, λ<sub>γ</sub>) and repeat the key cells with three seeds.</li>
    <li>For real data, estimate how many genes are heavily queued (for example from disome profiling) before relying on the model's advantage on queued genes.</li>
  </ul>
</section>

<footer class="colophon">
  <h2>Method and files</h2>
  <p class="prose">Read-only: no model was trained. All comparisons are paired by gene over the 1,920 held-out test genes; intervals are percentile intervals from {CM['bootstrap']['resamples']:,} gene-bootstrap resamples of the median paired difference (NumPy PCG64, seed 42). Regime views resample within regimes. Gene features come from <code>biological_truth_metadata.csv</code>; captured depth from each campaign's <code>quality_scores.tsv</code>.</p>
  <dl class="defs files">
    <div><dt>Analysis</dt><dd><code>.venv/bin/python analyses/analyze_ribounmix_recovery_vs_baselines.py</code></dd></div>
    <div><dt>Report</dt><dd><code>.venv/bin/python analyses/render_ribounmix_recovery_vs_baselines.py</code></dd></div>
    <div><dt>Tables</dt><dd><code>Docs/assets/ribounmix_recovery_vs_baselines_20261109/</code></dd></div>
    <div><dt>Inputs</dt><dd>{len(CM['inputs'])} files hashed; manifest SHA-256 <code class="hash">{manifest_sha}</code></dd></div>
  </dl>
</footer>
"""
    return PAGE.replace("__BODY__", body)


CSS = r"""
:root {
  /* Verdict dossier: answer first, then evidence by question; one 72ch reading column with wider figure plates. */
  --bg: #f3f5f7; --surface: #fcfcfd; --ink: #10141a; --ink-2: #4a5361; --ink-3: #69717e; --rule: #e0e4e9; --axis: #b9c0c9;
  --accent: #1c5cab; --code-bg: #eaeef2;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a;
  --r1: #86b6ef; --r2: #2a78d6; --r3: #104281;
  --good: #0ca30c; --warn: #fab219; --serious: #ec835a; --crit: #d03b3b;
  --m-good: #e3eefc; --m-bad: #fbe7e6; --m-mid: #f1f2f3;
  --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, "SF Mono", "Cascadia Mono", "Roboto Mono", Menlo, Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0e1114; --surface: #161a1f; --ink: #eef1f5; --ink-2: #b6beca; --ink-3: #8c95a3; --rule: #272d35; --axis: #3d4550;
    --accent: #6da7ec; --code-bg: #1f252c;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70;
    --r1: #184f95; --r2: #3987e5; --r3: #9ec5f4;
    --m-good: #17283d; --m-bad: #3a1f1f; --m-mid: #1f242a;
    color-scheme: dark;
  }
  :root:not([data-theme="light"]) .hm-cell { fill: var(--hd); }
}
:root[data-theme="dark"] {
  --bg: #0e1114; --surface: #161a1f; --ink: #eef1f5; --ink-2: #b6beca; --ink-3: #8c95a3; --rule: #272d35; --axis: #3d4550;
  --accent: #6da7ec; --code-bg: #1f252c;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70;
  --r1: #184f95; --r2: #3987e5; --r3: #9ec5f4;
  --m-good: #17283d; --m-bad: #3a1f1f; --m-mid: #1f242a;
  color-scheme: dark;
}
:root[data-theme="dark"] .hm-cell { fill: var(--hd); }
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 16px/1.6 var(--font-sans); }
.page { max-width: 1120px; margin: 0 auto; padding-inline: max(16px, 4vw); padding-block: 44px 80px; }
h1, h2, h3 { text-wrap: balance; margin: 0; }
h1 { font-size: clamp(30px, 4.6vw, 44px); line-height: 1.08; letter-spacing: -0.022em; font-weight: 680; }
h2 { font-size: 23px; line-height: 1.25; letter-spacing: -0.012em; font-weight: 650; display: flex; align-items: baseline; gap: 12px; }
h3 { font-size: 16.5px; font-weight: 650; margin-top: 6px; }
p { margin: 0; }
a { color: var(--accent); text-underline-offset: 2px; }
a:focus-visible, [tabindex]:focus-visible, summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
code { font-family: var(--font-mono); font-size: 0.86em; background: var(--code-bg); padding: 0.08em 0.36em; border-radius: 4px; overflow-wrap: anywhere; }
.prose { max-width: 72ch; }
.eyebrow { font-size: 12px; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase; color: var(--ink-3); }
.sec-num { font-family: var(--font-mono); font-size: 15px; font-weight: 500; color: var(--ink-3); }
.masthead { display: grid; gap: 18px; padding-bottom: 34px; }
.lede { font-size: 18.5px; line-height: 1.55; max-width: 68ch; }
.meta { display: flex; flex-wrap: wrap; gap: 10px 28px; margin: 4px 0 0; }
.meta div { display: grid; gap: 1px; }
.meta dt { font-size: 11.5px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink-3); }
.meta dd { margin: 0; font-family: var(--font-mono); font-size: 13.5px; color: var(--ink-2); }
.toc { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; padding-top: 14px; border-top: 1px solid var(--rule); }
.toc a { text-decoration: none; }
.toc a:hover { text-decoration: underline; }
section, .colophon { padding-block: 40px 6px; border-top: 1px solid var(--rule); display: grid; gap: 18px; min-width: 0; }
.points { margin: 0; padding-left: 1.2em; display: grid; gap: 10px; }
.defs { margin: 0; display: grid; gap: 10px; max-width: 84ch; }
.defs div { display: grid; grid-template-columns: minmax(110px, 160px) 1fr; gap: 14px; }
.defs dt { font-weight: 650; }
.defs dd { margin: 0; color: var(--ink-2); min-width: 0; }
.files dd { color: var(--ink); }
.hash { font-size: 12px; word-break: break-all; }
.figure { margin: 0; background: var(--surface); border: 1px solid var(--rule); border-radius: 10px; padding: 18px 18px 14px; display: grid; gap: 12px; min-width: 0; }
.figure figcaption { display: grid; gap: 2px; font-weight: 650; font-size: 15.5px; }
.fig-label { font-family: var(--font-mono); font-size: 11.5px; font-weight: 500; letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink-3); }
.caption { font-size: 13.5px; color: var(--ink-2); max-width: 84ch; }
.scroll { overflow-x: auto; min-width: 0; }
.scroll.wide > svg { min-width: 680px; max-width: 900px; }
.scroll.mid > svg { min-width: 560px; max-width: 780px; }
svg.chart { display: block; width: 100%; height: auto; font-family: var(--font-sans); }
.legend-scale { display: block; width: 100%; max-width: 540px; height: auto; font-family: var(--font-sans); }
.t-axis { font-size: 11px; fill: var(--ink-3); font-variant-numeric: tabular-nums; }
.multiple .t-axis { font-size: 13px; }
.multiples.two .t-axis { font-size: 11px; }
.t-group { font-size: 11.5px; font-weight: 600; fill: var(--ink-2); }
.t-camp { font-size: 12px; font-weight: 650; fill: var(--ink-2); }
.t-row { font-size: 12px; fill: var(--ink-2); }
.t-note { font-size: 11px; fill: var(--ink-2); paint-order: stroke; stroke: var(--surface); stroke-width: 3px; stroke-linejoin: round; }
.multiple .t-note { font-size: 12px; }
.grid { stroke: var(--rule); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1.2; }
.mark-rule { stroke: var(--ink-3); stroke-width: 1; }
.hm-cell { fill: var(--hl); }
.hm-cell.is-hot { stroke: var(--ink); stroke-width: 1.5; }
.ns-dot { fill: var(--ink-3); pointer-events: none; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.line-s1 { stroke: var(--s1); } .line-s2 { stroke: var(--s2); } .line-s3 { stroke: var(--s3); }
.line-r1 { stroke: var(--r1); } .line-r2 { stroke: var(--r2); } .line-r3 { stroke: var(--r3); }
.dot { stroke: var(--surface); stroke-width: 2; }
.dot-s1 { fill: var(--s1); } .dot-s2 { fill: var(--s2); } .dot-s3 { fill: var(--s3); }
.dot-r1 { fill: var(--r1); } .dot-r2 { fill: var(--r2); } .dot-r3 { fill: var(--r3); }
circle.dot[data-tt] { cursor: pointer; }
circle.dot.is-hot { stroke: var(--ink); }
.hit { fill: var(--ink); fill-opacity: 0; cursor: crosshair; }
.hit.is-hot, .hit:focus-visible { fill-opacity: 0.05; outline: none; }
.legend { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13.5px; color: var(--ink-2); }
.legend li { display: inline-flex; align-items: center; gap: 7px; }
.key { width: 18px; height: 2px; border-radius: 1px; display: inline-block; }
.key-s1 { background: var(--s1); } .key-s2 { background: var(--s2); } .key-s3 { background: var(--s3); }
.key-r1 { background: var(--r1); } .key-r2 { background: var(--r2); } .key-r3 { background: var(--r3); }
.key-none { background: transparent; }
.swatch { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
.sw-s1 { background: var(--s1); } .sw-s2 { background: var(--s2); }
.multiples { display: grid; grid-template-columns: repeat(auto-fit, minmax(168px, 1fr)); gap: 10px 14px; }
.multiples.two { grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); max-width: 640px; }
.multiple { min-width: 0; display: grid; gap: 2px; }
.multiple-title { font-size: 13px; font-weight: 600; color: var(--ink-2); }
table { border-collapse: collapse; width: 100%; font-size: 14px; font-variant-numeric: tabular-nums; }
caption { caption-side: top; text-align: left; font-weight: 650; font-size: 14.5px; padding-bottom: 8px; }
th, td { text-align: left; vertical-align: top; padding: 7px 10px; border-bottom: 1px solid var(--rule); }
thead th { font-size: 12.5px; font-weight: 600; color: var(--ink-2); border-bottom-color: var(--axis); }
tbody th { font-weight: 500; }
.num { text-align: right; white-space: nowrap; }
.ns { color: var(--ink-3); }
.nsmark { font-size: 11px; letter-spacing: 0.04em; }
table.compact { max-width: 940px; }
.verdict { max-width: 980px; }
.verdict tr.group th { padding-top: 16px; font-size: 13px; font-weight: 650; color: var(--ink-2); border-bottom-color: var(--axis); }
.verdict tr.group th[scope="col"] { font-weight: 600; }
.verdict tbody th[scope="row"] { width: 22%; }
.vcell { cursor: default; }
.vcell.is-hot { background: var(--code-bg); }
.vrange { display: block; font-size: 12.5px; color: var(--ink-3); margin-top: 2px; padding-left: 25px; }
.matrix tr.group th { padding-top: 14px; font-weight: 650; color: var(--ink-2); border-bottom-color: var(--axis); }
.m-good { background: var(--m-good); } .m-bad { background: var(--m-bad); } .m-mid { background: var(--m-mid); }
details.tableview > summary { cursor: pointer; color: var(--accent); font-size: 14px; width: max-content; }
details.tableview[open] > summary { margin-bottom: 8px; }
details.tableview table { font-size: 13px; }
.claims td:first-child { width: 34%; }
.claims td:nth-child(2) { width: 1%; white-space: nowrap; }
.claim { font-weight: 550; }
.src { font-size: 12.5px; color: var(--ink-3); margin-top: 3px; }
.chip { display: inline-flex; align-items: center; gap: 7px; font-size: 13.5px; font-weight: 600; color: var(--ink); }
.chip-icon { width: 18px; height: 18px; border-radius: 50%; display: inline-grid; place-items: center; font-size: 11px; font-weight: 800; line-height: 1; flex: none; }
.chip-crit { background: var(--crit); color: #ffffff; }
.chip-warn { background: var(--warn); color: #1a1a19; }
.chip-serious { background: var(--serious); color: #1a1a19; }
.chip-good { background: var(--good); color: #ffffff; }
.colophon h2 { font-size: 18px; }
#tip { position: fixed; z-index: 10; max-width: min(360px, calc(100vw - 24px)); background: var(--surface); color: var(--ink);
  border: 1px solid var(--axis); border-radius: 8px; padding: 9px 11px; font-size: 12.5px; line-height: 1.45;
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.14); pointer-events: none; }
.tip-title { color: var(--ink-2); margin-bottom: 4px; }
.tip-value { font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; }
.tip-note { color: var(--ink-3); margin-top: 2px; }
.tip-row { display: grid; grid-template-columns: 18px 1fr auto; align-items: center; gap: 8px; }
.tip-row strong { font-variant-numeric: tabular-nums; }
@media (max-width: 640px) {
  .defs div { grid-template-columns: 1fr; gap: 2px; }
  .lede { font-size: 17px; }
  .claims td:first-child { width: auto; }
  .verdict tbody th[scope="row"] { width: auto; }
}
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; } }
"""

JS = r"""
(() => {
  const tip = document.getElementById('tip');
  let active = null;
  const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; };
  function build(target) {
    tip.replaceChildren(el('div', 'tip-title', target.dataset.title || ''));
    if (target.dataset.rows) {
      for (const [key, label, value] of JSON.parse(target.dataset.rows)) {
        const r = el('div', 'tip-row');
        r.append(el('span', 'key key-' + key), el('span', '', label), el('strong', '', value));
        tip.append(r);
      }
    } else {
      tip.append(el('div', 'tip-value', target.dataset.value || ''));
      if (target.dataset.note) tip.append(el('div', 'tip-note', target.dataset.note));
    }
  }
  function place(x, y) {
    const pad = 14, box = tip.getBoundingClientRect();
    let left = x + pad, top = y + pad;
    if (left + box.width > window.innerWidth - 8) left = x - box.width - pad;
    if (top + box.height > window.innerHeight - 8) top = y - box.height - pad;
    tip.style.left = Math.max(8, left) + 'px';
    tip.style.top = Math.max(8, top) + 'px';
  }
  function show(target, x, y) {
    if (active !== target) {
      if (active) active.classList.remove('is-hot');
      active = target;
      active.classList.add('is-hot');
      build(target);
    }
    tip.hidden = false;
    place(x, y);
  }
  function hide() {
    if (active) active.classList.remove('is-hot');
    active = null;
    tip.hidden = true;
  }
  document.addEventListener('pointermove', (e) => {
    const target = e.target.closest ? e.target.closest('[data-tt]') : null;
    if (target) show(target, e.clientX, e.clientY); else if (active) hide();
  });
  document.addEventListener('focusin', (e) => {
    const target = e.target.closest ? e.target.closest('[data-tt]') : null;
    if (target) { const r = target.getBoundingClientRect(); show(target, r.left + r.width / 2, r.top); }
  });
  document.addEventListener('focusout', hide);
  window.addEventListener('scroll', () => { if (active && document.activeElement !== active) hide(); }, { passive: true });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hide(); });
})();
"""

PAGE = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Does RiboUnmix v2 Beat Pooling and γ=1?</title>
<meta name="description" content="Where RiboUnmix v2 recovers the simulated biology better or worse than average pooling, weighted pooling and γ=1, and the conditions that make it fail.">
<style>{CSS}</style>
</head>
<body>
<main class="page">
__BODY__
</main>
<div id="tip" role="tooltip" hidden></div>
<script>{JS}</script>
</body>
</html>
"""


def main() -> None:
    page = build()
    TARGET.write_text(page)
    print(json.dumps(dict(status="written", path=str(TARGET.relative_to(ROOT)), bytes=len(page.encode()),
                          sha256=hashlib.sha256(page.encode()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
