#!/usr/bin/env python3
"""Render Docs/RiboUnmix_weakspot_audit.html from the weak-spot audit tables.

Run from the repository root after analyses/audit_ribounmix_weakspots.py:
  .venv/bin/python analyses/render_ribounmix_weakspot_audit.py

Every number on the page is read from Docs/assets/ribounmix_weakspot_audit_20261101/.
The only hand-entered values are the claims quoted from the audited documents
(DOC_REPLICA_RATIOS and the claim texts) and the two quality-table hashes in
RECORDED_BEFORE_REWRITE, which the manifests no longer hold.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "Docs/assets/ribounmix_weakspot_audit_20261101"
TARGET = ROOT / "Docs/RiboUnmix_weakspot_audit.html"

PANELS = ["all_sixteen", "proposal1_end_motifs", "proposal2_variable_fragments",
          "proposal3_length_gc_pair", "proposal4_protocol_families"]
P4 = "proposal4_protocol_families"
A16 = "all_sixteen"
DEPTHS = [0.25, 2.0, 20.0]
CELL = {"all_sixteen": "All 16", "proposal1_end_motifs": "P1", "proposal2_variable_fragments": "P2",
        "proposal3_length_gc_pair": "P3", "proposal4_protocol_families": "P4"}
COL = {**CELL, "all_sixteen": "All"}
PANEL_LONG = {"all_sixteen": "All 16 libraries", "proposal1_end_motifs": "P1 · end motifs",
              "proposal2_variable_fragments": "P2 · variable fragments", "proposal3_length_gc_pair": "P3 · length & GC",
              "proposal4_protocol_families": "P4 · protocol families"}
CAMPAIGN = {"delta0": "Earlier generator (δ = 0)", "composite": "Composite loss (NB + PCC), fixed α",
            "nb_fixed": "NB only, fixed α = 0.1", "nb_learned": "NB only, learned α", "beta_coupled": "β coupled",
            "beta_decoupled": "β decoupled", "beta_dnso": "β DNSO", "mixed_depth": "Mixed depth",
            "replica_imbalance": "Replica imbalance"}
ARM = {"predicted_gamma_score": "Score weights · τ=2", "predicted_gamma_equal": "Equal weights · τ=2",
       "predicted_gamma_score_tau1": "Score weights · τ=1", "predicted_gamma_score_tau3": "Score weights · τ=3",
       "normalized_gamma_equal": "v1 amplitude · equal", "predicted_unity": "γ=1", "normalized_unity": "γ=1 · v1 amplitude"}
HM_ARMS = ["predicted_gamma_score", "predicted_gamma_equal", "predicted_gamma_score_tau1",
           "predicted_gamma_score_tau3", "normalized_gamma_equal"]
BAL3 = ["composite", "nb_fixed", "nb_learned"]
BETA = ["beta_coupled", "beta_decoupled", "beta_dnso"]
DOCS = {
    "ident": ("Identifiability & NB loss", "RiboUnmix_identifiability_and_nb_loss_analysis.html"),
    "beta": ("Learned α & β sweep", "RiboUnmix_learned_alpha_peak_attenuation_and_beta_analysis.html"),
    "imb": ("Imbalance & mixed depth", "RiboUnmix_imbalanced_replicas_and_mixed_depth_modifications.html"),
    "gpt": ("GPT Depth=20 audit", "RiboUnmix_gpt_depth20_remaining_flaws.html"),
}
# rep2/rep1 ratios as listed in the imbalance document, §7 (claims under test)
DOC_REPLICA_RATIOS = {"proposal1_end_motifs_capture_B1": 3.82, "proposal1_end_motifs_capture_B2": 0.264,
                      "proposal2_variable_fragments_capture_B1": 0.312, "proposal2_variable_fragments_capture_B2": 3.18,
                      "proposal3_length_gc_pair_capture_B1": 8.37, "proposal3_length_gc_pair_capture_B2": 0.119,
                      "proposal4_protocol_families_capture_B1": 0.112, "proposal4_protocol_families_capture_B2": 5.93}
# quality_scores.tsv hashes read from the manifests during this audit on 2026-11-01, before the
# manifests were re-hashed at 21:29-21:30 that evening (they no longer record these values)
RECORDED_BEFORE_REWRITE = {"mixed_depth": ("55585c8f816b", "8cf98fc9134c"),
                           "replica_imbalance": ("eb342ca46a10", "b97520e4d18a")}
MINUS = "−"

P = pd.read_csv(ASSETS / "paired_comparisons.csv")
P["sig"] = P["sig"].astype(str)
M = pd.read_csv(ASSETS / "cell_medians.csv")
S = pd.read_csv(ASSETS / "strata_nb_fixed.csv")
D = pd.read_csv(ASSETS / "depth_change.csv")
R = pd.read_csv(ASSETS / "run_settings.csv")
AB = pd.read_csv(ASSETS / "scope_ab_depth20.csv")
PROV = json.loads((ASSETS / "provenance.json").read_text())
CM_PATH = ASSETS / "computation_manifest.json"
CM = json.loads(CM_PATH.read_text())


# ---------------------------------------------------------------- formatting
def esc(value) -> str:
    return html.escape(str(value), quote=True)


def num(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace("-", MINUS)


def sgn(x: float, nd: int = 3) -> str:
    return f"{x:+.{nd}f}".replace("-", MINUS)


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def dlabel(d: float) -> str:
    return {0.25: "0.25", 2.0: "2", 20.0: "20"}[float(d)]


def cell(panel: str, depth: float) -> str:
    return f"{CELL[panel]} @ E={dlabel(depth)}"


def row(family, campaign, arm, panel, depth, metric="pcc_L_K", ref_arm=None):
    q = P[(P.family == family) & (P.campaign == campaign) & (P.arm == arm) & (P.panel == panel)
          & (P.depth == depth) & (P.metric == metric)]
    if ref_arm is not None:
        q = q[q.ref_arm == ref_arm]
    if len(q) != 1:
        raise KeyError((family, campaign, arm, panel, depth, metric, ref_arm, len(q)))
    return q.iloc[0]


def counts(sub: pd.DataFrame) -> tuple[int, int, int]:
    return int((sub.sig == "+").sum()), int((sub.sig == "0").sum()), int((sub.sig == "-").sum())


def td_delta(r, nd: int = 3) -> str:
    title = f"95% CI [{sgn(r.lo, 4)}, {sgn(r.hi, 4)}]; arm better in {pct(r.win)} of genes"
    if r.sig == "0":
        return f'<td class="num ns" title="{esc(title)}">{sgn(r.med_diff, nd)} <span class="nsmark">ns</span></td>'
    return f'<td class="num" title="{esc(title)}">{sgn(r.med_diff, nd)}</td>'


def cell_mean(campaign: str, arm: str, metric: str) -> float:
    sub = M[(M.campaign == campaign) & (M.arm == arm)]
    if len(sub) != 15:
        raise ValueError((campaign, arm, len(sub)))
    return float(sub[metric].mean())


# ---------------------------------------------------------------- color (OKLab interpolation)
def _lin(c: int) -> float:
    c = c / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c: float) -> int:
    c = min(1.0, max(0.0, c))
    v = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return round(min(1.0, max(0.0, v)) * 255)


def _oklab(hexcol: str):
    r, g, b = (_lin(int(hexcol[i:i + 2], 16)) for i in (1, 3, 5))
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _hex(L: float, a: float, b: float) -> str:
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return "#%02x%02x%02x" % (_gam(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
                              _gam(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
                              _gam(-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s))


def mix(c1: str, c2: str, t: float) -> str:
    a, b = _oklab(c1), _oklab(c2)
    return _hex(*(x + (y - x) * t for x, y in zip(a, b)))


POLES = {"light": {"pos": "#256abf", "neg": "#e34948", "mid": "#e7e8e6"},
         "dark": {"pos": "#6da7ec", "neg": "#e66767", "mid": "#383835"}}
VMAX = 0.03


def diverge(v: float, mode: str) -> str:
    t = max(-1.0, min(1.0, v / VMAX))
    pole = POLES[mode]
    return mix(pole["mid"], pole["pos"] if t > 0 else pole["neg"], abs(t))


def swatch_vars(v: float) -> str:
    return f"--hl:{diverge(v, 'light')};--hd:{diverge(v, 'dark')}"


def tt(title: str, value: str = "", note: str = "", rows: list | None = None) -> str:
    attrs = f' data-tt="1" data-title="{esc(title)}"'
    if rows is not None:
        attrs += f' data-rows="{esc(json.dumps(rows))}"'
    else:
        attrs += f' data-value="{esc(value)}" data-note="{esc(note)}"'
    return attrs


# ---------------------------------------------------------------- figure 1: gamma vs gamma=1 heatmap
def heatmap_svg() -> str:
    label_w, cw, ch, gap, group_gap = 214, 32, 20, 2, 12
    cols = [(d, p) for d in DEPTHS for p in PANELS]

    def x(j: int) -> float:
        return label_w + j * (cw + gap) + (j // 5) * group_gap

    out = []
    for g, d in enumerate(DEPTHS):
        x0, x1 = x(g * 5), x(g * 5 + 4) + cw
        out.append(f'<text class="t-group" x="{(x0 + x1) / 2:.1f}" y="13" text-anchor="middle">E = {dlabel(d)}</text>')
        out.append(f'<line class="rule" x1="{x0}" x2="{x1}" y1="19.5" y2="19.5"/>')
    for j, (d, p) in enumerate(cols):
        out.append(f'<text class="t-axis" x="{x(j) + cw / 2:.1f}" y="35" text-anchor="middle">{COL[p]}</text>')
    y = 46
    for camp in BAL3:
        out.append(f'<text class="t-camp" x="0" y="{y + 12}">{esc(CAMPAIGN[camp])}</text>')
        y += 20
        for arm in HM_ARMS:
            ref = "normalized_unity" if arm.startswith("normalized") else "predicted_unity"
            out.append(f'<text class="t-row" x="{label_w - 10}" y="{y + 14}" text-anchor="end">{esc(ARM[arm])}</text>')
            for j, (d, p) in enumerate(cols):
                r = row("gamma_vs_unity", camp, arm, p, d)
                note = f"95% CI [{sgn(r.lo, 4)}, {sgn(r.hi, 4)}] · γ better in {pct(r.win)} of genes"
                title = f"{CAMPAIGN[camp]} · {ARM[arm]} vs {ARM[ref]} · {cell(p, d)}"
                out.append(f'<rect class="hm-cell" x="{x(j)}" y="{y}" width="{cw}" height="{ch}" rx="2" '
                           f'style="{swatch_vars(r.med_diff)}"{tt(title, sgn(r.med_diff, 4), note)}/>')
                if r.sig == "0":
                    out.append(f'<circle class="ns-dot" cx="{x(j) + cw / 2}" cy="{y + ch / 2}" r="2.4"/>')
            y += ch + gap
        y += 12
    width = x(14) + cw + 2
    return (f'<svg class="chart" viewBox="0 0 {width} {y}" role="img" aria-labelledby="fig1-title">'
            + "".join(out) + "</svg>")


def legend_scale_svg() -> str:
    steps = np.linspace(-VMAX, VMAX, 9)
    out = []
    for i, v in enumerate(steps):
        out.append(f'<rect class="hm-cell" x="{70 + i * 26}" y="2" width="24" height="12" rx="2" style="{swatch_vars(v)}"/>')
    out.append('<text class="t-axis" x="64" y="12" text-anchor="end">γ=1 better</text>')
    out.append(f'<text class="t-axis" x="{70 + 9 * 26 + 6}" y="12">γ better</text>')
    for i, label in ((0, f"{MINUS}0.03"), (4, "0"), (8, "+0.03")):
        out.append(f'<text class="t-axis" x="{70 + i * 26 + 12}" y="28" text-anchor="middle">{label}</text>')
    out.append('<circle class="ns-dot" cx="380" cy="8" r="2.4"/><text class="t-axis" x="388" y="12">interval includes 0</text>')
    return f'<svg class="legend-scale" viewBox="0 0 520 32" aria-hidden="true">{"".join(out)}</svg>'


def heatmap_table() -> str:
    head = "".join(f"<th class='num'>{esc(cell(p, d))}</th>" for d in DEPTHS for p in PANELS)
    body = []
    for camp in BAL3:
        for arm in HM_ARMS:
            tds = "".join(td_delta(row("gamma_vs_unity", camp, arm, p, d), 4) for d in DEPTHS for p in PANELS)
            body.append(f"<tr><th scope='row'>{esc(CAMPAIGN[camp])} · {esc(ARM[arm])}</th>{tds}</tr>")
    return f"<table><thead><tr><th>Campaign · γ arm</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


# ---------------------------------------------------------------- figure 2: small multiples by depth
SERIES = [("pool_equal", "s2", "pool_equal"), ("predicted_unity", "s3", "γ=1"),
          ("predicted_gamma_score", "s1", "γ · score τ=2")]


def small_multiple_svg(panel: str) -> str:
    sub = M[(M.campaign == "nb_fixed") & (M.panel == panel)].set_index(["arm", "depth"])
    xs = {0.25: 62.0, 2.0: 136.0, 20.0: 205.0}
    lo, hi, top, bottom = 0.2, 0.95, 12.0, 160.0

    def y(v: float) -> float:
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    out = []
    for tick in (0.2, 0.4, 0.6, 0.8):
        out.append(f'<line class="grid" x1="40" x2="236" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        out.append(f'<text class="t-axis" x="34" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:.1f}</text>')
    for d, xv in xs.items():
        out.append(f'<text class="t-axis" x="{xv}" y="178" text-anchor="middle">{dlabel(d)}</text>')
    for arm, key, _ in SERIES:
        pts = [(xs[d], y(float(sub.loc[(arm, d), "pcc_L_K"]))) for d in DEPTHS]
        out.append(f'<polyline class="line line-{key}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
        out.extend(f'<circle class="dot dot-{key}" cx="{a:.1f}" cy="{b:.1f}" r="4"/>' for a, b in pts)
    for d, xv in xs.items():
        rows = [[key, label, num(float(sub.loc[(arm, d), "pcc_L_K"]), 4)] for arm, key, label in SERIES]
        out.append(f'<rect class="hit" x="{xv - 34}" y="4" width="68" height="162" tabindex="0"'
                   f'{tt(f"{PANEL_LONG[panel]} · E = {dlabel(d)} · median K-PCC", rows=rows)}/>')
    return (f'<svg class="chart" viewBox="0 0 240 188" role="img" '
            f'aria-label="{esc(PANEL_LONG[panel])}: median K-PCC by depth">{"".join(out)}</svg>')


def small_multiples_table() -> str:
    body = []
    for panel in PANELS:
        for d in DEPTHS:
            vals = "".join(f"<td class='num'>{num(float(M[(M.campaign == 'nb_fixed') & (M.panel == panel) & (M.depth == d) & (M.arm == arm)].pcc_L_K.iloc[0]), 4)}</td>"
                           for arm, _, _ in SERIES)
            body.append(f"<tr><th scope='row'>{esc(cell(panel, d))}</th>{vals}</tr>")
    head = "".join(f"<th class='num'>{esc(label)}</th>" for _, _, label in SERIES)
    return f"<table><thead><tr><th>Cell</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def pool_delta_table() -> str:
    spec = [("γ=1", "predicted_unity", 0.25), ("γ · score τ=2", "predicted_gamma_score", 0.25),
            ("γ · score τ=2", "predicted_gamma_score", 2.0), ("γ · score τ=2", "predicted_gamma_score", 20.0)]
    body = []
    for label, arm, d in spec:
        tds = "".join(td_delta(row("vs_pool_equal", "nb_fixed", arm, p, d)) for p in PANELS)
        body.append(f"<tr><th scope='row'>{esc(label)}</th><td class='num'>{dlabel(d)}</td>{tds}</tr>")
    head = "".join(f"<th class='num'>{CELL[p]}</th>" for p in PANELS)
    return (f"<table><thead><tr><th>Arm (NB only, fixed α)</th><th class='num'>E</th>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>")


# ---------------------------------------------------------------- figure 3: strata at E=20
def _level_name(stratum: str, level: str) -> str:
    if stratum == "traffic_regime":
        return {"dilute": "Dilute", "moderate_traffic": "Moderate traffic", "high_queueing": "High queueing"}[level]
    if stratum == "epi_quartile":
        q, word = re.match(r"(Q\d) \((\w+)", level).groups()
        return f"{q} · {word.lower()}"
    q, rng = re.match(r"(Q\d) \((.*) cod\)", level).groups()
    return f"{q} · {rng.replace('<=', '≤').replace('-', '–')} codons"


STRATA = [("traffic_regime", "Traffic regime", ["dilute", "moderate_traffic", "high_queueing"]),
          ("epi_quartile", "Epistasis quartile", None), ("len_quartile", "Length quartile", None)]


def strata_rows():
    base = S[(S.panel == A16) & (S.depth == 20.0)]
    for stratum, title, order in STRATA:
        sub = base[(base.stratum == stratum)]
        levels = order or sorted(sub.level.unique())
        yield stratum, title, [(lvl, sub[(sub.arm == "predicted_gamma_score") & (sub.ref_arm == "pool_equal") & (sub.level == lvl)].iloc[0],
                                sub[(sub.arm == "predicted_unity") & (sub.ref_arm == "pool_equal") & (sub.level == lvl)].iloc[0])
                               for lvl in levels]


def hbar_path(x0: float, x1: float, y: float, h: float, r: float = 4.0) -> str:
    r = min(r, abs(x1 - x0) / 2, h / 2)
    if x1 >= x0:
        return f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z"
    return f"M{x0:.1f},{y:.1f} H{x1 + r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 + r:.1f},{y + h:.1f} H{x0:.1f} Z"


def strata_svg() -> str:
    left, width, lo, hi = 196.0, 400.0, -0.16, 0.26

    def x(v: float) -> float:
        return left + (v - lo) / (hi - lo) * width

    out, y = [], 26.0
    for tick in (-0.1, 0.0, 0.1, 0.2):
        cls = "axis" if tick == 0 else "grid"
        out.append(f'<text class="t-axis" x="{x(tick):.1f}" y="14" text-anchor="middle">{sgn(tick, 1) if tick else "0"}</text>')
        out.append(f'<line class="{cls}" x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="20" y2="__BOTTOM__"/>')
    for stratum, title, items in strata_rows():
        out.append(f'<text class="t-camp" x="0" y="{y + 12}">{esc(title)}</text>')
        y += 20
        for level, r, u in items:
            name = _level_name(stratum, level)
            out.append(f'<text class="t-row" x="{left - 12}" y="{y + 12}" text-anchor="end">{esc(name)} '
                       f'<tspan class="t-n">n={int(r.n)}</tspan></text>')
            x0, x1 = x(0.0), x(r.med_diff)
            note = (f"95% CI [{sgn(r.lo, 3)}, {sgn(r.hi, 3)}] · model better in {pct(r.win)} of genes · "
                    f"γ=1 − pool_equal: {sgn(u.med_diff, 3)}")
            out.append(f'<path class="bar {"bar-pos" if r.med_diff >= 0 else "bar-neg"}" d="{hbar_path(x0, x1, y, 16)}"'
                       f' tabindex="0"{tt(f"{name} · All 16 @ E=20 · γ score − pool_equal", sgn(r.med_diff, 3), note)}/>')
            anchor, lx = ("start", x1 + 6) if r.med_diff >= 0 else ("end", x1 - 6)
            out.append(f'<text class="t-val" x="{lx:.1f}" y="{y + 12.5}" text-anchor="{anchor}">{sgn(r.med_diff, 3)}</text>')
            y += 24
        y += 8
    svg = "".join(out).replace("__BOTTOM__", f"{y - 8:.1f}")
    return f'<svg class="chart" viewBox="0 0 640 {y:.0f}" role="img" aria-labelledby="fig3-title">{svg}</svg>'


def strata_table() -> str:
    body = []
    for stratum, title, items in strata_rows():
        for level, r, u in items:
            body.append(f"<tr><th scope='row'>{esc(title)} · {esc(_level_name(stratum, level))}</th><td class='num'>{int(r.n)}</td>"
                        f"<td class='num'>{sgn(r.med_diff)}</td><td class='num'>[{sgn(r.lo)}, {sgn(r.hi)}]</td>"
                        f"<td class='num'>{pct(r.win)}</td><td class='num'>{sgn(u.med_diff)}</td></tr>")
    return ("<table><thead><tr><th>Stratum</th><th class='num'>Genes</th><th class='num'>γ score − pool</th>"
            "<th class='num'>95% CI</th><th class='num'>Model better</th><th class='num'>γ=1 − pool</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>")


# ---------------------------------------------------------------- figure 4: beta families vs fixed alpha
def beta_rows():
    for fam in BETA:
        for metric, mlabel in (("pcc_L_K", "K-PCC"), ("local_peak_recall_L_K", "peak recall")):
            sub = P[(P.family == "beta_vs_fixed_alpha") & (P.campaign == fam) & (P.metric == metric)]
            yield fam, mlabel, counts(sub), len(sub)


def beta_svg() -> str:
    left, width = 196.0, 420.0
    out, y = [], 4.0
    last = None
    for fam, mlabel, (wins, ties, losses), total in beta_rows():
        if fam != last:
            out.append(f'<text class="t-camp" x="0" y="{y + 12}">{esc(CAMPAIGN[fam])} (6 β values × 15 cells)</text>')
            y += 20
            last = fam
        out.append(f'<text class="t-row" x="{left - 12}" y="{y + 13}" text-anchor="end">{mlabel}</text>')
        x = left
        for n, cls, label in ((wins, "pos", "β arm better"), (ties, "tie", "no clear difference"), (losses, "neg", "fixed α better")):
            if n == 0:
                continue
            w = n / total * width
            seg_w = max(w - 2, 1)
            note = f"{n} of {total} panel × depth × β comparisons"
            out.append(f'<rect class="seg seg-{cls}" x="{x:.1f}" y="{y}" width="{seg_w:.1f}" height="18" rx="3"'
                       f' tabindex="0"{tt(f"{CAMPAIGN[fam]} · {mlabel} · {label}", str(n), note)}/>')
            if seg_w >= 22:
                out.append(f'<text class="seg-label seg-label-{cls}" x="{x + seg_w / 2:.1f}" y="{y + 13}" text-anchor="middle">{n}</text>')
            x += w
        y += 26
    return f'<svg class="chart" viewBox="0 0 640 {y + 2:.0f}" role="img" aria-labelledby="fig4-title">{"".join(out)}</svg>'


def beta_table() -> str:
    body = "".join(f"<tr><th scope='row'>{esc(CAMPAIGN[f])} · {m}</th><td class='num'>{w}</td><td class='num'>{t}</td>"
                   f"<td class='num'>{l}</td></tr>" for f, m, (w, t, l), _ in beta_rows())
    return ("<table><thead><tr><th>Family · metric</th><th class='num'>β arm better</th><th class='num'>No clear difference</th>"
            f"<th class='num'>Fixed α better</th></tr></thead><tbody>{body}</tbody></table>")


# ---------------------------------------------------------------- facts used in the prose
def facts() -> dict:
    f = {}
    gvu = P[(P.family == "gamma_vs_unity") & (P.metric == "pcc_L_K")]
    real = gvu[gvu.campaign.isin(BAL3) & gvu.arm.isin(HM_ARMS)]
    a16 = real[(real.panel == A16) & (real.depth == 20.0)]
    f["a16_n"], f["a16_neg"] = len(a16), int((a16.sig == "-").sum())
    f["a16_lo"], f["a16_hi"] = float(a16.med_diff.min()), float(a16.med_diff.max())
    bvu = P[(P.family == "beta_vs_unity") & (P.metric == "pcc_L_K")]
    b20, b2 = bvu[(bvu.panel == A16) & (bvu.depth == 20.0)], bvu[(bvu.panel == A16) & (bvu.depth == 2.0)]
    f["b20_n"], f["b20_neg"], f["b2_neg"] = len(b20), int((b20.med_diff < 0).sum()), int((b2.med_diff < 0).sum())
    f["b20_lo"], f["b20_hi"] = float(b20.med_diff.min()), float(b20.med_diff.max())
    gs = real[(real.campaign == "nb_fixed") & (real.arm == "predicted_gamma_score")]
    f["gs_counts"] = counts(gs)
    f["gs_small"] = int((gs.med_diff < 0.005).sum())
    big = gs[gs.med_diff > 0.01].sort_values(["panel", "depth"])
    f["gs_big"] = ", ".join(f"{cell(r.panel, r.depth)} ({sgn(r.med_diff)})" for r in big.itertuples())
    f["tau1"] = {c: int((real[(real.campaign == c) & (real.arm == "predicted_gamma_score_tau1")].sig == "-").sum())
                 for c in ("nb_fixed", "nb_learned")}
    p4c = real[(real.campaign == "composite") & (real.panel == P4) & (real.depth == 0.25)]
    f["p4c_neg"], f["p4c_n"] = int((p4c.sig == "-").sum()), len(p4c)
    f["p4c_lo"], f["p4c_hi"] = float(p4c.med_diff.min()), float(p4c.med_diff.max())
    sel = R[(R.panel == P4) & (R.depth == 0.25) & R.campaign.isin(["composite", "nb_fixed"])]
    f["p4_epochs"] = {c: (sorted(sel[(sel.campaign == c) & sel.arm.isin(HM_ARMS)].best_epoch.astype(int).tolist()),
                          int(sel[(sel.campaign == c) & (sel.arm == "predicted_unity")].best_epoch.iloc[0]))
                      for c in ("composite", "nb_fixed")}
    tr = S[(S.stratum == "traffic_regime") & (S.arm == "predicted_gamma_score")]
    spread_u = tr[tr.ref_arm == "predicted_unity"].groupby(["panel", "depth"]).med_diff.agg(lambda v: v.max() - v.min())
    spread_p = tr[tr.ref_arm == "pool_equal"].groupby(["panel", "depth"]).med_diff.agg(lambda v: v.max() - v.min())
    f["spread_u_med"], f["spread_u_max"] = float(spread_u.median()), float(spread_u.max())
    f["spread_p_a16"] = float(spread_p.loc[(A16, 20.0)])

    # vs pooling
    share = [row("vs_pool_equal", "nb_fixed", "predicted_unity", p, 0.25).med_diff
             / row("vs_pool_equal", "nb_fixed", "predicted_gamma_score", p, 0.25).med_diff for p in PANELS]
    f["share_lo"], f["share_hi"] = min(share), max(share)
    vpe = P[(P.family == "vs_pool_equal") & (P.metric == "pcc_L_K") & P.campaign.isin(["nb_fixed", "nb_learned"])]
    e2 = vpe[(vpe.panel == A16) & (vpe.depth == 2.0)]
    f["e2_neg"], f["e2_n"], f["e2_lo"], f["e2_hi"] = int((e2.sig == "-").sum()), len(e2), float(e2.med_diff.min()), float(e2.med_diff.max())
    e20 = vpe[(vpe.depth == 20.0) & (vpe.panel != P4)]
    f["e20_neg"], f["e20_n"] = int((e20.sig == "-").sum()), len(e20)
    p4 = vpe[(vpe.depth == 20.0) & (vpe.panel == P4) & (vpe.campaign == "nb_fixed")]
    f["p4_20"] = {r.arm: (r.med_diff, r.sig) for r in p4.itertuples()}
    q = P[(P.family == "vs_pool_equal") & (P.metric == "pcc_L_qhat") & P.campaign.isin(["nb_fixed", "nb_learned"]) & (P.depth == 20.0)]
    f["q_lo"], f["q_hi"], f["q_neg"], f["q_n"] = float(q.med_diff.min()), float(q.med_diff.max()), int((q.sig == "-").sum()), len(q)
    st = S[(S.panel == A16) & (S.depth == 20.0) & (S.stratum == "traffic_regime")].set_index(["arm", "ref_arm", "level"])
    f["dil"] = st.loc[("predicted_gamma_score", "pool_equal", "dilute")]
    f["hq"] = st.loc[("predicted_gamma_score", "pool_equal", "high_queueing")]
    f["hq_u"] = st.loc[("predicted_unity", "pool_equal", "high_queueing")]
    md = P[(P.family == "vs_pool_equal") & (P.metric == "pcc_L_K") & (P.campaign == "mixed_depth") & (P.panel == A16)]
    pred = md[md.arm.str.startswith("predicted")]
    f["mix_pred"] = counts(pred)
    f["mix_norm"] = {r.depth: (r.med_diff, r.sig) for r in md[md.arm == "normalized_gamma_equal"].itertuples()}
    mg = gvu[(gvu.campaign == "mixed_depth") & gvu.arm.isin(["predicted_gamma_score", "predicted_gamma_equal"])]
    f["mix_g"] = counts(mg) + (float(mg.med_diff.min()), float(mg.med_diff.max()))
    f["schedules"] = next(c["schedules"] for c in PROV["campaigns"] if c["campaign"] == "mixed_depth")

    # why
    dc = D[D.campaign == "nb_fixed"].set_index(["arm", "panel"])
    f["dc"] = dc
    gm = M[(M.campaign == "nb_fixed") & (M.arm == "predicted_gamma_score") & (M.panel == A16)].set_index("depth")
    f["rmse_g"] = (float(gm.loc[0.25, "rmse_log_gamma_centered"]), float(gm.loc[20.0, "rmse_log_gamma_centered"]))
    f["lh"] = [float(gm.loc[d, "pcc_L_reference_consensus"]) for d in DEPTHS]
    nbc = P[(P.family == "nbonly_vs_composite") & (P.depth <= 2.0)]
    f["nbc_k"] = {a: nbc[(nbc.arm == a) & (nbc.metric == "pcc_L_K")] for a in ("predicted_gamma_score", "predicted_gamma_equal", "predicted_gamma_score_tau3")}
    f["nbc_g"] = nbc[(nbc.arm == "predicted_gamma_score") & (nbc.metric == "rmse_log_gamma_centered")]
    f["mean_comp"], f["mean_nb"] = cell_mean("composite", "predicted_gamma_score", "pcc_L_K"), cell_mean("nb_fixed", "predicted_gamma_score", "pcc_L_K")
    ab = AB.set_index(["panel", "readout"])
    f["ab"] = ab
    f["unmix_wins"] = [p for p in PANELS if ab.loc[(p, "B1_unmix_raw_equal"), "pcc_L_K"] > ab.loc[(p, "B0_pool_equal"), "pcc_L_K"]]
    variants = [r for r in AB.readout.unique() if re.match(r"B[4-9]_", r)]
    f["n_variants"] = len(variants)
    best = AB[(AB.panel == A16) & AB.readout.isin(variants)].sort_values("pcc_L_K").iloc[-1]
    f["best_b16"] = (best.readout, float(best.pcc_L_K))
    f["beta_rows"] = list(beta_rows())
    f["means"] = {key: (cell_mean(c, a, "pcc_L_K"), cell_mean(c, a, "local_peak_recall_L_K")) for key, (c, a) in {
        "fixed": ("nb_fixed", "predicted_gamma_score"), "learned": ("nb_learned", "predicted_gamma_score"),
        "coupled": ("beta_coupled", "predicted_gamma_score_beta0p4"), "decoupled": ("beta_decoupled", "predicted_gamma_score_beta0p4"),
        "dnso": ("beta_dnso", "predicted_gamma_score_beta0p4"), "composite": ("composite", "predicted_gamma_score")}.items()}
    beta_means = {(fam, b): (cell_mean(fam, f"predicted_gamma_score_beta{b}", "pcc_L_K"),
                             cell_mean(fam, f"predicted_gamma_score_beta{b}", "local_peak_recall_L_K"))
                  for fam in BETA for b in ("0p1", "0p2", "0p4", "0p6", "0p8", "1p0")}
    fixed_k, fixed_p = f["means"]["fixed"]
    f["beta_n"] = len(beta_means)
    f["beta_over_k"] = sorted(((v[0] - fixed_k, fam, b) for (fam, b), v in beta_means.items() if v[0] > fixed_k), reverse=True)
    f["beta_over_p"] = sorted(((v[1] - fixed_p, fam, b) for (fam, b), v in beta_means.items() if v[1] > fixed_p), reverse=True)

    # settings and selection
    logged = R[R.best_epoch.notna()]
    f["logged"], f["sel_ok"] = len(logged), int((R.selected_is_val_minimum == 1.0).sum())
    f["sel_checked"] = int(R.selected_is_val_minimum.notna().sum())
    f["extra_ckpt"] = int((R.n_best_checkpoint_files > 1).sum())
    f["epochs_med"] = float(logged.epochs.median())
    with_max = R[R.max_epochs.notna() & R.epochs.notna()]
    f["hit_max"] = int((with_max.epochs >= with_max.max_epochs).sum())
    f["gap_lo"], f["gap_hi"] = (float(logged.groupby("campaign").second_best_gap_rel.median().min()),
                                float(logged.groupby("campaign").second_best_gap_rel.median().max()))
    early = logged[logged.best_epoch <= 3]
    f["early_n"] = len(early)
    f["early_cells"] = sorted({cell(r.panel, r.depth) for r in early.itertuples()})
    f["imb_modes"] = R[R.campaign == "replica_imbalance"].groupby("arm")[["cross_replica_scale_mode", "replica_exposure_offset", "amplitude_mode", "alpha_mode"]].first()
    f["gt_dirs"] = sorted(R[R.source == "config"].ground_truth_latent.dropna().unique())
    f["kappa"] = pd.DataFrame(PROV["replica_kappa"]).set_index("library")
    f["cells_total"] = sum(PROV["cells_per_campaign"].values())
    f["cells_real"] = f["cells_total"] - PROV["cells_per_campaign"]["delta0"]
    f["camp"] = {c["campaign"]: c for c in PROV["campaigns"]}
    f["gpt"] = row("vs_pool_equal", "beta_dnso", "predicted_gamma_score_beta0p4", A16, 20.0)
    eq = P[(P.family == "equal_vs_score") & (P.panel == A16)]
    f["eq_mixed"] = eq[eq.campaign == "mixed_depth"]
    f["eq_bal"] = eq[eq.campaign.isin(BAL3)]
    f["eq_imb"] = eq[eq.campaign == "replica_imbalance"]
    d0 = gvu[(gvu.campaign == "delta0") & (gvu.arm == "predicted_gamma_score")]
    f["d0"] = counts(d0)
    f["d0_neg"] = ", ".join(cell(r.panel, r.depth) for r in d0[d0.sig == "-"].sort_values(["depth", "panel"]).itertuples())
    d0p = [row("vs_pool_equal", "delta0", "predicted_unity", p, 20.0).med_diff for p in PANELS]
    d0g = [row("vs_pool_equal", "delta0", "predicted_gamma_score", p, 20.0).med_diff for p in PANELS]
    f["d0_pool"] = (min(d0p), max(d0p), min(d0g), max(d0g))
    comp = [row("vs_pool_equal", "composite", "predicted_unity", p, 0.25).med_diff for p in PANELS]
    f["comp_u"] = (min(comp), max(comp))
    shares = PROV["reference_weight_shares_all16"]
    f["p3_share"] = [shares[k]["proposal3"] for k in ("0p25", "2", "20")]
    f["train_n"] = f["camp"]["nb_fixed"]["fold_counts"]["train"]
    return f


F = facts()


# ---------------------------------------------------------------- page sections
def chip(kind: str) -> str:
    icon, label = {"crit": ("✕", "Contradicted"), "warn": ("?", "Unsupported"),
                   "serious": ("!", "Needs correction"), "good": ("✓", "Holds")}[kind]
    return f'<span class="chip"><span class="chip-icon chip-{kind}" aria-hidden="true">{icon}</span>{label}</span>'


def doc(key: str, section: str = "") -> str:
    name, href = DOCS[key]
    return f'<a href="{href}">{esc(name)}</a>{(" · " + esc(section)) if section else ""}'


def claims_rows() -> list[tuple[str, str, str, str]]:
    ab, k = F["ab"], F["kappa"]
    eb = ", ".join(f"line {h.rsplit(':', 1)[1]}" for h in PROV["eb_literal_lines"])
    nbk = F["nbc_k"]
    worse = {a: int((v.med_diff < 0).sum()) for a, v in nbk.items()}
    imb = F["imb_modes"]
    raw = sorted(a for a, r in imb.iterrows() if r.cross_replica_scale_mode == "raw_transfer")
    tgt = sorted(a for a, r in imb.iterrows() if r.cross_replica_scale_mode == "target_replica")
    wrong = sum(1 for lib, claimed in DOC_REPLICA_RATIOS.items() if abs(np.log(claimed / k.loc[lib, "measured_rep2_over_rep1"])) > np.log(1.25))
    a_kappa = k[k.index.str.endswith(("_A1", "_A2"))].designed_kappa
    mixed_eq = F["eq_mixed"]
    eq_pos, eq_n = int((mixed_eq.med_diff > 0).sum()), len(mixed_eq)
    cmix = F["camp"]["mixed_depth"]
    gpt = F["gpt"]
    m = F["means"]
    p4row = ab.loc[(P4, "A1_native_L_bio")]
    p4pool = ab.loc[(P4, "B0_pool_equal")]
    return [
        ("ident", "§1.6 Solution A", "An empirical-Bayes readout reaches 0.9112 on all 16 libraries at E=20, ‘verified on all 1,920 test transcripts’.", "warn",
         f"0.9112 is typed into <code>analyses/analyze_and_render_realistic_tasep_results.py</code> ({eb}); no function in the repository computes it. "
         f"The count-using readouts that were computed reach {num(F['best_b16'][1], 4)} at best (<code>{F['best_b16'][0]}</code>), below pool_equal ({num(ab.loc[(A16, 'B0_pool_equal'), 'pcc_L_K'], 4)})."),
        ("ident", "Part 1", "v2 beats the equal and weighted averages by +0.19 to +0.52 at E=0.25 because it unmixes technical bias.", "serious",
         f"γ=1, which does no unmixing, beats pool_equal by {sgn(F['comp_u'][0], 2)} to {sgn(F['comp_u'][1], 2)} in the same campaign. The margin comes from the sequence prior."),
        ("ident", "§1.5 Mechanism 4", "K-PCC is lower at E=20 than at E=0.25 because the 0.5 raw + 0.5 VST PCC loss overfits training spikes.", "crit",
         f"The NB-only campaign has no PCC terms and shows the same drop: all 16 {sgn(F['dc'].loc[('predicted_gamma_score', A16), 'med_diff'])}, "
         f"P4 {sgn(F['dc'].loc[('predicted_gamma_score', P4), 'med_diff'])} (paired, E=0.25 → 20)."),
        ("ident", "§1.5 Mechanism 2", "Training uses N_train = 7,680 transcripts.", "crit",
         f"Every campaign manifest lists {F['train_n']:,} training genes (plus 1,920 validation and 1,920 test)."),
        ("ident", "§1.5 Mechanism 3", "P3's share of the reference weights falls from 56.0% (E=0.25) and 50.65% (E=2) to 35.8% (E=20).", "serious",
         f"The frozen weights give {pct(F['p3_share'][0])}, {pct(F['p3_share'][1])} and {pct(F['p3_share'][2])}. The direction holds; the low-depth values are off."),
        ("ident", "Part 3", "Switching to the NB-only loss is ‘both theoretically and empirically superior’.", "crit",
         f"NB-only lowers K-PCC in {worse['predicted_gamma_score']} of 10 E≤2 cells for γ score τ=2 ({worse['predicted_gamma_equal']} for equal weights, {worse['predicted_gamma_score_tau3']} for τ=3). "
         f"Mean K-PCC over 15 cells: {num(F['mean_nb'], 4)} NB-only vs {num(F['mean_comp'], 4)} composite. NB-only does cut the γ error."),
        ("ident", "§1.5 cross-campaign proof", "On the δ=0 generator v2 beats pool_equal everywhere, which proves epistasis is the E=20 cap.", "serious",
         f"On that generator γ=1 beats pooling by about as much ({sgn(F['d0_pool'][0], 3)} to {sgn(F['d0_pool'][1], 3)} at E=20, vs {sgn(F['d0_pool'][2], 3)} to {sgn(F['d0_pool'][3], 3)} for γ), "
         f"and γ loses to γ=1 at {F['d0_neg']}."),
        ("beta", "§6.1", "DNSO β=0.4 is the best single setting across all 15 cells (★).", "crit",
         f"Its own table, and the recomputation, put fixed α = 0.1 ahead: mean K-PCC {num(m['fixed'][0], 4)} vs {num(m['dnso'][0], 4)}, "
         f"mean peak recall {num(m['fixed'][1], 4)} vs {num(m['dnso'][1], 4)}."),
        ("beta", "§7.1", "Learning γ beats γ=1 in 14 of 15 cells.", "serious",
         f"That count picks the best β per cell on the test genes. With any single β, γ loses to γ=1 on all 16 libraries at E=20 "
         f"({F['b20_neg']} of {F['b20_n']} settings) and at E=2 ({F['b2_neg']} of {F['b20_n']})."),
        ("beta", "§7.3", "Dividing the observed counts by γ̂ (Y/γ̂) bridges the E=20 gap to pooling.", "crit",
         f"Y/γ̂ loses to pool_equal in {5 - len(F['unmix_wins'])} of 5 panels (all 16: {num(ab.loc[(A16, 'B1_unmix_raw_equal'), 'pcc_L_K'], 4)} vs {num(ab.loc[(A16, 'B0_pool_equal'), 'pcc_L_K'], 4)}); "
         f"it wins only {', '.join(CELL[p] for p in F['unmix_wins'])}, by {sgn(ab.loc[(F['unmix_wins'][0], 'B1_unmix_raw_equal'), 'pcc_L_K'] - ab.loc[(F['unmix_wins'][0], 'B0_pool_equal'), 'pcc_L_K'], 4)}."),
        ("beta", "§8", "Count unmixing beats or ties pool_equal on median PCC in all five panels.", "serious",
         f"Each panel's winner was picked among {F['n_variants']} blend and MAP variants on the test genes. On all 16 libraries even the best ({num(F['best_b16'][1], 4)}) is below pool_equal."),
        ("beta", "§8", "The sequence-only model recovers 12,434 more true peaks than pooling.", "serious",
         f"Peak recall has no false-positive penalty. In P4 the model calls {int(p4row.peaks_pred_total):,} peaks for {int(p4row.peaks_true_total):,} true ones; "
         f"precision {num(p4row.precision, 3)} vs {num(p4pool.precision, 3)} for pooling."),
        ("imb", "§3", "180 tasks over 4 mixed-depth schedules, including family_contrast_mix.", "crit",
         f"The manifest has {len(F['schedules'])} schedules ({', '.join(F['schedules'].values())}) × 5 panels × "
         f"{len(cmix['arms'])} arms = {cmix['tasks']} tasks."),
        ("imb", "§3.1, §7.1, §7.2", "Results for the pool_score_01 and pool_score_01_shape_balanced baselines.", "warn",
         "No campaign output has these arms, and no script, table or asset in the repository produces them."),
        ("imb", "§7", "The 8 A libraries have balanced replicas; the B libraries have the listed rep2/rep1 ratios.", "crit",
         f"The A libraries were designed at {num(a_kappa.min(), 2)}–{num(a_kappa.max(), 2)}×. {wrong} of the 8 listed B ratios disagree with the data by more than 25% (table below)."),
        ("imb", "§7.3", "Replica offsets cut the cross-replica NLL by 0.185 at E=20.", "serious",
         f"The offset arm is scored with {imb.loc['predicted_gamma_score_offset_beta0p4', 'cross_replica_scale_mode']}, its comparator "
         f"<code>predicted_gamma_score_beta0p4</code> with {imb.loc['predicted_gamma_score_beta0p4', 'cross_replica_scale_mode']}, "
         f"so the NLL gap mixes the offset with a change of metric. In this campaign {len(raw)} arms use raw_transfer and {len(tgt)} use target_replica."),
        ("imb", "§7, takeaway 2", "QC score weights beat equal weights at every depth.", "serious",
         f"True in this campaign, but in the mixed-depth campaign equal weights beat score weights in {eq_pos} of {eq_n} "
         f"all-16 comparisons (equal − score from {sgn(mixed_eq.med_diff.min())} to {sgn(mixed_eq.med_diff.max())})."),
        ("imb", "§3.4", "Neural RiboUnmix beats all pooling baselines under mixed depths.", "serious",
         f"Not on K-PCC against pool_equal: on all 16 libraries the predicted-amplitude arms lose or tie in every schedule "
         f"({F['mix_pred'][0]} better / {F['mix_pred'][1]} no difference / {F['mix_pred'][2]} worse). §3.3 compares against the weaker pool_score."),
        ("gpt", "§2", "DNSO β=0.4 trails pool_equal on all 16 libraries at E=20 by a paired median of −0.0570, winning 26.5% of genes.", "good",
         f"Reproduced: {sgn(gpt.med_diff, 4)}, model better in {100 * gpt.win:.1f}% of genes."),
        ("gpt", "§7", "The empirical-Bayes 0.9112 is unverified.", "good",
         "Confirmed (first row of this table)."),
    ]


def claims_table() -> str:
    body = []
    for key, section, claim, verdict, evidence in claims_rows():
        body.append(f"<tr><td><p class='claim'>“{esc(claim)}”</p><p class='src'>{doc(key, section)}</p></td>"
                    f"<td>{chip(verdict)}</td><td>{evidence}</td></tr>")
    return ("<table class='claims'><thead><tr><th>Claim</th><th>Verdict</th><th>What the saved results show</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>")


def kappa_table() -> str:
    k = F["kappa"]
    body = []
    for lib, claimed in DOC_REPLICA_RATIOS.items():
        r = k.loc[lib]
        off = abs(np.log(claimed / r.measured_rep2_over_rep1)) > np.log(1.25)
        body.append(f"<tr><th scope='row'><code>{esc(lib)}</code></th><td class='num'>{num(claimed, 3)}</td>"
                    f"<td class='num'>{num(r.designed_rep2_over_rep1, 3)}</td><td class='num'>{num(r.measured_rep2_over_rep1, 3)}</td>"
                    f"<td>{'disagrees' if off else 'agrees'}</td></tr>")
    return ("<table><thead><tr><th>Library</th><th class='num'>Document (rep2/rep1)</th><th class='num'>Designed</th>"
            f"<th class='num'>Measured, E=20</th><th>Document</th></tr></thead><tbody>{''.join(body)}</tbody></table>")


def settings_table() -> str:
    body = []
    for camp in ["delta0", "composite", "nb_fixed", "nb_learned", *BETA, "mixed_depth", "replica_imbalance"]:
        sub = R[R.campaign == camp]
        loss = "NB + 0.5 raw PCC + 0.5 VST PCC" if (sub.raw_pcc_weight.fillna(0) > 0).any() else "NB only"
        alpha = " / ".join(sorted(sub.alpha_mode.dropna().unique()))
        modes = sorted(sub.experiment_mode.dropna().unique())
        betas = sorted({float(b) for b in sub.beta.dropna()})
        short = {"mean_gradient_reweighted_nb": "coupled", "decoupled_nb_mean_gradient": "decoupled", "domain_normalized_shape_only_nb": "DNSO"}
        beta = ("none" if betas == [0.0] else ", ".join(f"{b:g}" for b in betas if b > 0) + " · " + ", ".join(short.get(m, m) for m in modes if m not in ("fixed_alpha", "standard_nb")))
        amp = " / ".join(sorted(sub.amplitude_mode.dropna().unique()))
        taus = " / ".join(f"{t:g}" for t in sorted(sub.reference_power_tau.dropna().unique()))
        src = f"{int((sub.source == 'config').sum())} / {len(sub)}"
        body.append(f"<tr><th scope='row'>{esc(CAMPAIGN[camp])}</th><td class='num'>{src}</td><td>{esc(loss)}</td><td>{esc(alpha)}</td>"
                    f"<td>{esc(beta)}</td><td>{esc(amp)}</td><td class='num'>{esc(taus)}</td></tr>")
    return ("<table><thead><tr><th>Campaign</th><th class='num'>Fits read from config</th><th>Loss</th><th>α</th><th>Mean-gradient β</th>"
            f"<th>Amplitude</th><th class='num'>Gauge τ</th></tr></thead><tbody>{''.join(body)}</tbody></table>")


def build() -> str:
    f = F
    w, t, l = f["gs_counts"]
    dc = f["dc"]
    ab = f["ab"]
    cmix = f["camp"]["mixed_depth"]
    cimb = f["camp"]["replica_imbalance"]
    local = {c: (int((R[R.campaign == c].source == "config").sum()), int(R[R.campaign == c].best_epoch.notna().sum()))
             for c in ("mixed_depth", "replica_imbalance")}
    drift = sorted({len(c["code_files_changed"]) for c in PROV["campaigns"] if c["campaign"] not in ("mixed_depth", "replica_imbalance")})
    untracked = [p for p, tracked in PROV["v2_files_git_tracked"].items() if not tracked]
    commit = PROV["v2_model_last_commit"].split()
    p4_20 = f["p4_20"]
    mixn = f["mix_norm"]
    sched = {float(k): v.replace("_mix", "").replace("_", "-") for k, v in f["schedules"].items()}
    manifest_sha = hashlib.sha256(CM_PATH.read_bytes()).hexdigest()

    depth_rows = "".join(
        f"<tr><th scope='row'>{esc(PANEL_LONG[p])}</th>"
        + "".join(f"<td class='num'>{sgn(dc.loc[(a, p), 'med_diff'])}</td><td class='num'>{pct(dc.loc[(a, p), 'frac_worse'])}</td>"
                  for a in ("predicted_unity", "predicted_gamma_score"))
        + "</tr>" for p in PANELS)
    nbc_rows = "".join(
        f"<tr><th scope='row'>{esc(cell(r.panel, r.depth))}</th>{td_delta(r)}"
        f"{td_delta(f['nbc_g'][(f['nbc_g'].panel == r.panel) & (f['nbc_g'].depth == r.depth)].iloc[0])}</tr>"
        for r in f["nbc_k"]["predicted_gamma_score"].sort_values(["depth", "panel"]).itertuples())
    ab_rows = "".join(
        f"<tr><th scope='row'>{esc(PANEL_LONG[p])}</th><td class='num'>{num(ab.loc[(p, 'B0_pool_equal'), 'pcc_L_K'], 4)}</td>"
        f"<td class='num'>{num(ab.loc[(p, 'B1_unmix_raw_equal'), 'pcc_L_K'], 4)}</td>"
        f"<td class='num'>{sgn(ab.loc[(p, 'B1_unmix_raw_equal'), 'pcc_L_K'] - ab.loc[(p, 'B0_pool_equal'), 'pcc_L_K'], 4)}</td>"
        f"<td class='num'>{num(ab.loc[(p, 'A1_native_L_bio'), 'pcc_L_K'], 4)}</td></tr>" for p in PANELS)
    mean_rows = "".join(
        f"<tr><th scope='row'>{esc(label)}</th><td class='num'>{num(f['means'][k][0], 4)}</td><td class='num'>{num(f['means'][k][1], 4)}</td></tr>"
        for k, label in (("fixed", "Fixed α = 0.1, no β (NB only)"), ("learned", "Learned α, no β"), ("coupled", "Learned α, β coupled 0.4"),
                         ("decoupled", "Learned α, β decoupled 0.4"), ("dnso", "Learned α, β DNSO 0.4"), ("composite", "Fixed α, composite loss")))
    other_rows = []
    gvu = P[(P.family == "gamma_vs_unity") & (P.metric == "pcc_L_K")]
    for camp, arm, label, note in (
            ("mixed_depth", "predicted_gamma_score", "Mixed depth · score weights", "matched γ=1"),
            ("mixed_depth", "predicted_gamma_equal", "Mixed depth · equal weights", "matched γ=1"),
            ("replica_imbalance", "predicted_gamma_score", "Replica imbalance · score weights", "matched γ=1"),
            ("delta0", "predicted_gamma_score", "Earlier generator (δ = 0) · score weights", "matched γ=1"),
            ("beta_dnso", "predicted_gamma_score_beta0p4", "β DNSO 0.4 vs learned-α γ=1", "other campaign; loss differs")):
        sub = gvu[(gvu.campaign == camp) & (gvu.arm == arm)] if camp != "beta_dnso" else \
            P[(P.family == "beta_vs_unity") & (P.metric == "pcc_L_K") & (P.campaign == camp) & (P.arm == arm)]
        a, b, c = counts(sub)
        other_rows.append(f"<tr><th scope='row'>{esc(label)}</th><td class='num'>{a} / {b} / {c}</td>"
                          f"<td class='num'>{sgn(sub.med_diff.min())} to {sgn(sub.med_diff.max())}</td><td>{esc(note)}</td></tr>")
    early = ", ".join(f["early_cells"])
    imb = f["imb_modes"]
    imb_rows = "".join(f"<tr><th scope='row'><code>{esc(a)}</code></th><td>{esc(r.alpha_mode)}</td><td>{esc(r.amplitude_mode)}</td>"
                       f"<td>{esc(r.cross_replica_scale_mode)}</td><td>{esc(r.replica_exposure_offset)}</td></tr>"
                       for a, r in imb.iterrows())

    body = f"""
<header class="masthead">
  <p class="eyebrow">Results audit · RiboUnmix v2 · realistic TASEP campaigns</p>
  <h1>RiboUnmix v2 Weak-Spot Audit</h1>
  <p class="lede">Learning the per-library bias γ gives a small, nearly constant gain over the same model without bias correction (γ=1), and that gain turns into a loss on the 16-library panel at high depth. Almost all of the model's advantage over count pooling comes from its sequence prior, which γ=1 shares; at E ≥ 2 pooling wins. Several headline claims in the four audited documents do not survive a check against the saved per-gene results.</p>
  <dl class="meta">
    <div><dt>Date</dt><dd>1 November 2026</dd></div>
    <div><dt>Scope</dt><dd>8 realistic campaigns + δ=0 control</dd></div>
    <div><dt>Test genes</dt><dd>1,920 held out</dd></div>
    <div><dt>Fits</dt><dd>seed 42, saved checkpoints</dd></div>
    <div><dt>Intervals</dt><dd>1,000 gene-bootstrap resamples</dd></div>
    <div><dt>New training</dt><dd>none</dd></div>
  </dl>
  <nav class="toc" aria-label="Sections">
    <a href="#verdict">Short version</a><a href="#reading">Reading the numbers</a><a href="#gamma">γ vs γ=1</a><a href="#pooling">Model vs pooling</a>
    <a href="#why">Why</a><a href="#settings">Settings</a><a href="#claims">Document claims</a><a href="#provenance">Reproducibility</a><a href="#next">What to change</a>
  </nav>
</header>

<section id="verdict">
  <h2>The short version</h2>
  <ul class="findings">
    <li><strong>γ never helps on all 16 libraries at E=20.</strong> {f['a16_neg']} of {f['a16_n']} γ arms in the three balanced campaigns lose significantly to their matched γ=1 ({sgn(f['a16_lo'])} to {sgn(f['a16_hi'])}), and {f['b20_neg']} of {f['b20_n']} learned-α β settings lose there too.</li>
    <li><strong>Elsewhere the gain is small and uniform.</strong> The fixed-α NB arm beats γ=1 in {w} of 15 cells, by less than 0.005 in {f['gs_small']} of them. The gain is the same for dilute, trafficked and queued genes.</li>
    <li><strong>The win over pooling belongs to the sequence prior.</strong> At E=0.25, γ=1 already has {pct(f['share_lo'])}–{pct(f['share_hi'])} of γ's margin over pool_equal. On all 16 libraries pooling beats {f['e2_neg']} of {f['e2_n']} arms already at E=2; at E=20 it wins everywhere except P4.</li>
    <li><strong>More reads make the model worse.</strong> From E=0.25 to E=20 the fixed-α NB model loses K-PCC in all five panels (P4 {sgn(dc.loc[('predicted_gamma_score', P4), 'med_diff'])}), while the γ error keeps falling.</li>
    <li><strong>β weighting only repairs what learning α breaks.</strong> No β family beats plain fixed α = 0.1, and mixed depth is the one design where γ clearly earns its keep.</li>
  </ul>
</section>

<section id="reading">
  <h2>Reading the numbers</h2>
  <dl class="defs">
    <div><dt>K-PCC</dt><dd>Pearson correlation between a gene's predicted profile and its true dwell profile K over all CDS codons. Summaries are medians over the 1,920 test genes.</dd></div>
    <div><dt>γ=1</dt><dd><code>predicted_unity</code>: the same network with the per-library bias correction switched off.</dd></div>
    <div><dt>pool_equal</dt><dd>The gene's raw counts averaged over all libraries and both replicates. It sees the test gene's counts; the model never does.</dd></div>
    <div><dt>Cell</dt><dd>One panel at one nominal depth E, written “P4 @ E=20”. Five panels × three depths give 15 cells per arm.</dd></div>
    <div><dt>Paired Δ</dt><dd>Median over genes of (arm − reference), positive when the arm is better. “ns” marks a 95% interval that includes 0. All fits use one training seed, so the intervals do not cover seed-to-seed variation.</dd></div>
    <div><dt>Matched</dt><dd>A γ=1 control trained with the same α mode, loss, amplitude mode and selection metric as the γ arm it is compared with.</dd></div>
  </dl>
</section>

<section id="gamma">
  <h2><span class="sec-num">1</span>Learning γ versus γ=1</h2>
  <p class="prose">Each γ arm is compared with the γ=1 run from the same campaign, gene by gene. Blue cells are where learning γ helps; red cells are where it hurts.</p>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 1</span><span id="fig1-title">Paired ΔK-PCC, γ arm minus matched γ=1</span></figcaption>
    {legend_scale_svg()}
    <div class="scroll wide">{heatmap_svg()}</div>
    <p class="caption">Color saturates at ±0.03. Hover a cell for its interval; the table view lists every value.</p>
    <details class="tableview"><summary>Table view</summary><div class="scroll">{heatmap_table()}</div></details>
  </figure>
  <ul class="prose points">
    <li><strong>All 16 @ E=20 is below zero in every row.</strong> {f['a16_neg']} of {f['a16_n']} comparisons are significantly negative. With learned α, all {f['b20_n']} β settings also lose there ({sgn(f['b20_lo'])} to {sgn(f['b20_hi'])}), and {f['b2_neg']} of {f['b20_n']} lose at E=2.</li>
    <li><strong>Gains above 0.01 are rare.</strong> For the fixed-α NB arm (score weights, τ=2) they occur only at {f['gs_big']}. Its full record is {w} better, {t} no difference, {l} worse.</li>
    <li><strong>The gain doesn't target particular genes.</strong> Across the three traffic regimes the γ − γ=1 difference varies by a median of {num(f['spread_u_med'], 4)} per cell (at most {num(f['spread_u_max'], 4)}). The model-versus-pooling gap varies by {num(f['spread_p_a16'], 3)} across the same strata on all 16 @ E=20.</li>
    <li><strong>τ=1 is the weakest gauge.</strong> It loses to γ=1 in {f['tau1']['nb_fixed']} cells with fixed α and {f['tau1']['nb_learned']} with learned α.</li>
    <li><strong>P4 @ E=0.25 is undertrained for the γ arms.</strong> {f['p4c_neg']} of {f['p4c_n']} composite-loss γ arms lose to γ=1 ({sgn(f['p4c_lo'])} to {sgn(f['p4c_hi'])}). Those runs were selected at epochs {', '.join(map(str, f['p4_epochs']['composite'][0]))}, against epoch {f['p4_epochs']['composite'][1]} for γ=1 (NB only: {', '.join(map(str, f['p4_epochs']['nb_fixed'][0]))} vs {f['p4_epochs']['nb_fixed'][1]}).</li>
  </ul>
  <h3>Other designs</h3>
  <div class="scroll"><table>
    <thead><tr><th>Design · γ arm</th><th class="num">Cells better / ns / worse</th><th class="num">Range of Δ</th><th>Control</th></tr></thead>
    <tbody>{''.join(other_rows)}</tbody>
  </table></div>
  <p class="prose">Mixed depth is the one design where γ clearly helps: {f['mix_g'][0]} of {sum(f['mix_g'][:3])} matched comparisons favour γ, by {sgn(f['mix_g'][3])} to {sgn(f['mix_g'][4])}. A likely reason, not tested here: without γ the shared profile follows the one deep library in each family and inherits its bias.</p>
</section>

<section id="pooling">
  <h2><span class="sec-num">2</span>The model versus pooling</h2>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 2</span><span id="fig2-title">Median K-PCC by sequencing depth, NB only with fixed α</span></figcaption>
    <ul class="legend" aria-label="Series">
      <li><span class="key key-s1"></span>γ · score τ=2</li><li><span class="key key-s3"></span>γ=1</li><li><span class="key key-s2"></span>pool_equal</li>
    </ul>
    <div class="multiples">
      {''.join(f'<div class="multiple"><p class="multiple-title">{esc(PANEL_LONG[p])}</p>{small_multiple_svg(p)}</div>' for p in PANELS)}
    </div>
    <p class="caption">Horizontal axis: nominal depth E (0.25, 2, 20 reads per codon before capture). The two model lines overlap almost everywhere; pooling climbs past them.</p>
    <details class="tableview"><summary>Table view</summary><div class="scroll">{small_multiples_table()}</div></details>
  </figure>
  <div class="scroll"><table class="compact">
    <caption>Paired ΔK-PCC against pool_equal (positive = model better)</caption>
    {pool_delta_table()[7:-8]}
  </table></div>
  <ul class="prose points">
    <li><strong>γ=1 holds {pct(f['share_lo'])}–{pct(f['share_hi'])} of the E=0.25 margin.</strong> The advantage at low depth comes from predicting a smooth profile from sequence, which γ=1 does just as well.</li>
    <li><strong>All 16 @ E=2 already favours pooling.</strong> {f['e2_neg']} of {f['e2_n']} neural arms (fixed and learned α) lose there ({sgn(f['e2_lo'])} to {sgn(f['e2_hi'])}).</li>
    <li><strong>At E=20 pooling wins outside P4.</strong> {f['e20_neg']} of {f['e20_n']} arm × panel comparisons on all 16 and P1–P3 are significantly negative. In P4 the sign depends on the arm: τ=3 {sgn(p4_20['predicted_gamma_score_tau3'][0])}, score weights {sgn(p4_20['predicted_gamma_score'][0])}, γ=1 {sgn(p4_20['predicted_unity'][0])}.</li>
    <li><strong>On realized occupancy q̄ the model loses everywhere at E=20</strong> ({sgn(f['q_hi'], 2)} to {sgn(f['q_lo'], 2)}).</li>
  </ul>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 3</span><span id="fig3-title">Who loses at E=20: γ score minus pool_equal on all 16 libraries, by gene group</span></figcaption>
    <div class="scroll mid">{strata_svg()}</div>
    <p class="caption">Paired median ΔK-PCC within each group; groups come from the simulator's biological metadata. Hover a bar for its interval and the γ=1 value.</p>
    <details class="tableview"><summary>Table view</summary><div class="scroll">{strata_table()}</div></details>
  </figure>
  <p class="prose">The model wins only on the {int(f['hq'].n)} heavily queued genes ({sgn(f['hq'].med_diff)}, better in {pct(f['hq'].win)} of them), and γ=1 wins there by the same amount ({sgn(f['hq_u'].med_diff)}). On the {int(f['dil'].n)} dilute genes it loses by {num(abs(f['dil'].med_diff))} and is better in only {pct(f['dil'].win)}. Losses grow with epistasis and with gene length, which is where the test gene's own counts carry information a sequence-only predictor can't have.</p>
  <p class="prose">Under mixed depth, the predicted-amplitude arms still tie or lose to pool_equal on all 16 libraries in every schedule ({f['mix_pred'][0]} better / {f['mix_pred'][1]} ns / {f['mix_pred'][2]} worse). The v1-amplitude arm with equal weights is the exception: {', '.join(f"{sched[d]} {sgn(v)}{'' if s != '0' else ' ns'}" for d, (v, s) in sorted(mixn.items()))}.</p>
</section>

<section id="why">
  <h2><span class="sec-num">3</span>Why the gains stay small</h2>
  <h3>More reads, worse model</h3>
  <div class="scroll"><table class="compact">
    <thead><tr><th>Panel (NB only, fixed α)</th><th class="num">γ=1: Δ E=0.25→20</th><th class="num">genes worse</th><th class="num">γ score: Δ E=0.25→20</th><th class="num">genes worse</th></tr></thead>
    <tbody>{depth_rows}</tbody>
  </table></div>
  <p class="prose">Same genes, same model, more reads: K-PCC drops in every panel for the γ arm. Over the same range the γ error falls from {num(f['rmse_g'][0], 3)} to {num(f['rmse_g'][1], 3)} (log-scale RMSE, all 16), while L's correlation with its own reference target stays at {num(min(f['lh']), 3)}–{num(max(f['lh']), 3)}. The sequence-only profile saturates by E≈0.25–2; extra depth improves γ, not L.</p>
  <h3>Better γ, not better K</h3>
  <div class="scroll"><table class="compact">
    <thead><tr><th>Cell (γ score τ=2)</th><th class="num">ΔK-PCC, NB only − composite</th><th class="num">Δγ error (positive = NB only better)</th></tr></thead>
    <tbody>{nbc_rows}</tbody>
  </table></div>
  <p class="prose">Dropping the PCC terms cuts the γ error at low depth, yet K-PCC falls in most of these cells. Over all 15 cells the composite loss has the higher mean K-PCC ({num(f['mean_comp'], 4)} vs {num(f['mean_nb'], 4)}).</p>
  <h3>γ̂ doesn't help on measured counts either</h3>
  <div class="scroll"><table class="compact">
    <thead><tr><th>Panel, E=20</th><th class="num">pool_equal</th><th class="num">counts ÷ γ̂</th><th class="num">difference</th><th class="num">sequence only</th></tr></thead>
    <tbody>{ab_rows}</tbody>
  </table></div>
  <p class="prose">Dividing each library's counts by the learned γ̂ before averaging (<code>B1_unmix_raw_equal</code>, fixed-α fit) loses to plain pooling in {5 - len(f['unmix_wins'])} of 5 panels. Relative γ̂ removes library-to-library differences that averaging already cancels and leaves the shared capture bias in place.</p>
  <h3>β weighting versus fixed α</h3>
  <figure class="figure">
    <figcaption><span class="fig-label">Figure 4</span><span id="fig4-title">Each β arm against the fixed-α NB arm, per cell</span></figcaption>
    <ul class="legend" aria-label="Outcome">
      <li><span class="swatch sw-pos"></span>β arm better</li><li><span class="swatch sw-tie"></span>no clear difference</li><li><span class="swatch sw-neg"></span>fixed α better</li>
    </ul>
    <div class="scroll mid">{beta_svg()}</div>
    <p class="caption">Counts of panel × depth × β comparisons (90 per row) whose 95% interval is above 0, includes 0, or is below 0.</p>
    <details class="tableview"><summary>Table view</summary><div class="scroll">{beta_table()}</div></details>
  </figure>
  <div class="scroll"><table class="compact">
    <caption>Mean over the 15 cells of the median per-gene score</caption>
    <thead><tr><th>Setting (γ score)</th><th class="num">K-PCC</th><th class="num">Peak recall</th></tr></thead>
    <tbody>{mean_rows}</tbody>
  </table></div>
  <p class="prose">β was introduced to stop learned α from flattening peaks. Fixed α = 0.1 avoids that problem in the first place. Of all {f['beta_n']} β settings, {len(f['beta_over_k'])} beat it on mean K-PCC{(' (best: ' + CAMPAIGN[f['beta_over_k'][0][1]] + ' β=' + f['beta_over_k'][0][2].replace('p', '.') + ', ' + sgn(f['beta_over_k'][0][0], 4) + ')') if f['beta_over_k'] else ''} and {len(f['beta_over_p'])} on mean peak recall; per cell, the paired comparisons above favour fixed α.</p>
</section>

<section id="settings">
  <h2><span class="sec-num">4</span>Settings and finished results</h2>
  <h3>What checks out</h3>
  <ul class="prose checks">
    <li>All {f['cells_total']:,} panel × depth × arm cells ({f['cells_real']:,} in the realistic campaigns) hold exactly 1,920 distinct test genes.</li>
    <li>pool_equal is identical gene by gene across the six balanced realistic campaigns (largest difference {num(PROV['pool_equal_max_abs_gene_difference_across_balanced'], 1)}).</li>
    <li>The frozen run configs match the documented arms (table below).</li>
    <li>{f['sel_ok']} of {f['sel_checked']} runs with both a training log and a training summary predicted from their best-validation checkpoint. {f['extra_ckpt']} run folders hold extra <code>best-epoch</code> files from earlier epochs; predictions did not use them.</li>
    <li>{'No run reached its' if f['hit_max'] == 0 else str(f['hit_max']) + ' runs reached their'} 150-epoch cap; the median run stopped after {f['epochs_med']:.0f} epochs (patience 10).</li>
    <li>The configs' <code>synthetic_ground_truth</code> paths point to <code>{esc(', '.join(f['gt_dirs']))}</code>, an older dataset, but only the v1 training module reads that block, so it had no effect.</li>
  </ul>
  <div class="scroll"><table class="compact">
    <caption>Settings by campaign, from the frozen run configs (manifest values where the config isn't synced locally)</caption>
    {settings_table()[7:-8]}
  </table></div>
  <h3>Settings that bias comparisons</h3>
  <div class="scroll"><table>
    <thead><tr><th>Issue</th><th>Where</th><th>Consequence</th></tr></thead>
    <tbody>
      <tr><td>Mixed checkpoint-selection metrics</td><td>Replica imbalance</td><td>The γ=1 control and two γ arms select checkpoints with <code>raw_transfer</code>, the setting the imbalance document itself says breaks under replica imbalance. The other five arms use <code>target_replica</code>.</td></tr>
      <tr><td><code>nb_crossreplica</code> means different things</td><td>All campaigns with v1-amplitude or profiled arms</td><td>With <code>target_replica</code> the amplitude is fitted on the replica being scored; v1-amplitude arms take it from the other replica's counts; predicted arms use no counts. NLL differences between such arms mix model quality with metric definition.</td></tr>
      <tr><td>Missing matched controls</td><td>β sweeps, mixed depth, imbalance</td><td>The β campaigns have no γ=1 arm and no fixed-α + β arm. Mixed depth's γ=1 matches only the fixed-α arms; the imbalance γ=1 matches only <code>predicted_gamma_score</code>.</td></tr>
      <tr><td>Nearly flat selection metric</td><td>All campaigns</td><td>Best and second-best validation scores differ by a median of {100 * f['gap_lo']:.3f}–{100 * f['gap_hi']:.3f}% per campaign. {f['early_n']} runs were selected at epoch 2–3, all at {esc(early)}.</td></tr>
      <tr><td>One training seed</td><td>All campaigns</td><td>Differences below about 0.01 have no estimate of seed-to-seed variation.</td></tr>
    </tbody>
  </table></div>
  <div class="scroll"><table class="compact">
    <caption>Replica-imbalance arms (from the campaign manifest)</caption>
    <thead><tr><th>Arm</th><th>α</th><th>Amplitude</th><th>Cross-replica scale</th><th>Replica offset</th></tr></thead>
    <tbody>{imb_rows}</tbody>
  </table></div>
</section>

<section id="claims">
  <h2><span class="sec-num">5</span>Claims in the documents</h2>
  <p class="prose">Each claim is checked against the saved per-gene results, frozen configs and manifests. The GPT Depth=20 audit reproduces; the other three documents each contain headline claims that fail.</p>
  <div class="scroll">{claims_table()}</div>
  <h3>Replica ratios in the imbalance document</h3>
  <div class="scroll"><table class="compact">{kappa_table()[7:-8]}</table></div>
</section>

<section id="provenance">
  <h2><span class="sec-num">6</span>Reproducibility</h2>
  <ul class="prose points">
    <li><strong>Two manifests were re-hashed after the runs.</strong> The mixed-depth and imbalance manifests were rewritten on {esc(cmix['manifest_mtime'][:10])} at {esc(cmix['manifest_mtime'][11:16])} and {esc(cimb['manifest_mtime'][11:16])}; their <code>created_at</code> still reads {esc(cmix['created_at'][:10])} and {esc(cimb['created_at'][:10])}. They now match today's files, but the runs' own execution records show different versions of {len(cmix['manifest_vs_execution_differs'])} files (mixed depth, {cmix['runs_with_execution_hashes']} runs checked) and {len(cimb['manifest_vs_execution_differs'])} files (imbalance, {cimb['runs_with_execution_hashes']} run checked). For these two campaigns, <code>runs/*/execution_status.json</code> is the record of what ran.</li>
    <li><strong><code>quality_scores.tsv</code> was edited in both roots after preparation.</strong> Before the rewrite the manifests recorded {RECORDED_BEFORE_REWRITE['mixed_depth'][0]}… (mixed depth) and {RECORDED_BEFORE_REWRITE['replica_imbalance'][0]}… (imbalance); the files now hash to {RECORDED_BEFORE_REWRITE['mixed_depth'][1]}… and {RECORDED_BEFORE_REWRITE['replica_imbalance'][1]}…, with added <code>_01</code> columns. Training used the reference weights frozen into each run config, so the fits are unaffected.</li>
    <li><strong>Today's code differs from what the balanced campaigns ran.</strong> {'–'.join(map(str, drift))} of 34 hashed files differ from their manifests, which still agree with the runs' execution records.</li>
    <li><strong>The v2 model code entered git after the campaigns.</strong> It was committed in <code>{esc(commit[0])}</code> on 1 November; {len(untracked)} files that launch the campaigns are still untracked: {', '.join(f'<code>{esc(p)}</code>' for p in untracked)}.</li>
    <li><strong>Local copies are partial for two campaigns.</strong> Mixed depth has configs for {local['mixed_depth'][0]} and training logs for {local['mixed_depth'][1]} of its {cmix['training_tasks']} fits; imbalance has {local['replica_imbalance'][0]} and {local['replica_imbalance'][1]} of {cimb['training_tasks']}. Their remaining settings come from the manifests and their results from the synced analysis tables.</li>
  </ul>
</section>

<section id="next">
  <h2><span class="sec-num">7</span>What to change</h2>
  <ul class="prose points">
    <li>Give every γ arm a matched γ=1 (same α, loss, amplitude and selection metric) and report it next to pool_equal, not the weaker pool_score.</li>
    <li>Use fixed α = 0.1 with no β weighting as the default; the β machinery hasn't beaten it.</li>
    <li>To beat pooling at E ≥ 2, add a readout that uses the gene's own counts, tune it on validation genes, and confirm it on fresh genes or a fresh simulator seed.</li>
    <li>Run at least three training seeds before reporting differences below 0.01, and select checkpoints with a metric that tracks the target.</li>
    <li>Commit the runners, and leave campaign roots and manifests untouched once a campaign is prepared.</li>
  </ul>
</section>

<footer class="colophon">
  <h2>Method and files</h2>
  <p class="prose">Read-only: no model was trained or changed. Comparisons are paired by gene over the 1,920 held-out test genes; intervals are percentile intervals from {CM['bootstrap']['resamples']:,} gene-bootstrap resamples of the median paired difference (NumPy PCG64, seed 42). Gene strata come from <code>biological_truth_metadata.csv</code>; peak precision comes from the saved Scope A/B readouts.</p>
  <dl class="defs files">
    <div><dt>Analysis</dt><dd><code>.venv/bin/python analyses/audit_ribounmix_weakspots.py</code></dd></div>
    <div><dt>Report</dt><dd><code>.venv/bin/python analyses/render_ribounmix_weakspot_audit.py</code></dd></div>
    <div><dt>Tables</dt><dd><code>Docs/assets/ribounmix_weakspot_audit_20261101/</code>: cell medians, paired comparisons, gene strata, depth changes, run settings, Scope A/B precision, provenance</dd></div>
    <div><dt>Inputs</dt><dd>{len(CM['inputs']):,} files hashed (per-gene metrics, manifests, configs, logs); manifest SHA-256 <code class="hash">{manifest_sha}</code></dd></div>
  </dl>
</footer>
"""
    return PAGE.replace("__BODY__", body)


CSS = r"""
:root {
  /* Audit dossier: one 72ch reading column with wider figure plates; numbered sections because the argument builds in order. */
  --bg: #f3f5f7; --surface: #fcfcfd; --ink: #10141a; --ink-2: #4a5361; --ink-3: #69717e; --rule: #e0e4e9; --axis: #b9c0c9;
  --accent: #1c5cab; --code-bg: #eaeef2;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a;
  --pos: #256abf; --neg: #e34948; --tie: #c6ccd4; --on-pos: #ffffff; --on-neg: #ffffff; --on-tie: #10141a;
  --good: #0ca30c; --warn: #fab219; --serious: #ec835a; --crit: #d03b3b;
  --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, "SF Mono", "Cascadia Mono", "Roboto Mono", Menlo, Consolas, monospace;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0e1114; --surface: #161a1f; --ink: #eef1f5; --ink-2: #b6beca; --ink-3: #8c95a3; --rule: #272d35; --axis: #3d4550;
    --accent: #6da7ec; --code-bg: #1f252c;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70;
    --pos: #6da7ec; --neg: #e66767; --tie: #4a525d; --on-pos: #0e1114; --on-neg: #0e1114; --on-tie: #eef1f5;
    color-scheme: dark;
  }
  :root:not([data-theme="light"]) .hm-cell { fill: var(--hd); }
}
:root[data-theme="dark"] {
  --bg: #0e1114; --surface: #161a1f; --ink: #eef1f5; --ink-2: #b6beca; --ink-3: #8c95a3; --rule: #272d35; --axis: #3d4550;
  --accent: #6da7ec; --code-bg: #1f252c;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70;
  --pos: #6da7ec; --neg: #e66767; --tie: #4a525d; --on-pos: #0e1114; --on-neg: #0e1114; --on-tie: #eef1f5;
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
h3 { font-size: 16.5px; font-weight: 650; margin-top: 8px; }
p { margin: 0; }
a { color: var(--accent); text-underline-offset: 2px; }
a:focus-visible, [tabindex]:focus-visible, summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
code { font-family: var(--font-mono); font-size: 0.86em; background: var(--code-bg); padding: 0.08em 0.36em; border-radius: 4px; overflow-wrap: anywhere; }
.prose { max-width: 72ch; }
.eyebrow { font-size: 12px; font-weight: 600; letter-spacing: 0.09em; text-transform: uppercase; color: var(--ink-3); }
.sec-num { font-family: var(--font-mono); font-size: 15px; font-weight: 500; color: var(--ink-3); }
.masthead { display: grid; gap: 18px; padding-bottom: 34px; }
.lede { font-size: 18.5px; line-height: 1.55; max-width: 66ch; color: var(--ink); }
.meta { display: flex; flex-wrap: wrap; gap: 10px 28px; margin: 4px 0 0; }
.meta div { display: grid; gap: 1px; }
.meta dt { font-size: 11.5px; letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink-3); }
.meta dd { margin: 0; font-family: var(--font-mono); font-size: 13.5px; color: var(--ink-2); }
.toc { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 14px; padding-top: 14px; border-top: 1px solid var(--rule); }
.toc a { text-decoration: none; }
.toc a:hover { text-decoration: underline; }
section, .colophon { padding-block: 40px 6px; border-top: 1px solid var(--rule); display: grid; gap: 18px; min-width: 0; }
.findings { list-style: none; margin: 0; padding: 0; display: grid; gap: 0; max-width: 80ch; }
.findings li { padding: 14px 0; border-bottom: 1px solid var(--rule); }
.findings li:last-child { border-bottom: 0; }
.findings strong { display: block; font-size: 17px; margin-bottom: 2px; }
.points { margin: 0; padding-left: 1.2em; display: grid; gap: 10px; }
.checks { margin: 0; padding-left: 0; list-style: none; display: grid; gap: 8px; }
.checks li { padding-left: 1.6em; position: relative; }
.checks li::before { content: "✓"; position: absolute; left: 0.1em; color: var(--good); font-weight: 700; }
.defs { margin: 0; display: grid; gap: 10px; max-width: 80ch; }
.defs div { display: grid; grid-template-columns: minmax(96px, 150px) 1fr; gap: 14px; }
.defs dt { font-weight: 650; }
.defs dd { margin: 0; color: var(--ink-2); min-width: 0; }
.files dd { color: var(--ink); }
.hash { font-size: 12px; word-break: break-all; }
.figure { margin: 0; background: var(--surface); border: 1px solid var(--rule); border-radius: 10px; padding: 18px 18px 14px; display: grid; gap: 12px; min-width: 0; }
.figure figcaption { display: grid; gap: 2px; font-weight: 650; font-size: 15.5px; }
.fig-label { font-family: var(--font-mono); font-size: 11.5px; font-weight: 500; letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink-3); }
.caption { font-size: 13.5px; color: var(--ink-2); max-width: 80ch; }
.scroll { overflow-x: auto; min-width: 0; }
.scroll.wide > svg { min-width: 700px; }
.scroll.mid > svg { min-width: 560px; max-width: 780px; }
svg.chart { display: block; width: 100%; height: auto; font-family: var(--font-sans); }
.legend-scale { display: block; width: 100%; max-width: 520px; height: auto; font-family: var(--font-sans); }
.t-axis { font-size: 11px; fill: var(--ink-3); font-variant-numeric: tabular-nums; }
.t-group { font-size: 11.5px; font-weight: 600; fill: var(--ink-2); }
.t-camp { font-size: 12px; font-weight: 650; fill: var(--ink-2); letter-spacing: 0.01em; }
.t-row { font-size: 12px; fill: var(--ink-2); }
.t-n { fill: var(--ink-3); font-size: 10.5px; }
.t-val { font-size: 11.5px; fill: var(--ink-2); font-variant-numeric: tabular-nums; paint-order: stroke; stroke: var(--surface); stroke-width: 3px; stroke-linejoin: round; }
.multiple .t-axis { font-size: 13.5px; }
.rule, .grid { stroke: var(--rule); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.hm-cell { fill: var(--hl); }
.hm-cell.is-hot { stroke: var(--ink); stroke-width: 1.5; }
.ns-dot { fill: var(--ink-3); pointer-events: none; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.line-s1 { stroke: var(--s1); } .line-s2 { stroke: var(--s2); } .line-s3 { stroke: var(--s3); }
.dot { stroke: var(--surface); stroke-width: 2; }
.dot-s1 { fill: var(--s1); } .dot-s2 { fill: var(--s2); } .dot-s3 { fill: var(--s3); }
.hit { fill: var(--ink); fill-opacity: 0; cursor: crosshair; }
.hit.is-hot, .hit:focus-visible { fill-opacity: 0.05; outline: none; }
.bar-pos { fill: var(--pos); } .bar-neg { fill: var(--neg); }
.bar.is-hot { opacity: 0.8; }
.seg-pos { fill: var(--pos); } .seg-neg { fill: var(--neg); } .seg-tie { fill: var(--tie); }
.seg.is-hot { opacity: 0.82; }
.seg-label { font-size: 11.5px; font-weight: 600; font-variant-numeric: tabular-nums; pointer-events: none; }
.seg-label-pos { fill: var(--on-pos); } .seg-label-neg { fill: var(--on-neg); } .seg-label-tie { fill: var(--on-tie); }
.legend { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13.5px; color: var(--ink-2); }
.legend li { display: inline-flex; align-items: center; gap: 7px; }
.key { width: 18px; height: 2px; border-radius: 1px; display: inline-block; }
.key-s1 { background: var(--s1); } .key-s2 { background: var(--s2); } .key-s3 { background: var(--s3); }
.swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.sw-pos { background: var(--pos); } .sw-neg { background: var(--neg); } .sw-tie { background: var(--tie); }
.multiples { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px 14px; }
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
table.compact { max-width: 900px; }
details.tableview > summary { cursor: pointer; color: var(--accent); font-size: 14px; width: max-content; }
details.tableview[open] > summary { margin-bottom: 8px; }
details.tableview table { font-size: 13px; }
.claims td { min-width: 0; }
.claims td:first-child { width: 34%; }
.claims td:nth-child(2) { width: 1%; white-space: nowrap; }
.claim { font-weight: 550; }
.src { font-size: 12.5px; color: var(--ink-3); margin-top: 3px; }
.chip { display: inline-flex; align-items: center; gap: 7px; font-size: 13px; font-weight: 600; color: var(--ink); }
.chip-icon { width: 18px; height: 18px; border-radius: 50%; display: inline-grid; place-items: center; font-size: 11px; font-weight: 800; line-height: 1; }
.chip-crit { background: var(--crit); color: #ffffff; }
.chip-warn { background: var(--warn); color: #1a1a19; }
.chip-serious { background: var(--serious); color: #1a1a19; }
.chip-good { background: var(--good); color: #ffffff; }
.colophon h2 { font-size: 18px; }
#tip { position: fixed; z-index: 10; max-width: min(340px, calc(100vw - 24px)); background: var(--surface); color: var(--ink);
  border: 1px solid var(--axis); border-radius: 8px; padding: 9px 11px; font-size: 12.5px; line-height: 1.45;
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.14); pointer-events: none; }
.tip-title { color: var(--ink-2); margin-bottom: 3px; }
.tip-value { font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; }
.tip-note { color: var(--ink-3); margin-top: 2px; }
.tip-row { display: grid; grid-template-columns: 18px 1fr auto; align-items: center; gap: 8px; }
.tip-row strong { font-variant-numeric: tabular-nums; }
@media (max-width: 640px) {
  .defs div { grid-template-columns: 1fr; gap: 2px; }
  .lede { font-size: 17px; }
  .claims td:first-child { width: auto; }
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
  document.addEventListener('pointerleave', hide);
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
<title>RiboUnmix v2 Weak-Spot Audit</title>
<meta name="description" content="Where learning γ fails to beat γ=1 or count pooling in the saved realistic-TASEP RiboUnmix v2 campaigns, and which document claims and settings don't hold.">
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
