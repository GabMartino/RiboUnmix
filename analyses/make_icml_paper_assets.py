#!/usr/bin/env python3
"""Numbers, figures and tables for the ICML draft built on RiboUnmix v2. Read-only on results/.

Run from the repository root:
  .venv/bin/python analyses/make_icml_paper_assets.py

Writes ICML_draft/data/*.csv + paper_assets_manifest.json, ICML_draft/figures/main/*.pdf,
ICML_draft/figures/appendix/synthetic/*.pdf and ICML_draft/tables/synthetic/*.tex.

Main configuration ("RiboUnmix"): predicted amplitude, tau=2 power-mean gauge, uniform
reference weights, NB-only, fixed alpha=0.1 (arm predicted_gamma_equal). The replica-imbalance
campaign has no uniform-weight fixed-alpha arm, so it reports the QC-weighted arm
(predicted_gamma_score), which is also shown as a variant elsewhere. The gamma=1 control is
predicted_unity from the same campaign (identical settings, corrections fixed to one).
Loaders and paired gene-bootstrap statistics (1,000 resamples, seed 42) are reused from
analyze_ribounmix_recovery_vs_baselines.py, so the paper and the 9 Nov report agree.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyses import analyze_ribounmix_recovery_vs_baselines as rb  # noqa: E402

PAPER = ROOT / "ICML_draft"
DATA, FIG, FIG_APP, TAB = PAPER / "data", PAPER / "figures/main", PAPER / "figures/appendix/synthetic", PAPER / "tables/synthetic"

QC, UNITY = "predicted_gamma_score", "predicted_unity"
DESIGNS = {"balanced": "nb_fixed", "imbalance": "replica_imbalance", "mixed": "mixed_depth"}
MAIN = {"balanced": "predicted_gamma_equal", "mixed": "predicted_gamma_equal", "imbalance": QC}
BAL = MAIN["balanced"]
PANELS = ["proposal1_end_motifs", "proposal2_variable_fragments", "proposal3_length_gc_pair",
          "proposal4_protocol_families", "all_sixteen"]
PANEL_SHORT = dict(zip(PANELS, ["P1", "P2", "P3", "P4", "All-16"]))
SCHEDULE = {1.0: "balanced mix", 2.0: "sparse-heavy", 3.0: "deep-heavy"}
REGIME_LABEL = {"dilute": "dilute", "moderate_traffic": "moderate traffic", "high_queueing": "heavy queueing"}
# Balanced-design variants: (campaign, arm, label, parent campaign, parent arm). Each row is paired
# by gene against its parent, which differs from it in exactly one setting.
ABLATIONS = [
    ("nb_fixed", BAL, "RiboUnmix (main)", None, None),
    ("nb_fixed", QC, "QC-weighted reference $\\pi$", "nb_fixed", BAL),
    ("nb_fixed", "predicted_gamma_score_tau1", "QC $\\pi$, arithmetic gauge $\\tau{=}1$", "nb_fixed", QC),
    ("nb_fixed", "predicted_gamma_score_tau3", "QC $\\pi$, power-mean gauge $\\tau{=}3$", "nb_fixed", QC),
    ("nb_fixed", "normalized_gamma_equal", "observed-mean scale ($S^{(r)}_{t,d}=\\langle\\mathbf Y^{(r)}_{t,d}\\rangle$)", "nb_fixed", BAL),
    ("nb_learned", BAL, "learned dispersion $\\alpha$", "nb_fixed", BAL),
    ("composite", BAL, "NB + raw/VST PCC penalties", "nb_fixed", BAL),
    ("nb_learned", QC, "QC $\\pi$, learned $\\alpha$", "nb_fixed", QC),
    ("beta_dnso", "predicted_gamma_score_beta0p2", "\\quad + shape-only NB gradient, $\\beta{=}0.2$", "nb_learned", QC),
    ("beta_dnso", "predicted_gamma_score_beta0p4", "\\quad + shape-only NB gradient, $\\beta{=}0.4$", "nb_learned", QC),
    ("beta_dnso", "predicted_gamma_score_beta1p0", "\\quad + shape-only NB gradient, $\\beta{=}1.0$", "nb_learned", QC),
    ("nb_fixed", UNITY, "$\\gamma\\equiv1$ (no corrections)", "nb_fixed", BAL),
    ("nb_fixed", "pool_equal", "average (equal $\\pi$)", "nb_fixed", BAL),
    ("nb_fixed", "pool_score", "weighted-average (QC $\\pi$)", "nb_fixed", BAL),
]
RULE_AFTER = {("nb_fixed", BAL), ("beta_dnso", "predicted_gamma_score_beta1p0")}

# Validated light palette (dataviz skill): categorical slots 1-5 and the ordinal blue ramp.
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
PANEL_COLOR = dict(zip(PANELS, CAT))
PANEL_MARKER = dict(zip(PANELS, ["o", "s", "^", "D", "*"]))
ORDINAL = ["#86b6ef", "#2a78d6", "#104281"]
INK, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
OUTPUTS: list[Path] = []


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.linewidth": 0.6,
        "axes.edgecolor": BASE, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.4,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})


def save_csv(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    path = DATA / name
    frame.to_csv(path, index=False, float_format="%.6g")
    OUTPUTS.append(path)
    return frame


def save_fig(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    OUTPUTS.append(path)


def save_tex(text: str, name: str) -> None:
    path = TAB / name
    path.write_text(text)
    OUTPUTS.append(path)


def stats(a: pd.Series, b: pd.Series, metric: str, prefix: str) -> dict:
    s = rb.boot_stats(rb.diff(a, b, metric), rb.IDX)
    return {f"{prefix}_{k}": s[k] for k in ("med_diff", "lo", "hi", "win")}


def own_estimand() -> dict[tuple[str, str, str, float], tuple[float, float]]:
    """Per cell: median PCC(L, H_tau), agreement with the noiseless consensus the gauge defines, and median
    RMSE between fitted and true centred log-corrections."""
    out = {}
    for key in DESIGNS.values():
        path = rb.note(rb.RESULTS / rb.CAMPAIGNS[key] / "analysis/per_transcript_metrics.csv")
        frame = pd.read_csv(path, usecols=["panel", "depth", "arm", "pcc_L_reference_consensus", "rmse_log_gamma_centered"])
        frame = frame[frame.arm.isin([BAL, QC])]
        for (arm, panel, depth), sub in frame.groupby(["arm", "panel", "depth"]):
            out[(key, arm, panel, float(depth))] = (float(sub.pcc_L_reference_consensus.median()),
                                                     float(sub.rmse_log_gamma_centered.median()))
    return out


def effective_libraries() -> pd.DataFrame:
    """Effective number of libraries (sum w)^2 / sum w^2 under yield weights (what pooling and gamma=1 use)
    and under the QC reference weights. Yield = captured reads per codon per replicate on training genes."""
    neff = lambda w: float(w.sum() ** 2 / (w ** 2).sum())
    rows = []
    for design, key in DESIGNS.items():
        q = pd.read_csv(rb.note(rb.RESULTS / rb.CAMPAIGNS[key] / "quality_scores.tsv"), sep="\t")
        for t in json.loads(rb.note(rb.RESULTS / rb.CAMPAIGNS[key] / "experiment_manifest.json").read_text())["tasks"]:
            if t["arm"] != QC:
                continue
            yields = q[q.exposure == float(t["depth"])].set_index("dataset").depth.reindex(t["datasets"]).to_numpy()
            pi = np.array([float(t["reference_weights"][d]) for d in t["datasets"]])
            rows.append(dict(design=design, panel=t["panel"], depth=float(t["depth"]), n_libraries=len(yields),
                             neff_yield=neff(yields), neff_qc=neff(pi)))
    return pd.DataFrame(rows)


def main_cells(cells, cap: pd.DataFrame, own, ceiling: pd.DataFrame) -> pd.DataFrame:
    rows = []
    capi = cap.set_index(["campaign", "panel", "depth"]).captured_per_codon
    ceil = ceiling.set_index(["panel", "depth"])
    for design, key in DESIGNS.items():
        arm = MAIN[design]
        for (c, panel, depth), w in cells.items():
            if c != key:
                continue
            K, q = (lambda a: w[("pcc_L_K", a)]), (lambda a: w[("pcc_L_qhat", a)])
            row = dict(design=design, arm=arm, panel=panel, depth=depth, captured_per_codon=float(capi.loc[(key, panel, depth)]))
            for a, name in ((arm, "model"), (UNITY, "unity"), ("pool_equal", "pool"), ("pool_score", "pool_score"), (QC, "qc")):
                row[f"K_{name}"], row[f"q_{name}"] = float(K(a).median()), float(q(a).median())
            row.update(stats(K(arm), K("pool_equal"), "pcc_L_K", "dK_pool"))
            row.update(stats(K(arm), K("pool_score"), "pcc_L_K", "dK_pscore"))
            row.update(stats(K(arm), K(UNITY), "pcc_L_K", "dK_unity"))
            row.update(stats(K(UNITY), K("pool_equal"), "pcc_L_K", "dKu_pool"))
            row.update(stats(q(arm), q("pool_equal"), "pcc_L_qhat", "dq_pool"))
            row.update(stats(K(QC), K(UNITY), "pcc_L_K", "dKqc_unity"))
            row.update(stats(K(arm), K(QC), "pcc_L_K", "dK_qc"))
            for metric in ("spearman_L_K", "rmse_L_K", "local_peak_recall_L_K"):
                row.update(stats(w[(metric, arm)], w[(metric, "pool_equal")], metric, f"d_{metric}"))
            row["pcc_L_Htau"], row["rmse_log_gamma"] = own[(key, arm, panel, depth)]
            if design == "balanced":
                row["pcc_Htau_K"] = float(ceil.loc[(panel, depth), "pcc_H_tau_K"])
                row["sd_log_shared_capture"] = float(ceil.loc[(panel, depth), "std_log_C_tau"])
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame["panel_order"] = frame.panel.map(PANELS.index)
    return frame.sort_values(["design", "depth", "panel_order"]).drop(columns="panel_order")


def regimes(cells, genes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-regime paired differences against pooling and the heavy-queueing share at which the model breaks even."""
    regime = genes.traffic_regime.to_numpy()
    groups = {r: np.flatnonzero(regime == r) for r in rb.REGIMES}
    rng = np.random.default_rng(11)
    boot = {r: rng.integers(0, len(g), size=(rb.N_BOOT, len(g))) for r, g in groups.items()}
    hq = regime == "high_queueing"
    rows, shares = [], []
    for (c, panel, depth), w in cells.items():
        if c != "nb_fixed":
            continue
        for arm in (BAL, UNITY):
            d = (w[("pcc_L_K", arm)] - w[("pcc_L_K", "pool_equal")]).to_numpy()
            for r, g in groups.items():
                b = np.median(d[g][boot[r]], axis=1)
                rows.append(dict(arm=arm, panel=panel, depth=depth, regime=r, n=len(g),
                                 K_model=float(np.median(w[("pcc_L_K", arm)].to_numpy()[g])),
                                 K_pool=float(np.median(w[("pcc_L_K", "pool_equal")].to_numpy()[g])),
                                 med_diff=float(np.median(d[g])), lo=float(np.percentile(b, 2.5)),
                                 hi=float(np.percentile(b, 97.5)), win=float(np.mean(d[g] > 0))))
            order = np.argsort(d)
            ds, hs = d[order], hq[order]
            cum_h, cum_o = np.cumsum(hs) / hs.sum(), np.cumsum(~hs) / (~hs).sum()
            meds = np.array([ds[np.searchsorted(f * cum_h + (1 - f) * cum_o, 0.5)] for f in rb.SHARES])
            above = np.flatnonzero(meds >= 0)
            f_star = 0.0 if meds[0] >= 0 else (float(rb.SHARES[above[0]]) if len(above) else np.nan)
            shares.append(dict(arm=arm, panel=panel, depth=depth, f_star=f_star, sim_share=float(hq.mean())))
    return pd.DataFrame(rows), pd.DataFrame(shares)


def depth_crossings(main: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    """Captured depth at which the paired median advantage over pooling reaches zero (log-linear interpolation)."""
    bal = main[main.design == "balanced"]
    series = []
    for panel in PANELS:
        sub = bal[bal.panel == panel].sort_values("captured_per_codon")
        x = sub.captured_per_codon.to_numpy()
        series += [("model", panel, "all", x, sub.dK_pool_med_diff.to_numpy()),
                   ("unity", panel, "all", x, sub.dKu_pool_med_diff.to_numpy())]
        for r in rb.REGIMES:
            for arm, name in ((BAL, "model"), (UNITY, "unity")):
                s = reg[(reg.arm == arm) & (reg.panel == panel) & (reg.regime == r)].merge(
                    sub[["depth", "captured_per_codon"]], on="depth").sort_values("captured_per_codon")
                series.append((name, panel, r, s.captured_per_codon.to_numpy(), s.med_diff.to_numpy()))
    rows = []
    for name, panel, view, x, y in series:
        lx, cross = np.log10(x), np.nan
        for i in range(len(y) - 1):
            if y[i] > 0 >= y[i + 1]:
                cross = float(10 ** (lx[i] + (lx[i + 1] - lx[i]) * y[i] / (y[i] - y[i + 1])))
                break
        state = ("crosses" if np.isfinite(cross) else "never loses" if (y > 0).all()
                 else "always loses" if (y <= 0).all() else "other")
        rows.append(dict(arm=name, panel=panel, view=view, crossing_captured_per_codon=cross, state=state,
                         max_tested=float(x.max()), min_tested=float(x.min())))
    return pd.DataFrame(rows)


def gene_drivers(cells, genes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which gene properties predict the main arm's advantage over pooling or over gamma=1 (balanced design)."""
    feats = pd.DataFrame({"traffic_distortion": 1 - genes.pcc_K_qbar, "unpredictable_residual": genes.epi_std,
                          "log_length": np.log10(genes.n_codons)}, index=genes.index)
    z = (feats - feats.mean()) / feats.std()
    design = np.column_stack([np.ones(len(z)), z.to_numpy()])
    coef_rows, bin_rows = [], []
    for (c, panel, depth), w in cells.items():
        if c != "nb_fixed":
            continue
        for ref, ref_arm in (("pool_equal", "pool_equal"), ("unity", UNITY)):
            d = (w[("pcc_L_K", BAL)] - w[("pcc_L_K", ref_arm)]).to_numpy()
            beta, *_ = np.linalg.lstsq(design, d, rcond=None)
            r2 = 1 - np.sum((d - design @ beta) ** 2) / np.sum((d - d.mean()) ** 2)
            coef_rows.append(dict(panel=panel, depth=depth, ref=ref, intercept=beta[0], **dict(zip(feats.columns, beta[1:])), r2=r2))
            for feat in feats.columns:
                quint = pd.qcut(feats[feat], 5, labels=False).to_numpy()
                for b in range(5):
                    m = quint == b
                    bin_rows.append(dict(panel=panel, depth=depth, ref=ref, feature=feat, quintile=b + 1,
                                         feature_median=float(np.median(feats[feat].to_numpy()[m])),
                                         med_diff=float(np.median(d[m])), win=float(np.mean(d[m] > 0))))
    return pd.DataFrame(coef_rows), pd.DataFrame(bin_rows)


def ablations(cells) -> pd.DataFrame:
    rows = []
    for campaign, arm, label, pc, pa in ABLATIONS:
        for (c, panel, depth), w in cells.items():
            if c != campaign:
                continue
            row = dict(campaign=campaign, arm=arm, label=label, parent_campaign=pc, parent_arm=pa, panel=panel, depth=depth,
                       K=float(w[("pcc_L_K", arm)].median()), q=float(w[("pcc_L_qhat", arm)].median()))
            if pc is not None:
                s = rb.boot_stats(rb.diff(w[("pcc_L_K", arm)], cells[(pc, panel, depth)][("pcc_L_K", pa)], "pcc_L_K"), rb.IDX)
                row.update(d_parent=s["med_diff"], lo=s["lo"], hi=s["hi"])
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures

def errorbar(ax, x, med, lo, hi, panel, *, filled=True, small=4.0):
    x, med, lo, hi = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (x, med, lo, hi))
    ax.errorbar(x, med, yerr=[med - lo, hi - med], color=PANEL_COLOR[panel],
                marker=PANEL_MARKER[panel], ms=small * (1.8 if panel == "all_sixteen" else 1.0),
                mfc=PANEL_COLOR[panel] if filled else "white", mec=PANEL_COLOR[panel] if not filled else "white",
                mew=0.6 if filled else 0.9, lw=0, elinewidth=0.8, capsize=0, zorder=3)


def fig_depth(main: pd.DataFrame, cross: pd.DataFrame) -> None:
    bal = main[main.design == "balanced"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.1), gridspec_kw=dict(wspace=0.42, width_ratios=[1.12, 0.94, 1.0]))
    titles = ["A  Target $K$: model minus pooling", "B  Where pooling catches up", "C  Target $\\bar q$: model minus pooling"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=6.8, pad=4)
    for ax, key in ((axes[0], "dK_pool"), (axes[2], "dq_pool")):
        ax.axhline(0, color=BASE, lw=0.8, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for panel in PANELS:
            sub = bal[bal.panel == panel].sort_values("captured_per_codon")
            x = sub.captured_per_codon.to_numpy()
            if key == "dK_pool":
                ax.plot(x, sub.dKu_pool_med_diff, color=PANEL_COLOR[panel], lw=0.9, ls=(0, (2.5, 1.5)), zorder=2)
            ax.plot(x, sub[f"{key}_med_diff"], color=PANEL_COLOR[panel], lw=1.2, zorder=2)
            errorbar(ax, x, sub[f"{key}_med_diff"], sub[f"{key}_lo"], sub[f"{key}_hi"], panel)
        ax.set_xscale("log")
        ax.set_xlabel("captured reads per codon")
    axes[0].set_ylabel("paired median $\\Delta$ PCC")
    handles = [Line2D([], [], color=PANEL_COLOR[p], marker=PANEL_MARKER[p], ms=5.5 if p == "all_sixteen" else 4, mec="white", mew=0.5, lw=1.1,
                      label=PANEL_SHORT[p]) for p in PANELS]
    handles += [Line2D([], [], color=MUTED, lw=1.2, label="RiboUnmix"),
                Line2D([], [], color=MUTED, lw=0.9, ls=(0, (2.5, 1.5)), label="$\\gamma{=}1$")]
    axes[0].legend(handles=handles, loc="upper right", ncol=2, handlelength=1.6, columnspacing=0.7, labelspacing=0.2,
                   borderaxespad=0.0, handletextpad=0.4)
    ax, xmax = axes[1], 400.0
    for j, r in enumerate(rb.REGIMES):
        for i, panel in enumerate(PANELS):
            row = cross[(cross.arm == "model") & (cross.panel == panel) & (cross.view == r)].iloc[0]
            y = i + (j - 1) * 0.25
            if row.state == "crosses":
                ax.plot(row.crossing_captured_per_codon, y, marker="o", ms=4.3, color=ORDINAL[j], mec="white", mew=0.5, ls="none")
            elif row.state == "never loses":
                ax.annotate("", xy=(xmax, y), xytext=(row.max_tested, y),
                            arrowprops=dict(arrowstyle="-|>", color=ORDINAL[j], lw=0.9, mutation_scale=5.5, shrinkA=0, shrinkB=0))
            else:
                raise ValueError(f"Unexpected crossing state {row.state} for {panel}/{r}")
    ax.set_xscale("log")
    ax.set_xlim(2, xmax)
    ax.set_ylim(len(PANELS) - 0.5, -0.5)
    ax.set_yticks(range(len(PANELS)), [PANEL_SHORT[p] for p in PANELS])
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.set_xlabel("captured reads per codon")
    rh = [Line2D([], [], color=ORDINAL[j], marker="o", ms=4, lw=0, label=REGIME_LABEL[r]) for j, r in enumerate(rb.REGIMES)]
    rh.append(Line2D([], [], color=MUTED, lw=0.9, marker=">", ms=3, label="not within tested depths"))
    ax.legend(handles=rh, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, handletextpad=0.3, labelspacing=0.2,
              columnspacing=0.8, borderaxespad=0.0, fontsize=5.8)
    axes[2].set_ylabel("paired median $\\Delta$ PCC")
    save_fig(fig, FIG / "depth_vs_pooling.pdf")


def fig_gamma_and_genes(matched: pd.DataFrame, bins: pd.DataFrame) -> None:
    groups = [("nb_fixed", d, f"E={d:g}") for d in (0.25, 2.0, 20.0)]
    groups += [("replica_imbalance", d, f"E={d:g}") for d in (0.25, 2.0, 20.0)]
    groups += [("mixed_depth", d, SCHEDULE[d]) for d in (1.0, 2.0, 3.0)]
    sub = matched[(matched.unity_arm == UNITY) & (matched.metric == "pcc_L_K")]
    fig = plt.figure(figsize=(6.9, 2.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 0.85, 0.85], wspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax.set_title("A  Per-library corrections: $\\gamma$ minus matched $\\gamma{=}1$", fontsize=6.8, pad=4)
    ax.axhline(0, color=BASE, lw=0.8, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for gi, (campaign, depth, _) in enumerate(groups):
        arms = [(QC, False)] if campaign == "replica_imbalance" else [(BAL, True), (QC, False)]
        for pi, panel in enumerate(PANELS):
            for k, (arm, filled) in enumerate(arms):
                r = sub[(sub.campaign == campaign) & (sub.arm == arm) & (sub.panel == panel) & (sub.depth == depth)].iloc[0]
                x = gi + (pi - 2) * 0.155 + (0.05 if (not filled and len(arms) == 2) else 0.0)
                errorbar(ax, x, r.med_diff, r.lo, r.hi, panel, filled=filled, small=3.6)
    ax.set_xticks(range(len(groups)), [g[2] for g in groups], rotation=30, ha="right")
    for x0, x1, name in ((0, 2, "balanced depth"), (3, 5, "replicate imbalance"), (6, 8, "mixed depth")):
        ax.annotate(name, xy=((x0 + x1) / 2, 0.985), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6.3, color=INK)
    for x in (2.5, 5.5):
        ax.axvline(x, color=GRID, lw=0.6)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylabel("$\\Delta$ PCC with $K$")
    handles = [Line2D([], [], color=PANEL_COLOR[p], marker=PANEL_MARKER[p], ms=5.5 if p == "all_sixteen" else 3.6, mec="white", mew=0.5, lw=0,
                      label=PANEL_SHORT[p]) for p in PANELS]
    handles += [Line2D([], [], color=MUTED, marker="o", ms=3.6, mec="white", lw=0, label="equal $\\pi$"),
                Line2D([], [], color=MUTED, marker="o", ms=3.6, mfc="white", mew=0.9, lw=0, label="QC $\\pi$")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.9), ncol=2, handletextpad=0.2, labelspacing=0.15,
              columnspacing=0.6, borderaxespad=0.1)
    feats = [("traffic_distortion", "traffic distortion\nquintile, $1-\\mathrm{PCC}(K,\\bar q)$", "B  Traffic helps the model"),
             ("unpredictable_residual", "unpredictable residual\nquintile, SD", "C  Residuals help average")]
    axes = [fig.add_subplot(gs[1]), None]
    axes[1] = fig.add_subplot(gs[2], sharey=axes[0])
    for ax, (feat, label, title) in zip(axes, feats):
        ax.set_title(title, fontsize=6.8, pad=4)
        ax.axhline(0, color=BASE, lw=0.8, zorder=0)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ys_end = [float(bins[(bins.panel == "all_sixteen") & (bins.depth == depth) & (bins.ref == "pool_equal") & (bins.feature == feat)].med_diff.iloc[-1]) for depth in (0.25, 2.0, 20.0)]
        # Sort vertical label offsets by actual y value at quintile 5 so E=0.25/2/20 never collide
        rank_y = np.argsort(np.argsort(ys_end))
        offsets_by_rank = [-5.0, 0.0, 5.0]
        for j, depth in enumerate((0.25, 2.0, 20.0)):
            s = bins[(bins.panel == "all_sixteen") & (bins.depth == depth) & (bins.ref == "pool_equal") & (bins.feature == feat)]
            ax.plot(s.quintile, s.med_diff, color=ORDINAL[j], marker="o", ms=3.0, mec="white", mew=0.4, lw=1.3)
            ax.annotate(f"E={depth:g}", xy=(5, s.med_diff.iloc[-1]), xytext=(3, offsets_by_rank[int(rank_y[j])]), textcoords="offset points",
                        va="center", fontsize=5.8, color=INK)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlim(0.7, 6.3)
        ax.set_xlabel(label)
    axes[0].set_ylabel("$\\Delta$ PCC with $K$, minus average")
    plt.setp(axes[1].get_yticklabels(), visible=False)
    save_fig(fig, FIG / "gamma_unity_and_genes.pdf")


def fig_metric_matrix(main: pd.DataFrame) -> None:
    """Appendix: advantage over equal-weight pooling for five metrics, balanced design."""
    bal = main[main.design == "balanced"]
    metrics = [("dK_pool", "PCC with $K$"), ("d_spearman_L_K", "Spearman with $K$"), ("d_rmse_L_K", "RMSE to $K$ (sign flipped)"),
               ("d_local_peak_recall_L_K", "peak recall vs $K$"), ("dq_pool", "PCC with $\\bar q$")]
    cols = [(d, p) for d in (0.25, 2.0, 20.0) for p in PANELS]
    cell = lambda d, p: bal[(bal.depth == d) & (bal.panel == p)].iloc[0]
    mat = np.array([[cell(d, p)[f"{m}_med_diff"] for d, p in cols] for m, _ in metrics])
    sig = np.array([[np.sign(cell(d, p)[f"{m}_lo"]) == np.sign(cell(d, p)[f"{m}_hi"]) for d, p in cols] for m, _ in metrics])
    scaled = mat / np.abs(mat).max(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("div", ["#e34948", "#f3b2a6", "#f0efec", "#a9c9f0", "#2a78d6"])
    fig, ax = plt.subplots(figsize=(6.6, 1.9))
    ax.imshow(scaled, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.2f}".replace("-", "−") + ("" if sig[i, j] else " ns"), ha="center", va="center",
                    fontsize=5.4, color=INK)
    ax.set_yticks(range(len(metrics)), [m[1] for m in metrics])
    ax.set_xticks(range(len(cols)), [PANEL_SHORT[p] for _, p in cols], fontsize=6)
    for k, d in enumerate((0.25, 2.0, 20.0)):
        ax.annotate(f"E = {d:g}", xy=(k * 5 + 2, -0.75), xycoords="data", ha="center", va="bottom", fontsize=6.5, color=INK,
                    annotation_clip=False)
        if k:
            ax.axvline(k * 5 - 0.5, color="white", lw=2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    save_fig(fig, FIG_APP / "metric_matrix.pdf")


# ----------------------------------------------------------------------------- tables

Z_95 = 1.96


def f3(x: float) -> str:
    return f"{x:.3f}"


def _fmt_val(v: float) -> str:
    if abs(v) < 5e-4:
        return ".000"
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0") else s.replace("-0.", "-.")


def _fmt_signed(v: float) -> str:
    if abs(v) < 5e-4:
        return "+.000"
    return f"{v:+.3f}".replace("+0.", "+.").replace("-0.", "-.")


def _fmt_err(e: float) -> str:
    s = f"{max(0.0, e):.3f}"
    return s[1:] if s.startswith("0") else s


def fmt_ci_cell(mean: float, ci_half: float, *, is_best: bool = False, is_overlap: bool = False, signed: bool = False) -> str:
    vs = _fmt_signed(round(mean, 3)) if signed else _fmt_val(round(mean, 3))
    es = _fmt_err(round(ci_half, 3))
    if is_best:
        return rf"$\underline{{\mathbf{{{vs}}}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}$"
    if is_overlap:
        return rf"$\mathbf{{{vs}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}$"
    return rf"${vs}{{\scriptscriptstyle\pm{es}}}$"


def _mean_se95(arr: np.ndarray) -> tuple[float, float]:
    x = np.asarray(arr, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    return float(np.mean(x)), float(Z_95 * np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def _highlight_keys(entries: dict[str, tuple[float, float]]) -> tuple[set[str], set[str]]:
    max_r = max(round(v[0], 3) for v in entries.values())
    best_k = {k for k, v in entries.items() if round(v[0], 3) == max_r}
    b_lo = min(entries[k][0] - entries[k][1] for k in best_k)
    b_hi = max(entries[k][0] + entries[k][1] for k in best_k)
    ov_k = {
        k
        for k, v in entries.items()
        if k not in best_k and (v[0] + v[1]) >= b_lo and (v[0] - v[1]) <= b_hi
    }
    return best_k, ov_k


def sgn(x: float, nd: int = 3) -> str:
    if abs(x) < 0.5 * 10 ** -nd:
        return f"{0:.{nd}f}"
    return f"{x:+.{nd}f}".replace("-", "$-$")


def ci(med: float, lo: float, hi: float, nd: int = 3) -> str:
    return f"{sgn(med, nd)} [{sgn(lo, nd)}, {sgn(hi, nd)}]"


def _load_post_vectors() -> dict[tuple[str, str, float, str, str], np.ndarray]:
    post_dir = ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing"
    files = {
        "balanced": post_dir / "per_transcript_icml_main_arms.parquet",
        "mixed": post_dir / "per_transcript_icml_main_arms_mixed.parquet",
        "imbalance": post_dir / "per_transcript_icml_main_arms_imbalance.parquet",
    }
    out: dict[tuple[str, str, float, str, str], np.ndarray] = {}
    for design, pq_path in files.items():
        df = pd.read_parquet(
            pq_path,
            columns=["panel", "depth", "arm", "readout", "transcript_id", "pcc_L_K", "pcc_L_qhat"],
        )
        mapping = {
            "avg": ("predicted_gamma_score" if design == "imbalance" else "predicted_gamma_equal", "B0_pool_equal"),
            "wavg": ("predicted_gamma_score" if design == "imbalance" else "predicted_gamma_equal", "B0_pool_score"),
            "unity": ("predicted_unity", "A1_native_L_bio"),
            "ru_eq": ("predicted_gamma_score", "A1_equal_gauge") if design == "imbalance" else ("predicted_gamma_equal", "A1_native_L_bio"),
            "ru_qc": ("predicted_gamma_score", "A1_native_L_bio"),
            "ru_qc_post": ("predicted_gamma_score", "B10_canonical_nb2_map"),
        }
        for (panel, depth, arm, ro), g in df.groupby(["panel", "depth", "arm", "readout"]):
            for mkey, (req_a, req_r) in mapping.items():
                if arm == req_a and ro == req_r:
                    gs = g.sort_values("transcript_id")
                    out[(design, str(panel), float(depth), mkey, "K")] = gs["pcc_L_K"].to_numpy(dtype=np.float64)
                    out[(design, str(panel), float(depth), mkey, "q")] = gs["pcc_L_qhat"].to_numpy(dtype=np.float64)
    return out


def _own_estimand_mean_ci() -> dict[tuple[str, str, str, float], tuple[float, float]]:
    out = {}
    for key in DESIGNS.values():
        path = rb.note(rb.RESULTS / rb.CAMPAIGNS[key] / "analysis/per_transcript_metrics.csv")
        frame = pd.read_csv(path, usecols=["panel", "depth", "arm", "pcc_L_reference_consensus"])
        frame = frame[frame.arm.isin([BAL, QC])]
        for (arm, panel, depth), sub in frame.groupby(["arm", "panel", "depth"]):
            out[(key, arm, panel, float(depth))] = _mean_se95(sub.pcc_L_reference_consensus.to_numpy(dtype=np.float64))
    return out


def table_main(main: pd.DataFrame) -> None:
    bal = main[main.design == "balanced"]
    lines = [r"\begin{tabular}{@{}l c ccc ccc ccc@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{$E=0.25$} & \multicolumn{3}{c}{$E=2$} & \multicolumn{3}{c}{$E=20$}\\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"Panel & $H_\tau$ & RU & $\gamma{=}1$ & pool & RU & $\gamma{=}1$ & pool & RU & $\gamma{=}1$ & pool\\", r"\midrule"]
    for panel in PANELS:
        cells = []
        for depth in (0.25, 2.0, 20.0):
            r = bal[(bal.panel == panel) & (bal.depth == depth)].iloc[0]
            vals = [r.K_model, r.K_unity, r.K_pool]
            cells += [(r"\textbf{" + f3(v) + "}") if v == max(vals) else f3(v) for v in vals]
        ceil = bal[(bal.panel == panel) & (bal.depth == 20.0)].iloc[0].pcc_Htau_K
        lines.append(f"{PANEL_SHORT[panel]} & {f3(ceil)} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save_tex("\n".join(lines) + "\n", "main_kpcc.tex")


def table_cells(main: pd.DataFrame, design: str, name: str, post_vecs: dict, own_mc: dict) -> None:
    sub = main[main.design == design]
    camp_key = DESIGNS[design]
    main_arm = MAIN[design]
    label = (lambda d: SCHEDULE[d]) if design == "mixed" else (lambda d: f"{d:g}")
    eq_hdr = r"\textbf{RU ($\pi$ eq.)}$^\ast$" if design == "imbalance" else r"\textbf{RU ($\pi$ eq.)}"
    lines = [
        r"\begin{tabular}{@{}l l r cccccc c@{}}",
        r"\toprule",
        (r"Panel & schedule" if design == "mixed" else r"Panel & $E$")
        + rf" & reads & average & weighted-avg. & $\gamma{{=}}1$ & {eq_hdr} & \textbf{{RU ($\pi$ QC)}} & \textbf{{RU ($\pi$ QC)+post}} & $(\mathbf L,\mathbf H)$\\",
        r"\midrule",
    ]
    mkeys = ["avg", "wavg", "unity", "ru_eq", "ru_qc", "ru_qc_post"]
    for depth in sorted(sub.depth.unique()):
        for panel in PANELS:
            r = sub[(sub.panel == panel) & (sub.depth == depth)].iloc[0]
            entries = {
                mk: _mean_se95(post_vecs[(design, panel, float(depth), mk, "K")])
                for mk in mkeys
            }
            best_k, ov_k = _highlight_keys(entries)
            mcells = [
                fmt_ci_cell(entries[mk][0], entries[mk][1], is_best=(mk in best_k), is_overlap=(mk in ov_k))
                for mk in mkeys
            ]
            htau = own_mc[(camp_key, main_arm, panel, float(depth))]
            lines.append(
                f"{PANEL_SHORT[panel]} & {label(depth)} & {r.captured_per_codon:.1f} & "
                + " & ".join(mcells)
                + f" & {fmt_ci_cell(htau[0], htau[1])}"
                + r"\\"
            )
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    save_tex("\n".join(lines) + "\n", name)


def table_regimes(cells_dict: dict, genes: pd.DataFrame) -> None:
    regime = genes.traffic_regime.to_numpy()
    groups = {r: np.flatnonzero(regime == r) for r in rb.REGIMES}
    hq = regime == "high_queueing"
    lines = [r"\begin{tabular}{@{}l l ccc c@{}}", r"\toprule",
             r"Panel & $E$ & dilute (966) & moderate (783) & heavy queueing (171) & break-even share\\", r"\midrule"]
    for depth in (0.25, 2.0, 20.0):
        for panel in PANELS:
            w = cells_dict[("nb_fixed", panel, float(depth))]
            d = (w[("pcc_L_K", BAL)] - w[("pcc_L_K", "pool_equal")]).to_numpy(dtype=np.float64)
            rcells = []
            for g in rb.REGIMES:
                m, se95 = _mean_se95(d[groups[g]])
                rcells.append(fmt_ci_cell(m, se95, signed=True))
            mean_h = float(np.mean(d[hq]))
            mean_o = float(np.mean(d[~hq]))
            if mean_o >= 0.0:
                f_star = 0.0
            elif mean_h <= 0.0:
                f_star = 1.0
            else:
                f_star = float(np.clip(-mean_o / (mean_h - mean_o), 0.0, 1.0))
            lines.append(f"{PANEL_SHORT[panel]} & {depth:g} & " + " & ".join(rcells) + f" & {100 * f_star:.0f}\\%" + r"\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    save_tex("\n".join(lines) + "\n", "regimes.tex")


def table_drivers(cells_dict: dict, genes: pd.DataFrame) -> None:
    feats = pd.DataFrame({"traffic_distortion": 1 - genes.pcc_K_qbar, "unpredictable_residual": genes.epi_std,
                          "log_length": np.log10(genes.n_codons)}, index=genes.index)
    z = (feats - feats.mean()) / feats.std()
    X = np.column_stack([np.ones(len(z)), z.to_numpy()])
    n, p = X.shape
    xtx_inv_diag = np.diag(np.linalg.inv(X.T @ X))
    lines = [r"\begin{tabular}{@{}l l cccc c@{}}", r"\toprule",
             r" & & \multicolumn{4}{c}{RiboUnmix minus average} & minus $\gamma{=}1$\\", r"\cmidrule(lr){3-6}\cmidrule(lr){7-7}",
             r"Panel & $E$ & traffic & residual & $\log$ length & $R^2$ & $R^2$\\", r"\midrule"]
    for depth in (0.25, 2.0, 20.0):
        for panel in PANELS:
            w = cells_dict[("nb_fixed", panel, float(depth))]
            d_pe = (w[("pcc_L_K", BAL)] - w[("pcc_L_K", "pool_equal")]).to_numpy(dtype=np.float64)
            beta, *_ = np.linalg.lstsq(X, d_pe, rcond=None)
            resid = d_pe - X @ beta
            s2 = float((resid @ resid) / (n - p))
            se95 = Z_95 * np.sqrt(s2 * xtx_inv_diag)
            r2_pe = 1.0 - float((resid @ resid) / np.sum((d_pe - d_pe.mean()) ** 2))

            d_un = (w[("pcc_L_K", BAL)] - w[("pcc_L_K", UNITY)]).to_numpy(dtype=np.float64)
            b_u, *_ = np.linalg.lstsq(X, d_un, rcond=None)
            res_u = d_un - X @ b_u
            r2_un = 1.0 - float((res_u @ res_u) / np.sum((d_un - d_un.mean()) ** 2))

            lines.append(
                f"{PANEL_SHORT[panel]} & {depth:g} & "
                + f"{fmt_ci_cell(float(beta[1]), float(se95[1]), signed=True)} & "
                + f"{fmt_ci_cell(float(beta[2]), float(se95[2]), signed=True)} & "
                + f"{fmt_ci_cell(float(beta[3]), float(se95[3]), signed=True)} & "
                + f"{r2_pe:.2f} & {r2_un:.3f}" + r"\\"
            )
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    save_tex("\n".join(lines) + "\n", "gene_drivers.tex")


def table_neff(main: pd.DataFrame) -> None:
    label = lambda design, d: {"balanced": "balanced", "imbalance": "replicate imbalance"}.get(design, "mixed") + \
        (f", {SCHEDULE[d]}" if design == "mixed" else f", $E={d:g}$")
    lines = [r"\begin{tabular}{@{}l " + "c" * len(PANELS) + r"@{}}", r"\toprule",
             r"Design & " + " & ".join(PANEL_SHORT[p] + (" (16)" if p == "all_sixteen" else " (4)") for p in PANELS) + r"\\",
             r"\midrule"]
    for design in DESIGNS:
        for depth in sorted(main[main.design == design].depth.unique()):
            sub = main[(main.design == design) & (main.depth == depth)].set_index("panel")
            lines.append(label(design, depth) + " & " +
                         " & ".join(f"{sub.loc[p, 'neff_yield']:.1f} / {sub.loc[p, 'neff_qc']:.1f}" for p in PANELS) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save_tex("\n".join(lines) + "\n", "neff.tex")


def table_ablations(cells_dict: dict, post_vecs: dict) -> None:
    depths = (0.25, 2.0, 20.0)
    seq_rows = ABLATIONS[:12]

    def _row_stats(row_spec):
        campaign, arm, label, pc, pa = row_spec
        per_d = {}
        for d in depths:
            mat = np.column_stack([cells_dict[(campaign, p, d)][("pcc_L_K", arm)].to_numpy(dtype=np.float64) for p in PANELS])
            per_d[d] = _mean_se95(mat.mean(axis=1))
        if pc is None:
            counts, dm = "n/a", "n/a"
        else:
            better, worse = 0, 0
            d_all = []
            for d in depths:
                for p in PANELS:
                    v_cur = cells_dict[(campaign, p, d)][("pcc_L_K", arm)].to_numpy(dtype=np.float64)
                    v_par = cells_dict[(pc, p, d)][("pcc_L_K", pa)].to_numpy(dtype=np.float64)
                    dv = v_cur - v_par
                    m_c, se_c = _mean_se95(dv)
                    if m_c - se_c > 0:
                        better += 1
                    elif m_c + se_c < 0:
                        worse += 1
                    d_all.append(dv)
            dg = np.column_stack(d_all).mean(axis=1)
            dm_m, dm_se = _mean_se95(dg)
            counts = f"{better} / {worse}"
            dm = fmt_ci_cell(dm_m, dm_se, signed=True)
        return f"{campaign}:{arm}", label, per_d, counts, dm

    brows = [_row_stats(r) for r in seq_rows]
    col_hl = {
        d: _highlight_keys({rk: per_d[d] for rk, _, per_d, _, _ in brows})
        for d in depths
    }
    lines = [
        r"\begin{tabular}{@{}l ccc c c@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{mean per-gene PCC $\pm$ 95\% CI over 5 panels} & cells better / worse & mean $\Delta\pm$ 95\% CI\\",
        r"\cmidrule(lr){2-4}",
        r"Sequence-model variant (compared with parent row) & $E=0.25$ & $E=2$ & $E=20$ & than parent (of 15) & vs.\ parent\\",
        r"\midrule",
    ]
    for rk, label, per_d, counts, dm in brows:
        dcells = []
        for d in depths:
            bk, ok = col_hl[d]
            dcells.append(fmt_ci_cell(per_d[d][0], per_d[d][1], is_best=(rk in bk), is_overlap=(rk in ok)))
        lines.append(f"{label} & " + " & ".join(dcells) + f" & {counts} & {dm}" + r"\\")
        if rk == f"nb_fixed:{BAL}" or rk == "beta_dnso:predicted_gamma_score_beta1p0":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save_tex("\n".join(lines) + "\n", "ablations_legacy.tex")


def real_panel_neff() -> pd.DataFrame:
    """Yield-based effective number of datasets in each source-disjoint HEK panel (CDS P-site reads per dataset)."""
    panels = pd.read_csv(rb.note(REAL_PANELS))
    reads = 10 ** pd.read_csv(rb.note(HEK_QC), sep="\t").set_index("dataset").log10_cds_psite_reads
    rows = []
    for panel, g in panels.groupby("panel"):
        r = reads.reindex(g.dataset_name).to_numpy()
        if np.isnan(r).any():
            raise ValueError(f"Missing CDS read totals in {panel}")
        rows.append(dict(panel=panel, datasets=len(r), neff_yield=float(r.sum() ** 2 / (r ** 2).sum()),
                         min_cds_reads=float(r.min()), max_cds_reads=float(r.max())))
    return pd.DataFrame(rows)


def table_real_neff(neff: pd.DataFrame) -> None:
    lines = [r"\begin{tabular}{@{}l c c c@{}}", r"\toprule",
             r"Panel & datasets & CDS P-site reads per dataset (millions) & yield-weighted $N_{\mathrm{eff}}$\\", r"\midrule"]
    for r in neff.itertuples():
        lines.append(f"{r.panel.replace('_', ' ')} & {r.datasets} & {r.min_cds_reads / 1e6:.2f}--{r.max_cds_reads / 1e6:.1f} & {r.neff_yield:.1f}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    save_tex("\n".join(lines) + "\n", "real_neff.tex")


def table_real() -> pd.DataFrame:
    summary = pd.read_csv(rb.note(REAL / "paired_summary.csv"))
    fit = pd.read_csv(rb.note(REAL / "validation_fit_comparison.csv"))
    get = lambda m, s, c: float(summary[(summary.metric == m) & (summary.statistic == s)][c].iloc[0])
    lines = [r"\begin{tabular}{@{}l c c c@{}}", r"\toprule",
             r"Cross-panel agreement of $\mathbf L_t$ & learned $\gamma$ & $\gamma\equiv1$ & paired improvement\\", r"\midrule"]
    for metric, label in (("PCC", "PCC (higher is better)"), ("RMSE", "RMSE, centred log (lower)"), ("peak_Jaccard", "peak Jaccard (higher)")):
        lines.append(f"{label} & {get(metric, 'equal', 'median'):.3f} & {get(metric, 'gamma1', 'median'):.3f} & "
                     + ci(get(metric, "paired_improvement", "median"), get(metric, "paired_improvement", "ci95_low"),
                          get(metric, "paired_improvement", "ci95_high")) + r"\\")
    lines += [r"\midrule",
              f"selected validation loss, 4 panels & {fit.equal_selected_val_loss.min():.2f}--{fit.equal_selected_val_loss.max():.2f} & "
              f"{fit.gamma1_selected_val_loss.min():.2f}--{fit.gamma1_selected_val_loss.max():.2f} & \\\\",
              r"\bottomrule", r"\end{tabular}"]
    save_tex("\n".join(lines) + "\n", "real_gamma_unity.tex")
    return summary


def main() -> None:
    started = time.monotonic()
    for d in (DATA, FIG, FIG_APP, TAB):
        d.mkdir(parents=True, exist_ok=True)
    style()
    cells = rb.load_cells()
    genes = rb.gene_table(next(iter(cells.values())).index)
    cap = rb.captured_depth()
    ceiling = pd.read_csv(rb.note(rb.RESULTS / rb.CAMPAIGNS["composite"] / "analysis/identifiability_ceiling_summary.csv"))
    ceiling = ceiling[ceiling.arm == BAL]
    main_tab = main_cells(cells, cap, own_estimand(), ceiling).merge(effective_libraries(), on=["design", "panel", "depth"],
                                                                     how="left", validate="one_to_one")
    save_csv(main_tab, "main_cells.csv")
    reg, shares = regimes(cells, genes)
    save_csv(reg, "regimes_balanced.csv")
    save_csv(shares, "queue_share_breakeven_balanced.csv")
    cross = save_csv(depth_crossings(main_tab, reg), "depth_crossings_balanced.csv")
    coefs, bins = gene_drivers(cells, genes)
    save_csv(coefs, "gene_driver_regression.csv")
    save_csv(bins, "gene_driver_bins.csv")
    matched = save_csv(rb.matched_unity(cells), "matched_gamma_vs_unity.csv")
    abl = save_csv(ablations(cells), "ablations_balanced.csv")
    save_csv(genes.traffic_regime.value_counts().rename_axis("regime").reset_index(name="test_genes"), "test_regimes.csv")
    fig_depth(main_tab, cross)
    fig_gamma_and_genes(matched, bins)
    fig_metric_matrix(main_tab)
    post_vecs = _load_post_vectors()
    own_mc = _own_estimand_mean_ci()
    table_main(main_tab)
    for design in DESIGNS:
        table_cells(main_tab, design, f"cells_{design}.tex", post_vecs, own_mc)
    table_ablations(cells, post_vecs)
    table_neff(main_tab)
    table_regimes(cells, genes)
    table_drivers(cells, genes)
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), command="analyses/make_icml_paper_assets.py",
                    main_arms=MAIN, qc_arm=QC, unity_arm=UNITY, designs=DESIGNS,
                    bootstrap=dict(resamples=rb.N_BOOT, unit="test gene", seed=42),
                    seconds=round(time.monotonic() - started, 1), inputs=rb.INPUTS,
                    outputs={str(p.relative_to(ROOT)): rb.sha256(p) for p in OUTPUTS})
    (DATA / "paper_assets_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(status="completed", seconds=manifest["seconds"], outputs=len(OUTPUTS) + 1), indent=2))


if __name__ == "__main__":
    main()
