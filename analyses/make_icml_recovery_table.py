#!/usr/bin/env python3
"""Recovery tables with analytical 95% CIs (mean +/- 1.96 SE) for the ICML draft.

Generates:
  - Main-text Table 4 (`tables/synthetic/recovery_regimes.tex`):
    Full-width 9-row x 9-column table of K_t recovery across P1, P4, All-16 x E in {0.25, 2, 20}
    over all N=1,920 untouched test transcripts (mean +/- 95% CI).
  - Main-text single-column Table 5 (`tables/synthetic/recovery_unbalanced_summary.tex`):
    Single-column 9-row x 2-column table of K_t recovery on All-16 under Mixed depth (1/2/1)
    and Replicate imbalance (E=2) over all N=1,920 untouched test transcripts (mean +/- 95% CI).
  - Full Appendix Tables for balanced, mixed-depth, and replicate-imbalance designs
    (`recovery_regimes_full_{K,q}.tex`, `recovery_regimes_mixed_{K,q}.tex`,
    `recovery_regimes_imbalance_{K,q}.tex`): all 10 methods x 5 panels x 3 exposures/schedules x 3 regimes
    for both K_t and q_bar_t with mean +/- 95% CIs.
  - Paired per-transcript difference tables (`recovery_regimes_diffs_{K,q}.tex`) and
    W/T/L summary (`recovery_other_designs.tex`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POST_DIR = ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing"
SHAPE_AVG_PQ = POST_DIR / "per_transcript_shape_average.parquet"
TABLES = ROOT / "ICML_draft/tables/synthetic"
DATA = ROOT / "ICML_draft/data"

DESIGNS = {
    "balanced": (
        POST_DIR / "per_transcript_icml_main_arms.parquet",
        [0.25, 2.0, 20.0],
        [r"$E{=}0.25$", r"$E{=}2$", r"$E{=}20$"],
    ),
    "mixed": (
        POST_DIR / "per_transcript_icml_main_arms_mixed.parquet",
        [1.0, 2.0, 3.0],
        ["balanced mix", "sparse-heavy", "deep-heavy"],
    ),
    "imbalance": (
        POST_DIR / "per_transcript_icml_main_arms_imbalance.parquet",
        [0.25, 2.0, 20.0],
        [r"$E{=}0.25$", r"$E{=}2$", r"$E{=}20$"],
    ),
}

PANELS = [
    ("proposal1_end_motifs", "P1"),
    ("proposal2_variable_fragments", "P2"),
    ("proposal3_length_gc_pair", "P3"),
    ("proposal4_protocol_families", "P4"),
    ("all_sixteen", "All-16"),
]

REGIMES = [("dilute", "dil."), ("moderate_traffic", "mod."), ("high_queueing", "queue")]
TARGETS = [("pcc_L_K", r"$\mathbf K_t$"), ("pcc_L_qhat", r"$\bar{\mathbf q}_t$")]

METHODS = [
    ("avg", "average", "counts"),
    ("wavg", "weighted-average", "counts"),
    ("savg", "shape-average", "counts"),
    ("unity", r"$\gamma{=}1$", "seq"),
    ("ru_qc", r"\textbf{RiboUnmix ($\pi$ QC, $\mathbf L_t$)}", "seq"),
    ("ru_eq", r"\textbf{RiboUnmix ($\pi$ equal, $\mathbf L_t$)}", "seq"),
    ("ru_s1", r"\textbf{RiboUnmix (Step 1, $\mathbf L'_t$)}", "seq"),
    ("unity_post", r"$\gamma{=}1$+post", "fused"),
    ("ru_qc_post", r"\textbf{RiboUnmix ($\pi$ QC)+post}", "fused"),
    ("ru_eq_post", r"\textbf{RiboUnmix+post (Step 2)}", "fused"),
]

METHOD_INPUTS = {
    "avg": r"$\bar{\mathbf Y}$",
    "wavg": r"$\bar{\mathbf Y}$+QC",
    "savg": r"$\bar{\mathbf Y}$",
    "unity": r"$\mathbf X_t$",
    "ru_qc": r"\textbf{$\mathbf X_t$; train QC}",
    "ru_eq": r"\textbf{$\mathbf X_t$ (no QC/$E_d$)}",
    "ru_s1": r"\textbf{$\mathbf X_t$; $\pi$ eq.$\to$S1}",
    "unity_post": r"$\mathbf X_t,\bar{\mathbf Y}$",
    "ru_qc_post": r"\textbf{$\mathbf X_t,\bar{\mathbf Y}$; $\pi$ QC$\to$S1$\to$S2}",
    "ru_eq_post": r"\textbf{$\mathbf X_t,\bar{\mathbf Y}$; $\pi$ eq.$\to$S1$\to$S2}",
}

IMBALANCE_METHOD_INPUTS = {
    "ru_eq": r"\textbf{$\mathbf X_t$; $\pi$ QC$\to\pi$ eq.}",
    "ru_s1": r"\textbf{$\mathbf X_t$; $\pi$ QC$\to$S1}",
    "ru_eq_post": r"\textbf{$\mathbf X_t,\bar{\mathbf Y}$; $\pi$ QC$\to$S1$\to$S2}",
}

MAIN_METHODS = [
    ("avg", "average", "counts"),
    ("wavg", "weighted-average", "counts"),
    ("savg", "shape-average", "counts"),
    ("unity", r"$\gamma{=}1$", "seq"),
    ("ru_qc", r"\textbf{RiboUnmix ($\pi$ QC, $\mathbf L_t$)}", "seq"),
    ("ru_eq", r"\textbf{RiboUnmix ($\pi$ equal, $\mathbf L_t$)}", "seq"),
    ("ru_s1", r"\textbf{RiboUnmix (Step 1, $\mathbf L'_t$)}", "seq"),
    ("unity_post", r"$\gamma{=}1$+post", "fused"),
    ("ru_eq_post", r"\textbf{RiboUnmix+post (Step 2)}", "fused"),
]

COMPARISONS = [
    (r"\textbf{RiboUnmix (Step 1)}$-\gamma{=}1$", "ru_s1", "unity"),
    (r"\textbf{RiboUnmix (Step 1)}${-}$\textbf{RiboUnmix ($\pi$ eq.)}", "ru_s1", "ru_eq"),
    (r"\textbf{RiboUnmix+post}$-$average", "ru_eq_post", "avg"),
    (r"\textbf{RiboUnmix+post}$-\gamma{=}1$+post", "ru_eq_post", "unity_post"),
]

Z_95 = 1.96


def suffix(design: str) -> str:
    return "" if design == "balanced" else f"_{design}"


def load(design: str, shape_df: pd.DataFrame) -> tuple[dict, np.ndarray]:
    post_path, _, _ = DESIGNS[design]
    post = pd.read_parquet(
        post_path,
        columns=["panel", "depth", "arm", "readout", "transcript_id", "traffic_regime", "pcc_L_K", "pcc_L_qhat"],
    )
    tids = sorted(post.transcript_id.unique())
    regime = post.drop_duplicates("transcript_id").set_index("transcript_id").traffic_regime.loc[tids].to_numpy()
    vec: dict[tuple[str, str, float, str], np.ndarray] = {}

    if design in ("balanced", "mixed"):
        mapping = {
            "avg": ("predicted_gamma_equal", "B0_pool_equal"),
            "wavg": ("predicted_gamma_equal", "B0_pool_score"),
            "unity": ("predicted_unity", "A1_native_L_bio"),
            "ru_eq": ("predicted_gamma_equal", "A1_native_L_bio"),
            "ru_qc": ("predicted_gamma_score", "A1_native_L_bio"),
            "ru_s1": ("predicted_gamma_equal", "A7_canonical_L_tilde"),
            "unity_post": ("predicted_unity", "B10_canonical_nb2_map"),
            "ru_eq_post": ("predicted_gamma_equal", "B10_canonical_nb2_map"),
            "ru_qc_post": ("predicted_gamma_score", "B10_canonical_nb2_map"),
        }
    else:
        mapping = {
            "avg": ("predicted_gamma_score", "B0_pool_equal"),
            "wavg": ("predicted_gamma_score", "B0_pool_score"),
            "unity": ("predicted_unity", "A1_native_L_bio"),
            "ru_eq": ("predicted_gamma_score", "A1_equal_gauge"),
            "ru_qc": ("predicted_gamma_score", "A1_native_L_bio"),
            "ru_s1": ("predicted_gamma_score", "A7_canonical_L_tilde"),
            "unity_post": ("predicted_unity", "B10_canonical_nb2_map"),
            "ru_eq_post": ("predicted_gamma_score", "B10_canonical_nb2_map"),
            "ru_qc_post": ("predicted_gamma_score", "B10_canonical_nb2_map"),
        }

    for (panel, depth, arm, readout), g in post.groupby(["panel", "depth", "arm", "readout"]):
        g = g.set_index("transcript_id").loc[tids]
        for key, (req_arm, req_ro) in mapping.items():
            if arm == req_arm and readout == req_ro:
                for metric, _ in TARGETS:
                    vec[(key, panel, float(depth), metric)] = g[metric].to_numpy(dtype=np.float64)

    sub_s = shape_df[shape_df["design"] == design]
    for (panel, depth), g in sub_s.groupby(["panel", "depth"]):
        g = g.set_index("transcript_id").loc[tids]
        for metric, _ in TARGETS:
            vec[("savg", str(panel), float(depth), metric)] = g[metric].to_numpy(dtype=np.float64)

    return vec, regime


def fmt(v: float) -> str:
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0") else s.replace("-0.", "-.")


def fmt_err(e: float) -> str:
    s = f"{max(0.0, e):.3f}"
    return s[1:] if s.startswith("0") else s


def fmt_ci_cell(mean: float, ci_half: float, *, is_best: bool, is_overlap: bool) -> str:
    vs = fmt(round(mean, 3))
    es = fmt_err(round(ci_half, 3))
    if is_best:
        return rf"$\underline{{\mathbf{{{vs}}}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}$"
    if is_overlap:
        return rf"$\mathbf{{{vs}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}$"
    return rf"${vs}{{\scriptscriptstyle\pm{es}}}$"


def overall_means(design: str, vec: dict) -> pd.DataFrame:
    depths = DESIGNS[design][1]
    rows = []
    for panel, plabel in PANELS:
        for depth in depths:
            for metric, _ in TARGETS:
                for key, _, group in METHODS:
                    x = vec[(key, panel, depth, metric)]
                    n = int(len(x))
                    mean = float(np.mean(x))
                    ci_half = float(Z_95 * np.std(x, ddof=1) / np.sqrt(n))
                    rows.append(
                        dict(
                            design=design,
                            panel=plabel,
                            depth=depth,
                            target=metric,
                            method=key,
                            group=group,
                            n=n,
                            mean_pcc=mean,
                            ci_half=ci_half,
                            ci_lo=mean - ci_half,
                            ci_hi=mean + ci_half,
                        )
                    )
    return pd.DataFrame(rows)


def regime_means(design: str, vec: dict, masks: dict) -> pd.DataFrame:
    depths = DESIGNS[design][1]
    rows = []
    for panel, plabel in PANELS:
        for depth in depths:
            for metric, _ in TARGETS:
                for r, _ in REGIMES:
                    for key, _, group in METHODS:
                        x = vec[(key, panel, depth, metric)][masks[r]]
                        n = int(len(x))
                        mean = float(np.mean(x))
                        ci_half = float(Z_95 * np.std(x, ddof=1) / np.sqrt(n))
                        rows.append(
                            dict(
                                design=design,
                                panel=plabel,
                                depth=depth,
                                target=metric,
                                regime=r,
                                method=key,
                                group=group,
                                n=n,
                                mean_pcc=mean,
                                ci_half=ci_half,
                                ci_lo=mean - ci_half,
                                ci_hi=mean + ci_half,
                            )
                        )
    return pd.DataFrame(rows)


def _highlights_from_rows(rows: dict[str, pd.Series]) -> tuple[set[str], set[str]]:
    max_round = max(round(float(rows[k]["mean_pcc"]), 3) for k in rows)
    best_keys = {k for k in rows if round(float(rows[k]["mean_pcc"]), 3) == max_round}
    best_lo = min(float(rows[k]["ci_lo"]) for k in best_keys)
    best_hi = max(float(rows[k]["ci_hi"]) for k in best_keys)
    overlap_keys = {
        k
        for k in rows
        if k not in best_keys and float(rows[k]["ci_hi"]) >= best_lo and float(rows[k]["ci_lo"]) <= best_hi
    }
    return best_keys, overlap_keys


def _column_highlights(
    sub_df: pd.DataFrame,
    plabel: str,
    depth: float,
    metric: str,
    regime: str,
    method_list: list[tuple[str, str, str]] = METHODS,
) -> tuple[set[str], set[str]]:
    rows = {k: sub_df.loc[(plabel, depth, metric, regime, k)] for k, _, _ in method_list}
    return _highlights_from_rows(rows)


def write_main_table4(overall_df: pd.DataFrame, out_path: Path) -> None:
    """Full-width 9-row x 9-column Main-Text Table 4: K_t across (P1, P4, All-16) x E in {0.25, 2, 20}."""
    _, depths, dlabels = DESIGNS["balanced"]
    idx_df = overall_df.set_index(["panel", "depth", "target", "method"])
    panel_headers = [
        ("P1", "P1 (dataset-specific)"),
        ("P4", "P4 (shared bias)"),
        ("All-16", "All-16 (16-dataset)"),
    ]
    lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l ccc ccc ccc@{}}", r"\toprule"]
    lines.append(
        " & ".join([" "] + [rf"\multicolumn{{3}}{{c}}{{{ph}}}" for _, ph in panel_headers]) + r"\\"
    )
    lines.append(r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}")
    lines.append(" & ".join(["Method"] + [dl for _ in panel_headers for dl in dlabels]) + r"\\")
    lines.append(r"\midrule")

    cols = [(plabel, d) for plabel, _ in panel_headers for d in depths]
    highlights = {
        (plabel, d): _highlights_from_rows(
            {k: idx_df.loc[(plabel, d, "pcc_L_K", k)] for k, _, _ in MAIN_METHODS}
        )
        for plabel, d in cols
    }

    for mi, (key, mlabel, _) in enumerate(MAIN_METHODS):
        if mi in (3, 7):
            lines.append(r"\midrule")
        cells = []
        for plabel, d in cols:
            row = idx_df.loc[(plabel, d, "pcc_L_K", key)]
            best_k, ov_k = highlights[(plabel, d)]
            cells.append(
                fmt_ci_cell(
                    float(row["mean_pcc"]),
                    float(row["ci_half"]),
                    is_best=(key in best_k),
                    is_overlap=(key in ov_k),
                )
            )
        lines.append(" & ".join([mlabel] + cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    out_path.write_text("\n".join(lines) + "\n")


def write_unbalanced_summary(overall_all: dict[str, pd.DataFrame]) -> None:
    """Single-column 9-row x 2-column Table 5: All-16 K_t under Mixed (1/2/1) & Imbalance (E=2)."""
    slices = [
        ("mixed", "All-16", 1.0, "Mixed depth"),
        ("imbalance", "All-16", 2.0, r"Replicate imb."),
    ]
    sub_headers = ["(1/2/1)", r"($E{=}2$)"]
    idx_all = {
        d: overall_all[d].set_index(["panel", "depth", "target", "method"])
        for d, _, _, _ in slices
    }
    highlights = {
        (d, p, dep): _highlights_from_rows(
            {k: idx_all[d].loc[(p, dep, "pcc_L_K", k)] for k, _, _ in MAIN_METHODS}
        )
        for d, p, dep, _ in slices
    }

    lines = [
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l cc@{}}",
        r"\toprule",
        " & " + " & ".join(s[3] for s in slices) + r"\\",
        "Method & " + " & ".join(sub_headers) + r"\\",
        r"\midrule",
    ]
    for mi, (key, mlabel, _) in enumerate(MAIN_METHODS):
        if mi in (3, 7):
            lines.append(r"\midrule")
        cells = []
        for d, p, dep, _ in slices:
            row = idx_all[d].loc[(p, dep, "pcc_L_K", key)]
            best_k, ov_k = highlights[(d, p, dep)]
            cell = fmt_ci_cell(
                float(row["mean_pcc"]),
                float(row["ci_half"]),
                is_best=(key in best_k),
                is_overlap=(key in ov_k),
            )
            if d == "imbalance" and key in ("ru_eq", "ru_s1", "ru_eq_post"):
                cell = cell + r"$^\ast$"
            cells.append(cell)
        lines.append(" & ".join([mlabel] + cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (TABLES / "recovery_unbalanced_summary.tex").write_text("\n".join(lines) + "\n")


def write_full_target_tables(design: str, stats_df: pd.DataFrame) -> None:
    """Write full 5-panel x 3-depth/schedule x 3-regime tables with 95% CIs per target (K_t and q_bar_t)."""
    _, depths, dlabels = DESIGNS[design]
    idx_df = stats_df.set_index(["panel", "depth", "target", "regime", "method"])
    # In replicate imbalance, only the QC-weighted RiboUnmix checkpoint was trained, so ru_qc_post
    # and ru_eq_post are identical; omit the redundant duplicate row and star all QC-derived rows.
    method_rows = [m for m in METHODS if not (design == "imbalance" and m[0] == "ru_qc_post")]
    nrows = len(method_rows)

    for metric, _ in TARGETS:
        t_tag = "K" if metric == "pcc_L_K" else "q"
        lines = [r"\begin{tabular}{@{}l l l ccc ccc ccc@{}}", r"\toprule"]
        lines.append(" & ".join([" ", " ", " "] + [rf"\multicolumn{{3}}{{c}}{{{dl}}}" for dl in dlabels]) + r"\\")
        lines.append(r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}")
        lines.append(" & ".join(["Panel", "Method", r"Inputs \& prior"] + [rl for _ in depths for _, rl in REGIMES]) + r"\\")
        lines.append(r"\midrule")

        cols = [(metric, d, r) for d in depths for r, _ in REGIMES]
        for pi, (_, plabel) in enumerate(PANELS):
            highlights = {c: _column_highlights(idx_df, plabel, c[1], c[0], c[2], method_rows) for c in cols}
            for mi, (key, mlabel, _) in enumerate(method_rows):
                if mi in (3, 7):
                    lines.append(r"\cmidrule(l){2-12}")
                first = rf"\multirow{{{nrows}}}{{*}}{{{plabel}}}" if mi == 0 else ""
                is_imb_derived = (design == "imbalance") and (key in ("ru_eq", "ru_s1", "ru_eq_post"))
                label_out = mlabel + (r"$^\ast$" if is_imb_derived else "")
                inp_out = IMBALANCE_METHOD_INPUTS[key] if is_imb_derived else METHOD_INPUTS[key]
                cells = []
                for c in cols:
                    row = idx_df.loc[(plabel, c[1], c[0], c[2], key)]
                    best_k, ov_k = highlights[c]
                    cells.append(
                        fmt_ci_cell(
                            float(row["mean_pcc"]),
                            float(row["ci_half"]),
                            is_best=(key in best_k),
                            is_overlap=(key in ov_k),
                        )
                    )
                lines.append(" & ".join([first, label_out, inp_out] + cells) + r"\\")
            if pi + 1 < len(PANELS):
                lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        fname = (
            f"recovery_regimes_full_{t_tag}.tex"
            if design == "balanced"
            else f"recovery_regimes_{design}_{t_tag}.tex"
        )
        (TABLES / fname).write_text("\n".join(lines) + "\n")


def paired_diffs(design: str, vec: dict, masks: dict) -> pd.DataFrame:
    depths = DESIGNS[design][1]
    rows = []
    for panel, plabel in PANELS:
        for depth in depths:
            for metric, _ in TARGETS:
                for r, _ in REGIMES:
                    for _, a, b in COMPARISONS:
                        d = (vec[(a, panel, depth, metric)] - vec[(b, panel, depth, metric)])[masks[r]]
                        n = int(len(d))
                        mean_d = float(np.mean(d))
                        ci_half = float(Z_95 * np.std(d, ddof=1) / np.sqrt(n))
                        lo, hi = mean_d - ci_half, mean_d + ci_half
                        rows.append(
                            dict(
                                design=design,
                                panel=plabel,
                                depth=depth,
                                target=metric,
                                regime=r,
                                comparison=f"{a}-{b}",
                                mean_diff=mean_d,
                                ci_half=ci_half,
                                lo=lo,
                                hi=hi,
                                win=float(np.mean(d > 0)),
                                verdict="W" if lo > 0 else ("L" if hi < 0 else "T"),
                            )
                        )
    return pd.DataFrame(rows)


def write_diff_tables(dif: pd.DataFrame) -> None:
    def dcell(row) -> str:
        m = round(float(row.mean_diff), 3)
        e = fmt_err(round(float(row.ci_half), 3))
        if abs(m) < 5e-4:
            ms = "+.000"
        else:
            ms = f"{m:+.3f}".replace("+0.", "+.").replace("-0.", "-.")
        body = rf"${ms}{{\scriptscriptstyle\pm{e}}}$"
        if row.verdict == "W":
            return rf"\textcolor{{posc}}{{{body}}}"
        if row.verdict == "L":
            return rf"\textcolor{{negc}}{{{body}}}"
        return rf"{{\color{{black!55}}{body}}}"

    D = dif.set_index(["panel", "depth", "target", "regime", "comparison"])
    depths = DESIGNS["balanced"][1]
    for metric, _ in TARGETS:
        tl = [r"\begin{tabular}{@{}l r " + " ".join(["ccc"] * len(COMPARISONS)) + "@{}}", r"\toprule"]
        tl.append(" & ".join([" ", " "] + [rf"\multicolumn{{3}}{{c}}{{{c[0]}}}" for c in COMPARISONS]) + r"\\")
        tl.append("".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(COMPARISONS))))
        tl.append(" & ".join(["Panel", "$E$"] + [rl for _ in COMPARISONS for _, rl in REGIMES]) + r"\\")
        tl.append(r"\midrule")
        for pi, (_, plabel) in enumerate(PANELS):
            for depth in depths:
                cells = [
                    dcell(D.loc[(plabel, depth, metric, r, f"{a}-{b}")])
                    for _, a, b in COMPARISONS
                    for r, _ in REGIMES
                ]
                tl.append(" & ".join([plabel if depth == depths[0] else "", f"{depth:g}"] + cells) + r"\\")
            if pi + 1 < len(PANELS):
                tl.append(r"\addlinespace[2pt]")
        tl += [r"\bottomrule", r"\end{tabular}"]
        (TABLES / f"recovery_regimes_diffs_{'K' if metric == 'pcc_L_K' else 'q'}.tex").write_text("\n".join(tl) + "\n")


def write_other_designs_wtl(difs: dict[str, pd.DataFrame]) -> None:
    labels = {f"{a}-{b}": lab for lab, a, b in COMPARISONS}
    tex = [
        r"\begin{tabular}{@{}l l cc cc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{PCC with $\mathbf K_t$} & \multicolumn{2}{c}{PCC with $\bar{\mathbf q}_t$}\\",
        r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
        r"Design & Comparison & W / T / L & range & W / T / L & range\\",
        r"\midrule",
    ]
    rows = []
    for di, (design, dlabel) in enumerate((("mixed", "mixed depth"), ("imbalance", "replicate imbalance"))):
        out = difs[design]
        rows.append(out)
        for ci, comp in enumerate(labels):
            cells = []
            for metric, _ in TARGETS:
                s = out[(out.target == metric) & (out.comparison == comp)]
                c = s.verdict.value_counts()
                cells += [
                    f"{c.get('W', 0)} / {c.get('T', 0)} / {c.get('L', 0)}",
                    f"{s.mean_diff.min():+.3f} to {s.mean_diff.max():+.3f}".replace("-", "$-$"),
                ]
            tex.append(" & ".join([dlabel if ci == 0 else "", labels[comp]] + cells) + r"\\")
        if di == 0:
            tex.append(r"\midrule")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "recovery_other_designs.tex").write_text("\n".join(tex) + "\n")
    pd.concat(rows).to_csv(DATA / "recovery_other_designs_diffs.csv", index=False)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    shape_df = pd.read_parquet(SHAPE_AVG_PQ)
    overall_all, stats_all, difs = {}, {}, {}
    for design in DESIGNS:
        vec, regime = load(design, shape_df)
        masks = {r: regime == r for r, _ in REGIMES}
        ov_df = overall_means(design, vec)
        ov_df.to_csv(DATA / f"recovery_overall{suffix(design)}.csv", index=False)
        overall_all[design] = ov_df

        stats_df = regime_means(design, vec, masks)
        stats_df.to_csv(DATA / f"recovery_regimes{suffix(design)}.csv", index=False)
        write_full_target_tables(design, stats_df)

        dif = paired_diffs(design, vec, masks)
        dif.to_csv(DATA / f"recovery_regimes_diffs{suffix(design)}.csv", index=False)
        stats_all[design], difs[design] = stats_df, dif

    write_main_table4(overall_all["balanced"], TABLES / "recovery_regimes.tex")
    write_unbalanced_summary(overall_all)
    write_diff_tables(difs["balanced"])
    write_other_designs_wtl(difs)
    print("Wrote Table 4, Table 5, and full Appendix regime & paired-difference tables.")


if __name__ == "__main__":
    main()
