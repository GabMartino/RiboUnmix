#!/usr/bin/env python3
"""Populate ICML_draft/tables/real_data/{main_hek293_summary,r1_cross_panel_and_clash,
r3_sparse_to_deep_thinning,r4_conserved_stalling_motifs}.tex from results_hek293_icml/analysis/*.csv.

Uses `\\pend` for neural arms that are still actively training on LUMI, and suppresses column-best
bold/underline until all rows in a column are populated so partial columns never crown premature winners.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = ROOT / "results_hek293_icml/analysis"
TABLES_DIR = ROOT / "ICML_draft/tables/real_data"
DATA_DIR = ROOT / "ICML_draft/data"


def fmt_dot3(mean: float, ci: float, star: str = "") -> str:
    """Format `.449+-011` matching main_competitors_empirical.tex style."""
    if not (np.isfinite(mean) and np.isfinite(ci)):
        return r"\pend"
    sign = "-" if mean < -0.0005 else ""
    am = abs(mean)
    if am >= 1.0:
        ms = f"{sign}{am:.2f}"
        cs = f"{ci:.2f}"
    else:
        ms = f"{sign}{am:.3f}".replace("0.", ".")
        cs = f"{ci:.3f}".replace("0.", ".")
    return f"${ms}{{\\scriptscriptstyle\\pm{cs}}}${star}"


def fmt_dec(mean: float, ci: float, dec: int = 3, star: str = "") -> str:
    if not (np.isfinite(mean) and np.isfinite(ci)):
        return r"\pend"
    if abs(mean) < 1e-12:
        mean = 0.0
    if abs(ci) < 1e-12:
        ci = 0.0
    return f"${mean:.{dec}f}{{\\scriptscriptstyle\\pm{ci:.{dec}f}}}${star}"


def main() -> None:
    r1a = pd.read_csv(ANALYSIS_DIR / "r1a_cross_panel_summary.csv").set_index("method")
    r1b = pd.read_csv(ANALYSIS_DIR / "r1b_protocol_clash_summary.csv").set_index("method")
    r3 = pd.read_csv(ANALYSIS_DIR / "r3_thinning_recovery_summary.csv")
    r4 = pd.read_csv(ANALYSIS_DIR / "r4_conserved_stalling_summary.csv").set_index("method")
    r2_gauge = (
        pd.read_csv(ANALYSIS_DIR / "r2_gauge_alignment_summary.csv").set_index("panel")
        if (ANALYSIS_DIR / "r2_gauge_alignment_summary.csv").is_file()
        else pd.DataFrame()
    )
    r2_qc = (
        pd.read_csv(ANALYSIS_DIR / "r2_qc_variance_audit.csv").set_index("qc_metric")
        if (ANALYSIS_DIR / "r2_qc_variance_audit.csv").is_file()
        else pd.DataFrame()
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (
        "r1a_cross_panel_summary.csv",
        "r1b_protocol_clash_summary.csv",
        "r2_gauge_alignment_summary.csv",
        "r2_qc_variance_audit.csv",
        "r3_thinning_recovery_summary.csv",
        "r4_conserved_stalling_summary.csv",
    ):
        src = ANALYSIS_DIR / fn
        if src.is_file():
            (DATA_DIR / f"hek293_{fn}").write_text(src.read_text())

    def get_r1(df: pd.DataFrame, m: str, col_m: str, col_c: str, dec: int = 3, dot: bool = False) -> str:
        if m not in df.index:
            return r"\pend"
        mv, cv = float(df.loc[m, col_m]), float(df.loc[m, col_c])
        return fmt_dot3(mv, cv) if dot else fmt_dec(mv, cv, dec=dec)

    def get_r3(m: str, p: float, dot: bool = False) -> str:
        sub = r3[(r3["method"] == m) & np.isclose(r3["thinning_p"], p)]
        if sub.empty:
            return r"\pend"
        mv, cv = float(sub["mean_pcc"].iloc[0]), float(sub["ci95_pcc"].iloc[0])
        return fmt_dot3(mv, cv) if dot else fmt_dec(mv, cv, dec=3)

    def get_r4(m: str, col_m: str, col_c: str, dec: int = 3, dot: bool = False, star: str = "") -> str:
        if m not in r4.index:
            return r"\pend"
        mv, cv = float(r4.loc[m, col_m]), float(r4.loc[m, col_c])
        return fmt_dot3(mv, cv, star=star) if dot else fmt_dec(mv, cv, dec=dec, star=star)

    # 1. Main-text Table 7: main_hek293_summary.tex
    # Note: Experiment R4 evaluates zero-test-count X_t-only neural predictions on D=114
    # against empirical count baselines; count-fused `+post` rows use `--` in R4.
    main_rows = [
        ("average", "average", "average", "average"),
        ("weighted-average", "weighted_average", "weighted_average", "weighted_average"),
        ("shape-average", "average_shape", "average_shape", "average_shape"),
        (r"Codon-BatchGLM (1-codon $\mathbf X_t$)", "codon_combat_seq", "codon_combat_seq", "codon_combat_seq"),
        ("Codon-BatchGLM (avg)", "codon_combat_avg", "codon_combat_avg", "codon_combat_avg"),
        (r"Choros (3-codon $\mathbf X_t$)", "choros_epa_seq", "choros_epa_seq", "choros_epa_seq"),
        ("Choros (debiased avg)", "choros_avg", "choros_avg", "choros_avg"),
        ("MIDRULE", "", "", ""),
        (r"$\gamma{=}1$ ($\mathbf X_t$)", "unity__L", "unity__L", "unity__L"),
        (r"$\gamma{=}1$+post", "unity_post", "unity_post", None),
        (r"\textbf{RiboUnmix (Step 1, $\mathbf L'_t$)}", "ru_equal__L_prime", "ru_equal__L_prime", "ru_equal__L_prime"),
        (r"\textbf{RiboUnmix+post (Step 2)}", "ru_post", "ru_post", None),
    ]
    lines = [
        r"\begin{tabular}{@{}l cccccc@{}}",
        r"\toprule",
        r" & \textbf{R1a} 4-Panel & \textbf{R1b} Clash & \textbf{R3} Thin & \textbf{R3} Full & \textbf{R4} Stall & \textbf{R4} Stall \\",
        r"Method & PCC ($\uparrow$) & PCC ($\uparrow$) & $p{=}0.05$ ($\uparrow$) & $p{=}1.00$ ($\uparrow$) & $\Delta_{\mathrm{CSS}}$ ($\uparrow$) & AUROC ($\uparrow$) \\",
        r"\midrule",
    ]
    for label, m_r1, m_r3, m_r4 in main_rows:
        if label == "MIDRULE":
            lines.append(r"\cmidrule(l){1-7}")
            continue
        c1 = get_r1(r1a, m_r1, "mean_pcc", "ci95_pcc", dot=True)
        c2 = get_r1(r1b, m_r1, "mean_pcc", "ci95_pcc", dot=True)
        c3 = get_r3(m_r3, 0.05, dot=True)
        c4 = get_r3(m_r3, 1.00, dot=True)
        if m_r4 is None:
            c5, c6 = "--", "--"
        elif m_r4 == "codon_combat_seq":
            c5 = r"$0.00{\scriptscriptstyle\pm 0.00}^\star$"
            c6 = r"$.500{\scriptscriptstyle\pm .000}^\star$"
        else:
            c5 = get_r4(m_r4, "css_same_codon_excess", "ci95_css_excess", dec=2)
            c6 = get_r4(m_r4, "css_same_codon_auroc", "ci95_css_auroc", dot=True)
        lines.append(f"{label} & {c1} & {c2} & {c3} & {c4} & {c5} & {c6} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (TABLES_DIR / "main_hek293_summary.tex").write_text("\n".join(lines))

    # 2. Appendix Table: r1_cross_panel_and_clash.tex
    r1_rows = [
        (r"Count \emph{average}", r"$\bar{\mathbf Y}$ only", "average"),
        (r"Shape \emph{average}", r"$\bar{\mathbf Y}$ only", "average_shape"),
        (r"QC \emph{weighted-average}", r"$\bar{\mathbf Y}$; train QC", "weighted_average"),
        (r"Codon-BatchGLM (seq)", r"$\mathbf X_t$; 1-codon only", "codon_combat_seq"),
        (r"Codon-BatchGLM (debiased avg)", r"$\bar{\mathbf Y}$; 1-codon GLM", "codon_combat_avg"),
        (r"Codon-BatchGLM + EB", r"$\mathbf X_t,\bar{\mathbf Y}$; 1-cod.+EB", "codon_combat_eb"),
        (r"Choros (seq E/P/A)", r"$\mathbf X_t$; 3-cod.+30-nt", "choros_epa_seq"),
        (r"Choros (debiased avg)", r"$\bar{\mathbf Y}$; 30-nt GLM", "choros_avg"),
        (r"Choros + EB", r"$\mathbf X_t,\bar{\mathbf Y}$; 30-nt+EB", "choros_eb"),
        ("MIDRULE", "", ""),
        (r"Uncorrected BiGRU ($\boldsymbol\gamma\equiv 1$)", r"$\mathbf X_t$ (no $\boldsymbol\gamma$)", "unity__L"),
        (r"$\gamma{=}1$+post", r"$\mathbf X_t,\bar{\mathbf Y}$ (no $\boldsymbol\gamma$)", "unity_post"),
        (r"\textbf{RiboUnmix ($\boldsymbol\pi$ equal, $\mathbf L_t$)}", r"\textbf{$\mathbf X_t$ only (no QC/motifs)}", "ru_equal__L"),
        (r"\textbf{RiboUnmix ($\boldsymbol\pi$ QC, $\mathbf L_t$)}", r"\textbf{$\mathbf X_t$ only; train QC}", "ru_qc__L"),
        (r"\textbf{RiboUnmix (Step 1, $\mathbf L'_t$)}", r"\textbf{$\mathbf X_t$; $\pi$ eq.$\to$S1 (no QC)}", "ru_equal__L_prime"),
        (r"\textbf{RiboUnmix+post (Step 2)}", r"\textbf{$\mathbf X_t,\bar{\mathbf Y}$; S1$\to$S2 (no QC)}", "ru_post"),
    ]
    r1_lines = [
        r"\begin{table}[!htbp]",
        r"\caption{\textbf{Experiment R1: Cross-laboratory sequence-profile convergence} on untouched test transcripts ($N{=}1{,}574$) across four balanced cluster-disjoint HEK293 panels (\textbf{R1a}, mean over $\binom{4}{2}=6$ disjoint panel pairs) and across the deliberate protocol-clash split (\textbf{R1b}, $D{=}31$ poly(A)/template-switching/MNase/RNase~A+T libraries vs.\ $D{=}25$ NEXTflex~4N/TruSeq/UMI/RNase~I libraries). Canonical Step~1 ($\text{S1}$) reweights the $\boldsymbol\pi$ equal checkpoint ($\mathbf L_t\to\mathbf L'_t$) and Step~2 ($\text{S2}$) chains NB2-MAP directly after Step~1. Values are mean $\pm$ 95\% CI across test genes; \pend{} marks neural runs currently in progress.}",
        r"\label{tab:hek293_r1}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l l ccc ccc@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\textbf{R1a: Four Balanced Disjoint Panels} ($\binom{4}{2}=6$ pairs)} & \multicolumn{3}{c}{\textbf{R1b: Protocol-Clash Disjoint Split} ($D{=}31$ vs.\ $D{=}25$)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Method & Test inputs \& prior & Cross-Panel PCC ($\uparrow$) & Profile RMSE ($\downarrow$) & Top-10\% Jaccard ($\uparrow$) & Cross-Panel PCC ($\uparrow$) & Profile RMSE ($\downarrow$) & Top-10\% Jaccard ($\uparrow$) \\",
        r"\midrule",
    ]
    for lbl, prior, m in r1_rows:
        if lbl == "MIDRULE":
            r1_lines.append(r"\cmidrule(l){1-8}")
            continue
        vals = [
            get_r1(r1a, m, "mean_pcc", "ci95_pcc", dec=3),
            get_r1(r1a, m, "mean_rmse", "ci95_rmse", dec=3),
            get_r1(r1a, m, "mean_top10_jaccard", "ci95_top10_jaccard", dec=3),
            get_r1(r1b, m, "mean_pcc", "ci95_pcc", dec=3),
            get_r1(r1b, m, "mean_rmse", "ci95_rmse", dec=3),
            get_r1(r1b, m, "mean_top10_jaccard", "ci95_top10_jaccard", dec=3),
        ]
        r1_lines.append(f"{lbl} & {prior} & " + " & ".join(vals) + r" \\")
    r1_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    (TABLES_DIR / "r1_cross_panel_and_clash.tex").write_text("\n".join(r1_lines))

    # 3. Appendix Table: r3_sparse_to_deep_thinning.tex
    r3_rows = [
        (r"Count \emph{average}", r"$\bar{\mathbf Y}^{\mathrm{thin}}$ only", "average"),
        (r"QC \emph{weighted-average}", r"$\bar{\mathbf Y}^{\mathrm{thin}}$; train QC", "weighted_average"),
        (r"Count \emph{shape-average}", r"$\bar{\mathbf Y}^{\mathrm{thin}}$ only", "average_shape"),
        (r"Codon-BatchGLM (seq)", r"$\mathbf X_t$; 1-codon only", "codon_combat_seq"),
        (r"Codon-BatchGLM (debiased avg)", r"$\bar{\mathbf Y}^{\mathrm{thin}}$; 1-codon GLM", "codon_combat_avg"),
        (r"Codon-BatchGLM + EB", r"$\mathbf X_t,\bar{\mathbf Y}^{\mathrm{thin}}$; 1-cod.+EB", "codon_combat_eb"),
        (r"Choros (seq E/P/A)", r"$\mathbf X_t$; 3-cod.+30-nt", "choros_epa_seq"),
        (r"Choros (debiased avg)", r"$\bar{\mathbf Y}^{\mathrm{thin}}$; 30-nt GLM", "choros_avg"),
        (r"Choros + EB", r"$\mathbf X_t,\bar{\mathbf Y}^{\mathrm{thin}}$; 30-nt+EB", "choros_eb"),
        ("MIDRULE", "", ""),
        (r"Uncorrected BiGRU ($\boldsymbol\gamma\equiv 1$)", r"$\mathbf X_t$ (no $\boldsymbol\gamma$)", "unity__L"),
        (r"$\gamma{=}1$+post", r"$\mathbf X_t,\bar{\mathbf Y}^{\mathrm{thin}}$ (no $\boldsymbol\gamma$)", "unity_post"),
        (r"\textbf{RiboUnmix (Step 1, $\mathbf L'_t$)}", r"\textbf{$\mathbf X_t$; $\pi$ eq.$\to$S1 (no QC)}", "ru_equal__L_prime"),
        (r"\textbf{RiboUnmix+post (Step 2)}", r"\textbf{$\mathbf X_t,\bar{\mathbf Y}^{\mathrm{thin}}$; S1$\to$S2 (no QC)}", "ru_post"),
    ]
    ps = [0.02, 0.05, 0.10, 0.25, 1.00]
    r3_lines = [
        r"\begin{table}[!htbp]",
        r"\caption{\textbf{Experiment R3: Cross-protocol sparse-to-deep binomial thinning recovery on held-out test transcripts} ($N{=}1{,}231$). Real integer footprint counts across the 31-library skewed panel (\emph{R1b}) are binomial-thinned on untouched test genes at retention fractions $p\in\{0.02,0.05,0.10,0.25,1.00\}$ without refitting any model, and scored by Pearson correlation (mean $\pm$ 95\% CI) against the untouched full-depth consensus of six high-periodicity \emph{TruSeq Ribo Profile} and \emph{NEXTflex~4N} multi-replicate studies from strictly disjoint source clusters (\pend{} marks neural runs in progress).}",
        r"\label{tab:hek293_r3}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l l ccccc@{}}",
        r"\toprule",
        r"Method & Test inputs \& prior & $p = 0.02$ & $p = 0.05$ & $p = 0.10$ & $p = 0.25$ & $p = 1.00$ \\",
        r"\midrule",
    ]
    for lbl, prior, m in r3_rows:
        if lbl == "MIDRULE":
            r3_lines.append(r"\cmidrule(l){1-7}")
            continue
        vals = [get_r3(m, p, dot=False) for p in ps]
        r3_lines.append(f"{lbl} & {prior} & " + " & ".join(vals) + r" \\")
    r3_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    (TABLES_DIR / "r3_sparse_to_deep_thinning.tex").write_text("\n".join(r3_lines))

    # 4. Appendix Table: r4_conserved_stalling_motifs.tex
    r4_rows = [
        (r"Count \emph{average}", r"$\bar{\mathbf Y}$ only", "average"),
        (r"QC \emph{weighted-average}", r"$\bar{\mathbf Y}$; train QC", "weighted_average"),
        (r"Count \emph{shape-average}", r"$\bar{\mathbf Y}$ only", "average_shape"),
        (r"Codon-BatchGLM (seq)", r"$\mathbf X_t$; 1-codon only", "codon_combat_seq"),
        (r"Codon-BatchGLM (debiased avg)", r"$\bar{\mathbf Y}$; 1-codon GLM", "codon_combat_avg"),
        (r"Codon-BatchGLM + EB", r"$\mathbf X_t,\bar{\mathbf Y}$; 1-cod.+EB", "codon_combat_eb"),
        (r"Choros (seq E/P/A)", r"$\mathbf X_t$; 3-cod.+30-nt", "choros_epa_seq"),
        (r"Choros (debiased avg)", r"$\bar{\mathbf Y}$; 30-nt GLM", "choros_avg"),
        (r"Choros + EB", r"$\mathbf X_t,\bar{\mathbf Y}$; 30-nt+EB", "choros_eb"),
        ("MIDRULE", "", ""),
        (r"Uncorrected BiGRU ($\boldsymbol\gamma\equiv 1$)", r"$\mathbf X_t$ (no $\boldsymbol\gamma$)", "unity__L"),
        (r"\textbf{RiboUnmix ($\boldsymbol\pi$ equal, $\mathbf L_t$)}", r"\textbf{$\mathbf X_t$ only (no QC/counts)}", "ru_equal__L"),
        (r"\textbf{RiboUnmix ($\boldsymbol\pi$ QC, $\mathbf L_t$)}", r"\textbf{$\mathbf X_t$ only; train QC}", "ru_qc__L"),
        (r"\textbf{RiboUnmix (Step 1, $\mathbf L'_t$)}", r"\textbf{$\mathbf X_t$; $\pi$ eq.$\to$S1 (no QC)}", "ru_equal__L_prime"),
    ]
    r4_lines = [
        r"\begin{table}[!htbp]",
        r"\caption{\textbf{Experiment R4: Evolutionarily conserved human stalling sites and contextual slowing motifs on untouched test transcripts} ($D{=}114$ HEK293 compendium; $161$ test stalling sites). Conserved Stall $\Delta_{\mathrm{CSS}}$ and Same-Codon AUROC compare each conserved mammalian stalling position strictly against non-stalling positions of the \emph{exact same sense codon} within the \emph{same} transcript (Equation~\ref{eq:r4_same_codon}; $^\star$any non-contextual 64-codon lookup table provably yields $\Delta_{\mathrm{CSS}}=0$ and $\mathrm{AUROC}=0.500$ identically). Values are mean $\pm$ 95\% CI (\pend{} marks neural runs in progress).}",
        r"\label{tab:hek293_r4}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{@{}l l ccccc@{}}",
        r"\toprule",
        r"Method & Test inputs \& prior & Conserved Stall $\Delta_{\mathrm{CSS}}$ ($\uparrow$) & Same-Codon AUROC ($\uparrow$) & Stall Top-10\% Recall ($\uparrow$) & Pro-Pro Occupancy ($\uparrow$) & Poly-Basic Exit Tunnel ($\uparrow$) \\",
        r"\midrule",
    ]
    for lbl, prior, m in r4_rows:
        if lbl == "MIDRULE":
            r4_lines.append(r"\cmidrule(l){1-7}")
            continue
        if m == "codon_combat_seq":
            c_exc = r"$0.000{\scriptscriptstyle\pm 0.000}^\star$"
            c_auc = r"$0.500{\scriptscriptstyle\pm 0.000}^\star$"
        else:
            c_exc = get_r4(m, "css_same_codon_excess", "ci95_css_excess", dec=3)
            c_auc = get_r4(m, "css_same_codon_auroc", "ci95_css_auroc", dec=3)
        c_rec = get_r4(m, "css_top10_recall", "ci95_css_top10_recall", dec=3)
        c_pp = get_r4(m, "pp_motif_occupancy", "ci95_pp_occupancy", dec=3)
        c_pb = get_r4(m, "polybasic_occupancy", "ci95_polybasic_occupancy", dec=3)
        r4_lines.append(f"{lbl} & {prior} & {c_exc} & {c_auc} & {c_rec} & {c_pp} & {c_pb} \\\\")
    r4_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    (TABLES_DIR / "r4_conserved_stalling_motifs.tex").write_text("\n".join(r4_lines))

    # 5. Appendix Table: r2_qc_and_gauge_audit.tex
    # Note: Left block (Part A) only populates once the joint full D=114 RiboUnmix run (`all114_ru_equal`) completes,
    # NOT from the 4-panel R1a fallback concatenation.
    vhat_csv = ANALYSIS_DIR / "r2_dataset_vhat_and_geometry.csv"
    is_joint_114 = False
    if vhat_csv.is_file():
        vdf_chk = pd.read_csv(vhat_csv, usecols=["source_model"])
        is_joint_114 = (len(vdf_chk) == 114) and (set(vdf_chk["source_model"].astype(str).unique()) == {"all114_ru_equal"})
    has_114_qc = is_joint_114 and (not r2_qc.empty) and ("n_datasets" in r2_qc.columns) and int(r2_qc["n_datasets"].iloc[0]) == 114

    def fmt_pval(pv: float) -> str:
        if pv < 0.001:
            mant, exp = f"{pv:.1e}".split("e")
            return rf"${mant}\times 10^{{{int(exp)}}}$"
        return f"${pv:.3f}$"

    def fmt_qc_pair(metric_key: str) -> tuple[str, str]:
        if not has_114_qc or metric_key not in r2_qc.index:
            return r"\pend", r"\pend"
        rho = float(r2_qc.loc[metric_key, "spearman_rho_with_vhat"])
        pv = float(r2_qc.loc[metric_key, "p_value"])
        return f"${rho:+.3f}$", fmt_pval(pv)

    def fmt_gauge_triplet(panel_key: str) -> tuple[str, str, str]:
        if r2_gauge.empty or panel_key not in r2_gauge.index:
            return r"\pend", r"\pend", r"\pend"
        row = r2_gauge.loc[panel_key]
        nat = fmt_dec(float(row["native_pcc_eq_vs_qc"]), float(row["ci95_native_pcc"]), dec=3)
        s1 = fmt_dec(float(row["step1_pcc_eq_vs_qc"]), float(row["ci95_step1_pcc"]), dec=3)
        g = float(row["gain_step1_minus_native"])
        cg = float(row.get("ci95_gain_step1_minus_native", np.nan))
        gain = f"${g:+.3f}{{\\scriptscriptstyle\\pm{cg:.3f}}}$" if np.isfinite(cg) else f"${g:+.3f}$"
        return nat, s1, gain

    qc_rows_spec = [
        (r"Composite 10-metric QC rank $Q_d$", "quality_rank"),
        (r"Frame-0 periodicity", "rank_periodicity"),
        (r"CDS P-site enrichment", "rank_cds_enrichment"),
        (r"Sequencing depth", "rank_depth"),
        (r"Transcript support ($\text{TPM}>1$)", "rank_transcript_support"),
        (r"RPF-length center ($|\bar\ell-30\text{ nt}|$)", "rank_rpf_length_center"),
        (r"RPF-length spread (IQR)", "rank_rpf_length_spread"),
        (r"STAR unique / total mapping", "STAR_PAIR"),
        (r"rRNA/tRNA contamination", "rank_rtrna_contamination"),
        (r"Within-library replicate PCC", "rank_replicate_agreement"),
    ]
    gauge_rows_spec = [
        (r"R1a $\mathcal P_1$ ($29$)", "panel_01"),
        (r"R1a $\mathcal P_2$ ($29$)", "panel_02"),
        (r"R1a $\mathcal P_3$ ($28$)", "panel_03"),
        (r"R1a $\mathcal P_4$ ($28$)", "panel_04"),
        (r"R1b Skewed ($31$)", "clash_polyA_mnase_skewed"),
        (r"R1b Clean ($25$)", "clash_ligase_truseq_clean"),
        (r"Full HEK293 ($114$)", "all114"),
    ]
    r2_lines = [
        r"\begin{table}[!htbp]",
        r"\caption{\textbf{Experiment R2: Blind validation distortion-variance audit and post-hoc Step~1 gauge alignment.} \emph{Left:} Spearman rank correlation $\rho$ between blind sequence-derived validation distortion variance $\hat v_d$ (\emph{RiboUnmix ($\pi$ equal)} across $D{=}114$ libraries, fitted with zero access to experimental QC metadata) and external riboWaltz/STAR quality ranks ($1=\text{cleanest}$). \emph{Right:} Test-gene profile agreement (mean PCC $\pm$ 95\% CI over $N{=}1{,}574$ test transcripts) between independently trained $\boldsymbol\pi^{\mathrm{equal}}$ and $\boldsymbol\pi^{\mathrm{QC}}$ RiboUnmix models before ($\mathbf L_t$) and after ($\mathbf L'_t$) Step~1 inverse-variance gauge re-weighting (\pend{} marks runs in progress).}",
        r"\label{tab:hek293_r2}",
        r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabularx}{\linewidth}{@{}l cc @{\hspace{12pt}} X ccc@{}}",
        r"\toprule",
        r"\multicolumn{3}{@{}l}{\textbf{A. Blind $\hat v_d$ vs.\ External QC Rank ($D{=}114$)}} & \multicolumn{4}{l}{\textbf{B. Step~1 Gauge Alignment ($\boldsymbol\pi^{\mathrm{equal}}$ vs.\ $\boldsymbol\pi^{\mathrm{QC}}$)}} \\",
        r"\cmidrule(r){1-3}\cmidrule(l){4-7}",
        r"External QC component & $\rho(\hat v_d, r_{dm})$ & $p$-value & Panel ($D$) & Native $\mathbf L_t$ PCC & Step~1 $\mathbf L'_t$ PCC & $\Delta$ PCC \\",
        r"\midrule",
    ]
    for idx in range(len(qc_rows_spec)):
        q_lbl, q_key = qc_rows_spec[idx]
        if q_key == "STAR_PAIR":
            if has_114_qc and "rank_star_unique_mapping" in r2_qc.index and "rank_star_total_mapping" in r2_qc.index:
                r_u = float(r2_qc.loc["rank_star_unique_mapping", "spearman_rho_with_vhat"])
                r_t = float(r2_qc.loc["rank_star_total_mapping", "spearman_rho_with_vhat"])
                p_u = float(r2_qc.loc["rank_star_unique_mapping", "p_value"])
                q_c1, q_c2 = f"${r_u:+.3f}$ / ${r_t:+.3f}$", fmt_pval(p_u)
            else:
                q_c1, q_c2 = r"\pend{} / \pend", r"\pend"
        else:
            q_c1, q_c2 = fmt_qc_pair(q_key)
        if idx < len(gauge_rows_spec):
            g_lbl, g_key = gauge_rows_spec[idx]
            g_c1, g_c2, g_c3 = fmt_gauge_triplet(g_key)
            r2_lines.append(f"{q_lbl} & {q_c1} & {q_c2} & {g_lbl} & {g_c1} & {g_c2} & {g_c3} \\\\")
        else:
            r2_lines.append(f"{q_lbl} & {q_c1} & {q_c2} & & & & \\\\")
    r2_lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""])
    (TABLES_DIR / "r2_qc_and_gauge_audit.tex").write_text("\n".join(r2_lines))
    print("Updated all 5 HEK293 LaTeX tables cleanly.")


if __name__ == "__main__":
    main()
