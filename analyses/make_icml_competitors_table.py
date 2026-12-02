#!/usr/bin/env python3
"""Build ICML external-competitor benchmark LaTeX tables and summary CSVs from
`results_competitors/analysis/` plus the saved RiboUnmix post-processing assets.

All entries report analytical Mean +/- 95% CI (r_bar +/- 1.96 SE across all N=1,920
untouched test genes), with bold+underlined (`\\underline{\\mathbf{...}}`) marking the
best populated method in each block/column and bold (`\\mathbf{...}`) marking methods
whose 95% CI overlaps the best method's 95% CI.

Generates:
  - `ICML_draft/tables/synthetic/competitors_core9_K.tex`
  - `ICML_draft/tables/synthetic/competitors_core9_q.tex`
  - `ICML_draft/tables/synthetic/competitors_context_K.tex` (within-gene multi-codon
    contextual slowdown discrimination, demeaned per sense codon within each gene)
  - `ICML_draft/data/competitors_core9_mean_ci.csv`
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyses.evaluate_scope_a_and_b_postprocessing import (
    CAMPAIGNS,
    _list_col_offsets_values,
    load_observed_counts,
    load_truth,
)
from Utils.ribounmix_postprocessing import (
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)

COMP_ANALYSIS = ROOT / "results_competitors/analysis"
COMP_METRICS_DIR = COMP_ANALYSIS / "per_task_gene_metrics"
COMP_RUNS_DIR = ROOT / "results_competitors/runs"
POST_DIR = ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing"
TABLES_DIR = ROOT / "ICML_draft/tables/synthetic"
DATA_DIR = ROOT / "ICML_draft/data"

Z_95 = 1.96

PART_A_GROUPS = [
    (
        "P1 (end motifs)",
        [
            ("balanced", "proposal1_end_motifs", 0.25, "P1", r"$E{=}.25$"),
            ("balanced", "proposal1_end_motifs", 2.0, "P1", r"$E{=}2$"),
            ("balanced", "proposal1_end_motifs", 20.0, "P1", r"$E{=}20$"),
        ],
    ),
    (
        "P2 (var. digests)",
        [
            ("balanced", "proposal2_variable_fragments", 0.25, "P2", r"$E{=}.25$"),
            ("balanced", "proposal2_variable_fragments", 2.0, "P2", r"$E{=}2$"),
            ("balanced", "proposal2_variable_fragments", 20.0, "P2", r"$E{=}20$"),
        ],
    ),
    (
        "P3 (len./GC/pair)",
        [
            ("balanced", "proposal3_length_gc_pair", 0.25, "P3", r"$E{=}.25$"),
            ("balanced", "proposal3_length_gc_pair", 2.0, "P3", r"$E{=}2$"),
            ("balanced", "proposal3_length_gc_pair", 20.0, "P3", r"$E{=}20$"),
        ],
    ),
]

PART_B_GROUPS = [
    (
        "P4 (shared bias)",
        [
            ("balanced", "proposal4_protocol_families", 0.25, "P4", r"$E{=}.25$"),
            ("balanced", "proposal4_protocol_families", 2.0, "P4", r"$E{=}2$"),
            ("balanced", "proposal4_protocol_families", 20.0, "P4", r"$E{=}20$"),
        ],
    ),
    (
        "All-16 (balanced)",
        [
            ("balanced", "all_sixteen", 0.25, "All-16", r"$E{=}.25$"),
            ("balanced", "all_sixteen", 2.0, "All-16", r"$E{=}2$"),
            ("balanced", "all_sixteen", 20.0, "All-16", r"$E{=}20$"),
        ],
    ),
    (
        r"$80\times$ Mixed depth (1/2/1)",
        [
            ("mixed_depth", "proposal1_end_motifs", 1.0, "Mix-P1", "P1"),
            ("mixed_depth", "proposal2_variable_fragments", 1.0, "Mix-P2", "P2"),
            ("mixed_depth", "proposal3_length_gc_pair", 1.0, "Mix-P3", "P3"),
            ("mixed_depth", "proposal4_protocol_families", 1.0, "Mix-P4", "P4"),
            ("mixed_depth", "all_sixteen", 1.0, "Mix-16", "All-16"),
        ],
    ),
]

ALL_TABLE_COLUMNS = [col for _, cols in (PART_A_GROUPS + PART_B_GROUPS) for col in cols]
CORE9_COLUMNS = ALL_TABLE_COLUMNS

SCOPE_A_CONTEXTUAL_ROWS = [
    ("ru_s1", r"\textbf{RiboUnmix (Step 1, $\mathbf L'_t$)} (ours)", r"\textbf{$\mathbf X_t$; $\pi$ eq.$\to$S1 (no $E_d$/QC)}"),
    ("ru_eq", r"\textbf{RiboUnmix ($\pi$ equal, $\mathbf L_t$)} (ours)", r"\textbf{$\mathbf X_t$ only (no $E_d$, motifs, QC)}"),
    ("ru_qc", r"\textbf{RiboUnmix ($\pi$ QC, $\mathbf L_t$)} (ours)", r"\textbf{$\mathbf X_t$ only; train QC $\boldsymbol\pi$ (no $E_d$)}"),
    ("gamma=1", r"Uncorrected BiGRU ($\gamma{=}1$)", r"$\mathbf X_t$ only (no $\boldsymbol\gamma_{t,d}$)"),
    ("riboclette_ens_yield", r"Riboclette-ens \citep{nallapareddy2025conditional}", r"$\mathbf X_t$ only; avg.\ $D$ ungauged heads"),
    ("riboformer_seqonly", r"Riboformer-seq$^\dagger$ \citep{shao2024riboformer}", r"$\mathbf X_t$ only; +$E_d$ on Mix"),
]

SCOPE_B_STANDALONE_ROWS = [
    ("ru_eq_post", r"\textbf{RiboUnmix+post (Step 2)} (ours)", r"\textbf{$\mathbf X_t,\bar{\mathbf Y}$; $\pi$ eq.$\to$S1$\to$S2 (no $E_d$/QC)}"),
    ("ru_qc_post", r"\textbf{RiboUnmix ($\pi$ QC)+post} (ours)", r"\textbf{$\mathbf X_t,\bar{\mathbf Y}$; $\pi$ QC$\to$S1$\to$S2 (no $E_d$)}"),
    ("unity_post", r"$\gamma{=}1$+post", r"$\mathbf X_t,\bar{\mathbf Y}$ (no $\boldsymbol\gamma_{t,d}$) + NB2-MAP"),
    ("pool", r"Count \emph{average}", r"$\bar{\mathbf Y}$ only; raw count pool"),
    ("savg", r"Count \emph{shape-average}", r"$\bar{\mathbf Y}$ only; equal-wt.\ norm.\ pool"),
    ("choros_pool_equal", r"Choros-avg \citep{mok2023choros}", r"$\bar{\mathbf Y}$; 30-nt motif GLM"),
    ("choros_pool_expnorm", r"Choros-avg (depth-norm.)$^\dagger$", r"$\bar{\mathbf Y}$; 30-nt GLM (+$E_d$ on Mix)"),
    ("codon_combat_pool", r"Codon-BatchGLM-avg", r"$\bar{\mathbf Y}$; 1-codon batch GLM"),
    ("riboformer_anchor", r"Riboformer-anchor \citep{shao2024riboformer}", r"$\mathbf X_t,\bar{\mathbf Y}$; translate to QC anchor $d^*$"),
    ("riboformer_pool", r"Riboformer-avg$^\dagger$", r"$\mathbf X_t,\bar{\mathbf Y}$; translate avg.\ (+$E_d$ on Mix)"),
]

DIAGNOSTIC_HYBRID_ROWS = [
    ("riboclette_trunk", r"Riboclette-trunk$^\ddagger$", r"$\mathbf X_t$; ungauged internal trunk"),
    ("choros_epa_seq", r"Choros-EPA", r"$\mathbf X_t$; 3-codon table + 30-nt GLM"),
    ("codon_combat_seq", r"Codon-BatchGLM-seq$^\star$", r"$\mathbf X_t$; 1-codon table (0 context)"),
    ("choros_to_bigru", r"Choros$\to$BiGRU$^\dagger$", r"$\mathbf X_t$; 30-nt GLM + BiGRU (+$E_d$ on Mix)"),
    ("choros_eb", r"Choros+post", r"$\mathbf X_t,\bar{\mathbf Y}$; 30-nt GLM + RiboUnmix MAP"),
    ("codon_combat_eb", r"Codon-BatchGLM+post", r"$\mathbf X_t,\bar{\mathbf Y}$; 1-codon + RiboUnmix MAP"),
]


def _depth_tag(depth: float) -> str:
    return str(float(depth)).rstrip("0").rstrip(".").replace(".", "p")


def fmt(v: float) -> str:
    if abs(v) < 5e-4:
        return ".000"
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0") else s.replace("-0.", "-.")


def fmt_err(e: float) -> str:
    s = f"{max(0.0, e):.3f}"
    return s[1:] if s.startswith("0") else s


def fmt_ci_cell(
    mean: float | None,
    ci_half: float | None,
    *,
    is_best: bool,
    is_overlap: bool,
    suffix: str = "",
) -> str:
    if mean is None or ci_half is None or not np.isfinite(mean) or not np.isfinite(ci_half):
        return "--"
    vs = fmt(round(mean, 3))
    es = fmt_err(round(ci_half, 3))
    if is_best:
        return rf"$\underline{{\mathbf{{{vs}}}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}${suffix}"
    if is_overlap:
        return rf"$\mathbf{{{vs}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}${suffix}"
    return rf"${vs}{{\scriptscriptstyle\pm{es}}}${suffix}"


def _mean_ci(vec: np.ndarray) -> tuple[float, float]:
    x = np.asarray(vec, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(len(x))
    mean = float(np.mean(x))
    ci_half = float(Z_95 * np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return mean, ci_half


def load_all_core9_stats() -> dict[tuple[str, str, float, str, str], tuple[float, float]]:
    """Return (mean, ci_half) keyed by (campaign, panel, depth, method_key, metric_col)."""
    stats: dict[tuple[str, str, float, str, str], tuple[float, float]] = {}

    sources = {
        "balanced": POST_DIR / "per_transcript_icml_main_arms.parquet",
        "mixed_depth": POST_DIR / "per_transcript_icml_main_arms_mixed.parquet",
    }
    ru_mapping = {
        "ru_s1": ("predicted_gamma_equal", "A7_canonical_L_tilde"),
        "ru_eq": ("predicted_gamma_equal", "A1_native_L_bio"),
        "ru_qc": ("predicted_gamma_score", "A1_native_L_bio"),
        "gamma=1": ("predicted_unity", "A1_native_L_bio"),
        "ru_eq_post": ("predicted_gamma_equal", "B10_canonical_nb2_map"),
        "ru_qc_post": ("predicted_gamma_score", "B10_canonical_nb2_map"),
        "unity_post": ("predicted_unity", "B10_canonical_nb2_map"),
        "pool": ("predicted_gamma_equal", "B0_pool_equal"),
    }
    for camp, pq_path in sources.items():
        df = pd.read_parquet(
            pq_path,
            columns=["panel", "depth", "arm", "readout", "transcript_id", "pcc_L_K", "pcc_L_qhat"],
        )
        for (panel, depth, arm, ro), g in df.groupby(["panel", "depth", "arm", "readout"]):
            for mkey, (req_arm, req_ro) in ru_mapping.items():
                if arm == req_arm and ro == req_ro:
                    g_sorted = g.sort_values("transcript_id")
                    for mcol in ("pcc_L_K", "pcc_L_qhat"):
                        stats[(camp, str(panel), float(depth), mkey, mcol)] = _mean_ci(
                            g_sorted[mcol].to_numpy(dtype=np.float64)
                        )

    shape_pq = POST_DIR / "per_transcript_shape_average.parquet"
    if shape_pq.is_file():
        sdf = pd.read_parquet(shape_pq)
        dmap = {"balanced": "balanced", "mixed": "mixed_depth"}
        for (des, panel, depth), g in sdf[sdf["design"].isin(dmap)].groupby(["design", "panel", "depth"]):
            g_sorted = g.sort_values("transcript_id")
            for mcol in ("pcc_L_K", "pcc_L_qhat"):
                stats[(dmap[str(des)], str(panel), float(depth), "savg", mcol)] = _mean_ci(
                    g_sorted[mcol].to_numpy(dtype=np.float64)
                )

    for pq_path in sorted(COMP_METRICS_DIR.glob("*.parquet")):
        df = pd.read_parquet(pq_path)
        for (camp, panel, depth, ro), g in df.groupby(["campaign", "panel", "depth", "readout"]):
            g_sorted = g.sort_values("transcript_id")
            for mcol in ("pcc_L_K", "pcc_L_qhat"):
                stats[(str(camp), str(panel), float(depth), str(ro), mcol)] = _mean_ci(
                    g_sorted[mcol].to_numpy(dtype=np.float64)
                )

    return stats


def _build_grouped_subtable_lines(
    stats: dict[tuple[str, str, float, str, str], tuple[float, float]],
    metric_col: str,
    groups: list[tuple[str, list[tuple[str, str, float, str, str]]]],
    blocks: list[tuple[str, list[tuple[str, str, str]]]],
) -> list[str]:
    columns = [col for _, cols in groups for col in cols]
    ncols = len(columns)
    col_spec = "@{}l l " + "c" * ncols + "@{}"
    lines: list[str] = [
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
    ]
    # Group header row + cmidrules
    grp_cells = ["", ""]
    cmids = []
    c_start = 3
    for g_title, g_cols in groups:
        span = len(g_cols)
        grp_cells.append(rf"\multicolumn{{{span}}}{{c}}{{\textbf{{{g_title}}}}}")
        cmids.append(rf"\cmidrule(lr){{{c_start}-{c_start + span - 1}}}")
        c_start += span
    lines.append(" & ".join(grp_cells) + r" \\")
    lines.append("".join(cmids))
    lines.append(r"Method & Test inputs \& required prior & " + " & ".join(c[4] for c in columns) + r" \\")
    lines.append(r"\midrule")

    oracle_ed_methods = {"riboformer_seqonly", "riboformer_pool", "choros_pool_expnorm", "choros_to_bigru"}
    p1_exact_motif_methods = {"choros_pool_equal", "choros_pool_expnorm"}
    ru_s1_keys = {"ru_s1", "ru_eq", "ru_qc"}
    ru_s2_keys = {"ru_eq_post", "ru_qc_post"}

    for b_idx, (block_title, block_rows) in enumerate(blocks):
        is_diag = (b_idx == 2)
        title_tex = rf"\textcolor{{black!58}}{{\emph{{{block_title}}}}}" if is_diag else rf"\emph{{{block_title}}}"
        lines.append(
            rf"\multicolumn{{{ncols + 2}}}{{@{{}}l}}{{{title_tex}}} \\"
        )
        lines.append(rf"\cmidrule(l){{1-{ncols + 2}}}")

        col_highlights: list[tuple[set[str], set[str]]] = []
        for camp, pan, dep, _, _ in columns:
            if is_diag:
                col_highlights.append((set(), set()))
                continue
            avail = {
                rkey: stats[(camp, pan, dep, rkey, metric_col)]
                for rkey, _, _ in block_rows
                if (camp, pan, dep, rkey, metric_col) in stats
                and np.isfinite(stats[(camp, pan, dep, rkey, metric_col)][0])
            }
            # Suppress bold/underline unless EVERY method in this block/column is populated
            if len(avail) < len(block_rows):
                col_highlights.append((set(), set()))
                continue
            # Restrict winner highlighting on mixed_depth columns to E_d-free methods
            elig = {
                k: v for k, v in avail.items()
                if not (camp == "mixed_depth" and k in oracle_ed_methods)
            }
            max_r = max(round(v[0], 3) for v in elig.values())
            best_k = {k for k, v in elig.items() if round(v[0], 3) == max_r}
            b_lo = min(elig[k][0] - elig[k][1] for k in best_k)
            b_hi = max(elig[k][0] + elig[k][1] for k in best_k)
            ov_k = {
                k
                for k, v in elig.items()
                if k not in best_k and (v[0] + v[1]) >= b_lo and (v[0] - v[1]) <= b_hi
            }
            col_highlights.append((best_k, ov_k))

        for rkey, rlabel, rprior in block_rows:
            cells: list[str] = []
            for j, (camp, pan, dep, _, _) in enumerate(columns):
                pair = stats.get((camp, pan, dep, rkey, metric_col))
                best_k, ov_k = col_highlights[j]
                if pair is None or not np.isfinite(pair[0]):
                    cells.append(r"\pend")
                else:
                    is_oracle = (camp == "mixed_depth" and rkey in oracle_ed_methods)
                    mk = (
                        r"$^\dagger$" if is_oracle
                        else (r"$^\circ$" if (pan == "proposal1_end_motifs" and rkey in p1_exact_motif_methods) else "")
                    )
                    cell = fmt_ci_cell(
                        pair[0],
                        pair[1],
                        is_best=(rkey in best_k),
                        is_overlap=(rkey in ov_k),
                        suffix=mk,
                    )
                    cells.append(rf"\textcolor{{black!58}}{{{cell}}}" if is_diag else cell)
            if is_diag:
                row_prefix = r"\rowcolor{rowDiag} "
                lbl_tex = rf"\textcolor{{black!58}}{{{rlabel}}}"
                pri_tex = rf"\textcolor{{black!58}}{{{rprior}}}"
            elif rkey in ru_s1_keys:
                row_prefix = r"\rowcolor{rowS1} "
                lbl_tex, pri_tex = rlabel, rprior
            elif rkey in ru_s2_keys:
                row_prefix = r"\rowcolor{rowS2} "
                lbl_tex, pri_tex = rlabel, rprior
            else:
                row_prefix = ""
                lbl_tex, pri_tex = rlabel, rprior
            lines.append(f"{row_prefix}{lbl_tex} & {pri_tex} & " + " & ".join(cells) + r" \\")
        if b_idx + 1 < len(blocks):
            lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    return lines


def build_core9_table(
    stats: dict[tuple[str, str, float, str, str], tuple[float, float]],
    metric_col: str,
    out_tex: Path,
    blocks: list[tuple[str, list[tuple[str, str]]]],
) -> None:
    lines: list[str] = []
    lines.extend(_build_grouped_subtable_lines(stats, metric_col, PART_A_GROUPS, blocks))
    lines.append(r"\par\vspace{5pt}")
    lines.extend(_build_grouped_subtable_lines(stats, metric_col, PART_B_GROUPS, blocks))
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n")


def _within_gene_codon_demeaned_pcc(
    pred_vecs: list[np.ndarray],
    target_demeaned: list[np.ndarray],
    cid_vecs: list[np.ndarray],
    multi_masks: list[np.ndarray],
    n_codons: int,
) -> tuple[float, float]:
    """Within each test transcript, demean log(P) per sense codon and correlate with demeaned log(K).
    Any 1-codon lookup table assigns identical values to all instances of sense codon c within a gene
    and therefore achieves identically 0.000 correlation.
    """
    r_vals = np.empty(len(pred_vecs), dtype=np.float64)
    for idx, (pv, ky, cv, mm) in enumerate(zip(pred_vecs, target_demeaned, cid_vecs, multi_masks)):
        lp = np.log(np.maximum(np.asarray(pv, dtype=np.float64), 1e-12))
        cnt = np.bincount(cv, minlength=n_codons).astype(np.float64)
        mean_c = np.bincount(cv, weights=lp, minlength=n_codons) / np.maximum(cnt, 1.0)
        xp = (lp - mean_c[cv])[mm]
        ax = xp - xp.mean()
        nx = float(np.linalg.norm(ax))
        ny = float(np.linalg.norm(ky))
        if nx < 1e-10 or ny < 1e-10:
            r_vals[idx] = 0.0
        else:
            r_vals[idx] = float(np.clip((ax @ ky) / (nx * ny), -1.0, 1.0))
    return _mean_ci(r_vals)


def _eval_context_column_worker(args: tuple) -> list[tuple[str, str, float, str, tuple[float, float]]]:
    (
        camp,
        panel,
        depth,
        tids_sorted,
        cid_vecs,
        multi_masks,
        target_demeaned,
        n_codons,
    ) = args
    out: list[tuple[str, str, float, str, tuple[float, float]]] = []
    dtag = _depth_tag(depth)
    cell_dir = COMP_RUNS_DIR / camp / f"{camp}__{panel}__E{dtag}"

    # 1. Competitor saved test_predictions.npz (only completed tasks with done.json)
    if cell_dir.is_dir():
        for npz_path in sorted(cell_dir.glob("*/test_predictions.npz")):
            if not (npz_path.parent / "done.json").is_file():
                continue
            npz = np.load(npz_path, allow_pickle=True)
            npz_tids = [str(x) for x in npz["transcript_ids"]]
            offs = npz["offsets"]
            t2i = {t: i for i, t in enumerate(npz_tids)}
            for k in sorted(npz.keys()):
                if not k.startswith("pred__"):
                    continue
                ro = k[6:]
                arr = npz[k]
                vecs = [arr[offs[t2i[t]] : offs[t2i[t] + 1]] for t in tids_sorted]
                mc = _within_gene_codon_demeaned_pcc(
                    vecs, target_demeaned, cid_vecs, multi_masks, n_codons
                )
                out.append((camp, panel, depth, ro, mc))

    # 2. RiboUnmix Scope A native L_bio (equal & QC) + gamma=1 from saved predictions
    base = CAMPAIGNS["fixed"] if camp == "balanced" else CAMPAIGNS["mix"]
    truth = load_truth(base)
    manifest = json.loads((base / "experiment_manifest.json").read_text())
    val_w_df = pd.read_parquet(POST_DIR / "validation_inverse_variance_weights.parquet")
    tag_key = "fixed" if camp == "balanced" else "mix"
    obs_counts_cache: dict[str, np.ndarray] | None = None

    for mkey, arm_name, need_post in [
        ("ru_eq", "predicted_gamma_equal", True),
        ("ru_qc", "predicted_gamma_score", True),
        ("gamma=1", "predicted_unity", False),
    ]:
        task = next(
            tk
            for tk in manifest["tasks"]
            if tk["panel"] == panel and float(tk["depth"]) == depth and tk["arm"] == arm_name
        )
        pred_pq = base / "runs" / task["task_id"] / "predictions/test_predictions.parquet"
        names = list(task["datasets"])
        D = len(names)
        import yaml

        enc = yaml.safe_load((base / "dataset_encoding.yaml").read_text())
        inv = {int(v): k for k, v in enc.items()}
        n2i = {n: j for j, n in enumerate(names)}

        L_dict: dict[str, np.ndarray] = {}
        G_dict: dict[str, np.ndarray] = {}
        for batch in pq.ParquetFile(pred_pq).iter_batches(
            batch_size=2048, columns=["transcript_id", "dataset_id", "L_bio", "gamma"]
        ):
            btids = batch.column("transcript_id").to_pylist()
            bdids = batch.column("dataset_id").to_numpy(zero_copy_only=False)
            Lo, Lv = _list_col_offsets_values(batch.column("L_bio"))
            go, gv = _list_col_offsets_values(batch.column("gamma"))
            for i, t in enumerate(btids):
                m = truth[t]["mask"]
                if t not in L_dict:
                    L_dict[t] = np.asarray(Lv[Lo[i] : Lo[i + 1]], dtype=np.float64)[m]
                    if need_post:
                        G_dict[t] = np.empty((D, int(m.sum())), dtype=np.float64)
                if need_post:
                    j = n2i[inv[int(bdids[i])]]
                    G_dict[t][j] = np.asarray(gv[go[i] : go[i + 1]], dtype=np.float64)[m]

        vecs_L = [L_dict[t] for t in tids_sorted]
        out.append(
            (
                camp,
                panel,
                depth,
                mkey,
                _within_gene_codon_demeaned_pcc(
                    vecs_L, target_demeaned, cid_vecs, multi_masks, n_codons
                ),
            )
        )

        if need_post:
            if obs_counts_cache is None:
                raw_obs = load_observed_counts(base, task, truth)
                obs_counts_cache = {
                    t: np.stack([raw_obs[t][dn] for dn in names], axis=0) for t in tids_sorted
                }
            sub_v = (
                val_w_df[(val_w_df["campaign"] == tag_key) & (val_w_df["task_id"] == task["task_id"])]
                .set_index("dataset")
                .loc[names]
            )
            pi_p = sub_v["pi_prime_val"].to_numpy(dtype=np.float64)
            pi_p = pi_p / pi_p.sum()
            vecs_s1 = []
            vecs_post = []
            for t in tids_sorted:
                L_p, G_p, *_ = reanchor_power_gauge(L_dict[t], G_dict[t], pi_p, tau=2.0)
                if mkey == "ru_eq":
                    vecs_s1.append(L_p)
                vecs_post.append(
                    solve_scope_b_nb2_map(
                        L_p, G_p, obs_counts_cache[t], weights=None, alpha=0.10, lam=2.0, n_steps=4
                    )
                )
            if mkey == "ru_eq":
                out.append(
                    (
                        camp,
                        panel,
                        depth,
                        "ru_s1",
                        _within_gene_codon_demeaned_pcc(
                            vecs_s1, target_demeaned, cid_vecs, multi_masks, n_codons
                        ),
                    )
                )
            out.append(
                (
                    camp,
                    panel,
                    depth,
                    f"{mkey}_post",
                    _within_gene_codon_demeaned_pcc(
                        vecs_post, target_demeaned, cid_vecs, multi_masks, n_codons
                    ),
                )
            )
            if mkey == "ru_eq":
                vecs_avg = [obs_counts_cache[t].mean(axis=0) + 1e-8 for t in tids_sorted]
                out.append(
                    (
                        camp,
                        panel,
                        depth,
                        "pool",
                        _within_gene_codon_demeaned_pcc(
                            vecs_avg, target_demeaned, cid_vecs, multi_masks, n_codons
                        ),
                    )
                )
                vecs_savg = []
                for t in tids_sorted:
                    Y = obs_counts_cache[t]
                    ms = Y.mean(axis=1, keepdims=True)
                    sh = np.where(ms > 0, Y / np.maximum(ms, 1e-12), 1.0)
                    vecs_savg.append(sh.mean(axis=0) + 1e-8)
                out.append(
                    (
                        camp,
                        panel,
                        depth,
                        "savg",
                        _within_gene_codon_demeaned_pcc(
                            vecs_savg, target_demeaned, cid_vecs, multi_masks, n_codons
                        ),
                    )
                )
        else:
            if obs_counts_cache is None:
                raw_obs = load_observed_counts(base, task, truth)
                obs_counts_cache = {
                    t: np.stack([raw_obs[t][dn] for dn in names], axis=0) for t in tids_sorted
                }
            vecs_upost = [
                solve_scope_b_nb2_map(
                    L_dict[t],
                    np.ones_like(obs_counts_cache[t]),
                    obs_counts_cache[t],
                    weights=None,
                    alpha=0.10,
                    lam=2.0,
                    n_steps=4,
                )
                for t in tids_sorted
            ]
            out.append(
                (
                    camp,
                    panel,
                    depth,
                    "unity_post",
                    _within_gene_codon_demeaned_pcc(
                        vecs_upost, target_demeaned, cid_vecs, multi_masks, n_codons
                    ),
                )
            )

    return out


def compute_context_stats() -> dict[tuple[str, str, float, str, str], tuple[float, float]]:
    fixed_base = CAMPAIGNS["fixed"]
    truth = load_truth(fixed_base)
    tids_sorted = sorted(truth.keys())
    test_set = set(tids_sorted)

    codons_masked: dict[str, np.ndarray] = {}
    codon_vocab: set[str] = set()
    for batch in pq.ParquetFile(fixed_base / "sequences.parquet").iter_batches(
        batch_size=1024, columns=["transcript_id", "codons"]
    ):
        for row in batch.to_pylist():
            t = row["transcript_id"]
            if t in test_set:
                m = truth[t]["mask"]
                cs = np.asarray([str(c).upper().replace("U", "T") for c in row["codons"]])[m]
                codons_masked[t] = cs
                codon_vocab.update(cs.tolist())

    codon_list = sorted(codon_vocab)
    c2i = {c: idx for idx, c in enumerate(codon_list)}
    n_codons = len(codon_list)

    cid_vecs: list[np.ndarray] = []
    multi_masks: list[np.ndarray] = []
    target_demeaned: list[np.ndarray] = []
    for t in tids_sorted:
        cv = np.asarray([c2i[c] for c in codons_masked[t]], dtype=np.int32)
        cnt = np.bincount(cv, minlength=n_codons)
        mm = cnt[cv] >= 2
        lk = np.log(np.maximum(truth[t]["K"], 1e-12))
        mean_k = np.bincount(cv, weights=lk, minlength=n_codons) / np.maximum(cnt, 1)
        yk = (lk - mean_k[cv])[mm]
        yk = yk - yk.mean()
        cid_vecs.append(cv)
        multi_masks.append(mm)
        target_demeaned.append(yk)

    worker_args = [
        (camp, pan, dep, tids_sorted, cid_vecs, multi_masks, target_demeaned, n_codons)
        for camp, pan, dep, _, _ in CORE9_COLUMNS
    ]
    ctx_stats: dict[tuple[str, str, float, str, str], tuple[float, float]] = {}
    with ProcessPoolExecutor(max_workers=min(8, len(worker_args))) as ex:
        for res_list in ex.map(_eval_context_column_worker, worker_args):
            for camp, pan, dep, mkey, mc in res_list:
                ctx_stats[(camp, pan, dep, mkey, "pcc_ctx_K")] = mc
    return ctx_stats


def main() -> None:
    blocks = [
        (
            r"Scope A: Contextual sequence-only models (same biased $D$-library training; test input $\mathbf X_t$ only, zero test counts)",
            SCOPE_A_CONTEXTUAL_ROWS,
        ),
        (
            r"Scope B: Count-debiasing, translation, and fusion methods (test input $(\mathbf X_t,\bar{\mathbf Y}_{t,1:D})$ across the same $D$ libraries)",
            SCOPE_B_STANDALONE_ROWS,
        ),
        (
            r"Diagnostic controls: zero-context codon tables, ungauged branch, and hybrids reusing RiboUnmix's BiGRU / NB2-MAP solver",
            DIAGNOSTIC_HYBRID_ROWS,
        ),
    ]

    if "--from-csv" in sys.argv:
        csv_df = pd.read_csv(DATA_DIR / "competitors_core9_mean_ci.csv")
        stats = {
            (str(r.campaign), str(r.panel), float(r.depth), str(r.method), str(r.metric)): (
                float(r.mean),
                float(r.ci_half),
            )
            for r in csv_df.itertuples(index=False)
        }
        build_core9_table(stats, "pcc_L_K", TABLES_DIR / "competitors_core9_K.tex", blocks)
        build_core9_table(stats, "pcc_L_qhat", TABLES_DIR / "competitors_core9_q.tex", blocks)
        build_core9_table(stats, "pcc_ctx_K", TABLES_DIR / "competitors_context_K.tex", blocks)
        print("Rebuilt competitors_core9_{K,q}.tex and competitors_context_K.tex from saved CSV.")
        return

    stats = load_all_core9_stats()
    ctx_stats = compute_context_stats()
    stats.update(ctx_stats)
    build_core9_table(stats, "pcc_L_K", TABLES_DIR / "competitors_core9_K.tex", blocks)
    build_core9_table(stats, "pcc_L_qhat", TABLES_DIR / "competitors_core9_q.tex", blocks)
    build_core9_table(stats, "pcc_ctx_K", TABLES_DIR / "competitors_context_K.tex", blocks)

    rows = []
    ctx_rows = []
    for (camp, pan, dep, mkey, mcol), (mean_v, ci_v) in sorted(stats.items()):
        rec = dict(
            campaign=camp,
            panel=pan,
            depth=dep,
            method=mkey,
            metric=mcol,
            mean=mean_v,
            ci_half=ci_v,
            ci_lo=mean_v - ci_v,
            ci_hi=mean_v + ci_v,
        )
        rows.append(rec)
        if mcol == "pcc_ctx_K":
            ctx_rows.append(rec)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(DATA_DIR / "competitors_core9_mean_ci.csv", index=False)
    pd.DataFrame(ctx_rows).to_csv(DATA_DIR / "competitors_context_K_mean_ci.csv", index=False)

    h2h_path = COMP_ANALYSIS / "head_to_head_with_ribounmix.csv"
    boot_path = COMP_ANALYSIS / "paired_bootstrap_vs_ribounmix.csv"
    if h2h_path.is_file():
        pd.read_csv(h2h_path).to_csv(DATA_DIR / "competitors_head_to_head_summary.csv", index=False)
    if boot_path.is_file():
        pd.read_csv(boot_path).to_csv(DATA_DIR / "competitors_paired_bootstrap.csv", index=False)

    print(
        f"Wrote {TABLES_DIR / 'competitors_core9_K.tex'} and "
        f"{TABLES_DIR / 'competitors_core9_q.tex'}."
    )


if __name__ == "__main__":
    main()
