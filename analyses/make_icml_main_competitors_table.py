#!/usr/bin/env python3
"""Generate single-column Main-Text Table 6 (`ICML_draft/tables/synthetic/main_competitors_empirical.tex`):
Head-to-head K_t recovery (mean +/- 95% CI across N=1,920 untouched test transcripts) comparing
canonical RiboUnmix (Step 1 sequence-only and Step 2 count-fused +post) against standalone multi-dataset
adaptations of Riboclette, Riboformer (seq, anchor, avg), Choros (unweighted and oracle depth-normalized),
Codon-BatchGLM (61-codon NB2 batch-GLM analogue of ComBat-seq), and raw count averaging across six
diagnostic regimes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

POST_DIR = ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing"
COMP_METRICS_DIR = ROOT / "results_competitors/analysis/per_task_gene_metrics"
OUT_TEX = ROOT / "ICML_draft/tables/synthetic/main_competitors_empirical.tex"
OUT_CSV = ROOT / "ICML_draft/data/main_competitors_empirical.csv"
OUT_PAIR_CSV = ROOT / "ICML_draft/data/main_competitors_paired_vs_ribounmix.csv"

Z_95 = 1.96

COLUMNS = [
    ("balanced", "proposal1_end_motifs", 20.0, "P1", r"$E{=}20$"),
    ("balanced", "proposal2_variable_fragments", 20.0, "P2", r"$E{=}20$"),
    ("balanced", "proposal3_length_gc_pair", 20.0, "P3", r"$E{=}20$"),
    ("balanced", "proposal1_end_motifs", 0.25, "P1", r"$E{=}0.25$"),
    ("balanced", "all_sixteen", 2.0, "All-16", r"$E{=}2$"),
    ("mixed_depth", "all_sixteen", 1.0, "Mix-16", "1/2/1"),
]

METHODS = [
    ("riboclette_ens_yield", r"Riboclette-ens ($\mathbf X_t$)", "seq"),
    ("riboformer_seqonly", r"Riboformer-seq ($\mathbf X_t$)$^\dagger$", "seq"),
    ("ru_s1", r"\textbf{RiboUnmix (Step 1, $\mathbf L'_t$)}", "seq"),
    ("pool", "average", "counts"),
    ("codon_combat_pool", "Codon-BatchGLM", "counts"),
    ("choros_pool_equal", "Choros", "counts"),
    ("choros_pool_expnorm", r"Choros (depth-norm.)$^\dagger$", "counts"),
    ("riboformer_anchor", "Riboformer-anchor", "counts"),
    ("riboformer_pool", r"Riboformer-avg$^\dagger$", "counts"),
    ("ru_eq_post", r"\textbf{RiboUnmix+post (Step 2)}", "counts"),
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


def fmt_ci_cell(mean: float, ci_half: float, *, is_best: bool, is_overlap: bool) -> str:
    vs = fmt(round(mean, 3))
    es = fmt_err(round(ci_half, 3))
    if is_best:
        return rf"$\underline{{\mathbf{{{vs}}}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}$"
    if is_overlap:
        return rf"$\mathbf{{{vs}}}{{\scriptscriptstyle\boldsymbol{{\pm}}\mathbf{{{es}}}}}$"
    return rf"${vs}{{\scriptscriptstyle\pm{es}}}$"


def load_ribounmix_vectors() -> dict[tuple[str, str, float, str], np.ndarray]:
    out: dict[tuple[str, str, float, str], np.ndarray] = {}
    sources = {
        "balanced": POST_DIR / "per_transcript_icml_main_arms.parquet",
        "mixed_depth": POST_DIR / "per_transcript_icml_main_arms_mixed.parquet",
    }
    mapping = {
        "pool": ("predicted_gamma_equal", "B0_pool_equal"),
        "ru_s1": ("predicted_gamma_equal", "A7_canonical_L_tilde"),
        "ru_eq_post": ("predicted_gamma_equal", "B10_canonical_nb2_map"),
    }
    for camp, pq_path in sources.items():
        df = pd.read_parquet(
            pq_path,
            columns=["panel", "depth", "arm", "readout", "transcript_id", "pcc_L_K"],
        )
        for (panel, depth, arm, ro), g in df.groupby(["panel", "depth", "arm", "readout"]):
            for key, (req_arm, req_ro) in mapping.items():
                if arm == req_arm and ro == req_ro:
                    x = g.sort_values("transcript_id")["pcc_L_K"].to_numpy(dtype=np.float64)
                    out[(camp, str(panel), float(depth), key)] = x
    return out


def load_competitor_vectors() -> dict[tuple[str, str, float, str], np.ndarray]:
    out: dict[tuple[str, str, float, str], np.ndarray] = {}
    needed_cells = {(c[0], c[1], c[2]) for c in COLUMNS}
    for camp, panel, depth in needed_cells:
        dtag = _depth_tag(depth)
        for pq in sorted(COMP_METRICS_DIR.glob(f"{camp}__{panel}__E{dtag}__*.parquet")):
            df = pd.read_parquet(pq, columns=["readout", "transcript_id", "pcc_L_K"])
            for ro, g in df.groupby("readout"):
                x = g.sort_values("transcript_id")["pcc_L_K"].to_numpy(dtype=np.float64)
                out[(camp, panel, float(depth), str(ro))] = x
    return out


def main() -> None:
    vecs = {}
    vecs.update(load_ribounmix_vectors())
    vecs.update(load_competitor_vectors())

    rows = []
    pair_rows = []
    for ci, (camp, panel, depth, pshort, dshort) in enumerate(COLUMNS):
        ref_post = vecs[(camp, panel, depth, "ru_eq_post")]
        ref_s1 = vecs[(camp, panel, depth, "ru_s1")]
        for mkey, _, mgroup in METHODS:
            x = vecs[(camp, panel, depth, mkey)]
            assert len(x) == len(ref_post), f"Mismatched test length for {mkey} on {panel}"
            mean = float(np.mean(x))
            ci_half = float(Z_95 * np.std(x, ddof=1) / np.sqrt(len(x)))
            rows.append(
                dict(
                    col_idx=ci,
                    campaign=camp,
                    panel=panel,
                    panel_short=pshort,
                    depth=depth,
                    depth_short=dshort,
                    group=mgroup,
                    method=mkey,
                    mean_pcc=mean,
                    ci_half=ci_half,
                    ci_lo=mean - ci_half,
                    ci_hi=mean + ci_half,
                )
            )
            diff_post = ref_post - x
            diff_s1 = ref_s1 - x
            pair_rows.append(
                dict(
                    col_idx=ci,
                    panel_short=pshort,
                    depth=depth,
                    method=mkey,
                    delta_ru_post_minus_m=float(np.mean(diff_post)),
                    ci95_delta_post=float(Z_95 * np.std(diff_post, ddof=1) / np.sqrt(len(diff_post))),
                    delta_ru_s1_minus_m=float(np.mean(diff_s1)),
                    ci95_delta_s1=float(Z_95 * np.std(diff_s1, ddof=1) / np.sqrt(len(diff_s1))),
                )
            )

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    pd.DataFrame(pair_rows).to_csv(OUT_PAIR_CSV, index=False)

    idx = df.set_index(["col_idx", "method"])
    highlights = {}
    for ci in range(len(COLUMNS)):
        sub_rows = {k: idx.loc[(ci, k)] for k, _, _ in METHODS}
        max_r = max(round(float(sub_rows[k]["mean_pcc"]), 3) for k in sub_rows)
        best_k = {k for k in sub_rows if round(float(sub_rows[k]["mean_pcc"]), 3) == max_r}
        b_lo = min(float(sub_rows[k]["ci_lo"]) for k in best_k)
        b_hi = max(float(sub_rows[k]["ci_hi"]) for k in best_k)
        ov_k = {
            k
            for k in sub_rows
            if k not in best_k
            and float(sub_rows[k]["ci_hi"]) >= b_lo
            and float(sub_rows[k]["ci_lo"]) <= b_hi
        }
        highlights[ci] = (best_k, ov_k)

    lines = [
        r"\begin{tabular}{@{}l cccccc@{}}",
        r"\toprule",
        "Method & " + " & ".join(c[3] for c in COLUMNS) + r"\\",
        " & " + " & ".join(c[4] for c in COLUMNS) + r"\\",
        r"\midrule",
    ]

    for mi, (mkey, mlabel, _) in enumerate(METHODS):
        if mi == 3:
            lines.append(r"\cmidrule(l){1-7}")
        cells = []
        for ci in range(len(COLUMNS)):
            r = idx.loc[(ci, mkey)]
            best_k, ov_k = highlights[ci]
            cells.append(
                fmt_ci_cell(
                    float(r["mean_pcc"]),
                    float(r["ci_half"]),
                    is_best=(mkey in best_k),
                    is_overlap=(mkey in ov_k),
                )
            )
        lines.append(" & ".join([mlabel] + cells) + r"\\")

    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_TEX} and {OUT_PAIR_CSV}")


if __name__ == "__main__":
    main()
