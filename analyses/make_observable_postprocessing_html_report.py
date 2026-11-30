#!/usr/bin/env python3
"""Generate rich HTML technical report `Docs/ICML_observable_postprocessing_report.html`
documenting the transition from the hidden simulator-exposure oracle (`M_bar_d / E_d`)
to purely observable Proposition-2 inverse-variance gauge re-weighting (`pi'_d = v_hat_d^{-1} / sum_e v_hat_e^{-1}`),
including updated Main-Text Tables 3, 4, and 6, exposure-invariance verification,
validation split stability, cross-replicate lambda tuning, and the full 45-cell side-by-side audit.
"""
from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POST_DIR = ROOT / "Docs/assets/ribounmix_scope_ab_postprocessing"
DATA_DIR = ROOT / "ICML_draft/data"
OUT_HTML = ROOT / "Docs/ICML_observable_postprocessing_report.html"

Z_95 = 1.96

PANEL_LABELS = {
    "proposal1_end_motifs": "P1 (5'/3' ligation)",
    "proposal2_variable_fragments": "P2 (var. digest)",
    "proposal3_length_gc_pair": "P3 (length/GC/circ.)",
    "proposal4_protocol_families": "P4 (shared 5'-motif)",
    "all_sixteen": "All-16 (consortium)",
}

PANEL_SHORT = {
    "proposal1_end_motifs": "P1",
    "proposal2_variable_fragments": "P2",
    "proposal3_length_gc_pair": "P3",
    "proposal4_protocol_families": "P4",
    "all_sixteen": "All-16",
}


def fmt3(v: float) -> str:
    return f"{v:.3f}"


def fmt_pm(mean: float, ci: float, *, best: bool = False, overlap: bool = False) -> str:
    txt = f"{mean:.3f} <span class='ci'>&plusmn;{ci:.3f}</span>"
    if best:
        return f"<span class='cell-best'>{txt}</span>"
    if overlap:
        return f"<span class='cell-bold'>{txt}</span>"
    return txt


def fmt_delta(d: float) -> str:
    cls = "delta-pos" if d >= 0.0005 else ("delta-neg" if d <= -0.0005 else "delta-neutral")
    return f"<span class='{cls}'>{d:+.4f}</span>"


def compute_summary_stats(x: np.ndarray) -> tuple[float, float]:
    m = float(np.mean(x))
    ci = float(Z_95 * np.std(x, ddof=1) / np.sqrt(len(x)))
    return m, ci


def highlight_flags(stats_by_key: dict[str, tuple[float, float]]) -> tuple[set[str], set[str]]:
    max_r = max(round(v[0], 3) for v in stats_by_key.values())
    best = {k for k, v in stats_by_key.items() if round(v[0], 3) == max_r}
    b_lo = min(stats_by_key[k][0] - stats_by_key[k][1] for k in best)
    b_hi = max(stats_by_key[k][0] + stats_by_key[k][1] for k in best)
    ov = {
        k
        for k, (m, c) in stats_by_key.items()
        if k not in best and (m + c) >= b_lo and (m - c) <= b_hi
    }
    return best, ov


def load_campaign_vectors(pq_path: Path) -> dict[tuple[str, float, str, str], np.ndarray]:
    df = pd.read_parquet(
        pq_path,
        columns=["panel", "depth", "arm", "readout", "transcript_id", "pcc_L_K"],
    )
    out: dict[tuple[str, float, str, str], np.ndarray] = {}
    for (panel, depth, arm, ro), g in df.groupby(["panel", "depth", "arm", "readout"]):
        vec = g.sort_values("transcript_id")["pcc_L_K"].to_numpy(dtype=np.float64)
        out[(str(panel), float(depth), str(arm), str(ro))] = vec
    return out


def build_main_table3_html(bal: dict) -> str:
    panels = [("proposal1_end_motifs", "P1 (library-specific)"), ("proposal4_protocol_families", "P4 (shared 5'-motif)"), ("all_sixteen", "All-16 (16-library)")]
    depths = [0.25, 2.0, 20.0]
    methods = [
        ("avg", "average", "predicted_gamma_equal", "B0_pool_equal"),
        ("wavg", "weighted-average", "predicted_gamma_equal", "B0_pool_score"),
        ("unity", "<code>&gamma;=1</code>", "predicted_unity", "A1_native_L_bio"),
        ("ru_eq", "<strong>RU (&pi; equal)</strong> (ours)", "predicted_gamma_equal", "A1_native_L_bio"),
        ("ru_qc", "<strong>RU (&pi; QC)</strong> (ours)", "predicted_gamma_score", "A1_native_L_bio"),
        ("ru_post", "<strong>RU (&pi; QC)+post</strong> (ours, observable)", "predicted_gamma_score", "B10_canonical_nb2_map"),
    ]
    cols = [(p, d) for p, _ in panels for d in depths]
    col_stats = {}
    for p, d in cols:
        col_stats[(p, d)] = {
            k: compute_summary_stats(bal[(p, d, arm, ro)])
            for k, _, arm, ro in methods
        }
    col_hl = {c: highlight_flags(col_stats[c]) for c in cols}

    rows_html = []
    for idx, (k, label, _, _) in enumerate(methods):
        sep_cls = " class='group-top'" if idx in (2, 5) else ""
        tds = [f"<td>{label}</td>"]
        for c in cols:
            m, ci = col_stats[c][k]
            best_s, ov_s = col_hl[c]
            tds.append(f"<td>{fmt_pm(m, ci, best=(k in best_s), overlap=(k in ov_s))}</td>")
        rows_html.append(f"<tr{sep_cls}>" + "".join(tds) + "</tr>")

    # Add comparison row showing old simulator oracle for transparency
    oracle_tds = ["<td class='oracle-row'><em>Ref: Old simulator-oracle RU (&pi; QC)+post (M&#772;<sub>d</sub>/E<sub>d</sub>)</em></td>"]
    for p, d in cols:
        vec_obs = bal[(p, d, "predicted_gamma_score", "B10_canonical_nb2_map")]
        vec_ora = bal[(p, d, "predicted_gamma_score", "B10_oracle_yield_nb2_map")]
        mo, cio = compute_summary_stats(vec_ora)
        diff = float(np.mean(vec_obs - vec_ora))
        oracle_tds.append(f"<td class='oracle-row'>{mo:.3f} <span class='ci'>&plusmn;{cio:.3f}</span><br>{fmt_delta(diff)}</td>")
    rows_html.append("<tr class='oracle-sep'>" + "".join(oracle_tds) + "</tr>")

    return f"""
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th rowspan="2">Method</th>
            <th colspan="3">P1 (library-specific)</th>
            <th colspan="3">P4 (shared 5'-motif)</th>
            <th colspan="3">All-16 (16-library consortium)</th>
          </tr>
          <tr>
            <th>E=0.25</th><th>E=2</th><th>E=20</th>
            <th>E=0.25</th><th>E=2</th><th>E=20</th>
            <th>E=0.25</th><th>E=2</th><th>E=20</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows_html)}
        </tbody>
      </table>
    </div>
    """


def build_main_table4_html(mix: dict, imb: dict) -> str:
    methods = [
        ("avg", "average"),
        ("wavg", "weighted-average"),
        ("unity", "<code>&gamma;=1</code>"),
        ("ru_eq", "<strong>RU (&pi; equal)</strong> (ours)"),
        ("ru_qc", "<strong>RU (&pi; QC)</strong> (ours)"),
        ("ru_post", "<strong>RU (&pi; QC)+post</strong> (ours, observable)"),
    ]
    mix_map = {
        "avg": ("predicted_gamma_equal", "B0_pool_equal"),
        "wavg": ("predicted_gamma_equal", "B0_pool_score"),
        "unity": ("predicted_unity", "A1_native_L_bio"),
        "ru_eq": ("predicted_gamma_equal", "A1_native_L_bio"),
        "ru_qc": ("predicted_gamma_score", "A1_native_L_bio"),
        "ru_post": ("predicted_gamma_score", "B10_canonical_nb2_map"),
    }
    imb_map = {
        "avg": ("predicted_gamma_score", "B0_pool_equal"),
        "wavg": ("predicted_gamma_score", "B0_pool_score"),
        "unity": ("predicted_unity", "A1_native_L_bio"),
        "ru_eq": ("predicted_gamma_score", "A1_equal_gauge"),
        "ru_qc": ("predicted_gamma_score", "A1_native_L_bio"),
        "ru_post": ("predicted_gamma_score", "B10_canonical_nb2_map"),
    }
    s_mix = {k: compute_summary_stats(mix[("all_sixteen", 1.0, *mix_map[k])]) for k, _ in methods}
    s_imb = {k: compute_summary_stats(imb[("all_sixteen", 2.0, *imb_map[k])]) for k, _ in methods}
    hl_mix = highlight_flags(s_mix)
    hl_imb = highlight_flags(s_imb)

    rows_html = []
    for idx, (k, label) in enumerate(methods):
        sep_cls = " class='group-top'" if idx in (2, 5) else ""
        c_mix = fmt_pm(*s_mix[k], best=(k in hl_mix[0]), overlap=(k in hl_mix[1]))
        c_imb = fmt_pm(*s_imb[k], best=(k in hl_imb[0]), overlap=(k in hl_imb[1]))
        if k == "ru_eq":
            c_imb += "<sup>*</sup>"
        rows_html.append(f"<tr{sep_cls}><td>{label}</td><td>{c_mix}</td><td>{c_imb}</td></tr>")

    d_mix = float(np.mean(mix[("all_sixteen", 1.0, "predicted_gamma_score", "B10_canonical_nb2_map")] - mix[("all_sixteen", 1.0, "predicted_gamma_score", "B10_oracle_yield_nb2_map")]))
    d_imb = float(np.mean(imb[("all_sixteen", 2.0, "predicted_gamma_score", "B10_canonical_nb2_map")] - imb[("all_sixteen", 2.0, "predicted_gamma_score", "B10_oracle_yield_nb2_map")]))
    om_m, oci_m = compute_summary_stats(mix[("all_sixteen", 1.0, "predicted_gamma_score", "B10_oracle_yield_nb2_map")])
    om_i, oci_i = compute_summary_stats(imb[("all_sixteen", 2.0, "predicted_gamma_score", "B10_oracle_yield_nb2_map")])
    rows_html.append(
        f"<tr class='oracle-sep'><td class='oracle-row'><em>Ref: Old simulator-oracle RU (&pi; QC)+post (M&#772;<sub>d</sub>/E<sub>d</sub>)</em></td>"
        f"<td class='oracle-row'>{om_m:.3f} <span class='ci'>&plusmn;{oci_m:.3f}</span> ({fmt_delta(d_mix)})</td>"
        f"<td class='oracle-row'>{om_i:.3f} <span class='ci'>&plusmn;{oci_i:.3f}</span> ({fmt_delta(d_imb)})</td></tr>"
    )
    return f"""
    <div class="table-wrap narrow-wrap">
      <table class="data-table">
        <thead>
          <tr><th>Method</th><th>Mixed depth (All-16, 1/2/1)</th><th>Replicate imbalance (All-16, E=2)</th></tr>
        </thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
    """


def build_main_table6_html() -> str:
    df = pd.read_csv(DATA_DIR / "main_competitors_empirical.csv")
    cols = [
        ("balanced", "proposal1_end_motifs", 20.0, "P1 (E=20)"),
        ("balanced", "proposal2_variable_fragments", 20.0, "P2 (E=20)"),
        ("balanced", "proposal3_length_gc_pair", 20.0, "P3 (E=20)"),
        ("balanced", "all_sixteen", 0.25, "All-16 (E=0.25)"),
        ("mixed_depth", "all_sixteen", 1.0, "Mix-16 (1/2/1)"),
    ]
    methods = [
        ("avg", "average"),
        ("codon_combat_pool", "Codon-ComBat"),
        ("choros_pool_equal", "Choros (Mok et al., 2023)"),
        ("choros_pool_expnorm", "Choros (exposure-norm. oracle E<sub>d</sub>)"),
        ("ru_qc", "<strong>RU (&pi; QC)</strong> (ours, X<sub>t</sub> only)"),
        ("ru_post", "<strong>RU (&pi; QC)+post</strong> (ours, observable)"),
    ]
    idx = df.set_index(["campaign", "panel", "depth", "method"])
    col_hl = {}
    for camp, pan, dep, _ in cols:
        st = {k: (float(idx.loc[(camp, pan, dep, k), "mean_pcc"]), float(idx.loc[(camp, pan, dep, k), "ci_half"])) for k, _ in methods}
        col_hl[(camp, pan, dep)] = highlight_flags(st)

    rows_html = []
    for mi, (k, label) in enumerate(methods):
        sep_cls = " class='group-top'" if mi == 4 else ""
        tds = [f"<td>{label}</td>"]
        for camp, pan, dep, _ in cols:
            r = idx.loc[(camp, pan, dep, k)]
            b_s, o_s = col_hl[(camp, pan, dep)]
            tds.append(f"<td>{fmt_pm(float(r['mean_pcc']), float(r['ci_half']), best=(k in b_s), overlap=(k in o_s))}</td>")
        rows_html.append(f"<tr{sep_cls}>" + "".join(tds) + "</tr>")

    return f"""
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr><th>Method</th>{''.join(f'<th>{c[3]}</th>' for c in cols)}</tr>
        </thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
    """


def build_all16_invariance_table(val_w: pd.DataFrame) -> str:
    slices = [
        ("balanced", 0.25, "predicted_gamma_score", "Bal E=0.25"),
        ("balanced", 2.0, "predicted_gamma_score", "Bal E=2"),
        ("balanced", 20.0, "predicted_gamma_score", "Bal E=20"),
        ("mixed", 1.0, "predicted_gamma_score", "Mix 1/2/1"),
        ("imbalance", 2.0, "predicted_gamma_score", "Imb E=2"),
    ]
    sub0 = val_w[
        (val_w["design"] == "balanced")
        & (val_w["panel"] == "all_sixteen")
        & (np.isclose(val_w["depth"], 2.0))
        & (val_w["arm"] == "predicted_gamma_score")
    ].sort_values("dataset_pos")
    datasets = list(sub0["dataset"])

    lookup = {}
    for dsg, dep, arm, _ in slices:
        s = val_w[
            (val_w["design"] == dsg)
            & (val_w["panel"] == "all_sixteen")
            & (np.isclose(val_w["depth"], dep))
            & (val_w["arm"] == arm)
        ].set_index("dataset")
        lookup[(dsg, dep)] = s

    rows_html = []
    for i, ds in enumerate(datasets):
        fam = f"P{(i // 4) + 1}"
        tds = [f"<td><strong>{escape(ds)}</strong> <span class='badge'>{fam}</span></td>"]
        for dsg, dep, _, _ in slices:
            row = lookup[(dsg, dep)].loc[ds]
            tds.append(f"<td>{row['v_hat_val']:.3f} <span class='ci'>(&pi;'={row['pi_prime_val']:.3f})</span></td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")

    neff_tds = ["<td><strong>Effective datasets N<sub>eff</sub>(&pi;')</strong></td>"]
    for dsg, dep, _, _ in slices:
        neff = float(lookup[(dsg, dep)].iloc[0]["neff_val"])
        neff_tds.append(f"<td><strong>{neff:.2f}</strong> / 16</td>")
    rows_html.append("<tr class='group-top'>" + "".join(neff_tds) + "</tr>")

    return f"""
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Library (Family)</th>
            {''.join(f'<th>{s[3]}<br><span class="th-sub">v&#770;<sub>d</sub> (&pi;\'<sub>d</sub>)</span></th>' for s in slices)}
          </tr>
        </thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
    """


def build_45cell_audit_table(bal: dict, mix: dict, imb: dict) -> str:
    configs = [
        ("Balanced", bal, [0.25, 2.0, 20.0], {0.25: "E=0.25", 2.0: "E=2", 20.0: "E=20"}, True),
        ("Mixed depth", mix, [1.0, 2.0, 3.0], {1.0: "1/2/1 (bal. mix)", 2.0: "1/1/2 (sparse)", 3.0: "2/1/1 (deep)"}, True),
        ("Replicate imb.", imb, [0.25, 2.0, 20.0], {0.25: "E=0.25", 2.0: "E=2", 20.0: "E=20"}, False),
    ]
    panels = [
        "proposal1_end_motifs",
        "proposal2_variable_fragments",
        "proposal3_length_gc_pair",
        "proposal4_protocol_families",
        "all_sixteen",
    ]
    rows_html = []
    diffs_scope_b = []
    diffs_scope_a = []
    wins_vs_native = 0
    wins_vs_avg = 0

    for d_name, store, depths, d_labels, has_eq_ckpt in configs:
        pool_arm = "predicted_gamma_equal" if has_eq_ckpt else "predicted_gamma_score"
        for p in panels:
            for dep in depths:
                avg_v = store[(p, dep, pool_arm, "B0_pool_equal")]
                uni_post = store[(p, dep, "predicted_unity", "B10_canonical_nb2_map")]
                nat_qc = store[(p, dep, "predicted_gamma_score", "A1_native_L_bio")]
                obs_a = store[(p, dep, "predicted_gamma_score", "A7_canonical_L_tilde")]
                ora_a = store[(p, dep, "predicted_gamma_score", "A7_oracle_yield_L_tilde")]
                obs_b = store[(p, dep, "predicted_gamma_score", "B10_canonical_nb2_map")]
                ora_b = store[(p, dep, "predicted_gamma_score", "B10_oracle_yield_nb2_map")]

                da = float(np.mean(obs_a - ora_a))
                db = float(np.mean(obs_b - ora_b))
                diffs_scope_a.append(da)
                diffs_scope_b.append(db)
                if float(np.mean(obs_b)) >= float(np.mean(nat_qc)) - 1e-6:
                    wins_vs_native += 1
                if float(np.mean(obs_b)) >= float(np.mean(avg_v)) - 1e-6:
                    wins_vs_avg += 1

                rows_html.append(
                    f"<tr>"
                    f"<td>{d_name}</td>"
                    f"<td><strong>{PANEL_SHORT[p]}</strong></td>"
                    f"<td>{d_labels[dep]}</td>"
                    f"<td>{np.mean(avg_v):.3f}</td>"
                    f"<td>{np.mean(uni_post):.3f}</td>"
                    f"<td>{np.mean(nat_qc):.3f}</td>"
                    f"<td><strong>{np.mean(obs_a):.3f}</strong></td>"
                    f"<td class='oracle-col'>{np.mean(ora_a):.3f}</td>"
                    f"<td>{fmt_delta(da)}</td>"
                    f"<td class='highlight-col'><strong>{np.mean(obs_b):.3f}</strong></td>"
                    f"<td class='oracle-col'>{np.mean(ora_b):.3f}</td>"
                    f"<td>{fmt_delta(db)}</td>"
                    f"</tr>"
                )

    summary = {
        "mean_da": float(np.mean(diffs_scope_a)),
        "min_da": float(np.min(diffs_scope_a)),
        "max_da": float(np.max(diffs_scope_a)),
        "mean_db": float(np.mean(diffs_scope_b)),
        "min_db": float(np.min(diffs_scope_b)),
        "max_db": float(np.max(diffs_scope_b)),
        "wins_vs_native": wins_vs_native,
        "wins_vs_avg": wins_vs_avg,
    }
    table_html = f"""
    <div class="table-wrap">
      <table class="data-table compact-table">
        <thead>
          <tr>
            <th rowspan="2">Campaign</th>
            <th rowspan="2">Panel</th>
            <th rowspan="2">Setting</th>
            <th rowspan="2">average</th>
            <th rowspan="2">&gamma;=1+post</th>
            <th rowspan="2">Native RU (&pi; QC)</th>
            <th colspan="3">Scope A: Re-weighted Sequence Prior L'<sub>t</sub></th>
            <th colspan="3">Scope B: Post-Processed Count Fusion K&#770;<sub>t</sub> (+post)</th>
          </tr>
          <tr>
            <th>Observable (new)</th><th>Oracle M&#772;/E</th><th>&Delta; (Obs&minus;Ora)</th>
            <th>Observable (new)</th><th>Oracle M&#772;/E</th><th>&Delta; (Obs&minus;Ora)</th>
          </tr>
        </thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
    """
    return table_html, summary


def build_lambda_table() -> str:
    df = pd.read_csv(DATA_DIR / "validation_lambda_tuning.csv")
    means = df.groupby("lambda")["val_cross_replica_nb2_nll"].mean()
    best_lam = float(means.idxmin())
    tds_h = [f"<th>&lambda; = {lam:g}</th>" for lam in means.index]
    tds_v = []
    for lam, val in means.items():
        if np.isclose(lam, best_lam):
            tds_v.append(f"<td class='highlight-col'><span class='cell-best'>{val:.4f}</span> (optimum)</td>")
        else:
            tds_v.append(f"<td>{val:.4f}</td>")
    return f"""
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>Metric (1,920 val. genes &times; 15 cells)</th>{''.join(tds_h)}</tr></thead>
        <tbody><tr><td><strong>Cross-replicate NB2 NLL (nats/codon)</strong></td>{''.join(tds_v)}</tr></tbody>
      </table>
    </div>
    """


def build_split_stability_table(split_df: pd.DataFrame) -> str:
    non_u = split_df[~split_df["arm"].str.endswith("_unity")].copy()
    camp_labels = {"fixed": "Balanced (30 ckpts)", "mix": "Mixed depth (30 ckpts)", "imb": "Replicate imbalance (15 ckpts)"}
    rows_html = []
    for camp_key in ("fixed", "mix", "imb"):
        sub = non_u[non_u["campaign"] == camp_key]
        rows_html.append(
            f"<tr>"
            f"<td><strong>{camp_labels[camp_key]}</strong></td>"
            f"<td>{len(sub)}</td>"
            f"<td>{sub['corr_val_vs_testseq_v'].mean():.5f}</td>"
            f"<td>{sub['corr_val_vs_testseq_v'].min():.5f}</td>"
            f"<td>{sub['max_abs_diff_val_vs_testseq_pi'].mean():.5f}</td>"
            f"<td>{sub['max_abs_diff_val_vs_testseq_pi'].max():.5f}</td>"
            f"</tr>"
        )
    rows_html.append(
        f"<tr class='group-top'>"
        f"<td><strong>All campaigns combined</strong></td>"
        f"<td><strong>{len(non_u)}</strong></td>"
        f"<td><strong>{non_u['corr_val_vs_testseq_v'].mean():.5f}</strong></td>"
        f"<td><strong>{non_u['corr_val_vs_testseq_v'].min():.5f}</strong></td>"
        f"<td><strong>{non_u['max_abs_diff_val_vs_testseq_pi'].mean():.5f}</strong></td>"
        f"<td><strong>{non_u['max_abs_diff_val_vs_testseq_pi'].max():.5f}</strong></td>"
        f"</tr>"
    )
    return f"""
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr>
            <th>Campaign (&gamma;-enabled checkpoints)</th>
            <th># Checkpoints</th>
            <th>Mean corr(v&#770;<sub>val</sub>, v&#770;<sub>test</sub>)</th>
            <th>Min corr(v&#770;<sub>val</sub>, v&#770;<sub>test</sub>)</th>
            <th>Mean max<sub>d</sub> |&Delta;&pi;'<sub>d</sub>|</th>
            <th>Worst max<sub>d</sub> |&Delta;&pi;'<sub>d</sub>|</th>
          </tr>
        </thead>
        <tbody>{''.join(rows_html)}</tbody>
      </table>
    </div>
    """


def main() -> None:
    bal = load_campaign_vectors(POST_DIR / "per_transcript_icml_main_arms.parquet")
    mix = load_campaign_vectors(POST_DIR / "per_transcript_icml_main_arms_mixed.parquet")
    imb = load_campaign_vectors(POST_DIR / "per_transcript_icml_main_arms_imbalance.parquet")
    val_w = pd.read_parquet(POST_DIR / "validation_inverse_variance_weights.parquet")
    split_df = pd.read_csv(POST_DIR / "observable_weight_split_stability.csv")
    non_unity_split = split_df[~split_df["arm"].str.endswith("_unity")]

    t3_html = build_main_table3_html(bal)
    t4_html = build_main_table4_html(mix, imb)
    t6_html = build_main_table6_html()
    inv_html = build_all16_invariance_table(val_w)
    split_html = build_split_stability_table(split_df)
    audit_html, audit_sum = build_45cell_audit_table(bal, mix, imb)
    lam_html = build_lambda_table()

    min_corr_split = float(non_unity_split["corr_val_vs_testseq_v"].min())
    max_diff_split = float(non_unity_split["max_abs_diff_val_vs_testseq_pi"].max())

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>RiboUnmix — Purely Observable Inverse-Variance Post-Processing Report</title>
  <script>
    window.MathJax = {{
      tex: {{ inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']] }},
      svg: {{ fontCache: 'global' }}
    }};
  </script>
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #0f766e;
      --accent-soft: #f0fdfa;
      --blue: #1d4ed8;
      --blue-soft: #eff6ff;
      --amber: #b45309;
      --amber-soft: #fffbeb;
      --sidebar: #0f172a;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.64;
      display: flex;
    }}
    nav.sidebar {{
      width: 292px;
      background: var(--sidebar);
      color: #e2e8f0;
      position: fixed;
      top: 0; left: 0; bottom: 0;
      padding: 26px 18px;
      overflow-y: auto;
    }}
    nav.sidebar h2 {{
      font-size: 1.04rem;
      margin: 0 0 5px 0;
      color: #5eead4;
      letter-spacing: 0.02em;
    }}
    nav.sidebar p.sub {{
      font-size: 0.79rem;
      color: #94a3b8;
      margin: 0 0 18px 0;
      padding-bottom: 12px;
      border-bottom: 1px solid #1e293b;
    }}
    nav.sidebar .nav-grp {{
      font-size: 0.68rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #64748b;
      margin: 14px 0 5px 8px;
    }}
    nav.sidebar a {{
      display: block;
      color: #cbd5e1;
      text-decoration: none;
      font-size: 0.84rem;
      padding: 6px 10px;
      border-radius: 6px;
      margin-bottom: 3px;
      line-height: 1.35;
    }}
    nav.sidebar a:hover {{
      background: rgba(255,255,255,0.08);
      color: #ffffff;
    }}
    main.content {{
      margin-left: 292px;
      padding: 36px 48px 80px 48px;
      max-width: 1380px;
      width: 100%;
    }}
    header.hero {{
      background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%);
      color: #ffffff;
      padding: 30px 34px;
      border-radius: 14px;
      margin-bottom: 28px;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }}
    header.hero h1 {{ margin: 0 0 10px 0; font-size: 1.7rem; }}
    header.hero p {{ margin: 0; color: #ccfbf1; font-size: 0.98rem; max-width: 1020px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 16px;
      margin-bottom: 28px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }}
    .kpi .val {{ font-size: 1.52rem; font-weight: 700; color: var(--accent); }}
    .kpi .lbl {{ font-size: 0.82rem; color: var(--muted); margin-top: 4px; }}
    section.card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 26px 30px;
      margin-bottom: 26px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }}
    section.card h2 {{
      margin-top: 0;
      font-size: 1.28rem;
      border-bottom: 2px solid var(--border);
      padding-bottom: 10px;
      color: #0f172a;
    }}
    section.card h3 {{ font-size: 1.05rem; margin-top: 22px; margin-bottom: 8px; color: #1e293b; }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
      margin: 14px 0;
    }}
    .mini-box {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
    }}
    .mini-box h4 {{ margin: 0 0 8px 0; font-size: 0.96rem; color: #0f172a; }}
    .callout {{
      padding: 16px 20px;
      border-radius: 10px;
      margin: 16px 0;
      font-size: 0.94rem;
    }}
    .callout.teal {{ background: var(--accent-soft); border-left: 4px solid var(--accent); }}
    .callout.blue {{ background: var(--blue-soft); border-left: 4px solid var(--blue); }}
    .callout.amber {{ background: var(--amber-soft); border-left: 4px solid var(--amber); }}
    .eq-box {{
      background: #f8fafc;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      padding: 14px 20px;
      margin: 16px 0;
      overflow-x: auto;
    }}
    .table-wrap {{ overflow-x: auto; margin: 16px 0; }}
    .narrow-wrap {{ max-width: 720px; }}
    table.data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
    }}
    table.compact-table {{ font-size: 0.80rem; }}
    table.text-table td, table.text-table th {{ white-space: normal !important; text-align: left !important; vertical-align: top; }}
    table.data-table th, table.data-table td {{
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      text-align: center;
      white-space: nowrap;
    }}
    table.data-table th:first-child, table.data-table td:first-child {{ text-align: left; }}
    table.data-table thead th {{
      background: #f1f5f9;
      font-weight: 600;
      color: #1e293b;
      border-bottom: 2px solid #cbd5e1;
    }}
    .th-sub {{ font-weight: 400; font-size: 0.76rem; color: #64748b; }}
    tr.group-top td {{ border-top: 2px solid #94a3b8; }}
    tr.oracle-sep td {{ border-top: 2px dashed #cbd5e1; background: #f8fafc; }}
    td.oracle-row, td.oracle-col {{ color: #64748b; font-size: 0.80rem; background: #f8fafc; }}
    td.highlight-col {{ background: #f0fdfa; }}
    .cell-best {{ font-weight: 700; text-decoration: underline; color: #0f766e; }}
    .cell-bold {{ font-weight: 700; color: #0f172a; }}
    .ci {{ color: #64748b; font-size: 0.78em; font-weight: 400; }}
    .badge {{
      display: inline-block;
      padding: 1px 6px;
      border-radius: 4px;
      background: #e2e8f0;
      color: #334155;
      font-size: 0.74rem;
      font-weight: 600;
    }}
    .delta-pos {{ color: #047857; font-weight: 600; }}
    .delta-neg {{ color: #b45309; font-weight: 600; }}
    .delta-neutral {{ color: #64748b; }}
    code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 0.88em; }}
  </style>
</head>
<body>
  <nav class="sidebar">
    <h2>RiboUnmix Post-Processing</h2>
    <p class="sub">Observable Upgrade &amp; Deployment Guide</p>
    <div class="nav-grp">Theory &amp; Mechanism</div>
    <a href="#problem">1. Why M&#772;<sub>d</sub>/E<sub>d</sub> &amp; Count QC Failed</a>
    <a href="#method">2. Two-Step Observable Post-Processing</a>
    <div class="nav-grp">Real Data &amp; Splits</div>
    <a href="#real-hek293">3. Real HEK293 (Unseen K<sub>t</sub>) &amp; Caveats</a>
    <a href="#splits">4. Validation, Test &amp; Unseen Sequences</a>
    <a href="#article-map">5. Manuscript &amp; Appendix E Map</a>
    <div class="nav-grp">Empirical Benchmarks</div>
    <a href="#invariance">6. 80&times; Exposure Invariance (All-16)</a>
    <a href="#main-tables">7. Updated Main-Text Tables 3, 4 &amp; 6</a>
    <a href="#lambda">8. Validation &lambda;* Tuning Curve</a>
    <a href="#audit45">9. Full 45-Cell Side-by-Side Audit</a>
  </nav>

  <main class="content">
    <header class="hero">
      <h1>Purely Observable Inverse-Variance Post-Processing in RiboUnmix</h1>
      <p>
        Complete mathematical derivation, real-data deployment guide (uncalibrated human HEK293 where $\\mathbf K_t$ and $E_d$ are unseen),
        validation/test/unseen-sequence execution contracts, manuscript &amp; Appendix E guide, and full 45-cell empirical audit
        replacing the simulator-exposure oracle ($\\pi'_d \\propto \\bar M_d / E_d$) with <strong>Proposition-2 inverse-variance
        reference weights</strong> ($\\pi'_d = \\hat v_d^{{-1}} / \\sum_e \\hat v_e^{{-1}}$).
      </p>
    </header>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="val">0 Oracles / 0 Hyperparams</div>
        <div class="lbl">Uses only learned $\\boldsymbol\\gamma_{{t,d}}(\\mathbf X_t)$ on validation sequences $\\mathcal T_{{\\mathrm{{val}}}}$</div>
      </div>
      <div class="kpi">
        <div class="val">{audit_sum['mean_db']:+.4f} PCC</div>
        <div class="lbl">Mean $\\Delta\\mathrm{{PCC}}(\\mathbf K_t)$ vs. old $\\bar M_d / E_d$ oracle across all 45 cells (range {audit_sum['min_db']:+.4f} to {audit_sum['max_db']:+.4f})</div>
      </div>
      <div class="kpi">
        <div class="val">r &ge; {min_corr_split:.4f}</div>
        <div class="lbl">Validation vs. test-sequence $\\hat v_d$ correlation across all 75 checkpoints (max $|\\Delta\\pi'_d| = {max_diff_split:.4f}$)</div>
      </div>
      <div class="kpi">
        <div class="val">&lambda;* = 2.0</div>
        <div class="lbl">Unchanged cross-replicate validation NB2 NLL optimum across 1,920 validation genes</div>
      </div>
    </div>

    <section class="card" id="problem">
      <h2>1. Diagnosis: Why Both Raw Count QC and $\\bar M_d / E_d$ Failed</h2>
      <p>
        Before training RiboUnmix, each library's positional distortion variance $v_d$ is unknown, so training must pick an initial
        reference weight vector $\\boldsymbol\\pi \\in \\Delta^{{D-1}}$ (either uniform $\\pi_d = 1/D$ or a count-based QC heuristic).
        Under the Ribo-seq generative process $\\mathbb E[\\bar Y_{{t,d,i}}] = E_d\\,\\bar q_{{t,i}}\\,b_{{t,d,i}}$, both pre-training
        heuristics and the previous $\\bar M_d / E_d$ post-processing formula suffer from fundamental structural flaws:
      </p>
      <div class="grid-2">
        <div class="mini-box">
          <h4>Flaw A: Count QC Confounds Exposure $E_d$ With Retention</h4>
          <p style="margin:0; font-size:0.9rem;">
            Every scalar count summary on library $d$ (median depth $\\bar M_d$, non-zero codon support, cross-replicate correlation)
            depends only on the <em>captured count product</em> $E_d\\langle\\bar{{\\mathbf q}}_t\\odot\\mathbf b_{{t,d}}\\rangle$. Under
            $80\\times$ mixed sequencing depth, a strongly biased <strong>P4</strong> library at $E_d=20$ ($6\\%$ retention, $\\bar M_d=1.21$,
            replicate agreement $0.51$) looks deeper and more reproducible than a clean <strong>P3</strong> library at $E_d=0.25$
            ($50\\%$ retention, $\\bar M_d=0.13$, agreement $0.09$). Without spike-ins, no function of raw counts can separate $E_d$ from $\\langle\\mathbf b_d\\rangle$.
          </p>
        </div>
        <div class="mini-box">
          <h4>Flaw B: $\\bar M_d / E_d$ Was an Oracle <em>and</em> Conflated Retention With Bias</h4>
          <p style="margin:0; font-size:0.9rem;">
            Dividing $\\bar M_d$ by $E_d$ required pre-capture sequencing effort $E_d$—an unobservable simulator parameter on real GEO
            Ribo-seq libraries. Worse still, $\\bar M_d / E_d \\approx \\langle\\bar{{\\mathbf q}}_t\\odot\\mathbf b_{{t,d}}\\rangle$ measures
            <em>mean retention</em>, not <em>positional shape distortion</em> $v_d$: in <code>All-16</code>, <strong>P1</strong> ($5'/3'$ ligation)
            and <strong>P2</strong> (variable digestion) share identical ~25% retention, yet P1 has nearly $3\\times$ higher positional distortion
            variance ($0.37$ vs. $0.13$)! A high-retention biased protocol would actually be <em>up-weighted</em> by $\\bar M_d / E_d$.
          </p>
        </div>
      </div>
    </section>

    <section class="card" id="method">
      <h2>2. Complete Mathematical Derivation of the Two-Step Observable Post-Processing</h2>
      <p>
        Once a single RiboUnmix model has been fitted under any initial gauge $\\boldsymbol\\pi$, its scalar scale head
        $S_{{t,d}} = \\exp(s_\\omega(\\mathbf X_t, d))$ has already absorbed both sequencing exposure $E_d$ and mean retention,
        leaving pure relative positional distortions inside the learned correction branch $\\boldsymbol\\gamma_{{t,d}}(\\mathbf X_t)$.
        Section 6.3 and Appendix E use $(\\mathbf L_t, \\{{\\boldsymbol\\gamma_{{t,d}}\\}})$ to resolve both pre-training $\\boldsymbol\\pi$
        suboptimality and test-gene count fusion <strong>with zero retraining</strong>:
      </p>

      <h3>Step 1a: Exact Likelihood-Preserving Power-Gauge Shift (Main Text Eq. 13, Prop. 1)</h3>
      <p>
        By Proposition 1, dividing positional structure between $\\mathbf L_t$ and $\\boldsymbol\\gamma_{{t,d}}$ is a pure gauge convention.
        Mapping $(\\mathbf L_t, \\boldsymbol\\gamma_{{t,d}})$ from training weights $\\boldsymbol\\pi$ to any new simplex vector
        $\\boldsymbol\\pi' \\in \\Delta^{{D-1}}$ via
      </p>
      <div class="eq-box">
        $$
        c'_{{t,i}} = \\frac{{1}}{{\\tau}}\\log\\sum_{{d=1}}^{{D}}\\pi'_d\\,\\gamma_{{t,d,i}}^{{\\tau}},
        \\qquad
        \\gamma'_{{t,d,i}} = \\gamma_{{t,d,i}}\\,e^{{-c'_{{t,i}}}},
        \\qquad
        \\mathbf L'_t = \\operatorname{{N}}\\bigl(\\mathbf L_t\\odot e^{{\\mathbf c'_t}}\\bigr)
        $$
      </div>
      <p>
        enforces $\\sum_{{d=1}}^D \\pi'_d \\gamma'^{{\\,\\tau}}_{{t,d,i}} = 1$ at every codon while leaving every dataset profile
        $\\mathbf P_{{t,d}} = \\operatorname{{N}}(\\mathbf L'_t\\odot\\boldsymbol\\gamma'_{{t,d}}) = \\operatorname{{N}}(\\mathbf L_t\\odot\\boldsymbol\\gamma_{{t,d}})$
        and the NB2 training likelihood <strong>identically unchanged</strong> (numerically $< 10^{{-12}}$ across all test transcripts).
      </p>

      <h3>Step 1b: Closing Proposition 2 via Double-Centred Validation Variance (Main Text Eq. 14 &amp; Appendix E.1)</h3>
      <p>
        <strong>Proposition 2</strong> proves that under reference weights $\\boldsymbol\\pi'$, RiboUnmix's residual dataset-specific bias
        variance is $\\sum_{{d=1}}^D (\\pi'_d)^2 v_d$, whose unique simplex minimizer by Lagrange multipliers is
        $\\pi'_d \\propto v_d^{{-1}}$. Evaluating $\\boldsymbol\\gamma_{{t,d}}(\\mathbf X_t)$ on coding sequences $\\mathcal T_{{\\mathrm{{val}}}}$,
        we double-centre $\\log\\boldsymbol\\gamma_{{t,d}}$ across codons and libraries:
      </p>
      <div class="eq-box">
        $$
        r_{{t,d,i}} = \\bigl(\\log\\gamma_{{t,d,i}} - \\langle\\log\\boldsymbol\\gamma_{{t,d}}\\rangle\\bigr)
        - \\frac{{1}}{{D}}\\sum_{{e=1}}^{{D}}\\bigl(\\log\\gamma_{{t,e,i}} - \\langle\\log\\boldsymbol\\gamma_{{t,e}}\\rangle\\bigr),
        \\qquad
        \\hat v_d = \\frac{{1}}{{|\\mathcal T_{{\\mathrm{{val}}}}|}}\\sum_{{t\\in\\mathcal T_{{\\mathrm{{val}}}}}}\\bigl\\langle\\mathbf r_{{t,d}}^2\\bigr\\rangle,
        \\qquad
        \\pi'_d = \\frac{{\\hat v_d^{{-1}}}}{{\\sum_{{e=1}}^{{D}}\\hat v_e^{{-1}}}}.
        $$
      </div>
      <p>
        <strong>Exact Appendix E.1 Proofs:</strong> Under $\\log b_{{t,d,i}} - \\langle\\log\\mathbf b_{{t,d}}\\rangle = \\sigma_{{t,i}} + u_{{t,d,i}}$
        and $\\log\\gamma_{{t,d,i}} = g_{{t,d,i}} - c_{{t,i}}$, subtracting the codon mean removes $-\\langle\\mathbf c_t\\rangle$ and subtracting
        the cross-library mean at codon $i$ cancels both $c_{{t,i}} - \\langle\\mathbf c_t\\rangle$ and the shared pan-library bias $\\sigma_{{t,i}}$
        <strong>identically</strong>: $r_{{t,d,i}} = u_{{t,d,i}} - D^{{-1}}\\sum_e u_{{t,e,i}}$ for <em>any</em> training weights $\\boldsymbol\\pi$
        and <em>any</em> $\\tau > 0$ (zero $\\tau^2$ kurtosis shift!). Furthermore, when ultra-sparse libraries carry finite-sample estimation error
        $\\boldsymbol\\varepsilon_{{t,d}}$ of variance $\\sigma^2_{{\\mathrm{{est}},d}}$, taking expectations gives:
      </p>
      <div class="eq-box">
        $$
        \\mathbb E\\bigl[\\langle\\mathbf r_{{t,d}}^2\\rangle\\bigr]
        = \\frac{{n_t - 1}}{{n_t}}\\left[
          \\Bigl(1 - \\frac{{2}}{{D}}\\Bigr)\\bigl(v_d + \\sigma^2_{{\\mathrm{{est}},d}}\\bigr)
          + \\frac{{1}}{{D^2}}\\sum_{{e=1}}^{{D}}\\bigl(v_e + \\sigma^2_{{\\mathrm{{est}},e}}\\bigr)
        \\right].
        $$
      </div>
      <p>
        For small panels ($D=4$), the additive floor $D^{{-2}}\\sum_e(v_e + \\sigma^2_{{\\mathrm{{est}},e}})$ provides natural finite-$D$
        variance shrinkage that prevents single noisy libraries from collapsing $N_{{\\mathrm{{eff}}}}(\\boldsymbol\\pi')$; as $D$ grows ($D=16$),
        $\\hat v_d \\to v_d + \\sigma^2_{{\\mathrm{{est}},d}}$, converging to the exact Proposition-2 minimizer while automatically down-weighting
        noisy $\\hat{{\\boldsymbol\\gamma}}_{{t,d}}$ estimates on ultra-sparse libraries—with <strong>zero free tuning hyperparameters</strong>.
      </p>

      <h3>Step 2: Empirical-Bayes NB2-MAP Count Fusion (Main Text Eq. 15 &amp; Appendix E.2 Eq. 24)</h3>
      <p>
        When noisy counts $\\bar{{\\mathbf Y}}_{{t,d}}$ are observed on a transcript, RiboUnmix estimates a zero-mean log-deviation $\\hat{{\\mathbf z}}_t$
        around $(\\mathbf L'_t, \\boldsymbol\\gamma'_{{t,d}})$ with observed scales $\\bar S_{{t,d}} = \\langle\\bar{{\\mathbf Y}}_{{t,d}}\\rangle$ in four
        clipped simplex-tangent Fisher-scoring updates ($&lt;1\\text{{ ms/gene}}$ on CPU):
      </p>
      <div class="eq-box">
        $$
        r_{{d,i}} = \\frac{{\\mu_{{d,i}} - \\bar Y_{{d,i}}}}{{1 + \\alpha\\mu_{{d,i}}}},
        \\qquad
        g_i = \\frac{{1}}{{D}}\\sum_{{d=1}}^{{D}}\\bigl(r_{{d,i}} - P'_{{d,i}}\\langle\\mathbf r_d\\rangle\\bigr) + \\lambda z_i,
        \\qquad
        F_i = \\frac{{1}}{{D}}\\sum_{{d=1}}^{{D}}\\frac{{\\mu_{{d,i}}}}{{1 + \\alpha\\mu_{{d,i}}}} + \\lambda,
        \\qquad
        \\hat{{\\mathbf K}}_t = \\operatorname{{N}}\\bigl(\\mathbf L'_t\\odot e^{{\\hat{{\\mathbf z}}_t}}\\bigr).
        $$
      </div>
      <p style="margin-bottom:0;">
        Each library is weighted codon-wise by its NB2 Fisher information $\\mu_{{d,i}}/(1+\\alpha\\mu_{{d,i}})$, which vanishes smoothly as
        $\\bar S_{{t,d}} \\to 0$ (exact prior fallback $\\hat{{\\mathbf K}}_t = \\mathbf L'_t$ when all counts are zero) and saturates at
        $1/\\alpha$ at high depth (preventing any single ultra-deep library from monopolizing fusion).
      </p>
    </section>

    <section class="card" id="real-hek293">
      <h2>3. Deploying on Real Uncalibrated Data (e.g., Human HEK293 Where $\\mathbf K_t$ and $E_d$ Are Unknown)</h2>
      <p>
        Suppose you train RiboUnmix on a real multi-laboratory human HEK293 cohort (such as the curated cohort in Appendix I), where
        <strong>true elongation kinetics $\\mathbf K_t$ are completely unobservable</strong>, pre-capture sequencing exposures $E_d$
        are unknown, and an initial weight vector $\\boldsymbol\\pi$ (e.g. uniform $1/D$ or heuristic QC) was chosen before training.
        <strong>Does applying this post-processing move $\\mathbf L_t$ closer to the unseen biological $\\mathbf K_t$?</strong>
      </p>

      <div class="callout teal">
        <strong>Yes — and here is the exact physical mechanism on real HEK293 data:</strong>
        Across independent HEK293 laboratories, intrinsic human codon decoding kinetics are shared across studies, whereas experimental
        artifacts—RNase I vs. MNase cleavage preferences, CircLigase I vs. T4 RNA ligase terminal skews, fragment size-selection windows,
        PCR GC bias, and finite-sample noise in shallow libraries—vary across protocols. Because $S_{{t,d}}$ absorbs each library's total
        read depth and overall capture efficiency, $\\boldsymbol\\gamma_{{t,d}}(\\mathbf X_t)$ captures <em>pure positional shape deviations</em>
        between labs. Computing $\\hat v_d$ on held-out coding sequences directly measures how strongly each lab $d$ distorts profiles
        relative to the cross-lab consensus, so $\\pi'_d = \\hat v_d^{{-1}} / \\sum_e \\hat v_e^{{-1}}$ automatically down-weights
        artifact-heavy protocols and noisy shallow libraries, shrinking $\\sum_d (\\pi'_d)^2 v_d$ (Proposition 2) without ever seeing $\\mathbf K_t$ or $E_d$.
      </div>

      <h3>Which Readout Should You Use on Real HEK293: Step 1 ($\\mathbf L'_t$) vs. Step 2 ($\\hat{{\\mathbf K}}_t$, <code>+post</code>)?</h3>
      <div class="grid-2">
        <div class="mini-box">
          <h4>Dilute &amp; Moderate-Traffic Genes (~85&ndash;90% of Human mRNAs) &rarr; Use Step 1 + Step 2 ($\\hat{{\\mathbf K}}_t$)</h4>
          <p style="margin:0; font-size:0.9rem;">
            Live-cell imaging and calibrated Ribo-seq indicate that most human mRNAs translate in the initiation-limited (dilute/moderate)
            regime where $\\bar{{\\mathbf q}}_t \\approx \\mathbf K_t$. Here, running <strong>Step 1 + Step 2 (<code>+post</code>)</strong>
            gets <em>even closer</em> to unseen $\\mathbf K_t$ than $\\mathbf L'_t$ alone: observed HEK293 counts inject real gene-specific
            pauses (cotranslational folding, SRP targeting, rare epistatic stalls invisible from local sequence) while dividing out each
            lab's learned capture bias $\\boldsymbol\\gamma'_{{t,d}}$.
          </p>
        </div>
        <div class="mini-box">
          <h4>Heavily Queued mRNAs or Unexpressed / Variant Sequences &rarr; Use Step 1 Alone ($\\mathbf L'_t$)</h4>
          <p style="margin:0; font-size:0.9rem;">
            On high-initiation mRNAs with strong downstream bottlenecks, real Ribo-seq footprints sample jammed ribosome density
            $\\bar{{\\mathbf q}}_t \\neq \\mathbf K_t$ (upstream steric pileups). Because RiboUnmix's sequence encoder $f_\\theta(\\mathbf X_t)$
            learns local motif dwell times across thousands of predominantly unqueued transcripts, <strong>Step 1 ($\\mathbf L'_t$)</strong>
            filters out transcript-global traffic jams and stays closer to intrinsic decoding dwell time $\\mathbf K_t$—and works on
            unexpressed genes or coding variants with zero reads!
          </p>
        </div>
      </div>

      <div class="callout amber">
        <strong>Two Critical Real-Data Caveats on HEK293:</strong>
        <ol style="margin:6px 0 0 0; padding-left:20px;">
          <li><strong>Pan-cohort shared bias cannot be removed without calibration (Corollary 1):</strong> Any biochemical capture preference shared identically by <em>every</em> HEK293 protocol in the panel ($\\boldsymbol\\sigma_t$) cancels out of $\\mathbf r_{{t,d}}$ and remains in both $\\mathbf L'_t$ and $\\hat{{\\mathbf K}}_t$.</li>
          <li><strong>Avoid a &ldquo;majority-clones&rdquo; panel (&ldquo;herd effect&rdquo;):</strong> Because $\\hat v_d$ measures variance around the cross-panel mean $D^{{-1}}\\sum_e g_{{t,e,i}}$, Proposition 2 assumes labs do not all share the exact same outlier artifact. If a user assembled <strong>9 clones of one heavily biased protocol</strong> (e.g., 9 identical old cycloheximide + CircLigase-I datasets) alongside <strong>1 modern flash-frozen dataset</strong>, the 9 identical datasets would define the panel mean and make the 1 clean dataset appear to have larger $\\hat v_d$! On real HEK293, always curate a <strong>protocol-diverse multi-laboratory panel</strong> (filtered for basic 3-nt periodicity and CDS framing QC) so protocol-specific artifacts average out rather than reinforce.</li>
        </ol>
      </div>
    </section>

    <section class="card" id="splits">
      <h2>4. How Post-Processing Works Across Validation, Test, and Unseen Sequences</h2>
      <p>
        A crucial architectural advantage of RiboUnmix is that $\\boldsymbol\\pi' = (\\pi'_1, \\dots, \\pi'_D)$ consists of only
        <strong>$D$ fixed panel-level scalars</strong> (one weight per training library $d$, <em>not</em> per transcript), and the
        neural forward pass $(\\mathbf L_t(\\mathbf X_t), \\{{\\boldsymbol\\gamma_{{t,d}}(\\mathbf X_t)\\}}_{{d=1}}^D)$ depends
        <strong>solely on coding sequence $\\mathbf X_t$ and training dataset indices $d \\in \\{{1,\\dots,D\\}}$</strong>. Consequently,
        both post-processing steps apply seamlessly across validation sets, test sets, and brand-new sequences:
      </p>

      <div class="table-wrap">
        <table class="data-table text-table">
          <thead>
            <tr>
              <th style="width:24%;">Target Transcript Split / Regime</th>
              <th style="width:38%;">Step 1: Re-Weighted Sequence Profile $\\mathbf L'_t$ (Eq. 13)</th>
              <th style="width:38%;">Step 2: Count-Fused Profile $\\hat{{\\mathbf K}}_t$ (<code>+post</code>, Eq. 15)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Validation sequences ($\\mathcal T_{{\\mathrm{{val}}}}$)</strong></td>
              <td>Runs forward pass on $\\mathbf X_t$ across $d=1,\\dots,D$ and applies fixed $\\boldsymbol\\pi'$ via Eq. 13. Zero counts required.</td>
              <td>Fuses $(\\mathbf L'_t, \\boldsymbol\\gamma'_{{t,d}})$ with validation counts $\\bar{{\\mathbf Y}}_{{t,d}}$ (used in cross-replicate $\\lambda^*$ tuning without touching test genes).</td>
            </tr>
            <tr>
              <td><strong>Held-out Test sequences ($\\mathcal T_{{\\mathrm{{test}}}}$)</strong></td>
              <td>Applies the exact validation-estimated $\\boldsymbol\\pi'$ to $(\\mathbf L_t(\\mathbf X_t), \\boldsymbol\\gamma_{{t,1:D}}(\\mathbf X_t))$ via Eq. 13. Zero test counts used (Scope A).</td>
              <td>Fuses $(\\mathbf L'_t, \\boldsymbol\\gamma'_{{t,d}})$ with observed test-gene counts $\\bar{{\\mathbf Y}}_{{t,d}}$ across available panel libraries (Scope B).</td>
            </tr>
            <tr>
              <td><strong>Partially observed real genes</strong><br><span class="ci">(e.g. expressed/sequenced in only $k &lt; D$ HEK293 studies)</span></td>
              <td>Works identically: $\\boldsymbol\\gamma_{{t,d}}(\\mathbf X_t)$ is still predicted for all $D$ studies from sequence $\\mathbf X_t$ alone.</td>
              <td>Any study $d$ with zero reads on transcript $t$ has $\\bar S_{{t,d}} = 0 \\implies \\mu_{{d,i}}/(1+\\alpha\\mu_{{d,i}}) = 0$ (zero Fisher weight), fusing cleanly over the $k$ active studies!</td>
            </tr>
            <tr>
              <td><strong>Brand-new unseen sequences / coding variants</strong><br><span class="ci">(zero Ribo-seq reads anywhere)</span></td>
              <td>Works directly out-of-the-box from sequence $\\mathbf X_t$ alone using the fixed panel weights $\\boldsymbol\\pi'$.</td>
              <td>When all $\\bar S_{{t,d}} = 0$, the zero-count short-circuit in <code>solve_scope_b_nb2_map</code> returns $\\hat{{\\mathbf K}}_t = \\mathbf L'_t$ identically.</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3>Split-Invariance of Estimating $\\hat v_d$ and $\\boldsymbol\\pi'$ Itself (Validation vs. Test Coding Sequences)</h3>
      <p>
        Even for estimating the $D$-vector $\\hat v_d$ itself (Eq. 14), <code>compute_observable_inverse_variance_weights</code> uses
        only sequence outputs $\\boldsymbol\\gamma_{{t,d}}(\\mathbf X_t)$ (zero counts). Across all 75 $\\boldsymbol\\gamma$-enabled
        checkpoints in our three benchmark campaigns, computing $\\hat v_d$ on the <strong>1,920 validation sequences</strong> vs.
        computing $\\hat v_d$ on the <strong>1,920 test sequences</strong> produces virtually identical variance vectors and weights
        (we use $\\mathcal T_{{\\mathrm{{val}}}}$ in the paper strictly so test-gene evaluation never inspects test sequences when setting panel-level scalars):
      </p>
      {split_html}
    </section>

    <section class="card" id="article-map">
      <h2>5. Summary of Updates Made to the ICML LaTeX Manuscript</h2>
      <div class="table-wrap">
        <table class="data-table text-table">
          <thead>
            <tr>
              <th style="width:26%;">Manuscript Location</th>
              <th style="width:74%;">Exact Content Updated in <code>ICML_draft/main.pdf</code></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>Main Text Section 6.3</strong><br><code>sections/estimands.tex</code></td>
              <td>Replaced $\\pi'_d \\propto \\bar M_d / E_d$ with the full two-limitation motivation, likelihood-preserving gauge shift (Eq. 13), Proposition-2 double-centred validation inverse-variance weights (Eq. 14), explicit statement that Eq. 13 applies to any validation, test, or unseen variant sequence $\\mathbf X_t$ without measured reads, and Fisher-information interpretation of NB2-MAP count fusion (Eq. 15)—with zero inline result numbers in prose.</td>
            </tr>
            <tr>
              <td><strong>Main Text Sections 7&ndash;10</strong><br><code>results.tex</code>, <code>unbalanced.tex</code>, <code>competitors.tex</code>, <code>conclusion.tex</code></td>
              <td>Updated prose, Main-Text Tables 3, 4 &amp; 6, and Figure 3 to use purely observable inverse-variance post-processing, highlighting in Section 9 that $E_d$-free RiboUnmix (<code>+post</code>) outperforms even oracle exposure-normalized <em>Choros</em>.</td>
            </tr>
            <tr>
              <td><strong>Appendix E.1 &amp; E.2</strong><br><code>appendix/methods/readouts.tex</code></td>
              <td>Added complete proofs of gauge invariance, count-QC mixed-depth inversion, exact $(\\boldsymbol\\pi, \\tau, \\boldsymbol\\sigma_t)$ cancellation ($r_{{t,d,i}} = u_{{t,d,i}} - D^{{-1}}\\sum_e u_{{t,e,i}}$), exact finite-$D$ expectation $\\mathbb E[\\langle\\mathbf r_{{t,d}}^2\\rangle]$, new <strong>Appendix Table 9</strong> (<code>tab:observable_weights_all16</code>), split-stability diagnostics, and updated 8-point cross-replicate validation $\\lambda^* = 2$ curve.</td>
            </tr>
            <tr>
              <td><strong>Appendices A, E.3&ndash;E.5 &amp; F</strong><br><code>notation.tex</code>, <code>readouts.tex</code>, <code>external_competitors.tex</code></td>
              <td>Updated Notation Table 7 with $(\\mathbf r_{{t,d}}, \\hat v_d, \\pi'_d)$ and regenerated all complete 8-method regime-stratified balanced, paired-difference, mixed-depth, replicate-imbalance, and external-competitor tables (Tables 10&ndash;21).</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="card" id="invariance">
      <h2>6. Empirical Verification: 80&times; Depth Invariance of Validation $\\hat v_d$ on All-16</h2>
      <p>
        Across all 16 libraries of the <code>All-16</code> consortium, validation-estimated $\\hat v_d$ cleanly separates
        low-distortion protocols (<strong>P2, P3</strong>: $\\hat v_d \\approx 0.10\\text{{--}}0.16$) from strongly
        distorted protocols (<strong>P1, P4</strong>: $\\hat v_d \\approx 0.31\\text{{--}}0.54$)—including separating P1 from P2
        despite their identical ~25% mean retention—while remaining virtually invariant across an $80\\times$ range of balanced
        exposures ($E \\in \\{{0.25, 2, 20\\}}$), $80\\times$ mixed library depths (<code>1/2/1</code>), and replicate depth imbalance.
      </p>
      {inv_html}
    </section>

    <section class="card" id="main-tables">
      <h2>7. Updated ICML Main-Text Tables (Mean &plusmn; 95% CI, $N=1{{,}}920$ Test Genes)</h2>

      <h3>Updated Main-Text Table 3 — Balanced Benchmark ($\\mathbf K_t$ Recovery Across Read Depths)</h3>
      <p>
        Every single winning highlight and scientific conclusion in Table 3 is preserved identically: observable
        <strong>RU (&pi; QC)+post</strong> is the sole column winner in all 9 columns across
        $E \\in \\{{0.25, 2, 20\\}}$, matching the old simulator-exposure oracle within <code>0.001–0.003</code> PCC.
      </p>
      {t3_html}

      <h3>Updated Main-Text Table 4 — Unbalanced Consortia (Single-Column Summary on All-16)</h3>
      {t4_html}

      <h3>Updated Main-Text Table 6 — Head-to-Head Comparison With External Baselines</h3>
      <p>
        Even when <em>Choros</em> is charitably granted the true simulator exposure $E_d$
        (<em>Choros exposure-norm.</em>), purely observable $E_d$-free <strong>RiboUnmix (+post)</strong> leads
        decisively on variable digestion (<strong>P2</strong>), length/GC/circularization (<strong>P3</strong>),
        sparse consortia (<strong>All-16, E=0.25</strong>), and $80\\times$ mixed depth (<strong>Mix-16</strong>).
      </p>
      {t6_html}
    </section>

    <section class="card" id="lambda">
      <h2>8. Cross-Replicate Validation Tuning of Prior Precision $\\lambda$</h2>
      <p>
        Re-running strictly inductive symmetric cross-replicate NB2 validation tuning on the 1,920 frozen validation
        transcripts under observable $\\boldsymbol\\pi'$ confirms the exact same flat global optimum at
        $\\lambda^* = 2.0$.
      </p>
      {lam_html}
    </section>

    <section class="card" id="audit45">
      <h2>9. Complete 45-Cell Side-by-Side Audit (Observable vs. Old Simulator Oracle)</h2>
      <p>
        Mean per-gene PCC with $\\mathbf K_t$ across all $N=1{{,}}920$ held-out test genes for every panel and
        depth/schedule in the Balanced (15 cells), Mixed-Depth (15 cells), and Replicate-Imbalance (15 cells)
        benchmarks. Across all 45 cells, mean Scope A difference is <strong>{audit_sum['mean_da']:+.4f}</strong>
        and mean Scope B difference is <strong>{audit_sum['mean_db']:+.4f}</strong>.
      </p>
      {audit_html}
    </section>
  </main>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
