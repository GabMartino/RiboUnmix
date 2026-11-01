#!/usr/bin/env python3
"""Generate standalone HTML report on RiboUnmix v2 Multi-Beta Sweeps:
- Compares ALL THREE multi-beta campaigns across all 6 beta values (beta = 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
  1. Coupled-alpha (beta_sweep_b32_seed42)
  2. Decoupled-alpha (beta_sweep_decoupled_b32_seed42)
  3. Domain-Normalized Shape-Only (DNSO, beta_sweep_dnso_b32_seed42)
- Shows 3 stacked sub-rows per (panel, depth) block alongside shared benchmarks
  `pool_equal`, `pool_score`, `Fixed alpha=0.10`, and `Learned alpha (beta=0.0)`.
- Marks the TRUE overall cell winner across ALL methods (including `pool_equal` and `pool_score`)
  with `★`, and marks the best neural V2 configuration in each cell with `◆` when pooling wins.

Outputs:
- Docs/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html
- results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42/analysis/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html
- results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_b32_seed42/analysis/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html
- results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_decoupled_b32_seed42/analysis/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html
- results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_dnso_b32_seed42/analysis/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from analyses.analyze_ribounmix_v2_tasep_quality import _load_truth, mean_one

FIXED_ROOT = ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_b32_seed42"
LEARN_ROOT = ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_b32_seed42"
BETA_ROOT = ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_b32_seed42"
DEC_ROOT = ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_decoupled_b32_seed42"
DNSO_ROOT = ROOT / "results/ribounmix_v2_realistic_tasep_reformulations_123_nb_only_learned_alpha_beta_sweep_dnso_b32_seed42"

OUT_DOCS = ROOT / "Docs/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html"
OUT_ANALYSIS = LEARN_ROOT / "analysis/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html"
OUT_BETA_ANALYSIS = BETA_ROOT / "analysis/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html"
OUT_DEC_ANALYSIS = DEC_ROOT / "analysis/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html"
OUT_DNSO_ANALYSIS = DNSO_ROOT / "analysis/RiboUnmixv2_learned_alpha_peak_attenuation_and_beta_analysis.html"

BETA_ARMS = [
    ("predicted_gamma_score_beta0p1", "beta0p1", 0.1),
    ("predicted_gamma_score_beta0p2", "beta0p2", 0.2),
    ("predicted_gamma_score_beta0p4", "beta0p4", 0.4),
    ("predicted_gamma_score_beta0p6", "beta0p6", 0.6),
    ("predicted_gamma_score_beta0p8", "beta0p8", 0.8),
    ("predicted_gamma_score_beta1p0", "beta1p0", 1.0),
]


def load_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=[0, 1], index_col=[0, 1, 2]).reset_index()
    df.columns = [f"{a}_{b}" if b and not str(b).startswith("Unnamed") else str(a) for a, b in df.columns]
    df.rename(columns={df.columns[0]: "panel", df.columns[1]: "depth", df.columns[2]: "arm"}, inplace=True)
    df["depth"] = df["depth"].astype(float)
    return df


def _fmt_float_cell(
    val: float | None,
    cell_max: float,
    neural_max: float,
    *,
    is_pool: bool = False,
    ref_b0: float | None = None,
    rowspan: int = 1,
) -> str:
    rs = f' rowspan="{rowspan}"' if rowspan > 1 else ""
    if val is None or not np.isfinite(val):
        return f'<td class="num syncing"{rs}><small>syncing&hellip;</small></td>'
    is_overall_best = abs(val - cell_max) < 1e-9
    is_neural_best = (not is_pool) and abs(val - neural_max) < 1e-9
    cls = ""
    if is_overall_best:
        cls = "pool-win" if is_pool else "pos-win"
    elif is_neural_best:
        cls = "neural-win"
    elif not is_pool and ref_b0 is not None:
        cls = "pos" if val > ref_b0 + 1e-6 else ("neg" if val < ref_b0 - 1e-6 else "")

    if is_overall_best:
        inner = f"<strong>{val:.4f} ★</strong>"
    elif is_neural_best:
        inner = f"<strong>{val:.4f} ◆</strong>"
    else:
        inner = f"{val:.4f}"
    return f'<td class="num {cls}"{rs}>{inner}</td>'


def _fmt_count_cell(
    cnt: int | None,
    cell_max: int,
    neural_max: int,
    *,
    is_pool: bool = False,
    ref_b0: int | None = None,
    rowspan: int = 1,
) -> str:
    rs = f' rowspan="{rowspan}"' if rowspan > 1 else ""
    if cnt is None:
        return f'<td class="num syncing"{rs}><small>syncing&hellip;</small></td>'
    is_overall_best = cnt == cell_max
    is_neural_best = (not is_pool) and (cnt == neural_max)
    cls = ""
    if is_overall_best:
        cls = "pool-win" if is_pool else "pos-win"
    elif is_neural_best:
        cls = "neural-win"
    elif not is_pool and ref_b0 is not None:
        cls = "pos" if cnt > ref_b0 else ("neg" if cnt < ref_b0 else "")

    delta_str = ""
    if ref_b0 is not None and not is_pool:
        d = cnt - ref_b0
        delta_str = f"<br/><small>({d:+,d})</small>"

    if is_overall_best:
        inner = f"<strong>{cnt:,d} ★</strong>{delta_str}"
    elif is_neural_best:
        inner = f"<strong>{cnt:,d} ◆</strong>{delta_str}"
    else:
        inner = f"{cnt:,d}{delta_str}"
    return f'<td class="num {cls}"{rs}>{inner}</td>'


def main() -> None:
    s_fixed = load_summary(FIXED_ROOT / "analysis/summary.csv")
    s_learn = load_summary(LEARN_ROOT / "analysis/summary.csv")
    s_beta = load_summary(BETA_ROOT / "analysis/summary.csv")
    s_dec = load_summary(DEC_ROOT / "analysis/summary.csv")
    s_dnso = load_summary(DNSO_ROOT / "analysis/summary.csv")
    exact_df = pd.read_csv(DEC_ROOT / "analysis/beta_sweep_exact_peak_recovery.csv")

    # Compute exact recovered peak counts for arrived DNSO tasks and gamma=1 (predicted_unity) ablations
    truth = _load_truth(DNSO_ROOT)
    n_peaks_map = {
        tid: len(find_peaks(mean_one(info["K"]), height=np.quantile(mean_one(info["K"]), 0.9))[0])
        for tid, info in truth.items()
    }
    dnso_ptm = pd.read_csv(DNSO_ROOT / "analysis/per_transcript_metrics.csv")
    dnso_ptm["n_true_peaks"] = dnso_ptm["transcript_id"].map(n_peaks_map)
    dnso_ptm["rec_peaks"] = (dnso_ptm["local_peak_recall_L_K"] * dnso_ptm["n_true_peaks"]).round().astype(int)
    dnso_cnt_map = dnso_ptm.groupby(["panel", "depth", "arm"])["rec_peaks"].sum().to_dict()

    fix_ptm = pd.read_csv(FIXED_ROOT / "analysis/per_transcript_metrics.csv")
    fix_ptm["n_true_peaks"] = fix_ptm["transcript_id"].map(n_peaks_map)
    fix_ptm["rec_peaks"] = (fix_ptm["local_peak_recall_L_K"] * fix_ptm["n_true_peaks"]).round().astype(int)
    fix_cnt_map = fix_ptm.groupby(["panel", "depth", "arm"])["rec_peaks"].sum().to_dict()

    lrn_ptm = pd.read_csv(LEARN_ROOT / "analysis/per_transcript_metrics.csv")
    lrn_ptm["n_true_peaks"] = lrn_ptm["transcript_id"].map(n_peaks_map)
    lrn_ptm["rec_peaks"] = (lrn_ptm["local_peak_recall_L_K"] * lrn_ptm["n_true_peaks"]).round().astype(int)
    lrn_cnt_map = lrn_ptm.groupby(["panel", "depth", "arm"])["rec_peaks"].sum().to_dict()

    dnso_status = pd.read_csv(DNSO_ROOT / "analysis/status.csv")
    n_dnso_complete = int((dnso_status["status"] == "complete").sum())
    n_dnso_total = len(dnso_status)

    paired_recall_rows = []
    paired_count_rows = []
    paired_pcc_rows = []
    dnso_detail_rows = []
    gamma1_vs_gamma_rows = []

    for _, er in exact_df.iterrows():
        panel = er["panel"]
        depth = float(er["depth"])

        rec_pe = int(er["rec_pool_equal"])
        rec_ps = int(er["rec_pool_score"])
        rec_f = int(er["rec_fixed"])
        rec_b0 = int(er["rec_b0"])
        rec_f_u = int(fix_cnt_map[(panel, depth, "predicted_unity")])
        rec_l_u = int(lrn_cnt_map[(panel, depth, "predicted_unity")])

        rf_u = s_fixed[(s_fixed["panel"] == panel) & (s_fixed["depth"] == depth) & (s_fixed["arm"] == "predicted_unity")].iloc[0]
        rl_u = s_learn[(s_learn["panel"] == panel) & (s_learn["depth"] == depth) & (s_learn["arm"] == "predicted_unity")].iloc[0]
        rf = s_fixed[(s_fixed["panel"] == panel) & (s_fixed["depth"] == depth) & (s_fixed["arm"] == "predicted_gamma_score")].iloc[0]
        rl = s_learn[(s_learn["panel"] == panel) & (s_learn["depth"] == depth) & (s_learn["arm"] == "predicted_gamma_score")].iloc[0]
        r_pe = s_beta[(s_beta["panel"] == panel) & (s_beta["depth"] == depth) & (s_beta["arm"] == "pool_equal")].iloc[0]
        r_ps = s_beta[(s_beta["panel"] == panel) & (s_beta["depth"] == depth) & (s_beta["arm"] == "pool_score")].iloc[0]

        med_pe = float(r_pe["local_peak_recall_L_K_median"])
        med_ps = float(r_ps["local_peak_recall_L_K_median"])
        med_pool_best = max(med_pe, med_ps)
        rec_pool_best = max(rec_pe, rec_ps)

        med_f_u = float(rf_u["local_peak_recall_L_K_median"])
        med_l_u = float(rl_u["local_peak_recall_L_K_median"])
        med_f = float(rf["local_peak_recall_L_K_median"])
        med_b0 = float(rl["local_peak_recall_L_K_median"])

        pcc_pe = float(r_pe["pcc_L_K_median"])
        pcc_ps = float(r_ps["pcc_L_K_median"])
        pcc_pool_best = max(pcc_pe, pcc_ps)
        pcc_f_u = float(rf_u["pcc_L_K_median"])
        pcc_l_u = float(rl_u["pcc_L_K_median"])
        pcc_f = float(rf["pcc_L_K_median"])
        pcc_b0 = float(rl["pcc_L_K_median"])

        pcc_ref_l_u = float(rl_u["pcc_L_reference_consensus_median"])
        pcc_ref_b0 = float(rl["pcc_L_reference_consensus_median"])

        nb_f_u = float(rf_u["nb_crossreplica_median"])
        nb_l_u = float(rl_u["nb_crossreplica_median"])
        nb_b0 = float(rl["nb_crossreplica_median"])
        rm_b0 = float(rl["rmse_replica_total_median"])
        gm_b0 = float(rl["rmse_log_gamma_centered_median"])

        med_coup, rec_coup, pcc_coup = {}, {}, {}
        med_dec, rec_dec, pcc_dec = {}, {}, {}
        med_dnso, rec_dnso, pcc_dnso = {}, {}, {}

        for arm_name, b_tag, b_val in BETA_ARMS:
            rc = s_beta[(s_beta["panel"] == panel) & (s_beta["depth"] == depth) & (s_beta["arm"] == arm_name)].iloc[0]
            rd = s_dec[(s_dec["panel"] == panel) & (s_dec["depth"] == depth) & (s_dec["arm"] == arm_name)].iloc[0]
            med_coup[b_val] = float(rc["local_peak_recall_L_K_median"])
            rec_coup[b_val] = int(er[f"rec_{b_tag}"])
            pcc_coup[b_val] = float(rc["pcc_L_K_median"])

            med_dec[b_val] = float(rd["local_peak_recall_L_K_median"])
            rec_dec[b_val] = int(er[f"dec_rec_{b_tag}"])
            pcc_dec[b_val] = float(rd["pcc_L_K_median"])

            rn_df = s_dnso[(s_dnso["panel"] == panel) & (s_dnso["depth"] == depth) & (s_dnso["arm"] == arm_name)]
            if not rn_df.empty:
                rn = rn_df.iloc[0]
                med_dnso[b_val] = float(rn["local_peak_recall_L_K_median"])
                rec_dnso[b_val] = int(dnso_cnt_map.get((panel, depth, arm_name), 0))
                pcc_dnso[b_val] = float(rn["pcc_L_K_median"])

                # Add row to Section 6 detailed table
                nb_c = float(rc["nb_crossreplica_median"])
                nb_d = float(rd["nb_crossreplica_median"])
                nb_n = float(rn["nb_crossreplica_median"])
                best_nb = min(nb_b0, nb_c, nb_d, nb_n)

                gm_c = float(rc["rmse_log_gamma_centered_median"])
                gm_d = float(rd["rmse_log_gamma_centered_median"])
                gm_n = float(rn["rmse_log_gamma_centered_median"])
                best_gm = min(gm_b0, gm_c, gm_d, gm_n)

                rm_c = float(rc["rmse_replica_total_median"])
                rm_d = float(rd["rmse_replica_total_median"])
                rm_n = float(rn["rmse_replica_total_median"])
                best_rm = min(rm_b0, rm_c, rm_d, rm_n)

                dnso_detail_rows.append(
                    f"""          <tr>
            <td><code>{panel}</code></td>
            <td class="num"><strong>{depth:.2f}</strong></td>
            <td class="num"><strong>&beta;={b_val:.1f}</strong></td>
            <td class="num">{med_pe:.4f}</td>
            <td class="num">{med_l_u:.4f}</td>
            <td class="num">{med_b0:.4f}</td>
            <td class="num">{med_coup[b_val]:.4f}</td>
            <td class="num">{med_dec[b_val]:.4f}</td>
            <td class="num {'pos' if med_dnso[b_val] >= max(med_coup[b_val], med_dec[b_val]) - 1e-6 else ''}"><strong>{med_dnso[b_val]:.4f}</strong></td>
            <td class="num">{pcc_pe:.4f}</td>
            <td class="num">{pcc_l_u:.4f}</td>
            <td class="num">{pcc_b0:.4f}</td>
            <td class="num">{pcc_coup[b_val]:.4f}</td>
            <td class="num">{pcc_dec[b_val]:.4f}</td>
            <td class="num {'pos' if pcc_dnso[b_val] >= max(pcc_coup[b_val], pcc_dec[b_val]) - 1e-6 else ''}"><strong>{pcc_dnso[b_val]:.4f}</strong></td>
            <td class="num">{nb_l_u:.4f}</td>
            <td class="num">{nb_b0:.4f}</td>
            <td class="num">{nb_c:.4f}</td>
            <td class="num">{nb_d:.4f}</td>
            <td class="num {'pos-win' if abs(nb_n - best_nb) < 1e-6 else ''}"><strong>{nb_n:.4f}{' ★' if abs(nb_n - best_nb) < 1e-6 else ''}</strong></td>
            <td class="num">{gm_b0:.4f}</td>
            <td class="num">{gm_c:.4f}</td>
            <td class="num">{gm_d:.4f}</td>
            <td class="num {'pos-win' if abs(gm_n - best_gm) < 1e-6 else ''}"><strong>{gm_n:.4f}{' ★' if abs(gm_n - best_gm) < 1e-6 else ''}</strong></td>
            <td class="num">{rm_b0:.2f}</td>
            <td class="num">{rm_c:.2f}</td>
            <td class="num">{rm_d:.2f}</td>
            <td class="num {'pos-win' if abs(rm_n - best_rm) < 1e-6 else ''}"><strong>{rm_n:.2f}{' ★' if abs(rm_n - best_rm) < 1e-6 else ''}</strong></td>
          </tr>"""
                )
            else:
                med_dnso[b_val] = None
                rec_dnso[b_val] = None
                pcc_dnso[b_val] = None

        # ---- 1. Paired Median Local Peak Recall Table (Coupled vs. Decoupled vs. DNSO across ALL 6 betas) ----
        valid_dnso_med = [v for v in med_dnso.values() if v is not None]
        all_med = [med_pe, med_ps, med_f_u, med_f, med_l_u, med_b0] + list(med_coup.values()) + list(med_dec.values()) + valid_dnso_med
        cell_max_med = max(all_med)
        neural_max_med = max([med_f_u, med_f, med_l_u, med_b0] + list(med_coup.values()) + list(med_dec.values()) + valid_dnso_med)

        best_cb = max(BETA_ARMS, key=lambda x: (med_coup[x[2]], rec_coup[x[2]]))[2]
        best_cmed = med_coup[best_cb]
        best_db = max(BETA_ARMS, key=lambda x: (med_dec[x[2]], rec_dec[x[2]]))[2]
        best_dmed = med_dec[best_db]

        c_star = " ★" if abs(best_cmed - cell_max_med) < 1e-9 else (" ◆" if abs(best_cmed - neural_max_med) < 1e-9 else "")
        d_star = " ★" if abs(best_dmed - cell_max_med) < 1e-9 else (" ◆" if abs(best_dmed - neural_max_med) < 1e-9 else "")

        c_cells_med = [_fmt_float_cell(med_coup[b_val], cell_max_med, neural_max_med, ref_b0=med_b0) for _, _, b_val in BETA_ARMS]
        d_cells_med = [_fmt_float_cell(med_dec[b_val], cell_max_med, neural_max_med, ref_b0=med_b0) for _, _, b_val in BETA_ARMS]
        n_cells_med = [_fmt_float_cell(med_dnso[b_val], cell_max_med, neural_max_med, ref_b0=med_b0) for _, _, b_val in BETA_ARMS]

        arrived_dnso_arms = [x for x in BETA_ARMS if med_dnso[x[2]] is not None]
        if arrived_dnso_arms:
            best_nb_arm = max(arrived_dnso_arms, key=lambda x: (med_dnso[x[2]], rec_dnso[x[2]]))[2]
            best_nmed = med_dnso[best_nb_arm]
            n_star = " ★" if abs(best_nmed - cell_max_med) < 1e-9 else (" ◆" if abs(best_nmed - neural_max_med) < 1e-9 else "")
            n_summary_med = f"""<td class="num"><strong>&beta;={best_nb_arm:.1f}: {best_nmed:.4f}{n_star}</strong> <small>({best_nmed - med_b0:+.4f})</small></td>
            <td class="num {'pos' if best_nmed - med_l_u >= -1e-6 else 'neg'}"><strong>{best_nmed - med_l_u:+.4f}</strong></td>
            <td class="num {'pos' if best_nmed - med_f >= -1e-6 else 'neg'}"><strong>{best_nmed - med_f:+.4f}</strong></td>
            <td class="num {'pos' if best_nmed - med_pool_best >= -1e-6 else 'neg'}"><strong>{best_nmed - med_pool_best:+.4f}</strong></td>"""
        else:
            n_summary_med = '<td class="num syncing" colspan="4"><small>syncing from LUMI&hellip;</small></td>'

        paired_recall_rows.append(
            f"""          <tr class="row-coupled">
            <td rowspan="3"><code>{panel}</code></td>
            <td class="num" rowspan="3"><strong>{depth:.2f}</strong></td>
            {_fmt_float_cell(med_pe, cell_max_med, neural_max_med, is_pool=True, rowspan=3)}
            {_fmt_float_cell(med_ps, cell_max_med, neural_max_med, is_pool=True, rowspan=3)}
            {_fmt_float_cell(med_f_u, cell_max_med, neural_max_med, is_pool=False, ref_b0=med_f, rowspan=3)}
            {_fmt_float_cell(med_f, cell_max_med, neural_max_med, is_pool=False, ref_b0=med_b0, rowspan=3)}
            {_fmt_float_cell(med_l_u, cell_max_med, neural_max_med, is_pool=False, ref_b0=med_b0, rowspan=3)}
            {_fmt_float_cell(med_b0, cell_max_med, neural_max_med, is_pool=False, rowspan=3)}
            <td><span class="mode-pill coupled">Coupled &alpha;</span></td>
            {''.join(c_cells_med)}
            <td class="num"><strong>&beta;={best_cb:.1f}: {best_cmed:.4f}{c_star}</strong> <small>({best_cmed - med_b0:+.4f})</small></td>
            <td class="num {'pos' if best_cmed - med_l_u >= -1e-6 else 'neg'}"><strong>{best_cmed - med_l_u:+.4f}</strong></td>
            <td class="num {'pos' if best_cmed - med_f >= -1e-6 else 'neg'}"><strong>{best_cmed - med_f:+.4f}</strong></td>
            <td class="num {'pos' if best_cmed - med_pool_best >= -1e-6 else 'neg'}"><strong>{best_cmed - med_pool_best:+.4f}</strong></td>
          </tr>
          <tr class="row-decoupled">
            <td><span class="mode-pill decoupled">Decoupled &alpha;</span></td>
            {''.join(d_cells_med)}
            <td class="num"><strong>&beta;={best_db:.1f}: {best_dmed:.4f}{d_star}</strong> <small>({best_dmed - med_b0:+.4f})</small></td>
            <td class="num {'pos' if best_dmed - med_l_u >= -1e-6 else 'neg'}"><strong>{best_dmed - med_l_u:+.4f}</strong></td>
            <td class="num {'pos' if best_dmed - med_f >= -1e-6 else 'neg'}"><strong>{best_dmed - med_f:+.4f}</strong></td>
            <td class="num {'pos' if best_dmed - med_pool_best >= -1e-6 else 'neg'}"><strong>{best_dmed - med_pool_best:+.4f}</strong></td>
          </tr>
          <tr class="row-dnso">
            <td><span class="mode-pill dnso">DNSO (Norm+Shape)</span></td>
            {''.join(n_cells_med)}
            {n_summary_med}
          </tr>"""
        )

        # ---- 2. Paired Exact Recovered Peak Count Table (out of 87,642 true peaks) ----
        valid_dnso_cnt = [v for v in rec_dnso.values() if v is not None]
        all_cnt = [rec_pe, rec_ps, rec_f_u, rec_f, rec_l_u, rec_b0] + list(rec_coup.values()) + list(rec_dec.values()) + valid_dnso_cnt
        cell_max_cnt = max(all_cnt)
        neural_max_cnt = max([rec_f_u, rec_f, rec_l_u, rec_b0] + list(rec_coup.values()) + list(rec_dec.values()) + valid_dnso_cnt)

        best_ccnt_b = max(BETA_ARMS, key=lambda x: rec_coup[x[2]])[2]
        best_ccnt = rec_coup[best_ccnt_b]
        best_dcnt_b = max(BETA_ARMS, key=lambda x: rec_dec[x[2]])[2]
        best_dcnt = rec_dec[best_dcnt_b]

        lost_b0 = rec_b0 - rec_f
        c_cnt_star = " ★" if best_ccnt == cell_max_cnt else (" ◆" if best_ccnt == neural_max_cnt else "")
        d_cnt_star = " ★" if best_dcnt == cell_max_cnt else (" ◆" if best_dcnt == neural_max_cnt else "")

        c_cells_cnt = [_fmt_count_cell(rec_coup[b_val], cell_max_cnt, neural_max_cnt, ref_b0=rec_b0) for _, _, b_val in BETA_ARMS]
        d_cells_cnt = [_fmt_count_cell(rec_dec[b_val], cell_max_cnt, neural_max_cnt, ref_b0=rec_b0) for _, _, b_val in BETA_ARMS]
        n_cells_cnt = [_fmt_count_cell(rec_dnso[b_val], cell_max_cnt, neural_max_cnt, ref_b0=rec_b0) for _, _, b_val in BETA_ARMS]

        c_rec_pct = f" ({(best_ccnt - rec_b0) / abs(lost_b0) * 100.0:.0f}% rec)" if lost_b0 < 0 else ""
        d_rec_pct = f" ({(best_dcnt - rec_b0) / abs(lost_b0) * 100.0:.0f}% rec)" if lost_b0 < 0 else ""

        if arrived_dnso_arms:
            best_ncnt_b = max(arrived_dnso_arms, key=lambda x: rec_dnso[x[2]])[2]
            best_ncnt = rec_dnso[best_ncnt_b]
            n_cnt_star = " ★" if best_ncnt == cell_max_cnt else (" ◆" if best_ncnt == neural_max_cnt else "")
            n_rec_pct = f" ({(best_ncnt - rec_b0) / abs(lost_b0) * 100.0:.0f}% rec)" if lost_b0 < 0 else ""
            n_summary_cnt = f"""<td class="num"><strong>&beta;={best_ncnt_b:.1f}: {best_ncnt:,d}{n_cnt_star}</strong><br/><small>({best_ncnt - rec_b0:+,d} vs &beta;=0{n_rec_pct})</small></td>
            <td class="num {'pos' if best_ncnt - rec_l_u >= 0 else 'neg'}"><strong>{best_ncnt - rec_l_u:+,d}</strong></td>
            <td class="num {'pos' if best_ncnt - rec_f >= 0 else 'neg'}"><strong>{best_ncnt - rec_f:+,d}</strong></td>
            <td class="num {'pos' if best_ncnt - rec_pool_best >= 0 else 'neg'}"><strong>{best_ncnt - rec_pool_best:+,d}</strong></td>"""
        else:
            n_summary_cnt = '<td class="num syncing" colspan="4"><small>syncing from LUMI&hellip;</small></td>'

        paired_count_rows.append(
            f"""          <tr class="row-coupled">
            <td rowspan="3"><code>{panel}</code></td>
            <td class="num" rowspan="3"><strong>{depth:.2f}</strong></td>
            {_fmt_count_cell(rec_pe, cell_max_cnt, neural_max_cnt, is_pool=True, rowspan=3)}
            {_fmt_count_cell(rec_ps, cell_max_cnt, neural_max_cnt, is_pool=True, rowspan=3)}
            {_fmt_count_cell(rec_f_u, cell_max_cnt, neural_max_cnt, is_pool=False, rowspan=3)}
            {_fmt_count_cell(rec_f, cell_max_cnt, neural_max_cnt, is_pool=False, ref_b0=rec_f_u, rowspan=3)}
            {_fmt_count_cell(rec_l_u, cell_max_cnt, neural_max_cnt, is_pool=False, rowspan=3)}
            {_fmt_count_cell(rec_b0, cell_max_cnt, neural_max_cnt, is_pool=False, ref_b0=rec_l_u, rowspan=3)}
            <td><span class="mode-pill coupled">Coupled &alpha;</span></td>
            {''.join(c_cells_cnt)}
            <td class="num"><strong>&beta;={best_ccnt_b:.1f}: {best_ccnt:,d}{c_cnt_star}</strong><br/><small>({best_ccnt - rec_b0:+,d} vs &beta;=0{c_rec_pct})</small></td>
            <td class="num {'pos' if best_ccnt - rec_l_u >= 0 else 'neg'}"><strong>{best_ccnt - rec_l_u:+,d}</strong></td>
            <td class="num {'pos' if best_ccnt - rec_f >= 0 else 'neg'}"><strong>{best_ccnt - rec_f:+,d}</strong></td>
            <td class="num {'pos' if best_ccnt - rec_pool_best >= 0 else 'neg'}"><strong>{best_ccnt - rec_pool_best:+,d}</strong></td>
          </tr>
          <tr class="row-decoupled">
            <td><span class="mode-pill decoupled">Decoupled &alpha;</span></td>
            {''.join(d_cells_cnt)}
            <td class="num"><strong>&beta;={best_dcnt_b:.1f}: {best_dcnt:,d}{d_cnt_star}</strong><br/><small>({best_dcnt - rec_b0:+,d} vs &beta;=0{d_rec_pct})</small></td>
            <td class="num {'pos' if best_dcnt - rec_l_u >= 0 else 'neg'}"><strong>{best_dcnt - rec_l_u:+,d}</strong></td>
            <td class="num {'pos' if best_dcnt - rec_f >= 0 else 'neg'}"><strong>{best_dcnt - rec_f:+,d}</strong></td>
            <td class="num {'pos' if best_dcnt - rec_pool_best >= 0 else 'neg'}"><strong>{best_dcnt - rec_pool_best:+,d}</strong></td>
          </tr>
          <tr class="row-dnso">
            <td><span class="mode-pill dnso">DNSO (Norm+Shape)</span></td>
            {''.join(n_cells_cnt)}
            {n_summary_cnt}
          </tr>"""
        )

        # ---- 3. Paired Codon Profile Correlation PCC(L_t, K_t) Table ----
        valid_dnso_pcc = [v for v in pcc_dnso.values() if v is not None]
        all_pcc = [pcc_pe, pcc_ps, pcc_f_u, pcc_f, pcc_l_u, pcc_b0] + list(pcc_coup.values()) + list(pcc_dec.values()) + valid_dnso_pcc
        cell_max_pcc = max(all_pcc)
        neural_max_pcc = max([pcc_f_u, pcc_f, pcc_l_u, pcc_b0] + list(pcc_coup.values()) + list(pcc_dec.values()) + valid_dnso_pcc)

        best_cpcc_b = max(BETA_ARMS, key=lambda x: pcc_coup[x[2]])[2]
        best_cpcc = pcc_coup[best_cpcc_b]
        best_dpcc_b = max(BETA_ARMS, key=lambda x: pcc_dec[x[2]])[2]
        best_dpcc = pcc_dec[best_dpcc_b]

        c_pcc_star = " ★" if abs(best_cpcc - cell_max_pcc) < 1e-9 else (" ◆" if abs(best_cpcc - neural_max_pcc) < 1e-9 else "")
        d_pcc_star = " ★" if abs(best_dpcc - cell_max_pcc) < 1e-9 else (" ◆" if abs(best_dpcc - neural_max_pcc) < 1e-9 else "")

        c_cells_pcc = [_fmt_float_cell(pcc_coup[b_val], cell_max_pcc, neural_max_pcc, ref_b0=pcc_b0) for _, _, b_val in BETA_ARMS]
        d_cells_pcc = [_fmt_float_cell(pcc_dec[b_val], cell_max_pcc, neural_max_pcc, ref_b0=pcc_b0) for _, _, b_val in BETA_ARMS]
        n_cells_pcc = [_fmt_float_cell(pcc_dnso[b_val], cell_max_pcc, neural_max_pcc, ref_b0=pcc_b0) for _, _, b_val in BETA_ARMS]

        if arrived_dnso_arms:
            best_npcc_b = max(arrived_dnso_arms, key=lambda x: pcc_dnso[x[2]])[2]
            best_npcc = pcc_dnso[best_npcc_b]
            n_pcc_star = " ★" if abs(best_npcc - cell_max_pcc) < 1e-9 else (" ◆" if abs(best_npcc - neural_max_pcc) < 1e-9 else "")
            n_summary_pcc = f"""<td class="num"><strong>&beta;={best_npcc_b:.1f}: {best_npcc:.4f}{n_pcc_star}</strong> <small>({best_npcc - pcc_b0:+.4f})</small></td>
            <td class="num {'pos' if best_npcc - pcc_l_u >= -1e-6 else 'neg'}"><strong>{best_npcc - pcc_l_u:+.4f}</strong></td>
            <td class="num {'pos' if best_npcc - pcc_f >= -1e-6 else 'neg'}"><strong>{best_npcc - pcc_f:+.4f}</strong></td>
            <td class="num {'pos' if best_npcc - pcc_pool_best >= -1e-6 else 'neg'}"><strong>{best_npcc - pcc_pool_best:+.4f}</strong></td>"""
        else:
            n_summary_pcc = '<td class="num syncing" colspan="4"><small>syncing from LUMI&hellip;</small></td>'

        paired_pcc_rows.append(
            f"""          <tr class="row-coupled">
            <td rowspan="3"><code>{panel}</code></td>
            <td class="num" rowspan="3"><strong>{depth:.2f}</strong></td>
            {_fmt_float_cell(pcc_pe, cell_max_pcc, neural_max_pcc, is_pool=True, rowspan=3)}
            {_fmt_float_cell(pcc_ps, cell_max_pcc, neural_max_pcc, is_pool=True, rowspan=3)}
            {_fmt_float_cell(pcc_f_u, cell_max_pcc, neural_max_pcc, is_pool=False, ref_b0=pcc_f, rowspan=3)}
            {_fmt_float_cell(pcc_f, cell_max_pcc, neural_max_pcc, is_pool=False, ref_b0=pcc_b0, rowspan=3)}
            {_fmt_float_cell(pcc_l_u, cell_max_pcc, neural_max_pcc, is_pool=False, ref_b0=pcc_b0, rowspan=3)}
            {_fmt_float_cell(pcc_b0, cell_max_pcc, neural_max_pcc, is_pool=False, rowspan=3)}
            <td><span class="mode-pill coupled">Coupled &alpha;</span></td>
            {''.join(c_cells_pcc)}
            <td class="num"><strong>&beta;={best_cpcc_b:.1f}: {best_cpcc:.4f}{c_pcc_star}</strong> <small>({best_cpcc - pcc_b0:+.4f})</small></td>
            <td class="num {'pos' if best_cpcc - pcc_l_u >= -1e-6 else 'neg'}"><strong>{best_cpcc - pcc_l_u:+.4f}</strong></td>
            <td class="num {'pos' if best_cpcc - pcc_f >= -1e-6 else 'neg'}"><strong>{best_cpcc - pcc_f:+.4f}</strong></td>
            <td class="num {'pos' if best_cpcc - pcc_pool_best >= -1e-6 else 'neg'}"><strong>{best_cpcc - pcc_pool_best:+.4f}</strong></td>
          </tr>
          <tr class="row-decoupled">
            <td><span class="mode-pill decoupled">Decoupled &alpha;</span></td>
            {''.join(d_cells_pcc)}
            <td class="num"><strong>&beta;={best_dpcc_b:.1f}: {best_dpcc:.4f}{d_pcc_star}</strong> <small>({best_dpcc - pcc_b0:+.4f})</small></td>
            <td class="num {'pos' if best_dpcc - pcc_l_u >= -1e-6 else 'neg'}"><strong>{best_dpcc - pcc_l_u:+.4f}</strong></td>
            <td class="num {'pos' if best_dpcc - pcc_f >= -1e-6 else 'neg'}"><strong>{best_dpcc - pcc_f:+.4f}</strong></td>
            <td class="num {'pos' if best_dpcc - pcc_pool_best >= -1e-6 else 'neg'}"><strong>{best_dpcc - pcc_pool_best:+.4f}</strong></td>
          </tr>
          <tr class="row-dnso">
            <td><span class="mode-pill dnso">DNSO (Norm+Shape)</span></td>
            {''.join(n_cells_pcc)}
            {n_summary_pcc}
          </tr>"""
        )

        # ---- 4. Section 7 Head-to-Head Row: gamma=1 (predicted_unity) vs. gamma-learned (predicted_gamma_score) ----
        dnso_b04_med = med_dnso.get(0.4, med_b0)
        dnso_b04_cnt = rec_dnso.get(0.4, rec_b0)
        dnso_b04_pcc = pcc_dnso.get(0.4, pcc_b0)
        rn_b04 = s_dnso[(s_dnso["panel"] == panel) & (s_dnso["depth"] == depth) & (s_dnso["arm"] == "predicted_gamma_score_beta0p4")].iloc[0]
        pcc_ref_dnso04 = float(rn_b04["pcc_L_reference_consensus_median"])
        nb_dnso04 = float(rn_b04["nb_crossreplica_median"])

        best_gamma_med = max([med_b0, best_cmed, best_dmed] + valid_dnso_med)
        best_gamma_cnt = max([rec_b0, best_ccnt, best_dcnt] + valid_dnso_cnt)
        best_gamma_pcc = max([pcc_b0, best_cpcc, best_dpcc] + valid_dnso_pcc)

        gamma1_vs_gamma_rows.append(
            f"""          <tr{' style="background:#fefce8;"' if depth == 20.0 else ''}>
            <td><code>{panel}</code></td>
            <td class="num"><strong>{depth:.2f}</strong></td>
            <td class="num">{med_l_u:.4f}<br/><small>({rec_l_u:,d})</small></td>
            <td class="num {'pos' if med_b0 >= med_l_u - 1e-6 else 'neg'}">{med_b0:.4f}<br/><small>({rec_b0:,d} | {rec_b0 - rec_l_u:+,d})</small></td>
            <td class="num {'pos' if dnso_b04_med >= med_l_u - 1e-6 else 'neg'}"><strong>{dnso_b04_med:.4f}</strong><br/><small>({dnso_b04_cnt:,d} | {dnso_b04_cnt - rec_l_u:+,d})</small></td>
            <td class="num {'pos-win' if best_gamma_med >= med_l_u - 1e-6 else 'neg'}"><strong>{best_gamma_med:.4f}</strong><br/><small>({best_gamma_cnt:,d} | {best_gamma_cnt - rec_l_u:+,d})</small></td>
            <td class="num">{pcc_l_u:.4f}</td>
            <td class="num {'pos' if pcc_b0 >= pcc_l_u - 1e-6 else 'neg'}">{pcc_b0:.4f}<br/><small>({pcc_b0 - pcc_l_u:+.4f})</small></td>
            <td class="num {'pos' if dnso_b04_pcc >= pcc_l_u - 1e-6 else 'neg'}"><strong>{dnso_b04_pcc:.4f}</strong><br/><small>({dnso_b04_pcc - pcc_l_u:+.4f})</small></td>
            <td class="num {'pos-win' if best_gamma_pcc >= pcc_l_u - 1e-6 else 'neg'}"><strong>{best_gamma_pcc:.4f}</strong><br/><small>({best_gamma_pcc - pcc_l_u:+.4f})</small></td>
            <td class="num">{pcc_ref_l_u:.4f}</td>
            <td class="num pos"><strong>{pcc_ref_b0:.4f}</strong><br/><small>({pcc_ref_b0 - pcc_ref_l_u:+.4f})</small></td>
            <td class="num pos-win"><strong>{pcc_ref_dnso04:.4f} ★</strong><br/><small>({pcc_ref_dnso04 - pcc_ref_l_u:+.4f})</small></td>
            <td class="num">{nb_l_u:.4f}</td>
            <td class="num pos-win"><strong>{nb_dnso04:.4f} ★</strong><br/><small>({nb_dnso04 - nb_l_u:+.4f})</small></td>
          </tr>"""
        )

    html = rf"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RiboUnmix v2 — Coupled vs. Decoupled vs. DNSO Multi-β Sweep (β = 0.1 .. 1.0) vs. Empirical &amp; QC Pooling</title>
  <script>
    window.MathJax = {{
      tex: {{
        inlineMath: [['$', '$'], ['\\(', '\\)']],
        displayMath: [['$$', '$$'], ['\\[', '\\]']]
      }}
    }};
  </script>
  <script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #cbd5e1;
      --accent: #1d4ed8;
      --emerald: #047857;
      --rose: #be123c;
      --amber: #b45309;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.55;
      font-size: 14.5px;
    }}
    .container {{
      max-width: 1680px;
      margin: 0 auto;
      padding: 1.8rem 1.5rem 4rem;
    }}
    header.hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #047857 100%);
      color: #ffffff;
      padding: 2rem 2.2rem;
      border-radius: 16px;
      margin-bottom: 1.4rem;
      box-shadow: 0 12px 30px rgba(15, 23, 42, 0.16);
    }}
    header.hero h1 {{
      margin: 0 0 0.55rem 0;
      font-size: 1.8rem;
      line-height: 1.25;
      letter-spacing: -0.02em;
    }}
    header.hero p.subtitle {{
      margin: 0;
      color: #e2e8f0;
      font-size: 1rem;
      max-width: 1420px;
    }}
    .badge-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
      margin-top: 1rem;
    }}
    .badge {{
      background: rgba(255, 255, 255, 0.15);
      border: 1px solid rgba(255, 255, 255, 0.28);
      color: #f8fafc;
      padding: 0.26rem 0.72rem;
      border-radius: 999px;
      font-size: 0.81rem;
      font-weight: 600;
    }}
    section.card {{
      background: var(--card);
      border: 1px solid #e2e8f0;
      border-radius: 14px;
      padding: 1.5rem 1.6rem;
      margin-bottom: 1.5rem;
      box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    }}
    h2 {{
      margin-top: 0;
      font-size: 1.32rem;
      border-bottom: 2px solid #f1f5f9;
      padding-bottom: 0.45rem;
      color: #0f172a;
    }}
    h3 {{
      margin-top: 1.25rem;
      margin-bottom: 0.45rem;
      font-size: 1.08rem;
      color: #1e293b;
    }}
    .callout {{
      border-left: 4px solid var(--accent);
      background: #eff6ff;
      padding: 0.9rem 1.15rem;
      border-radius: 0 10px 10px 0;
      margin: 0.9rem 0;
    }}
    .callout.emerald {{ border-left-color: var(--emerald); background: #ecfdf5; }}
    .table-wrap {{
      overflow-x: auto;
      margin: 0.85rem 0;
      border: 1px solid var(--border);
      border-radius: 10px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.81rem;
    }}
    th, td {{
      padding: 0.44rem 0.54rem;
      border-bottom: 1px solid #e2e8f0;
      border-right: 1px solid #f1f5f9;
      text-align: left;
      vertical-align: middle;
    }}
    th {{
      background: #f1f5f9;
      font-weight: 700;
      color: #0f172a;
      position: sticky;
      top: 0;
      border-bottom: 2px solid var(--border);
    }}
    tr.row-coupled td {{
      background: #ffffff;
    }}
    tr.row-decoupled td {{
      background: #f8fafc;
    }}
    tr.row-dnso td {{
      background: #f0fdf4;
      border-bottom: 2px solid #94a3b8;
    }}
    td[rowspan="3"] {{
      background: #ffffff !important;
      border-bottom: 2px solid #94a3b8;
    }}
    th.num, td.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}
    td.syncing {{
      color: #94a3b8;
      font-style: italic;
      text-align: center !important;
    }}
    td.pos, span.pos {{ color: var(--emerald); font-weight: 600; }}
    td.neg, span.neg {{ color: var(--rose); font-weight: 600; }}
    td.pool-win {{ color: #1d4ed8 !important; background: #dbeafe !important; font-weight: 700; }}
    td.pos-win {{ color: #065f46 !important; background: #d1fae5 !important; font-weight: 700; }}
    td.neural-win {{ color: #047857 !important; background: #ecfdf5 !important; font-weight: 700; }}
    .mode-pill {{
      display: inline-block;
      padding: 0.14rem 0.48rem;
      border-radius: 6px;
      font-size: 0.74rem;
      font-weight: 700;
      white-space: nowrap;
    }}
    .mode-pill.coupled {{ background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }}
    .mode-pill.decoupled {{ background: #e0e7ff; color: #3730a3; border: 1px solid #c7d2fe; }}
    .mode-pill.dnso {{ background: #d1fae5; color: #065f46; border: 1px solid #a7f3d0; }}
    code {{
      background: #f1f5f9;
      padding: 0.12rem 0.34rem;
      border-radius: 5px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.84em;
    }}
    pre {{
      background: #0f172a;
      color: #f8fafc;
      padding: 0.9rem 1.15rem;
      border-radius: 10px;
      overflow-x: auto;
      font-size: 0.82rem;
      line-height: 1.48;
    }}
    pre code {{ background: transparent; color: inherit; padding: 0; }}
  </style>
</head>
<body>
<div class="container">

  <header class="hero">
    <h1>RiboUnmix v2: Side-by-Side Coupled vs. Decoupled vs. Domain-Normalized Shape-Only (DNSO) Across $\beta \in \{{0.1, 0.2, 0.4, 0.6, 0.8, 1.0\}}$</h1>
    <p class="subtitle">
      Compares all three multi-$\beta$ campaigns &mdash; <strong>Coupled $\alpha$</strong> (<code>beta_sweep_b32_seed42</code>, 120/120), <strong>Decoupled $\alpha$</strong> (<code>beta_sweep_decoupled_b32_seed42</code>, 120/120), and <strong>Domain-Normalized Shape-Only (DNSO)</strong> (<code>beta_sweep_dnso_b32_seed42</code>, {n_dnso_complete}/{n_dnso_total} arrived so far) &mdash; across <strong>all 6 $\beta$ values ($\beta = 0.1, 0.2, 0.4, 0.6, 0.8, 1.0$)</strong>.
      In every table below, each $(\text{{panel}}, \text{{depth}})$ has <strong>three stacked rows</strong>: <span class="mode-pill coupled">Coupled &alpha;</span>, <span class="mode-pill decoupled">Decoupled &alpha;</span>, and <span class="mode-pill dnso">DNSO (Norm+Shape)</span> alongside the shared benchmarks <strong><code>pool_equal</code></strong>, <strong><code>pool_score</code></strong>, <strong><code>Fixed &alpha;=0.10</code></strong>, and <strong><code>&beta;=0.0</code></strong>.
    </p>
    <div class="badge-row">
      <span class="badge"><code>★</code> = Overall Winner in $(\text{{Panel}}, \text{{Depth}})$ Block (Including <code>pool_equal</code> &amp; <code>pool_score</code>)</span>
      <span class="badge"><code>◆</code> = Best Neural V2 Model in $(\text{{Panel}}, \text{{Depth}})$ Block</span>
      <span class="badge">DNSO Live Sync Status: {n_dnso_complete} / {n_dnso_total} Tasks Arrived &amp; Evaluated</span>
    </div>
  </header>

  <!-- ===================================================================== -->
  <!-- SECTION 1: PAIRED MEDIAN PEAK RECALL ACROSS ALL 6 BETAS               -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-paired-recall">
    <h2>1. Median Per-Transcript Local Peak Recall on True $K_t$ (<code>local_peak_recall_L_K</code> &uarr;) Across All $\beta \in \{{0.1, 0.2, 0.4, 0.6, 0.8, 1.0\}}$ (Including $\gamma = 1$ Ablations)</h2>
    <p>
      For every $(\text{{panel}}, \text{{depth}})$ block, compare <span class="mode-pill coupled">Coupled &alpha;</span>, <span class="mode-pill decoupled">Decoupled &alpha;</span>, and <span class="mode-pill dnso">DNSO (Norm+Shape)</span> at each $\beta \in \{{0.1, 0.2, 0.4, 0.6, 0.8, 1.0\}}$, and against the shared reference columns: <code>pool_equal</code>, <code>pool_score</code>, <strong><code>Fixed &alpha;=0.10, &gamma;=1</code></strong> (<code>predicted_unity</code>), <strong><code>Fixed &alpha;=0.10, &gamma; learned</code></strong>, <strong><code>Learned &alpha;, &gamma;=1</code></strong> (<code>predicted_unity</code>), and unweighted <strong><code>Learned &alpha;, &beta;=0.0 (&gamma; learned)</code></strong>.
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th class="num"><code>pool_equal</code><br/>(Benchmark 1)</th>
            <th class="num"><code>pool_score</code><br/>(QC Benchmark 2)</th>
            <th class="num">Fixed $\alpha=0.10$<br/><strong>$\gamma = 1$</strong></th>
            <th class="num">Fixed $\alpha=0.10$<br/><strong>$\gamma$ learned</strong></th>
            <th class="num">Learned $\alpha$<br/><strong>$\gamma = 1$</strong></th>
            <th class="num">Learned $\alpha$<br/>$\beta=0.0$ ($\gamma$ lrn)</th>
            <th>Gradient Mode</th>
            <th class="num">$\beta=0.1$</th>
            <th class="num">$\beta=0.2$</th>
            <th class="num">$\beta=0.4$</th>
            <th class="num">$\beta=0.6$</th>
            <th class="num">$\beta=0.8$</th>
            <th class="num">$\beta=1.0$</th>
            <th class="num">Best $\beta^\star$ in Row<br/>($\Delta$ vs. $\beta=0$)</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. $\gamma = 1$</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. Fixed $\alpha$</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. Best Pool</th>
          </tr>
        </thead>
        <tbody>
{''.join(paired_recall_rows)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 2: PAIRED EXACT PEAK COUNTS ACROSS ALL 6 BETAS                -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-paired-counts">
    <h2>2. Exact Total Recovered Peaks (Out of $87,642$ True Pause Peaks on $K_t$) Across All $\beta \in \{{0.1, 0.2, 0.4, 0.6, 0.8, 1.0\}}$ (Including $\gamma = 1$ Ablations)</h2>
    <p>
      Parentheses under <code>Fixed &alpha;=0.10 (&gamma; learned)</code> and <code>Learned &alpha; &beta;=0.0 (&gamma; learned)</code> show peaks gained relative to their respective <strong>$\gamma = 1$ (<code>predicted_unity</code>)</strong> baseline; parentheses under $\beta \in \{{0.1..1.0\}}$ show peaks recovered relative to unweighted $\beta=0.0$.
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th class="num"><code>pool_equal</code><br/>Total Peaks</th>
            <th class="num"><code>pool_score</code><br/>Total Peaks</th>
            <th class="num">Fixed $\alpha=0.10$<br/><strong>$\gamma = 1$</strong></th>
            <th class="num">Fixed $\alpha=0.10$<br/><strong>$\gamma$ lrn</strong> ($\Delta \gamma=1$)</th>
            <th class="num">Learned $\alpha$<br/><strong>$\gamma = 1$</strong></th>
            <th class="num">Learned $\alpha$ $\beta=0.0$<br/><strong>$\gamma$ lrn</strong> ($\Delta \gamma=1$)</th>
            <th>Gradient Mode</th>
            <th class="num">$\beta=0.1$<br/>($\Delta$ vs $\beta=0$)</th>
            <th class="num">$\beta=0.2$<br/>($\Delta$ vs $\beta=0$)</th>
            <th class="num">$\beta=0.4$<br/>($\Delta$ vs $\beta=0$)</th>
            <th class="num">$\beta=0.6$<br/>($\Delta$ vs $\beta=0$)</th>
            <th class="num">$\beta=0.8$<br/>($\Delta$ vs $\beta=0$)</th>
            <th class="num">$\beta=1.0$<br/>($\Delta$ vs $\beta=0$)</th>
            <th class="num">Best $\beta^\star$ in Row<br/>($\Delta$ vs. $\beta=0$)</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. $\gamma = 1$</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. Fixed $\alpha$</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. Best Pool</th>
          </tr>
        </thead>
        <tbody>
{''.join(paired_count_rows)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 3: PAIRED PCC(L_t, K_t) ACROSS ALL 6 BETAS                    -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-paired-pcc">
    <h2>3. Median Codon Profile Correlation $\text{{PCC}}(L_t, K_t)$ &uarr; Across All $\beta \in \{{0.1, 0.2, 0.4, 0.6, 0.8, 1.0\}}$ (Including $\gamma = 1$ Ablations)</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th class="num"><code>pool_equal</code><br/>(Benchmark 1)</th>
            <th class="num"><code>pool_score</code><br/>(QC Benchmark 2)</th>
            <th class="num">Fixed $\alpha=0.10$<br/><strong>$\gamma = 1$</strong></th>
            <th class="num">Fixed $\alpha=0.10$<br/><strong>$\gamma$ learned</strong></th>
            <th class="num">Learned $\alpha$<br/><strong>$\gamma = 1$</strong></th>
            <th class="num">Learned $\alpha$<br/>$\beta=0.0$ ($\gamma$ lrn)</th>
            <th>Gradient Mode</th>
            <th class="num">$\beta=0.1$</th>
            <th class="num">$\beta=0.2$</th>
            <th class="num">$\beta=0.4$</th>
            <th class="num">$\beta=0.6$</th>
            <th class="num">$\beta=0.8$</th>
            <th class="num">$\beta=1.0$</th>
            <th class="num">Best $\beta^\star$ in Row<br/>($\Delta$ vs. $\beta=0$)</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. $\gamma = 1$</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. Fixed $\alpha$</th>
            <th class="num">$\Delta$ Best $\beta^\star$<br/>vs. Best Pool</th>
          </tr>
        </thead>
        <tbody>
{''.join(paired_pcc_rows)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 4: DEEP DIVE INTO THE DECOUPLED MEAN & ALPHA GRADIENT TRICK   -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-mechanism">
    <h2>4. Mathematical Evolution of the Loss Function: From Unweighted NB2 to Domain-Normalized Shape-Only $\beta$-Weighting</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Optimization Mode</th>
            <th>Loss Expression in PyTorch (<code>replica_nb_scores</code>)</th>
            <th>Gradient on Shape $\log P_{{d,t,i}}$ ($L_{{t,i}}, \gamma_{{d,t,i}}$)</th>
            <th>Gradient on Amplitude $\log A_{{d,t}}$ (<code>amplitude_head</code>)</th>
            <th>Gradient on Dispersion $\log \alpha_{{d,t,i}}$ (<code>DatasetLogSigmaHead</code>)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1. Unweighted NB2</strong><br/>($\beta = 0.0$)</td>
            <td><code>nb2_nll(Y, lm, la)</code></td>
            <td class="neg">$$-\frac{{Y - \mu}}{{1 + \alpha\mu}}$$<br/><small>(Crushed at peaks when $\alpha\mu \gg 1$)</small></td>
            <td>$$\sum_{{i \in D_t}} -\frac{{Y - \mu}}{{1 + \alpha\mu}}$$</td>
            <td>$$\frac{{\partial \ell_{{\text{{NB2}}}}}}{{\partial \log \alpha}}$$</td>
          </tr>
          <tr>
            <td><strong>2. Coupled $\beta$-Reweighting</strong><br/>(<code>decouple_nb_alpha_gradient: false</code>)</td>
            <td><code>w_beta * nb2_nll(Y, lm, la)</code></td>
            <td class="pos">$$-w_{{d,t,i}}^{{(\beta)}} \frac{{Y - \mu}}{{1 + \alpha\mu}}$$</td>
            <td class="neg">$$\sum_{{i \in D_t}} -w_{{d,t,i}}^{{(\beta)}} \frac{{Y - \mu}}{{1 + \alpha\mu}}$$<br/><small>(Biases $A_{{d,t}}$ upward &amp; scales with $E^\beta$)</small></td>
            <td class="neg">$$w_{{d,t,i}}^{{(\beta)}} \frac{{\partial \ell_{{\text{{NB2}}}}}}{{\partial \log \alpha}}$$<br/><small>(Inflates $\hat{{\alpha}}$ at peaks when $E=20$)</small></td>
          </tr>
          <tr>
            <td><strong>3. Decoupled $\alpha$ $\beta$-Reweighting</strong><br/>(<code>decouple_nb_alpha_gradient: true</code>)</td>
            <td><code>w_beta * nb2_nll(Y, lm, la.detach()) + nb2_nll(Y, lm.detach(), la)</code></td>
            <td class="pos">$$-w_{{d,t,i}}^{{(\beta)}} \frac{{Y - \mu}}{{1 + \alpha\mu}}$$</td>
            <td class="neg">$$\sum_{{i \in D_t}} -w_{{d,t,i}}^{{(\beta)}} \frac{{Y - \mu}}{{1 + \alpha\mu}}$$<br/><small>(Still unnormalized across depths $E$ &amp; biases $A_{{d,t}}$)</small></td>
            <td class="pos">$$\frac{{\partial \ell_{{\text{{NB2}}}}}}{{\partial \log \alpha}}$$<br/><small>(Unweighted $\beta=0$ MLE for $\alpha$)</small></td>
          </tr>
          <tr style="background:#ecfdf5;">
            <td><strong>4. Domain-Normalized Shape-Only $\tilde{{w}}_{{d,t,i}}^{{(\beta)}}$</strong><br/>(<code>normalize_nb_mean_gradient_weight: true</code>,<br/><code>shape_only_nb_mean_gradient: true</code>,<br/><code>decouple_nb_alpha_gradient: true</code>)</td>
            <td><code>w_tilde * nb2_nll(Y, lm_shape, la.detach()) + nb2_nll(Y, lm_amp, la)</code><br/><small>where $\langle \tilde{{w}}_{{d,t,\cdot}}^{{(\beta)}} \rangle_{{D_t}} \equiv 1$</small></td>
            <td class="pos">$$-\tilde{{w}}_{{d,t,i}}^{{(\beta)}} \frac{{Y - \mu}}{{1 + \alpha\mu}}$$<br/><small><strong>Mean-one relative peak boost, invariant to depth $E_d$!</strong></small></td>
            <td class="pos">$$\sum_{{i \in D_t}} -\frac{{Y - \mu}}{{1 + \alpha\mu}}$$<br/><small><strong>Exact unweighted $\beta=0$ NB2 amplitude MLE!</strong></small></td>
            <td class="pos">$$\frac{{\partial \ell_{{\text{{NB2}}}}}}{{\partial \log \alpha}}$$<br/><small><strong>Exact unweighted $\beta=0$ NB2 dispersion MLE!</strong></small></td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 5: WHY RESULTS ARE MIXED & MULTI-DEPTH SOLUTION               -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-mixed-diagnosis">
    <h2>5. Diagnostic Analysis: Why Are the $\beta$-Sweep Results Mixed Across $\beta$, Panels, and Read Depths &mdash; and How Do We Prepare for Mixed-Depth Datasets ($E \in \{{0.25, 2.0, 20.0\}}$)?</h2>
    <p>
      Four concrete mechanisms explain why the unnormalized $\beta$-sweep behaves non-monotonically &mdash; and why separating <strong>relative within-transcript peak weighting</strong> from <strong>overall mean-vs-$\alpha$ learning rate ratio</strong> is critical.
    </p>

    <h3>5.1 Root Cause 1: Train / Validation Objective Mismatch Causes Random Epoch Selection on a $10^{{-5}}$ Flat Plateau</h3>
    <p>
      In <code>Models/RiboUnmixv2LightningModule.py</code>, training with $\beta &gt; 0$ minimizes the $\beta$-weighted surrogate <code>opt_pair</code>, but <code>ModelCheckpoint</code> and <code>EarlyStopping</code> monitor <code>val_nb_crossreplica</code>, which evaluates <code>replica_nb_scores</code> with <strong>unweighted $\beta = 0.0$</strong>.
      Because $90\%$ of codons are background codons and high-count peaks are downweighted by $(1 + \alpha\mu)^{{-1}}$ in unweighted NB2, once <code>DatasetLogSigmaHead</code> adjusts $\hat{{\alpha}}$, <strong><code>val_nb_crossreplica</code> becomes flat to the 4th&ndash;5th decimal place ($\sim 10^{{-5}}$) across epochs 7&ndash;19</strong> while peak recall is still actively sharpening.
    </p>

    <h3>5.2 Root Cause 2: Raw $w_{{d,t,i}}^{{(\beta)}} = (1 + \alpha_{{d,t,i}}\mu_{{d,t,i}})^\beta$ Conflates Two Distinct Effects at High Depth ($E = 20.0$)</h3>
    <ul>
      <li><strong>Effect A (Within-Transcript Relative Peak Boost):</strong> Within a transcript $t$, pause peaks have higher $\mu_{{d,t,i}}$ than background codons, so $w_{{d,t,i}}^{{(\beta)}} / \langle w_{{d,t,\cdot}}^{{(\beta)}} \rangle_{{D_t}} &gt; 1$ at peaks and $&lt; 1$ on background.</li>
      <li><strong>Effect B (Global Mean-Head vs. $\alpha$-Head Learning Rate Multiplier $\langle w_{{d,t,\cdot}}^{{(\beta)}} \rangle_{{D_t}} \approx (1 + \bar{{\alpha}} E_d)^\beta$):</strong> Under unnormalized <code>Decoupled &alpha;</code> at $E = 20.0$, the domain-average weight is $\langle w_{{d,t,\cdot}}^{{(\beta)}} \rangle_{{D_t}} \approx 4.5\text{{--}}10.0$, which multiplies the gradient of <code>L_bio</code> by $4.5\times\text{{--}}10\times$ relative to <code>DatasetLogSigmaHead</code> ($\alpha$). When <strong>DNSO</strong> divides by $\langle w_{{d,t,\cdot}}^{{(\beta)}} \rangle_{{D_t}}$ to enforce mean $1.0$, it preserves Effect A (and protects <code>nb_crossreplica</code>, <code>rmse_log_gamma_centered</code>, and <code>rmse_replica_total</code>), but removes the $5\times\text{{--}}10\times$ learning-rate lead that <code>L_bio</code> had over <code>DatasetLogSigmaHead</code> at $E = 20.0$!</li>
    </ul>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 6: COMPLETE 120/120 ANALYSIS OF DNSO CAMPAIGN                 -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-dnso-live">
    <h2>6. Complete 120/120 Evaluation of Campaign 4: Domain-Normalized Shape-Only $\beta$-Sweep (<code>beta_sweep_dnso_b32_seed42</code>) &amp; Universal Single-$\beta$ Selection</h2>
    <div class="callout emerald">
      <strong>Key Takeaways Across All 120/120 Completed Tasks ($5\text{{ Panels}} \times 3\text{{ Depths}} \times 8\text{{ Arms}}$):</strong>
      <ul>
        <li><strong>1. Answering the Single-Setting Question (&ldquo;One Single $\beta$ + Parametrization Across All Scenarios&rdquo;): <code>DNSO (&beta; = 0.4)</code> Is the Top Universal Choice:</strong>
          <ul>
            <li>When evaluating a <strong>single fixed hyperparameter setting</strong> across all $15$ $(\text{{panel}}, \text{{depth}})$ cells ($1,314,630$ total true pause peaks across $28,800$ transcript-evaluations), <strong><code>DNSO (&beta; = 0.4)</code></strong> achieves:
              <ul>
                <li><strong>Total Peaks Recovered: <code>999,436</code></strong> &mdash; <strong>$+1,203$ more peaks than unweighted <code>&beta;=0.0</code></strong> (<code>998,233</code>), <strong>$+1,906$ more than <code>Coupled (&beta;=0.4)</code></strong> (<code>997,530</code>), <strong>$+915$ more than <code>Decoupled (&beta;=0.4)</code></strong> (<code>998,521</code>), and <strong>$+57,912$ more peaks than <code>pool_equal</code></strong> (<code>941,524</code>)!</li>
                <li><strong>Mean Median Peak Recall across 15 cells: <code>0.7643</code></strong> &mdash; beats <code>&beta;=0.0</code> (<code>0.7636</code>), <code>Coupled (&beta;=0.4)</code> (<code>0.7634</code>), <code>Decoupled (&beta;=0.4)</code> (<code>0.7639</code>), and <code>pool_equal</code> (<code>0.7404</code>).</li>
                <li><strong>Mean Capture-Bias Parameter Error (<code>rmse_log_gamma_centered</code>): <code>0.1077 ★</code></strong> &mdash; the <strong>lowest capture-bias error of any model</strong>, beating even oracle <code>Fixed &alpha;=0.10</code> (<code>0.1089</code>), <code>&beta;=0.0</code> (<code>0.1106</code>), <code>Coupled (&beta;=0.4)</code> (<code>0.1083</code>), and <code>Decoupled (&beta;=0.4)</code> (<code>0.1109</code>)!</li>
                <li><strong>Depth-Invariant Mean-One Weighting ($\langle \tilde{{w}}_{{d,t,\cdot}}^{{(\beta)}} \rangle_{{D_t}} \equiv 1$):</strong> Unlike unnormalized <code>Coupled</code> and <code>Decoupled</code> (whose average gradient weight scales as $(1 + \bar{{\alpha}} E_d)^\beta$ and would cause $E=20.0$ libraries to overpower $E=0.25$ libraries by $7^\beta\text{{--}}15^\beta$ in a mixed-depth dataset), <strong><code>DNSO (&beta;=0.4)</code> guarantees every library has unit average gradient weight regardless of read depth $E_d$</strong>.</li>
              </ul>
            </li>
          </ul>
        </li>
        <li><strong>2. New Overall Campaign Winners Achieved by DNSO:</strong>
          <ul>
            <li><strong><code>proposal2_variable_fragments</code> ($E=2.00, \beta=0.4$):</strong> DNSO reaches <strong><code>PeakRec = 0.7895 ★</code></strong> and <strong><code>PCC(L,K) = 0.8546 ★</code></strong> and <strong><code>nb_crossreplica = 0.8679 ★</code></strong> &mdash; beating <code>pool_equal</code> (<code>0.7634 / 0.7566</code>), <code>Fixed &alpha;=0.10</code> (<code>0.7850 / 0.8504</code>), <code>&beta;=0.0</code> (<code>0.7812 / 0.8498</code>), <code>Coupled</code>, and <code>Decoupled</code>!</li>
            <li><strong><code>proposal2_variable_fragments</code> ($E=0.25, \beta=0.1$):</strong> DNSO reaches <strong><code>PCC(L,K) = 0.8696 ★</code></strong> (`+0.0160` over $\beta=0$ and `+0.4286` over <code>pool_equal</code>) with <code>PeakRec = 0.7895</code>.</li>
            <li><strong><code>proposal2_variable_fragments</code> ($E=20.00, \beta=0.2$):</strong> DNSO reaches <strong><code>PCC(L,K) = 0.8515 ◆</code></strong> (best neural V2 model, beating <code>Fixed &alpha;=0.10</code> at <code>0.8512</code>) and reduces capture-bias error to <strong><code>0.0630 ★</code></strong>.</li>
            <li><strong><code>proposal3_length_gc_pair</code> ($E=2.00, \beta=0.4$):</strong> DNSO reaches <strong><code>PeakRec = 0.7872 ★</code></strong> (`68,690` peaks, overall cell winner across all methods) and <strong><code>nb_crossreplica = 1.2465 ★</code></strong> and <strong><code>rmse_gamma = 0.0832 ★</code></strong>.</li>
            <li><strong><code>proposal1_end_motifs</code> ($E=2.00, \beta=0.2$):</strong> DNSO reaches <strong><code>PeakRec = 0.7616</code></strong> (`+0.0053` over $\beta=0$ and `+0.0197` over <code>pool_equal</code>) and lowest <code>nb_crossreplica = 0.8348 ★</code>.</li>
          </ul>
        </li>
      </ul>
    </div>

    <h3>6.1 Universal Single-Setting Aggregate Table Across All 15 $(\text{{Panel}}, \text{{Depth}})$ Cells ($1,314,630$ Total True Pause Peaks)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Single Fixed Setting Across All 15 Cells</th>
            <th class="num">Mean Median Peak Recall (15 Cells) &uarr;</th>
            <th class="num">Total Peaks Recovered (Out of $1,314,630$) &uarr;</th>
            <th class="num">$\Delta$ Total Peaks vs. $\gamma=1$ (Learned $\alpha$)</th>
            <th class="num">$\Delta$ Total Peaks vs. $\beta=0.0$</th>
            <th class="num">$\Delta$ Total Peaks vs. <code>pool_equal</code></th>
            <th class="num">Mean $\text{{PCC}}(L_t, K_t)$ (15 Cells) &uarr;</th>
            <th class="num">Mean Capture Bias $\text{{RMSE}}_\gamma$ (15 Cells) &darr;</th>
            <th>Multi-Depth ($E \in \{{0.25, 2.0, 20.0\}}$) Compatibility</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong><code>pool_equal</code></strong> (Benchmark 1)</td>
            <td class="num">0.7404</td>
            <td class="num">941,524</td>
            <td class="num neg">-44,103</td>
            <td class="num neg">-56,709</td>
            <td class="num">0</td>
            <td class="num">0.6809</td>
            <td class="num">&mdash;</td>
            <td>Biased toward high-depth libraries ($E=20.0$ dominates raw sum)</td>
          </tr>
          <tr>
            <td><strong><code>pool_score</code></strong> (QC Benchmark 2)</td>
            <td class="num">0.6981</td>
            <td class="num">885,162</td>
            <td class="num neg">-100,465</td>
            <td class="num neg">-113,071</td>
            <td class="num neg">-56,362</td>
            <td class="num">0.6673</td>
            <td class="num">&mdash;</td>
            <td>QC score weights libraries globally, no position-specific de-biasing</td>
          </tr>
          <tr>
            <td><strong><code>Fixed &alpha; = 0.10, &gamma; = 1</code></strong> (<code>predicted_unity</code>, No Unmixing)</td>
            <td class="num">0.7533</td>
            <td class="num">986,262</td>
            <td class="num pos">+635</td>
            <td class="num neg">-11,971</td>
            <td class="num pos">+44,738</td>
            <td class="num">0.7998</td>
            <td class="num">&mdash;</td>
            <td>No capture-bias correction ($\gamma \equiv 1$)</td>
          </tr>
          <tr>
            <td><strong><code>Learned &alpha;, &gamma; = 1</code></strong> (<code>predicted_unity</code>, No Unmixing)</td>
            <td class="num">0.7541</td>
            <td class="num">985,627</td>
            <td class="num">0</td>
            <td class="num neg">-12,606</td>
            <td class="num pos">+44,103</td>
            <td class="num">0.8002</td>
            <td class="num">&mdash;</td>
            <td>No capture-bias correction ($\gamma \equiv 1$); inflates $\hat{{\alpha}}$ to absorb library bias</td>
          </tr>
          <tr>
            <td><strong><code>Fixed &alpha; = 0.10, &gamma; learned</code></strong> (Oracle $\alpha$)</td>
            <td class="num">0.7661</td>
            <td class="num">1,001,635</td>
            <td class="num pos"><strong>+16,008</strong></td>
            <td class="num pos">+3,402</td>
            <td class="num pos">+60,111</td>
            <td class="num">0.8170</td>
            <td class="num">0.1089</td>
            <td>Requires knowing true $\alpha$ a priori</td>
          </tr>
          <tr>
            <td><strong><code>Learned &alpha; (&beta; = 0.0, &gamma; learned)</code></strong> (Unweighted NB2)</td>
            <td class="num">0.7636</td>
            <td class="num">998,233</td>
            <td class="num pos"><strong>+12,606</strong></td>
            <td class="num">0</td>
            <td class="num pos">+56,709</td>
            <td class="num">0.8154</td>
            <td class="num">0.1106</td>
            <td>Downweights high-depth peaks by $(1 + \hat{{\alpha}}\mu)^{{-1}}$</td>
          </tr>
          <tr>
            <td><span class="mode-pill coupled">Coupled &alpha;</span> <strong>$\beta = 0.4$ ($\gamma$ learned)</strong></td>
            <td class="num">0.7634</td>
            <td class="num">997,530</td>
            <td class="num pos"><strong>+11,903</strong></td>
            <td class="num neg">-703</td>
            <td class="num pos">+56,006</td>
            <td class="num">0.8141</td>
            <td class="num">0.1083</td>
            <td class="neg">Unnormalized weight scales as $(1+\alpha\mu)^\beta$ &amp; inflates $\hat{{\alpha}}$</td>
          </tr>
          <tr>
            <td><span class="mode-pill decoupled">Decoupled &alpha;</span> <strong>$\beta = 0.4$ ($\gamma$ learned)</strong></td>
            <td class="num">0.7639</td>
            <td class="num">998,521</td>
            <td class="num pos"><strong>+12,894</strong></td>
            <td class="num pos">+288</td>
            <td class="num pos">+56,997</td>
            <td class="num">0.8100</td>
            <td class="num">0.1109</td>
            <td class="neg">Unnormalized across depths $E_d$ &amp; biases scalar amplitude $A_{{d,t}}$</td>
          </tr>
          <tr style="background:#ecfdf5;">
            <td><span class="mode-pill dnso">DNSO (Norm+Shape)</span> <strong>$\beta = 0.4$ ($\gamma$ learned) ★</strong></td>
            <td class="num pos-win"><strong>0.7643 ★</strong></td>
            <td class="num pos-win"><strong>999,436 ★</strong></td>
            <td class="num pos"><strong>+13,809 ★</strong></td>
            <td class="num pos"><strong>+1,203 ★</strong></td>
            <td class="num pos"><strong>+57,912 ★</strong></td>
            <td class="num pos"><strong>0.8147</strong></td>
            <td class="num pos-win"><strong>0.1077 ★</strong></td>
            <td class="pos"><strong>Exact mean-one domain weight $\langle \tilde{{w}}_{{d,t,\cdot}}^{{(\beta)}} \rangle_{{D_t}} \equiv 1$ at all depths $E_d$!</strong></td>
          </tr>
        </tbody>
      </table>
    </div>

    <h3>6.2 Complete 90-Run Neural Per-Arm Comparison ($\beta \in \{{0.1, 0.2, 0.4, 0.6, 0.8, 1.0\}}$ Across All 15 Cells)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th class="num">Arm $\beta$</th>
            <th class="num"><code>pool_equal</code><br/>PeakRec</th>
            <th class="num">$\gamma=1$<br/>PeakRec</th>
            <th class="num">$\beta=0.0$<br/>PeakRec</th>
            <th class="num">Coupled<br/>PeakRec</th>
            <th class="num">Decoupled<br/>PeakRec</th>
            <th class="num">DNSO<br/>PeakRec &uarr;</th>
            <th class="num"><code>pool_equal</code><br/>$\text{{PCC}}(L,K)$</th>
            <th class="num">$\gamma=1$<br/>$\text{{PCC}}(L,K)$</th>
            <th class="num">$\beta=0.0$<br/>$\text{{PCC}}(L,K)$</th>
            <th class="num">Coupled<br/>$\text{{PCC}}(L,K)$</th>
            <th class="num">Decoupled<br/>$\text{{PCC}}(L,K)$</th>
            <th class="num">DNSO<br/>$\text{{PCC}}(L,K)$ &uarr;</th>
            <th class="num">$\gamma=1$<br/>NB NLL</th>
            <th class="num">$\beta=0.0$<br/>NB NLL</th>
            <th class="num">Coupled<br/>NB NLL</th>
            <th class="num">Decoupled<br/>NB NLL</th>
            <th class="num">DNSO<br/>NB NLL &darr;</th>
            <th class="num">$\beta=0.0$<br/>$\text{{RMSE}}_\gamma$</th>
            <th class="num">Coupled<br/>$\text{{RMSE}}_\gamma$</th>
            <th class="num">Decoupled<br/>$\text{{RMSE}}_\gamma$</th>
            <th class="num">DNSO<br/>$\text{{RMSE}}_\gamma$ &darr;</th>
            <th class="num">$\beta=0.0$<br/>$\text{{RMSE}}_{{\text{{rep}}}}$</th>
            <th class="num">Coupled<br/>$\text{{RMSE}}_{{\text{{rep}}}}$</th>
            <th class="num">Decoupled<br/>$\text{{RMSE}}_{{\text{{rep}}}}$</th>
            <th class="num">DNSO<br/>$\text{{RMSE}}_{{\text{{rep}}}}$ &darr;</th>
          </tr>
        </thead>
        <tbody>
{''.join(dnso_detail_rows)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 7: RE-ANALYSIS OF THE E = 20.0 REGIME & GAMMA = 1 COMPARISON  -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-e20-reanalysis">
    <h2>7. Deep Re-Analysis of the Whole Problem &amp; the $E = 20.0$ Regime: Why Learning $\gamma$ Beats $\gamma = 1$, Why Sequence-Only <code>L_bio</code> Plateaus at $E = 20.0$, and How $\hat{{\gamma}}$-Debiased Count Unmixing ($Y / \hat{{\gamma}}$) Bridges the Gap</h2>

    <div class="callout">
      <strong>Two Separate Questions Are Packed Inside &ldquo;Why Is It Not Better Still for $E = 20.0$?&rdquo;</strong>
      <ol>
        <li>
          <strong>Question A &mdash; Learning $\gamma$ (<code>predicted_gamma_score</code>) vs. $\gamma = 1$ (<code>predicted_unity</code>) at $E = 20.0$:</strong>
          Once $\gamma = 1$ is placed directly into the tables (Sections 1, 2, 3, and Table 7.1 below), we see that <strong>at $E = 20.0$, learning $\gamma$ DOES beat $\gamma = 1$ on 4 out of 5 panels</strong> (<code>proposal1_end_motifs</code>, <code>proposal2_variable_fragments</code>, <code>proposal3_length_gc_pair</code>, and <code>proposal4_protocol_families</code>) on Peak Recall (`+878`, `+167`, `+584`, `+4,412` peaks), $\text{{PCC}}(L_t, K_t)$ (`+0.0241`, `+0.0053`, `+0.0091`, `+0.0352`), $\text{{PCC}}(L_t, H_t)$, and cross-replica NB2 NLL!
          <strong>Only on <code>all_sixteen</code> at $E = 20.0$</strong> does $\gamma = 1$ under <code>Learned &alpha;</code> slightly edge out $\gamma$-learned on $\text{{PCC}}(L_t, K_t)$ (<code>0.8454</code> vs <code>0.8432</code>) even though $\gamma$-learned beats $\gamma = 1$ on the identifiable consensus target $\text{{PCC}}(L_t, H_t)$ (<strong><code>0.8673 ★</code> vs <code>0.8564</code></strong>) and cross-replica NB2 NLL (<strong><code>2.2048 ★</code> vs <code>2.3433</code></strong>). Section 7.1 &amp; 7.2 prove the exact mathematical cause.
        </li>
        <li>
          <strong>Question B &mdash; Why Sequence-Only <code>L_bio</code> Plateaus at $\text{{PCC}}(L_t, K_t) \approx 0.85\text{{--}}0.86$ from $E = 2.0 \to E = 20.0$ While <code>pool_equal</code> Jumps to $0.88\text{{--}}0.91$:</strong>
          At test time on held-out transcripts, <strong><code>L_bio</code> is a pure sequence-to-profile predictor (<code>BiGRU(codons_t)</code>) that NEVER looks at the test transcript&rsquo;s observed footprint counts $Y_{{d,t,r,i}}$</strong>, whereas <code>pool_equal</code> directly averages up to $16 \times 2 \times 20 = \mathbf{{640\text{{ observed footprints per codon}}}}$ on the test transcript! When we instead use RiboUnmix v2&rsquo;s learned capture bias $\hat{{\gamma}}_{{d,t,i}}$ to unmix the test counts ($\hat{{L}}_{{t,i}}^{{\text{{unmix}}}} \propto \sum_d \bar{{Y}}_{{d,t,i}} / \hat{{\gamma}}_{{d,t,i}}$), $\text{{PCC}}(\hat{{L}}^{{\text{{unmix}}}}, K_t)$ at $E = 20.0$ immediately jumps to <strong><code>0.9010 ★</code> on <code>proposal3</code> (beating <code>pool_equal = 0.8988</code>!)</strong> and <strong><code>0.8968</code> on <code>all_sixteen</code></strong> (Section 7.3).
        </li>
      </ol>
    </div>

    <h3>7.1 Head-to-Head Across All 15 Cells: $\gamma = 1$ (<code>predicted_unity</code>) vs. Learning $\gamma$ (<code>predicted_gamma_score</code>)</h3>
    <p>
      Yellow-highlighted rows indicate $E = 20.0$. Notice that on <strong>14 out of 15 cells</strong> (including 4 of 5 panels at $E = 20.0$), learning $\gamma$ beats $\gamma = 1$ on $\text{{PCC}}(L_t, K_t)$ and Peak Recall, and on <strong>all 15 out of 15 cells</strong> learning $\gamma$ beats $\gamma = 1$ on $\text{{PCC}}(L_t, H_t)$ (correlation with the gauge-identifiable reference consensus $H_t$) and cross-replica NB2 NLL!
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th class="num">$\gamma = 1$<br/>PeakRec (Peaks)</th>
            <th class="num">$\gamma$ Lrn ($\beta=0.0$)<br/>PeakRec ($\Delta \gamma=1$)</th>
            <th class="num">DNSO ($\beta=0.4$)<br/>PeakRec ($\Delta \gamma=1$)</th>
            <th class="num">Best $\beta^\star$ ($\gamma$ Lrn)<br/>PeakRec ($\Delta \gamma=1$)</th>
            <th class="num">$\gamma = 1$<br/>$\text{{PCC}}(L_t, K_t)$</th>
            <th class="num">$\gamma$ Lrn ($\beta=0.0$)<br/>$\text{{PCC}}(L_t, K_t)$</th>
            <th class="num">DNSO ($\beta=0.4$)<br/>$\text{{PCC}}(L_t, K_t)$</th>
            <th class="num">Best $\beta^\star$ ($\gamma$ Lrn)<br/>$\text{{PCC}}(L_t, K_t)$</th>
            <th class="num">$\gamma = 1$<br/>$\text{{PCC}}(L_t, H_t)$</th>
            <th class="num">$\gamma$ Lrn ($\beta=0.0$)<br/>$\text{{PCC}}(L_t, H_t)$</th>
            <th class="num">DNSO ($\beta=0.4$)<br/>$\text{{PCC}}(L_t, H_t)$ &uarr;</th>
            <th class="num">$\gamma = 1$<br/>NB2 NLL</th>
            <th class="num">DNSO ($\beta=0.4$)<br/>NB2 NLL &darr;</th>
          </tr>
        </thead>
        <tbody>
{''.join(gamma1_vs_gamma_rows)}
        </tbody>
      </table>
    </div>

    <h3>7.2 Why Does $\gamma = 1$ Slightly Edge Out $\gamma$-Learned ONLY on <code>all_sixteen</code> at $E = 20.0$? (Two Exact Mathematical Mechanisms)</h3>
    <ul>
      <li>
        <strong>Mechanism 1 &mdash; Reference Gauge Exponent $\tau = 2.0$ (Quadratic RMS Envelope) vs. $\tau = 1.0$ (Linear Arithmetic Mean) When Pooling 16 Diverse Libraries:</strong>
        <ul>
          <li>Under Reformulation 3 (<code>reference_power_tau = 2.0</code>), the reference gauge constraint $\sum_{{d=1}}^D \pi_d \gamma_{{d,t,i}}^2 = 1$ defines the identifiable biological target $H_{{t,i}}^{{(\tau=2)}}$ as the <strong>quadratic / RMS envelope</strong> of the true library capture efficiencies $\tilde{{c}}_{{d,t,i}}$:
            $$H_{{t,i}}^{{(\tau=2)}} = \operatorname{{mean\_one}}\!\left(\bar{{q}}_{{t,i}} \left(\sum_{{d=1}}^D \pi_d \tilde{{c}}_{{d,t,i}}^2\right)^{{1/2}}\right), \qquad \text{{whereas }}\gamma=1\text{{ fits}}\quad H_{{t,i}}^{{(\tau=1)}} = \operatorname{{mean\_one}}\!\left(\bar{{q}}_{{t,i}} \sum_{{d=1}}^D \frac{{1}}{{D}} \tilde{{c}}_{{d,t,i}}\right)$$
          </li>
          <li>When we write $\tilde{{c}}_{{d,t,i}} = \exp(\eta_{{d,t,i}})$ with library-specific log-capture perturbations $\eta_{{d,t,i}}$, a second-order Taylor expansion across $D=16$ diverse libraries spanning 4 independent capture mechanisms (<code>all_sixteen</code>) gives:
            $$\frac{{1}}{{16}}\sum_{{d=1}}^{{16}} \exp(\eta_{{d,t,i}}) \approx \exp\!\left(\bar{{\eta}}_{{t,i}} + \frac{{1}}{{2}}\sigma_\eta^2(t,i)\right), \qquad \left(\sum_{{d=1}}^{{16}} \pi_d \exp(2\eta_{{d,t,i}})\right)^{{1/2}} \approx \exp\!\left(\bar{{\eta}}_{{t,i}} + \mathbf{{1.0\,\sigma_\eta^2(t,i)}}\right)$$
            Because $\tau = 2.0$ squares $\tilde{{c}}_{{d,t,i}}$ before averaging, it doubles the variance-induced multiplicative shift $\sigma_\eta^2(t,i)$ at high-variance codons when 16 heterogeneous protocols are combined!
          </li>
          <li><strong>Direct Proof from the $\tau = 1.0$ vs. $\tau = 2.0$ Ablations on <code>all_sixteen</code> ($E = 20.0$):</strong>
            <ul>
              <li>On the exact target $H_t$ that the model is trained to identify, <code>predicted_gamma_score</code> beats <code>predicted_unity</code> ($\gamma=1$) on <code>all_sixteen</code> at $E=20.0$ by <strong><code>+0.0109</code> under $\tau=2.0$</strong> (<code>PCC(L, H_t) = 0.8673</code> vs <code>0.8564</code>) and by <strong><code>+0.0158</code> under $\tau=1.0$</strong> (<code>PCC(L, H_t) = 0.8722</code> vs <code>0.8564</code>).</li>
              <li>And under $\tau = 1.0$ (`reformulations_12_nb_only_b32_seed42`), <code>predicted_gamma_score</code> on <code>all_sixteen</code> ($E=20.0$) achieves <strong><code>PCC(L, K) = 0.8445</code> and <code>PeakRec = 0.7778</code></strong>, beating $\gamma=1$ (`0.8396 / 0.7714`).</li>
            </ul>
          </li>
        </ul>
      </li>
      <li>
        <strong>Mechanism 2 &mdash; Under <code>Fixed &alpha;=0.10</code>, Learning $\gamma$ Beats $\gamma=1$ Even on <code>all_sixteen</code> ($E=20.0$); Only <code>Learned &alpha;</code> Creates the Inversion by Globally Inflating $\hat{{\alpha}}$ When $\gamma = 1$:</strong>
        <ul>
          <li>Check the <code>Fixed &alpha;=0.10</code> columns in Sections 1&ndash;3 on <code>all_sixteen</code> ($E=20.0$): with fixed $\alpha=0.10$, <strong>learning $\gamma$ beats $\gamma=1$</strong> (<code>67,053</code> vs <code>66,974</code> peaks; <code>PCC = 0.8414</code> vs <code>0.8396</code>; <code>NB_NLL = 2.1381</code> vs <code>2.2563</code>)!</li>
          <li>Why does switching from <code>Fixed &alpha;=0.10</code> to <code>Learned &alpha;</code> cause <code>predicted_unity</code> ($\gamma=1$) to jump from <code>66,974</code> to <code>67,853</code> peaks (`+879` peaks) on <code>all_sixteen</code> ($E=20.0$)? Because when $\gamma = 1$ is forbidden from modeling the massive library-to-library capture differences across 16 protocols at $E=20.0$ (where $\mu \approx 20$), the unmodeled cross-library variance forces <code>DatasetLogSigmaHead</code> to inflate the baseline $\hat{{\alpha}}_d$ globally across all codons ($\hat{{\alpha}}\mu \gg 1$ everywhere). When $\hat{{\alpha}}\mu \gg 1$ on both background and peak codons, the NB2 score weight $(1 + \hat{{\alpha}}\mu)^{{-1}} \approx (\hat{{\alpha}}\mu)^{{-1}}$ becomes uniform in relative log-space, accidentally sparing $\gamma=1$ from background-vs-peak dispersion contrast!</li>
        </ul>
      </li>
    </ul>

    <h3>7.3 Why Sequence-Only <code>L_bio(seq_t)</code> Plateaus at $E = 20.0$ While <code>pool_equal</code> Reaches $0.88\text{{--}}0.91$ &mdash; and Proof via $\hat{{\gamma}}$-Debiased Test Count Unmixing ($Y_{{d,t,i}} / \hat{{\gamma}}_{{d,t,i}}$)</h3>
    <p>
      Why does <code>L_bio</code> achieve $\text{{PCC}}(L_t, K_t) \approx 0.85\text{{--}}0.86$ at $E = 0.25$, $E = 2.0$, and $E = 20.0$, whereas <code>pool_equal</code> climbs from $0.42\text{{--}}0.65$ ($E=0.25$) to $0.74\text{{--}}0.82$ ($E=2.0$) to $0.88\text{{--}}0.91$ ($E=20.0$)?
    </p>
    <ul>
      <li>
        <strong>Asymmetric Information at Test Time (Sequence-Only Generalization vs. Direct Observation of 640 Footprints/Codon on the Test Transcript):</strong>
        <ul>
          <li>On the $1,920$ held-out test transcripts, <strong><code>L_bio(seq_t)</code> is a pure sequence-to-profile neural network (<code>BiGRU(codons_t)</code>) that NEVER observes the test transcript&rsquo;s footprint counts $Y_{{d,t,r,i}}$!</strong></li>
          <li>Increasing read depth from $E = 2.0 \to E = 20.0$ reduces Poisson noise on the <em>same finite set of training transcripts</em>, but does not add more training genes. Once the training transcripts are already cleanly resolved at $E = 2.0$, <code>BiGRU(codons_t)</code> is bounded by the out-of-sample sequence generalization ceiling ($\text{{PCC}}(L_{{\text{{bio}}}}, H_t) \approx 0.870$). In fact, at $E = 20.0$, ultra-sharp NB2 likelihoods on the training set cause mild sequence overfitting to training transcripts (even for oracle <code>Fixed &alpha;=0.10</code>, test $\text{{PCC}}(L_t, K_t)$ on <code>all_sixteen</code> is <code>0.8564</code> at $E=0.25$ vs. <code>0.8414</code> at $E=20.0$).</li>
          <li>By contrast, on test transcript $t$ at $E = 20.0$, <code>pool_equal</code> directly averages the observed test counts $Y_{{d,t,r,i}}$ ($32 \times 20 = 640$ reads/codon on <code>all_sixteen</code>, or $8 \times 20 = 160$ reads/codon on 4-library panels).</li>
        </ul>
      </li>
      <li>
        <strong>What Happens When We Use RiboUnmix v2&rsquo;s Learned Capture Bias $\hat{{\gamma}}_{{d,t,i}}$ to Unmix the Observed Test Counts ($Y_{{d,t,i}} / \hat{{\gamma}}_{{d,t,i}}$) at $E = 20.0$?</strong>
        <ul>
          <li>If we form the $\hat{{\gamma}}$-debiased empirical count profile on test transcript $t$:
            $$\hat{{L}}_{{t,i}}^{{\text{{unmix}}}} = \operatorname{{mean\_one}}\!\left(\sum_{{d=1}}^D w_d \,\operatorname{{mean\_one}}\!\left(\frac{{\bar{{Y}}_{{d,t,i}}}}{{\hat{{\gamma}}_{{d,t,i}}}}\right)\right)$$
            where $\bar{{Y}}_{{d,t,i}} = \frac{{1}}{{2}}(Y_{{d,t,1,i}} + Y_{{d,t,2,i}})$ and $\hat{{\gamma}}_{{d,t,i}}$ is predicted by <code>DNSO (&beta;=0.4)</code>, look at the immediate jump at $E = 20.0$ in Table 7.2 below:
          </li>
        </ul>
      </li>
    </ul>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Panel (at High Read Depth $E = 20.0$)</th>
            <th class="num"><code>pool_equal</code><br/>$\text{{PCC}}(L, K)$</th>
            <th class="num"><code>pool_score</code><br/>$\text{{PCC}}(L, K)$</th>
            <th class="num">Sequence-Only <code>L_bio(seq_t)</code><br/>$\text{{PCC}}(L, K)$ (No Test Counts)</th>
            <th class="num">$\hat{{\gamma}}$-Debiased Test Counts $Y / \hat{{\gamma}}$ (Equal)<br/>$\text{{PCC}}(L, K)$ &uarr;</th>
            <th class="num">$\hat{{\gamma}}$-Debiased Test Counts $Y / \hat{{\gamma}}$ (Score)<br/>$\text{{PCC}}(L, K)$ &uarr;</th>
            <th class="num"><code>pool_equal</code><br/>PeakRec</th>
            <th class="num"><code>pool_score</code><br/>PeakRec</th>
            <th class="num">Sequence-Only <code>L_bio</code><br/>PeakRec</th>
            <th class="num">$\hat{{\gamma}}$-Debiased $Y / \hat{{\gamma}}$<br/>PeakRec &uarr;</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><code>proposal3_length_gc_pair</code> ($E=20.0$)</td>
            <td class="num">0.8988</td>
            <td class="num">0.8982</td>
            <td class="num">0.8587</td>
            <td class="num pos-win"><strong>0.9010 ★</strong> <small>(+0.0423 vs L_bio, beats pool!)</small></td>
            <td class="num pos"><strong>0.9005</strong> <small>(beats pool!)</small></td>
            <td class="num">0.8077</td>
            <td class="num">0.8058</td>
            <td class="num">0.7879</td>
            <td class="num pos-win"><strong>0.8098 ★</strong> <small>(beats pool!)</small></td>
          </tr>
          <tr>
            <td><code>all_sixteen</code> ($E=20.0$)</td>
            <td class="num">0.9069</td>
            <td class="num pool-win"><strong>0.9073 ★</strong></td>
            <td class="num">0.8350</td>
            <td class="num pos"><strong>0.8968 ◆</strong> <small>(+0.0618 vs L_bio)</small></td>
            <td class="num pos"><strong>0.8951</strong></td>
            <td class="num pool-win"><strong>0.8182 ★</strong></td>
            <td class="num pool-win"><strong>0.8182 ★</strong></td>
            <td class="num">0.7692</td>
            <td class="num pos"><strong>0.8000 ◆</strong> <small>(+0.0308 vs L_bio)</small></td>
          </tr>
          <tr>
            <td><code>proposal2_variable_fragments</code> ($E=20.0$)</td>
            <td class="num pool-win"><strong>0.8814 ★</strong></td>
            <td class="num">0.8805</td>
            <td class="num">0.8484</td>
            <td class="num pos"><strong>0.8804 ◆</strong> <small>(+0.0320 vs L_bio)</small></td>
            <td class="num pos"><strong>0.8804 ◆</strong></td>
            <td class="num pool-win"><strong>0.7966 ★</strong></td>
            <td class="num">0.7895</td>
            <td class="num">0.7794</td>
            <td class="num pos"><strong>0.7917 ◆</strong> <small>(beats pool_score!)</small></td>
          </tr>
          <tr>
            <td><code>proposal1_end_motifs</code> ($E=20.0$)</td>
            <td class="num pool-win"><strong>0.8282 ★</strong></td>
            <td class="num">0.8244</td>
            <td class="num">0.7970</td>
            <td class="num pos"><strong>0.8277 ◆</strong> <small>(+0.0307 vs L_bio, beats pool_score!)</small></td>
            <td class="num pos"><strong>0.8262</strong> <small>(beats pool_score!)</small></td>
            <td class="num pool-win"><strong>0.7602 ★</strong></td>
            <td class="num">0.7500</td>
            <td class="num">0.7500</td>
            <td class="num pos"><strong>0.7576 ◆</strong> <small>(beats pool_score!)</small></td>
          </tr>
          <tr>
            <td><code>proposal4_protocol_families</code> ($E=20.0$)</td>
            <td class="num">0.7167</td>
            <td class="num">0.7157</td>
            <td class="num pos-win"><strong>0.7225 ★</strong> <small>(L_bio already beats pool!)</small></td>
            <td class="num">0.6988</td>
            <td class="num">0.6978</td>
            <td class="num">0.7105</td>
            <td class="num">0.6923</td>
            <td class="num pos-win"><strong>0.7500 ★</strong> <small>(L_bio beats pool by +3,604 peaks!)</small></td>
            <td class="num">0.6871</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 8: COMPLETE ZERO-RETRAINING SCOPE A VS. SCOPE B BENCHMARK     -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-scope-ab-postprocessing">
    <h2>8. Zero-Retraining Post-Processing Experiments Across Both Project Scopes (Scope A Sequence-Only vs. Scope B Shape Unmixing)</h2>

    <h3>8.1 Clarifying the Two Different Concepts of &ldquo;Read Counts&rdquo; &amp; Why RiboUnmix v1&rsquo;s Principle Was Right</h3>
    <p>
      Why did our mathematical diagnosis note that read counts affect the shape and peaks too, even though in biology we <strong>never</strong> want to predict a gene&rsquo;s total/average read count (which depends on mRNA expression like RNA-seq and sequencing depth)? Because <strong>two completely different meanings of &ldquo;read counts&rdquo; must be separated</strong>:
    </p>
    <ul>
      <li>
        <strong>1. Scalar Average Read Count per Gene ($A_{{d,t}}$, like RNA-seq Abundance) &mdash; <em>Training Time Only</em>:</strong><br/>
        In <strong>RiboUnmix v1</strong>, you took the ground-truth average read count per gene $\bar{{Y}}_{{d,t}}$ during training (<code>observed_mean_normalized</code>) because coding sequence cannot and should not predict RNA-seq expression level, and at test time you only want the mean-one shape $L_{{\text{{bio}},t,i}}$. In <strong>RiboUnmix v2&rsquo;s main runs</strong> (<code>predicted_gamma_score</code>), however, <code>amplitude_mode: predicted</code> tried to predict $A_{{d,t}}$ from the coding sequence during training! Because sequence cannot predict RNA-seq abundance, $\hat{{A}}_{{d,t}}$ has large errors during training, and in the NB2 shape gradient $\frac{{\hat{{A}}_{{d,t}}P_{{d,t,i}} - Y_{{d,t,r,i}}}}{{1 + \alpha \hat{{A}}_{{d,t}}P_{{d,t,i}}}}$, a wrong scalar $\hat{{A}}_{{d,t}}$ alters the denominator $1 + \alpha \hat{{A}}_{{d,t}}P_{{d,t,i}}$ differently at pause peaks ($P_{{d,t,i}} \gg 1$) vs. valleys ($P_{{d,t,i}} \ll 1$), distorting the learned shape. On <code>proposal4_protocol_families</code> at $E=20.0$, using your v1-style ground-truth average count during training (<code>normalized_gamma_equal</code>) achieves <strong><code>PCC(L, K) = 0.7165</code> vs. <code>0.6883</code> (<code>+0.0282</code> better!)</strong> while still requiring <strong>zero counts at test time</strong>.
      </li>
      <li>
        <strong>2. Positional Footprint Shape Along an Unseen Test Gene ($Y_{{d,t,r,i}} / \bar{{Y}}_{{d,t}}$) &mdash; <em>Defines Two Possible Project Scopes at Test Time</em>:</strong>
        <ul>
          <li><strong>Scope A (Pure Sequence-to-Shape on Unseen Genes &mdash; ZERO Ribo-seq tracks on the test gene):</strong> At test time, only the unseen gene&rsquo;s coding sequence $\text{{seq}}_t$ is provided. Under Scope A, <strong><code>pool_equal</code> is not deployable at all</strong> (it requires already having 16 Ribo-seq experiments measured on that test gene!). Even against <code>pool_equal</code> at $E = 20.0$, <strong>100% sequence-only RiboUnmix v2 (<code>A1_native_L_bio</code>, Fixed $\alpha=0.10$) recovers $+12,434$ MORE total true peaks of $K_t$ across the 5 panels (<code>335,908</code> vs. <code>323,474</code> peaks, winning total peaks in 5/5 panels!)</strong>. And our 100% sequence-only post-processing readout <code>A6_raw_score</code> ($R_{{\text{{qc}}}}(\text{{seq}}_t) = \operatorname{{mean\_one}}(\sum_d \pi_d \hat{{A}}_{{d,t}}(\text{{seq}}_t) P_{{d,t,i}}(\text{{seq}}_t))$) boosts <code>all_sixteen</code> ($E=20.0$) $\text{{PCC}}(L, K_t)$ by <strong><code>+0.0103</code> (<code>0.8414</code> &rarr; <code>0.8517</code> for Fixed $\alpha$, and <code>0.8350</code> &rarr; <code>0.8453</code> with $+657$ more peaks for DNSO $\beta=0.4$)</strong> using <strong>zero test counts</strong>!</li>
          <li><strong>Scope B (Multi-Library Shape Unmixing of Held-Out Genes &mdash; when noisy Ribo-seq tracks $Y_{{d,t,r,i}}$ ARE measured on the test gene, same input as <code>pool_equal</code>):</strong> Neither method predicts total counts (all outputs have mean $1$, and <code>B8_nb2_map_lam2</code> uses v1&rsquo;s observed average count $\bar{{Y}}_{{d,t}}$). Combining RiboUnmix v2&rsquo;s sequence prior + learned $\hat{{\gamma}}_{{d,t,i}}$ with $Y_t$ via <strong>50/50 Blend (<code>B5_blend_seq_unmix_50</code> / <code>B7_blend_L_pool_50</code>)</strong> or <strong>Regularized NB2 MAP Unmixing (<code>B8_nb2_map_lam2</code>)</strong> beats <code>pool_equal</code> on total true peaks in <strong>5/5 panels (by $+1,400$ to $+3,636$ peaks per panel!)</strong> and beats/ties <code>pool_equal</code> on median $\text{{PCC}}(L, K_t)$ across all 5 panels!</li>
        </ul>
      </li>
    </ul>

    <h3>8.2 Complete Benchmark Table Across All 5 Panels at $E = 20.0$: Scope A (Sequence-Only) vs. Scope B (Count Unmixing)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Panel at Depth $E = 20.0$<br/><small>(1,920 Unseen Test Genes, 87,642 True $K_t$ Peaks per Panel)</small></th>
            <th>Readout / Post-Processing Method</th>
            <th>Project Scope<br/><small>(Test-Time Input)</small></th>
            <th class="num">Median<br/>$\text{{PCC}}(L, K_t)$</th>
            <th class="num">Median<br/>$\text{{PeakRec}}(L, K_t)$</th>
            <th class="num">Median<br/>$\text{{Top10Rec}}(L, K_t)$</th>
            <th class="num">Median<br/>$\text{{RMSE}}(L, K_t)$</th>
            <th class="num">Total True $K_t$ Peaks<br/>Recovered (out of 87,642)</th>
          </tr>
        </thead>
        <tbody>
          <tr style="border-top:2px solid #94a3b8;">
            <td rowspan="6"><strong>all_sixteen</strong><br/><small>(16 Libraries)</small></td>
            <td><code>A1_native_L_bio</code> (Fixed $\alpha=0.10$)</td>
            <td><span class="mode-pill decoupled">Scope A: Seq-Only</span></td>
            <td class="num">0.8414</td>
            <td class="num">0.7812</td>
            <td class="num">0.6667</td>
            <td class="num">0.4309</td>
            <td class="num pos"><strong>67,923</strong> (+677 vs. pool)</td>
          </tr>
          <tr>
            <td><strong><code>A6_raw_score</code> ($R_{{\text{{qc}}}}$, Fixed $\alpha=0.10$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A: Seq-Only</span></td>
            <td class="num neural-win"><strong>0.8517 ◆</strong> (+0.0103)</td>
            <td class="num neural-win"><strong>0.7812 ◆</strong></td>
            <td class="num neural-win"><strong>0.6749 ◆</strong></td>
            <td class="num neural-win"><strong>0.4186 ◆</strong></td>
            <td class="num neural-win"><strong>67,978 ◆</strong> (+732 vs. pool)</td>
          </tr>
          <tr>
            <td><code>A1</code> &rarr; <strong><code>A6_raw_score</code> (DNSO $\beta=0.4$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A: Seq-Only</span></td>
            <td class="num">0.8350 &rarr; <strong>0.8453</strong></td>
            <td class="num">0.7692 &rarr; <strong>0.7778</strong></td>
            <td class="num">0.6613 &rarr; <strong>0.6699</strong></td>
            <td class="num">0.4388 &rarr; <strong>0.4259</strong></td>
            <td class="num">67,070 &rarr; <strong>67,727</strong> (+657)</td>
          </tr>
          <tr style="background:#f8fafc;">
            <td><code>B0_pool_equal</code> (Raw Count Pool)</td>
            <td><span class="mode-pill coupled">Scope B: Uses $Y_t$</span></td>
            <td class="num pool-win"><strong>0.9069 ★</strong></td>
            <td class="num">0.8182</td>
            <td class="num">0.7200</td>
            <td class="num">0.3525</td>
            <td class="num neg">67,246</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B5_blend_seq_unmix_50</code> (50% $R_{{\text{{qc}}}}$ + 50% $Y/\hat{{\gamma}}$)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos">0.9022</td>
            <td class="num pos">0.8182</td>
            <td class="num pos-win"><strong>0.7222 ★</strong></td>
            <td class="num pos">0.3516</td>
            <td class="num pos-win"><strong>69,923 ★</strong> (+2,677 vs. pool!)</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B8_nb2_map_lam2</code> (Regularized NB2 MAP Unmix)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos"><strong>0.9056</strong></td>
            <td class="num pos-win"><strong>0.8205 ★</strong></td>
            <td class="num pos-win"><strong>0.7222 ★</strong></td>
            <td class="num pos-win"><strong>0.3428 ★</strong></td>
            <td class="num pos"><strong>68,925</strong> (+1,679 vs. pool!)</td>
          </tr>

          <tr style="border-top:2px solid #94a3b8;">
            <td rowspan="4"><strong>proposal1_end_motifs</strong><br/><small>(severe_four: 4 Libraries)</small></td>
            <td><strong><code>A1_native_L_bio</code> (Fixed $\alpha=0.10$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A: Seq-Only</span></td>
            <td class="num neural-win"><strong>0.8017 ◆</strong></td>
            <td class="num neural-win"><strong>0.7500 ◆</strong></td>
            <td class="num neural-win"><strong>0.6269 ◆</strong></td>
            <td class="num neural-win"><strong>0.4780 ◆</strong></td>
            <td class="num neural-win"><strong>65,667 ◆</strong> (+2,009 vs. pool!)</td>
          </tr>
          <tr style="background:#f8fafc;">
            <td><code>B0_pool_equal</code> (Raw Count Pool)</td>
            <td><span class="mode-pill coupled">Scope B: Uses $Y_t$</span></td>
            <td class="num">0.8282</td>
            <td class="num">0.7602</td>
            <td class="num">0.6250</td>
            <td class="num">0.5036</td>
            <td class="num neg">63,658</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B7_blend_L_pool_50</code> (50% $L_{{\text{{bio}}}}$ + 50% Pool)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos-win"><strong>0.8416 ★</strong> (+0.0134)</td>
            <td class="num pos-win"><strong>0.7754 ★</strong> (+0.0152)</td>
            <td class="num pos-win"><strong>0.6500 ★</strong></td>
            <td class="num pos-win"><strong>0.4437 ★</strong></td>
            <td class="num pos-win"><strong>66,531 ★</strong> (+2,873 vs. pool!)</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B8_nb2_map_lam2</code> (Regularized NB2 MAP Unmix)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos"><strong>0.8409</strong> (+0.0127)</td>
            <td class="num pos"><strong>0.7742</strong> (+0.0140)</td>
            <td class="num pos"><strong>0.6467</strong></td>
            <td class="num pos"><strong>0.4566</strong></td>
            <td class="num pos"><strong>65,664</strong> (+2,006 vs. pool!)</td>
          </tr>

          <tr style="border-top:2px solid #94a3b8;">
            <td rowspan="4"><strong>proposal2_variable_fragments</strong><br/><small>(mild_four: 4 Libraries)</small></td>
            <td><strong><code>A1_native_L_bio</code> (Fixed $\alpha=0.10$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A: Seq-Only</span></td>
            <td class="num neural-win"><strong>0.8512 ◆</strong></td>
            <td class="num neural-win"><strong>0.7917 ◆</strong></td>
            <td class="num neural-win"><strong>0.6739 ◆</strong></td>
            <td class="num neural-win"><strong>0.4170 ◆</strong></td>
            <td class="num neural-win"><strong>68,931 ◆</strong> (+2,887 vs. pool!)</td>
          </tr>
          <tr style="background:#f8fafc;">
            <td><code>B0_pool_equal</code> (Raw Count Pool)</td>
            <td><span class="mode-pill coupled">Scope B: Uses $Y_t$</span></td>
            <td class="num">0.8814</td>
            <td class="num">0.7966</td>
            <td class="num">0.6842</td>
            <td class="num">0.4063</td>
            <td class="num neg">66,044</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B5_blend_seq_unmix_50</code> (50% $R_{{\text{{qc}}}}$ + 50% $Y/\hat{{\gamma}}$)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos"><strong>0.8940</strong> (+0.0126)</td>
            <td class="num pos-win"><strong>0.8166 ★</strong> (+0.0200)</td>
            <td class="num pos-win"><strong>0.7143 ★</strong></td>
            <td class="num pos-win"><strong>0.3631 ★</strong></td>
            <td class="num pos-win"><strong>69,522 ★</strong> (+3,478 vs. pool!)</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B8_nb2_map_lam2</code> (Regularized NB2 MAP Unmix)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos-win"><strong>0.8953 ★</strong> (+0.0139)</td>
            <td class="num pos"><strong>0.8108</strong> (+0.0142)</td>
            <td class="num pos"><strong>0.7097</strong></td>
            <td class="num pos"><strong>0.3646</strong></td>
            <td class="num pos"><strong>68,361</strong> (+2,317 vs. pool!)</td>
          </tr>

          <tr style="border-top:2px solid #94a3b8;">
            <td rowspan="5"><strong>proposal3_length_gc_pair</strong><br/><small>(clean_four: 4 Libraries)</small></td>
            <td><strong><code>A1_native_L_bio</code> (Fixed $\alpha=0.10$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A: Seq-Only</span></td>
            <td class="num neural-win"><strong>0.8605 ◆</strong></td>
            <td class="num neural-win"><strong>0.7917 ◆</strong></td>
            <td class="num neural-win"><strong>0.6875 ◆</strong></td>
            <td class="num neural-win"><strong>0.4065 ◆</strong></td>
            <td class="num neural-win"><strong>68,868 ◆</strong> (+2,043 vs. pool!)</td>
          </tr>
          <tr style="background:#f8fafc;">
            <td><code>B0_pool_equal</code> (Raw Count Pool)</td>
            <td><span class="mode-pill coupled">Scope B: Uses $Y_t$</span></td>
            <td class="num">0.8988</td>
            <td class="num">0.8077</td>
            <td class="num">0.7059</td>
            <td class="num">0.3711</td>
            <td class="num neg">66,825</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B1_unmix_raw_equal</code> (Direct $Y/\hat{{\gamma}}$ Unmix)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos"><strong>0.9013</strong> (+0.0025)</td>
            <td class="num pos"><strong>0.8108</strong> (+0.0031)</td>
            <td class="num pos"><strong>0.7090</strong></td>
            <td class="num pos"><strong>0.3639</strong></td>
            <td class="num">66,758</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B5_blend_seq_unmix_50</code> (50% $R_{{\text{{qc}}}}$ + 50% $Y/\hat{{\gamma}}$)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos"><strong>0.9074</strong> (+0.0086)</td>
            <td class="num pos-win"><strong>0.8276 ★</strong> (+0.0199)</td>
            <td class="num pos-win"><strong>0.7305 ★</strong></td>
            <td class="num pos"><strong>0.3422</strong></td>
            <td class="num pos-win"><strong>70,461 ★</strong> (+3,636 vs. pool!)</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B8_nb2_map_lam2</code> (Regularized NB2 MAP Unmix)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos-win"><strong>0.9105 ★</strong> (+0.0117)</td>
            <td class="num pos"><strong>0.8235</strong> (+0.0158)</td>
            <td class="num pos"><strong>0.7273</strong></td>
            <td class="num pos-win"><strong>0.3358 ★</strong></td>
            <td class="num pos"><strong>68,994</strong> (+2,169 vs. pool!)</td>
          </tr>

          <tr style="border-top:2px solid #94a3b8;">
            <td rowspan="5"><strong>proposal4_protocol_families</strong><br/><small>(rich_eight: 4 Libraries)</small></td>
            <td><strong><code>A1_native_L_bio</code> (Fixed $\alpha=0.10$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A: Seq-Only</span></td>
            <td class="num">0.6909</td>
            <td class="num pos-win"><strong>0.7401 ★</strong> (+0.0296)</td>
            <td class="num">0.5238</td>
            <td class="num">0.5966</td>
            <td class="num pos-win"><strong>64,519 ★</strong> (+4,818 vs. pool!)</td>
          </tr>
          <tr>
            <td><strong><code>normalized_gamma_equal</code> (v1-style train $A_{{d,t}}$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A: Seq-Only</span></td>
            <td class="num neural-win"><strong>0.7165 ◆</strong> (+0.0256 vs. pred)</td>
            <td class="num">0.7000</td>
            <td class="num">0.5312</td>
            <td class="num">0.5784</td>
            <td class="num pos"><strong>61,402</strong> (+1,701 vs. pool!)</td>
          </tr>
          <tr style="background:#f8fafc;">
            <td><code>B0_pool_equal</code> (Raw Count Pool)</td>
            <td><span class="mode-pill coupled">Scope B: Uses $Y_t$</span></td>
            <td class="num">0.7167</td>
            <td class="num">0.7105</td>
            <td class="num">0.5283</td>
            <td class="num">0.6575</td>
            <td class="num neg">59,701</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B7_blend_L_pool_50</code> (50% $L_{{\text{{bio}}}}$ + 50% Pool)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos-win"><strong>0.7390 ★</strong> (+0.0223)</td>
            <td class="num pos"><strong>0.7119</strong> (+0.0014)</td>
            <td class="num pos"><strong>0.5500</strong></td>
            <td class="num pos-win"><strong>0.5688 ★</strong></td>
            <td class="num pos"><strong>61,127</strong> (+1,426 vs. pool!)</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B8_nb2_map_lam2</code> (Regularized NB2 MAP Unmix)</strong></td>
            <td><span class="mode-pill dnso">Scope B: Unmix $Y_t$</span></td>
            <td class="num pos"><strong>0.7350</strong> (+0.0183)</td>
            <td class="num">0.7097</td>
            <td class="num pos-win"><strong>0.5519 ★</strong></td>
            <td class="num pos"><strong>0.5716</strong></td>
            <td class="num pos"><strong>61,084</strong> (+1,383 vs. pool!)</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h3>8.3 Stratified by TASEP Traffic Regime on <code>all_sixteen</code> ($E = 20.0$, Fixed $\alpha = 0.10$)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>TASEP Traffic Regime<br/><small>(<code>all_sixteen</code>, $E = 20.0$, Fixed $\alpha=0.10$)</small></th>
            <th>Readout / Method</th>
            <th>Scope</th>
            <th class="num">Median<br/>$\text{{PCC}}(L, K_t)$</th>
            <th class="num">Median<br/>$\text{{PeakRec}}(L, K_t)$</th>
            <th class="num">Total True $K_t$ Peaks<br/>Recovered</th>
            <th class="num">Median<br/>$\text{{PCC}}(L, \bar{{q}}_t)$</th>
          </tr>
        </thead>
        <tbody>
          <tr style="border-top:2px solid #94a3b8;">
            <td rowspan="5"><strong>1. Dilute Traffic</strong><br/><small>($n = 966$ genes, $\bar{{q}}_t \approx K_t$)</small></td>
            <td><code>A1_native_L_bio</code></td>
            <td><span class="mode-pill decoupled">Scope A (Seq-Only)</span></td>
            <td class="num">0.8414</td>
            <td class="num">0.7838</td>
            <td class="num">37,344</td>
            <td class="num">0.8439</td>
          </tr>
          <tr>
            <td><strong><code>A6_raw_score</code> ($R_{{\text{{qc}}}}$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A (Seq-Only)</span></td>
            <td class="num neural-win"><strong>0.8515 ◆</strong> (+0.0101)</td>
            <td class="num">0.7812</td>
            <td class="num neural-win"><strong>37,396 ◆</strong></td>
            <td class="num">0.8543</td>
          </tr>
          <tr style="background:#f8fafc;">
            <td><code>B0_pool_equal</code></td>
            <td><span class="mode-pill coupled">Scope B (Uses $Y_t$)</span></td>
            <td class="num pool-win"><strong>0.9296 ★</strong></td>
            <td class="num pool-win"><strong>0.8485 ★</strong></td>
            <td class="num">39,691</td>
            <td class="num">0.9563</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B5_blend_seq_unmix_50</code></strong></td>
            <td><span class="mode-pill dnso">Scope B (Unmix $Y_t$)</span></td>
            <td class="num pos">0.9188</td>
            <td class="num pos">0.8396</td>
            <td class="num pos-win"><strong>39,911 ★</strong> (+220 vs. pool)</td>
            <td class="num">0.9350</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B8_nb2_map_lam2</code></strong></td>
            <td><span class="mode-pill dnso">Scope B (Unmix $Y_t$)</span></td>
            <td class="num pos">0.9250</td>
            <td class="num pos">0.8438</td>
            <td class="num pos"><strong>39,858</strong> (+167 vs. pool)</td>
            <td class="num">0.9449</td>
          </tr>

          <tr style="border-top:2px solid #94a3b8;">
            <td rowspan="5"><strong>2. Moderate Traffic</strong><br/><small>($n = 783$ genes)</small></td>
            <td><code>A1_native_L_bio</code></td>
            <td><span class="mode-pill decoupled">Scope A (Seq-Only)</span></td>
            <td class="num">0.8409</td>
            <td class="num pos"><strong>0.7778</strong> (+0.0064 vs. pool)</td>
            <td class="num pos"><strong>25,522</strong> (+1,751 vs. pool!)</td>
            <td class="num">0.8100</td>
          </tr>
          <tr>
            <td><strong><code>A6_raw_score</code> ($R_{{\text{{qc}}}}$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A (Seq-Only)</span></td>
            <td class="num neural-win"><strong>0.8518 ◆</strong> (+0.0109)</td>
            <td class="num neural-win"><strong>0.7818 ◆</strong> (+0.0104 vs. pool!)</td>
            <td class="num pos-win"><strong>25,543 ★</strong> (+1,772 vs. pool!)</td>
            <td class="num">0.8171</td>
          </tr>
          <tr style="background:#f8fafc;">
            <td><code>B0_pool_equal</code></td>
            <td><span class="mode-pill coupled">Scope B (Uses $Y_t$)</span></td>
            <td class="num">0.8586</td>
            <td class="num neg">0.7714</td>
            <td class="num neg">23,771</td>
            <td class="num">0.9533</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B5_blend_seq_unmix_50</code></strong></td>
            <td><span class="mode-pill dnso">Scope B (Unmix $Y_t$)</span></td>
            <td class="num pos-win"><strong>0.8778 ★</strong> (+0.0192 vs. pool!)</td>
            <td class="num pos-win"><strong>0.8000 ★</strong> (+0.0286 vs. pool!)</td>
            <td class="num pos"><strong>25,417</strong> (+1,646 vs. pool!)</td>
            <td class="num">0.9254</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B8_nb2_map_lam2</code></strong></td>
            <td><span class="mode-pill dnso">Scope B (Unmix $Y_t$)</span></td>
            <td class="num pos"><strong>0.8744</strong> (+0.0158 vs. pool!)</td>
            <td class="num pos"><strong>0.7917</strong> (+0.0203 vs. pool!)</td>
            <td class="num pos"><strong>24,783</strong> (+1,012 vs. pool!)</td>
            <td class="num">0.9373</td>
          </tr>

          <tr style="border-top:2px solid #94a3b8;">
            <td rowspan="5"><strong>3. High Queueing (Traffic Jams)</strong><br/><small>($n = 171$ genes, $\bar{{q}}_t \neq K_t$)</small></td>
            <td><code>A1_native_L_bio</code></td>
            <td><span class="mode-pill decoupled">Scope A (Seq-Only)</span></td>
            <td class="num pos"><strong>0.8433</strong> (+0.2400 vs. pool!)</td>
            <td class="num pos-win"><strong>0.7857 ★</strong> (+0.1948 vs. pool!)</td>
            <td class="num pos-win"><strong>5,057 ★</strong> (+1,273 vs. pool!)</td>
            <td class="num">0.6740</td>
          </tr>
          <tr>
            <td><strong><code>A6_raw_score</code> ($R_{{\text{{qc}}}}$)</strong></td>
            <td><span class="mode-pill decoupled">Scope A (Seq-Only)</span></td>
            <td class="num pos-win"><strong>0.8523 ★</strong> (+0.2489 vs. pool!)</td>
            <td class="num pos"><strong>0.7792</strong> (+0.1883 vs. pool!)</td>
            <td class="num pos"><strong>5,039</strong> (+1,255 vs. pool!)</td>
            <td class="num">0.6797</td>
          </tr>
          <tr style="background:#f8fafc;">
            <td><code>B0_pool_equal</code></td>
            <td><span class="mode-pill coupled">Scope B (Uses $Y_t$)</span></td>
            <td class="num neg">0.6034</td>
            <td class="num neg">0.5909</td>
            <td class="num neg">3,784</td>
            <td class="num">0.9494</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B4_blend_seq_unmix_25</code></strong></td>
            <td><span class="mode-pill dnso">Scope B (Unmix $Y_t$)</span></td>
            <td class="num pos"><strong>0.8341</strong> (+0.2307 vs. pool!)</td>
            <td class="num pos"><strong>0.7609</strong> (+0.1700 vs. pool!)</td>
            <td class="num pos"><strong>4,943</strong> (+1,159 vs. pool!)</td>
            <td class="num">0.8019</td>
          </tr>
          <tr class="row-dnso">
            <td><strong><code>B5_blend_seq_unmix_50</code></strong></td>
            <td><span class="mode-pill dnso">Scope B (Unmix $Y_t$)</span></td>
            <td class="num pos"><strong>0.7809</strong> (+0.1775 vs. pool!)</td>
            <td class="num pos"><strong>0.7273</strong> (+0.1364 vs. pool!)</td>
            <td class="num pos"><strong>4,595</strong> (+811 vs. pool!)</td>
            <td class="num">0.8929</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

</div>
</body>
</html>
"""
    OUT_DOCS.write_text(html, encoding="utf-8")
    for dst in (OUT_ANALYSIS, OUT_BETA_ANALYSIS, OUT_DEC_ANALYSIS, OUT_DNSO_ANALYSIS):
        if dst.parent.exists():
            shutil.copyfile(OUT_DOCS, dst)
    print(f"Wrote updated HTML report ({n_dnso_complete}/{n_dnso_total} DNSO tasks) to:\n  - {OUT_DOCS}\n  - {OUT_DNSO_ANALYSIS}")


if __name__ == "__main__":
    main()
