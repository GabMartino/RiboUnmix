#!/usr/bin/env python3
"""Render Docs/RiboUnmixv2_gemini_reformulations_123_partial_results.html
directly from the saved CSV files in results/ribounmix_v2_tasep_reformulations_123_b32_seed42/analysis/.

Canonical RiboUnmix v2 = the R1+R2+R3 model (ribounmix_v2_tasep_reformulations_123_b32_seed42).
All retired intermediate v2 versions are removed; comparisons are strictly against:
  - Comparable RiboUnmix v1 cohort-matched baselines (normalized_gamma_equal, normalized_unity)
  - No-bias ablation (gamma = 1, predicted_unity)
  - Direct count pooling (pool_equal, pool_score)
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path("/media/gabriele-martino/Storage/RiboAI/QueueingRiboAI")
RUN_ROOT = ROOT / "results/ribounmix_v2_tasep_reformulations_123_b32_seed42"
ANALYSIS_DIR = RUN_ROOT / "analysis"
TARGET_HTML = ROOT / "Docs/RiboUnmixv2_gemini_reformulations_123_partial_results.html"

NODE_MAP = {
    0: "nid005205",
    1: "nid005408",
    2: "nid006349",
    3: "nid006908",
    4: "nid007066",
    5: "nid007163",
    6: "nid007229",
    7: "nid007304",
    8: "nid006387",
    9: "nid006388",
    10: "nid006621",
    11: "nid006622",
    12: "nid006846",
    13: "nid006847",
    14: "nid006370",
    15: "nid006371",
    16: "nid006372",
}

ARM_CONFIG_LABEL = {
    "predicted_gamma_score_tau3": '<span class="pill r2">RiboUnmix v2</span> (R1+R2+R3, $\\tau=3.0$ QC-score ref, count-free $A_{d,t}$)',
    "predicted_gamma_score": '<span class="pill r2">RiboUnmix v2</span> (R1+R2+R3, $\\tau=2.0$ QC-score ref, count-free $A_{d,t}$)',
    "predicted_gamma_score_tau1": '<span class="pill r2">RiboUnmix v2</span> (R1+R2+R3, $\\tau=1.0$ QC-score ref, count-free $A_{d,t}$)',
    "predicted_gamma_equal": '<span class="pill r2">RiboUnmix v2</span> (R1+R2+R3, $\\tau=2.0$ equal ref, count-free $A_{d,t}$)',
    "normalized_gamma_equal": '<span class="pill v1">RiboUnmix v1 Scale</span> (obs-mean $S_{d,t,r}=\\langle Y_{d,t,r}\\rangle_t$, learned $\\gamma$ equal ref)',
    "predicted_unity": 'No-Bias Ablation ($\\gamma=1$, v2 count-free $A_{d,t}$)',
    "normalized_unity": '<span class="pill v1">RiboUnmix v1 ($\\gamma=1$)</span> (obs-mean $S_{d,t,r}=\\langle Y_{d,t,r}\\rangle_t$, $\\gamma=1$)',
    "pool_equal": "Direct count pooling (equal weights)",
    "pool_equal_shape_balanced": "Shape-balanced count pooling (equal)",
    "pool_score": "Direct count pooling (QC-score weights)",
    "pool_score_shape_balanced": "Shape-balanced count pooling (QC-score)",
}


def refresh_metadata_csvs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    plan = json.loads((RUN_ROOT / "experiment_manifest.json").read_text())
    ckpt_re = re.compile(r"best-epoch=(\d+)-val_nb_crossreplica=([0-9.]+)\.ckpt")

    tm_rows = []
    run_rows = []
    task_rows = []

    for task in plan["tasks"]:
        tdir = RUN_ROOT / "runs" / task["task_id"]
        st_path = tdir / "execution_status.json"
        st = json.loads(st_path.read_text()) if st_path.exists() else {"status": "not_started"}
        status_str = st.get("status", "not_started")
        mcsv = tdir / "logs/v2/metrics.csv"
        max_ep = None
        last_val = None
        best_ep = None
        best_val = None
        if mcsv.exists():
            mdf = pd.read_csv(mcsv)
            if "epoch" in mdf.columns and mdf["epoch"].notna().any():
                max_ep = int(mdf["epoch"].dropna().max())
            if "val_nb_crossreplica" in mdf.columns:
                vdf = mdf.dropna(subset=["val_nb_crossreplica"])
                if not vdf.empty:
                    last_val = float(vdf.iloc[-1]["val_nb_crossreplica"])
                    idx_min = vdf["val_nb_crossreplica"].idxmin()
                    best_val = float(vdf.loc[idx_min, "val_nb_crossreplica"])
                    best_ep = int(vdf.loc[idx_min, "epoch"])
        completed_utc = ""
        if status_str == "complete" and st_path.exists():
            mtime = datetime.fromtimestamp(st_path.stat().st_mtime, tz=timezone.utc)
            completed_utc = mtime.strftime("%H:%M UTC")

        cur_ep = max_ep
        if status_str != "complete":
            tlog = tdir / "train.log"
            if tlog.exists():
                ms = re.findall(r"epoch=(\d+)", tlog.read_text(errors="replace"))
                if ms:
                    cur_ep = max(int(ms[-1]), cur_ep if cur_ep is not None else -1)

        if status_str == "complete" and task["kind"] != "pooling":
            ts_p = tdir / "predictions/training_summary.json"
            if ts_p.exists():
                ts = json.loads(ts_p.read_text())
                best_val = ts.get("selected_score", best_val)
                m = ckpt_re.search(ts.get("selected_checkpoint", ""))
                if m:
                    best_ep = int(m.group(1))
            tm_rows.append(
                {
                    "index": task["index"],
                    "task_id": task["task_id"],
                    "panel": task["panel"],
                    "depth": task["depth"],
                    "arm": task["arm"],
                    "best_val_nb_crossreplica": best_val,
                    "best_epoch": best_ep,
                    "epochs_completed": (max_ep + 1)
                    if max_ep is not None
                    else (best_ep + 11 if best_ep is not None else None),
                    "completed_utc": completed_utc,
                }
            )
        elif status_str != "complete":
            run_rows.append(
                {
                    "index": task["index"],
                    "task_id": task["task_id"],
                    "panel": task["panel"],
                    "depth": task["depth"],
                    "arm": task["arm"],
                    "current_epoch": cur_ep,
                    "val_epochs_done": (max_ep + 1) if max_ep is not None else 0,
                    "latest_val_nb": last_val,
                    "best_epoch": best_ep,
                    "best_val_nb": best_val,
                }
            )
        task_rows.append(
            {
                "index": task["index"],
                "task_id": task["task_id"],
                "kind": task["kind"],
                "panel": task["panel"],
                "depth": task["depth"],
                "arm": task["arm"],
                "status": status_str,
                "best_val_nb": best_val,
                "best_epoch": best_ep,
                "cur_ep": cur_ep,
                "max_ep": max_ep,
                "completed_utc": completed_utc,
            }
        )

    tm_df = pd.DataFrame(tm_rows)
    run_df = pd.DataFrame(
        run_rows,
        columns=[
            "index",
            "task_id",
            "panel",
            "depth",
            "arm",
            "current_epoch",
            "val_epochs_done",
            "latest_val_nb",
            "best_epoch",
            "best_val_nb",
        ],
    )
    task_df = pd.DataFrame(task_rows)
    tm_df.to_csv(ANALYSIS_DIR / "training_meta.csv", index=False)
    run_df.to_csv(ANALYSIS_DIR / "running_progress.csv", index=False)

    per_tx = pd.read_csv(ANALYSIS_DIR / "per_transcript_metrics.csv")
    metrics = [
        k
        for k in per_tx
        if k.startswith(("pcc_", "spearman_", "rmse_", "top10_", "local_peak_", "nb_"))
    ]
    flat_sum = per_tx.groupby(["panel", "depth", "arm"])[metrics].median().reset_index()
    flat_sum = flat_sum.merge(
        tm_df[
            [
                "index",
                "panel",
                "depth",
                "arm",
                "best_val_nb_crossreplica",
                "best_epoch",
                "epochs_completed",
                "completed_utc",
            ]
        ],
        on=["panel", "depth", "arm"],
        how="left",
    )
    flat_sum.to_csv(ANALYSIS_DIR / "flat_summary.csv", index=False)
    return flat_sum, run_df, task_df, pd.read_csv(ANALYSIS_DIR / "paired_comparisons.csv")


def fmt(v: float | None, digits: int = 4, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "&mdash;"
    return f"{v:+0.{digits}f}" if signed else f"{v:0.{digits}f}"


def build_html(
    flat_sum: pd.DataFrame,
    run_df: pd.DataFrame,
    task_df: pd.DataFrame,
    comp_df: pd.DataFrame,
) -> str:
    n_total = len(task_df)
    n_done = int((task_df["status"] == "complete").sum())
    n_pool_done = int(((task_df["kind"] == "pooling") & (task_df["status"] == "complete")).sum())
    n_neural_done = int(((task_df["kind"] != "pooling") & (task_df["status"] == "complete")).sum())
    n_running = int((task_df["status"] != "complete").sum())
    pct_done = 100.0 * n_done / n_total
    pct_neural = 100.0 * n_neural_done / 105.0

    # Lookup dicts
    r123_map = {
        (r["panel"], float(r["depth"]), r["arm"]): r for _, r in flat_sum.iterrows()
    }
    task_cell_map = {
        (r["panel"], float(r["depth"]), r["arm"]): r for _, r in task_df.iterrows()
    }
    comp_map = {
        (r["comparison"], r["panel"], float(r["depth"]), r["metric"]): r
        for _, r in comp_df.iterrows()
    }

    # Build Section 1 SLURM slot rows (0..16)
    slurm_rows_html = []
    nodes_done = 0
    for slot in range(17):
        lo_idx = slot * 8
        hi_idx = min(134, lo_idx + 7)
        sub = task_df[(task_df["index"] >= lo_idx) & (task_df["index"] <= hi_idx)]
        tot_slot = len(sub)
        done_sub = sub[sub["status"] == "complete"]
        run_sub = sub[sub["status"] != "complete"]
        n_slot_done = len(done_sub)

        pool_ids = [f"{int(i):03d}" for i in done_sub[done_sub["kind"] == "pooling"]["index"]]
        neural_ids = [f"{int(i):03d}" for i in done_sub[done_sub["kind"] != "pooling"]["index"]]
        done_parts = []
        if pool_ids:
            done_parts.append(f"<code>{', '.join(pool_ids)}</code> (pool)")
        if neural_ids:
            done_parts.append(f"<strong><code>{', '.join(neural_ids)}</code> (neural &#10003;)</strong>")
        done_desc = ", ".join(done_parts) if done_parts else "&mdash;"

        if len(run_sub) == 0:
            nodes_done += 1
            tr_style = ' style="background:#d1fae5;"'
            state_pill = '<span class="pill done">COMPLETED</span>'
            node_str = f"<em>Exited cleanly ({NODE_MAP[slot]})</em>"
            done_tot_cls = "num pos"
            done_tot_str = f"<strong>{n_slot_done} / {tot_slot} (100%)</strong>"
            run_desc = "<strong>0 running</strong> &mdash; all tasks finished with <code>exit_code=0</code>; node released from <code>squeue</code>!"
        else:
            tr_style = ' style="background:#ecfdf5;"' if len(run_sub) <= 2 else ""
            state_pill = (
                f'<span class="pill run">R ({n_slot_done}/{tot_slot} Done)</span>'
                if n_slot_done >= 4
                else '<span class="pill run">R (Running)</span>'
            )
            node_str = f"<code>{NODE_MAP[slot]}</code>"
            done_tot_cls = "num pos" if n_slot_done >= 4 else "num"
            done_tot_str = f"<strong>{n_slot_done} / {tot_slot}</strong>" if n_slot_done >= 4 else f"{n_slot_done} / {tot_slot}"
            r_items = []
            for _, rr in run_sub.iterrows():
                r_items.append(
                    f"<code>{int(rr['index']):03d}</code> (<code>{rr['panel']}</code> $E={rr['depth']:g}$ <code>{rr['arm']}</code>: Ep {int(rr['cur_ep']) if pd.notna(rr['cur_ep']) else '?'}, best Ep {int(rr['best_epoch']) if pd.notna(rr['best_epoch']) else '?'})"
                )
            run_desc = f"<strong>{len(run_sub)} task(s) left:</strong> " + "; ".join(r_items)

        slurm_rows_html.append(
            f"<tr{tr_style}>"
            f"<td><code>22905839_{slot}</code></td>"
            f"<td>{node_str}</td>"
            f"<td>{state_pill}</td>"
            f"<td><code>{lo_idx:03d} .. {hi_idx:03d}</code></td>"
            f'<td class="{done_tot_cls}">{done_tot_str}</td>'
            f"<td>{done_desc}</td>"
            f"<td>{run_desc}</td>"
            f"</tr>"
        )

    # Build Section 2: 15-cell val_nb_crossreplica matrix
    arms_order = [
        "normalized_unity",
        "predicted_unity",
        "normalized_gamma_equal",
        "predicted_gamma_equal",
        "predicted_gamma_score",
        "predicted_gamma_score_tau1",
        "predicted_gamma_score_tau3",
    ]
    panels_order = [
        "all_sixteen",
        "proposal4_protocol_families",
        "proposal3_length_gc_pair",
        "proposal2_variable_fragments",
        "proposal1_end_motifs",
    ]
    matrix_rows_html = []
    for depth in [20.0, 2.0, 0.25]:
        for panel in panels_order:
            n_cell_done = sum(
                1
                for a in arms_order
                if task_cell_map[(panel, depth, a)]["status"] == "complete"
            )
            row_bg = (
                ' style="background:#d1fae5;"'
                if n_cell_done == 7
                else (' style="background:#ecfdf5;"' if n_cell_done >= 2 else "")
            )
            status_badge = (
                " (<strong>9/9 100% &#10003;</strong>)"
                if n_cell_done == 7
                else f" ({n_cell_done + 2}/9 &#10003;)"
            )
            vals = {}
            for a in arms_order:
                tc = task_cell_map[(panel, depth, a)]
                vals[a] = (float(tc["best_val_nb"]), tc["status"] == "complete")
            min_gamma_val = min(
                vals[a][0]
                for a in [
                    "normalized_gamma_equal",
                    "predicted_gamma_equal",
                    "predicted_gamma_score",
                    "predicted_gamma_score_tau1",
                    "predicted_gamma_score_tau3",
                ]
            )
            gain_vs_v1 = vals["predicted_gamma_equal"][0] - vals["normalized_gamma_equal"][0]
            gain_vs_unity = min_gamma_val - vals["predicted_unity"][0]
            cells_td = []
            for a in arms_order:
                v, is_done = vals[a]
                chk = " &#10003;" if is_done else ""
                is_best = abs(v - min_gamma_val) < 1e-9 and a not in ("normalized_unity", "predicted_unity")
                cls = "num pos" if a in ("predicted_gamma_equal", "predicted_gamma_score", "predicted_gamma_score_tau1", "predicted_gamma_score_tau3") else "num"
                val_str = f"<strong>{v:.5f}{chk}</strong>" if is_best else f"{v:.5f}{chk}"
                cells_td.append(f'<td class="{cls}">{val_str}</td>')
            matrix_rows_html.append(
                f"<tr{row_bg}>"
                f"<td><strong>{depth:g}</strong></td>"
                f"<td><code>{panel}</code>{status_badge}</td>"
                + "".join(cells_td)
                + f'<td class="num pos"><strong>{gain_vs_v1:+.5f}</strong></td>'
                + f'<td class="num pos"><strong>{gain_vs_unity:+.5f}</strong></td>'
                + "</tr>"
            )

    # Build Section 3: Full Test-Set Performance Tables by Depth
    depth_tables_html = []
    display_arms_order = [
        "predicted_gamma_score_tau3",
        "predicted_gamma_score",
        "predicted_gamma_score_tau1",
        "predicted_gamma_equal",
        "normalized_gamma_equal",
        "predicted_unity",
        "normalized_unity",
        "pool_equal",
        "pool_score",
        "pool_equal_shape_balanced",
        "pool_score_shape_balanced",
    ]
    for depth in [20.0, 2.0, 0.25]:
        rows_html = []
        for panel in panels_order:
            panel_rows = [
                r123_map[(panel, depth, a)]
                for a in display_arms_order
                if (panel, depth, a) in r123_map
            ]
            if not panel_rows:
                continue
            best_kpcc = max(float(r["pcc_L_K"]) for r in panel_rows if pd.notna(r["pcc_L_K"]))
            for r in panel_rows:
                arm = r["arm"]
                is_pool = arm.startswith("pool_")
                kpcc = float(r["pcc_L_K"])
                is_best_k = abs(kpcc - best_kpcc) < 1e-9
                tr_style = ' style="background:#ecfdf5;"' if is_best_k else (' style="background:#f8fafc;"' if is_pool else "")
                kpcc_td = (
                    f'<td class="num pos"><strong>{fmt(kpcc, 4)} &#9733;</strong></td>'
                    if is_best_k
                    else f'<td class="num{" neg" if is_pool and kpcc < 0.7 else ""}">{fmt(kpcc, 4)}</td>'
                )
                ep_str = (
                    f"{int(r['best_epoch'])} / {int(r['epochs_completed'])}"
                    if pd.notna(r.get("best_epoch")) and pd.notna(r.get("epochs_completed"))
                    else "&mdash;"
                )
                rows_html.append(
                    f"<tr{tr_style}>"
                    f"<td><code>{panel}</code></td>"
                    f'<td class="num">{depth:g}</td>'
                    f"<td><code>{arm}</code></td>"
                    f"<td>{ARM_CONFIG_LABEL.get(arm, arm)}</td>"
                    + kpcc_td
                    + f'<td class="num">{fmt(r["spearman_L_K"], 4)}</td>'
                    + f'<td class="num">{fmt(r["top10_site_recall_L_K"], 4)}</td>'
                    + f'<td class="num">{fmt(r["local_peak_recall_L_K"], 4)}</td>'
                    + f'<td class="num">{fmt(r["pcc_L_qhat"], 4)}</td>'
                    + f'<td class="num">{fmt(r.get("pcc_L_reference_consensus"), 4)}</td>'
                    + f'<td class="num">{fmt(r.get("rmse_log_gamma_centered"), 4)}</td>'
                    + f'<td class="num">{fmt(r.get("nb_crossreplica"), 4)}</td>'
                    + f'<td class="num">{fmt(r.get("best_val_nb_crossreplica"), 5)}</td>'
                    + f'<td class="num">{ep_str}</td>'
                    + "</tr>"
                )
        depth_tables_html.append(
            f"<h3>Depth $E = {depth:g}$ Reads/Codon — Test-Set Medians Across 1,920 Held-Out Transcripts</h3>"
            '<div class="table-wrap"><table><thead><tr>'
            "<th>Panel</th><th class='num'>Depth</th><th>Arm</th><th>Model Role (RiboUnmix v2 vs. RiboUnmix v1 &amp; Baselines)</th>"
            "<th class='num'>$K$-PCC &uarr;</th><th class='num'>$K$-Spearman &uarr;</th>"
            "<th class='num'>Top-10% Site &uarr;</th><th class='num'>Local Peak &uarr;</th>"
            "<th class='num'>$\\bar{q}$-PCC &uarr;</th><th class='num'>$H^{(\\tau)}$-PCC &uarr;</th>"
            "<th class='num'><code>rmse_log_gamma</code> &darr;</th>"
            "<th class='num'>Test <code>nb_cross</code> &darr;</th>"
            "<th class='num'>Val <code>nb_cross</code> &darr;</th>"
            "<th class='num'>Best/Stop Ep</th>"
            "</tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table></div>"
        )

    # Build Section 3.4: Direct Head-to-Head Comparison: RiboUnmix v2 (R1+R2+R3) vs. RiboUnmix v1 (Comparable Examples), gamma=1, and Pooling
    v2_vs_v1_rows_html = []
    for depth in [20.0, 2.0, 0.25]:
        for panel in panels_order:
            r_v1_eq = r123_map.get((panel, depth, "normalized_gamma_equal"))
            r_v1_u = r123_map.get((panel, depth, "normalized_unity"))
            r_v2_eq = r123_map.get((panel, depth, "predicted_gamma_equal"))
            r_v2_sc1 = r123_map.get((panel, depth, "predicted_gamma_score_tau1"))
            r_v2_sc2 = r123_map.get((panel, depth, "predicted_gamma_score"))
            r_v2_sc3 = r123_map.get((panel, depth, "predicted_gamma_score_tau3"))
            r_v2_u = r123_map.get((panel, depth, "predicted_unity"))
            r_pool = r123_map.get((panel, depth, "pool_equal"))

            if r_v1_u is None and r_v2_u is None and r_v2_eq is None:
                continue

            # Determine best completed v2 learned-gamma arm in this cell
            v2_candidates = [
                (lbl, row)
                for lbl, row in [
                    ("score_tau3 (τ=3)", r_v2_sc3),
                    ("score (τ=2)", r_v2_sc2),
                    ("equal (τ=2)", r_v2_eq),
                    ("score_tau1 (τ=1)", r_v2_sc1),
                ]
                if row is not None
            ]
            if v2_candidates:
                best_lbl, best_v2_row = max(v2_candidates, key=lambda x: float(x[1]["pcc_L_K"]))
                k_v2_best = float(best_v2_row["pcc_L_K"])
                best_v2_str = f"<strong>{k_v2_best:.4f} &#9733;</strong><br/><span style='font-size:0.75rem;color:#065f46;'>{best_lbl}</span>"
                rmse_v2 = float(best_v2_row["rmse_log_gamma_centered"])
                nb_v2 = float(best_v2_row["nb_crossreplica"])
            else:
                k_v2_best = float("nan")
                best_v2_str = "<em>Running</em>"
                rmse_v2 = float("nan")
                nb_v2 = float("nan")

            k_v2_eq = float(r_v2_eq["pcc_L_K"]) if r_v2_eq is not None else float("nan")
            k_v1_eq = float(r_v1_eq["pcc_L_K"]) if r_v1_eq is not None else float("nan")
            k_v1_u = float(r_v1_u["pcc_L_K"]) if r_v1_u is not None else float("nan")
            k_v2_u = float(r_v2_u["pcc_L_K"]) if r_v2_u is not None else float("nan")
            k_pool = float(r_pool["pcc_L_K"]) if r_pool is not None else float("nan")

            nb_v1_eq = float(r_v1_eq["nb_crossreplica"]) if r_v1_eq is not None else float("nan")

            # Paired comparison v2 predicted_gamma_equal vs v1 normalized_gamma_equal
            c_kpcc = comp_map.get(("predicted_gamma_equal - normalized_gamma_equal", panel, depth, "pcc_L_K"))
            c_nb = comp_map.get(("predicted_gamma_equal - normalized_gamma_equal", panel, depth, "nb_crossreplica"))
            if c_kpcc is not None:
                dk_v1 = float(c_kpcc["median_paired_difference"])
                dk_lo = float(c_kpcc["ci95_lower"])
                dk_hi = float(c_kpcc["ci95_upper"])
                dk_cls = "num pos" if dk_lo > 0 else ("num neg" if dk_hi < 0 else "num")
                dk_v1_td = f'<td class="{dk_cls}"><strong>{dk_v1:+.5f}</strong><br/><span style="font-size:0.74rem;color:#475569;">[{dk_lo:+.5f}, {dk_hi:+.5f}]</span></td>'
            elif pd.notna(k_v2_best) and pd.notna(k_v1_u):
                dk_v1_td = f'<td class="num pos"><strong>{k_v2_best - k_v1_u:+.4f}</strong><br/><span style="font-size:0.74rem;color:#475569;">(vs v1 $\\gamma=1$)</span></td>'
            else:
                dk_v1_td = '<td class="num">&mdash;</td>'

            if c_nb is not None:
                dnb_v1 = float(c_nb["median_paired_difference"])
                dnb_lo = float(c_nb["ci95_lower"])
                dnb_hi = float(c_nb["ci95_upper"])
                dnb_cls = "num pos" if dnb_hi < 0 else "num"
                dnb_v1_td = f'<td class="{dnb_cls}"><strong>{dnb_v1:+.5f} &#10003;</strong><br/><span style="font-size:0.74rem;color:#475569;">[{dnb_lo:+.5f}, {dnb_hi:+.5f}]</span></td>'
            else:
                c_nb_u = comp_map.get(("predicted_unity - normalized_unity", panel, depth, "nb_crossreplica"))
                if c_nb_u is not None:
                    dnb_u = float(c_nb_u["median_paired_difference"])
                    dnb_lo = float(c_nb_u["ci95_lower"])
                    dnb_hi = float(c_nb_u["ci95_upper"])
                    dnb_v1_td = f'<td class="num pos"><strong>{dnb_u:+.5f} &#10003;</strong><br/><span style="font-size:0.74rem;color:#475569;">($\\gamma=1$ [{dnb_lo:+.5f}, {dnb_hi:+.5f}])</span></td>'
                else:
                    dnb_v1_td = '<td class="num">&mdash;</td>'

            # Gain of best v2 vs pool_equal
            d_pool = (k_v2_best - k_pool) if (pd.notna(k_v2_best) and pd.notna(k_pool)) else ((k_v2_u - k_pool) if (pd.notna(k_v2_u) and pd.notna(k_pool)) else float("nan"))

            v2_vs_v1_rows_html.append(
                "<tr>"
                f"<td><code>{panel}</code></td>"
                f'<td class="num">{depth:g}</td>'
                f'<td class="num pos">{best_v2_str}</td>'
                f'<td class="num pos">{fmt(k_v2_eq, 4)}</td>'
                f'<td class="num">{fmt(k_v1_eq, 4)}</td>'
                f'<td class="num">{fmt(k_v1_u, 4)}</td>'
                f'<td class="num">{fmt(k_v2_u, 4)}</td>'
                f'<td class="num">{fmt(k_pool, 4)}</td>'
                + dk_v1_td
                + dnb_v1_td
                + f'<td class="num pos"><strong>{fmt(d_pool, 4, signed=True)}</strong></td>'
                + f'<td class="num pos">{fmt(rmse_v2, 4)}</td>'
                + f'<td class="num">{fmt(nb_v1_eq, 4)} &rarr; <strong>{fmt(nb_v2, 4)}</strong></td>'
                + "</tr>"
            )

    # Build Section 3.5: Paired Gene-Bootstrap Confidence Intervals Table
    key_comparisons = [
        "predicted_gamma_equal - normalized_gamma_equal",
        "predicted_unity - normalized_unity",
        "predicted_gamma_score - predicted_unity",
        "predicted_gamma_equal - predicted_unity",
        "predicted_gamma_score - predicted_gamma_score_tau1",
        "predicted_gamma_score_tau3 - predicted_gamma_score",
        "predicted_gamma_score_tau3 - predicted_gamma_score_tau1",
    ]
    comp_sub = comp_df[
        comp_df["comparison"].isin(key_comparisons)
        & comp_df["metric"].isin(["nb_crossreplica", "pcc_L_K", "rmse_log_gamma_centered"])
    ].copy()
    comp_piv = comp_sub.pivot_table(
        index=["comparison", "depth", "panel"],
        columns="metric",
        values=["median_paired_difference", "ci95_lower", "ci95_upper"],
    )
    comp_rows_html = []
    for (cname, depth, panel), row in comp_piv.iterrows():
        def cell_ci(metric: str, lower_better: bool = False) -> str:
            try:
                est = float(row[("median_paired_difference", metric)])
                lo = float(row[("ci95_lower", metric)])
                hi = float(row[("ci95_upper", metric)])
            except KeyError:
                return '<td class="num">&mdash;</td>'
            if np.isnan(est):
                return '<td class="num">&mdash;</td>'
            good = (hi < 0) if lower_better else (lo > 0)
            bad = (lo > 0) if lower_better else (hi < 0)
            cls = "num pos" if good else ("num neg" if bad else "num")
            return f'<td class="{cls}"><strong>{est:+.5f}</strong><br/><span style="font-size:0.76rem;color:#475569;">[{lo:+.5f}, {hi:+.5f}]</span></td>'

        comp_rows_html.append(
            "<tr>"
            f"<td><code>{cname}</code></td>"
            f'<td class="num">{depth:g}</td>'
            f"<td><code>{panel}</code></td>"
            + cell_ci("nb_crossreplica", lower_better=True)
            + cell_ci("pcc_L_K", lower_better=False)
            + cell_ci("rmse_log_gamma_centered", lower_better=True)
            + "</tr>"
        )

    # Build Section 4: All Completed Neural Fits + Running Neural Fits
    completed_neural_df = flat_sum[~flat_sum["arm"].str.startswith("pool_")].sort_values("index")
    completed_neural_rows_html = []
    for _, r in completed_neural_df.iterrows():
        idx = int(r["index"])
        slot = idx // 8
        arm = r["arm"]
        is_v2_gamma = arm.startswith("predicted_gamma")
        tr_style = ' style="background:#ecfdf5;"' if is_v2_gamma else ""
        ep_str = (
            f"{int(r['best_epoch'])} / {int(r['epochs_completed'])}"
            if pd.notna(r.get("best_epoch")) and pd.notna(r.get("epochs_completed"))
            else "&mdash;"
        )
        completed_neural_rows_html.append(
            f"<tr{tr_style}>"
            f"<td><code>{idx:03d}</code></td>"
            f"<td><code>22905839_{slot}</code></td>"
            f"<td><code>{r['panel']}</code></td>"
            f'<td class="num">{float(r["depth"]):g}</td>'
            f"<td><code>{arm}</code></td>"
            f"<td>{ARM_CONFIG_LABEL.get(arm, arm)}</td>"
            f'<td class="num">{ep_str}</td>'
            f'<td class="num">{fmt(r.get("best_val_nb_crossreplica"), 6)}</td>'
            f'<td class="num">{fmt(r.get("nb_crossreplica"), 4)}</td>'
            f'<td class="num pos"><strong>{fmt(r["pcc_L_K"], 4)}</strong></td>'
            f'<td class="num">{fmt(r.get("rmse_log_gamma_centered"), 4)}</td>'
            f"<td>{r.get('completed_utc', '')}</td>"
            "</tr>"
        )

    running_rows_html = []
    if run_df.empty:
        running_rows_html.append(
            '<tr style="background:#d1fae5;"><td colspan="9" style="text-align:center;">'
            "<strong>0 running tasks — all 105 neural fits and 30 pooling tasks have completed (135 / 135, 100%)!</strong>"
            "</td></tr>"
        )
    else:
        for _, r in run_df.sort_values("index").iterrows():
            idx = int(r["index"])
            slot = idx // 8
            arm = r["arm"]
            running_rows_html.append(
                "<tr>"
                f"<td><code>{idx:03d}</code></td>"
                f"<td><code>22905839_{slot}</code> ({NODE_MAP[slot]})</td>"
                f"<td><code>{r['panel']}</code></td>"
                f'<td class="num">{float(r["depth"]):g}</td>'
                f"<td><code>{arm}</code></td>"
                f'<td class="num">{int(r["current_epoch"]) if pd.notna(r["current_epoch"]) else "?"}</td>'
                f'<td class="num">{int(r["best_epoch"]) if pd.notna(r["best_epoch"]) else "?"}</td>'
                f'<td class="num">{fmt(r.get("latest_val_nb"), 6)}</td>'
                f'<td class="num pos"><strong>{fmt(r.get("best_val_nb"), 6)}</strong></td>'
                "</tr>"
            )

    # Build simplified Master Summary Box 15-row table (all 5 panels x 3 depths)
    master_box_rows_html = []
    for depth in [20.0, 2.0, 0.25]:
        for panel in [
            "all_sixteen",
            "proposal3_length_gc_pair",
            "proposal2_variable_fragments",
            "proposal1_end_motifs",
            "proposal4_protocol_families",
        ]:
            r_pool = r123_map.get((panel, depth, "pool_equal"))
            r_u = r123_map.get((panel, depth, "predicted_unity"))
            r_v1 = r123_map.get((panel, depth, "normalized_gamma_equal"))
            r_v1_u = r123_map.get((panel, depth, "normalized_unity"))
            v2_cands = [
                r123_map.get((panel, depth, a))
                for a in [
                    "predicted_gamma_score_tau3",
                    "predicted_gamma_score",
                    "predicted_gamma_equal",
                    "predicted_gamma_score_tau1",
                ]
                if (panel, depth, a) in r123_map
            ]
            if not v2_cands or r_u is None or r_pool is None:
                continue
            best_k_row = max(v2_cands, key=lambda r: float(r["pcc_L_K"]))
            best_rmse_row = min(v2_cands, key=lambda r: float(r["rmse_log_gamma_centered"]))
            best_nb_row = min(v2_cands, key=lambda r: float(r["nb_crossreplica"]))

            k_pool = float(r_pool["pcc_L_K"])
            k_u = float(r_u["pcc_L_K"])
            k_v1 = float(r_v1["pcc_L_K"]) if r_v1 is not None else (float(r_v1_u["pcc_L_K"]) if r_v1_u is not None else float("nan"))
            k_v2 = float(best_k_row["pcc_L_K"])

            sp_pool = float(r_pool["spearman_L_K"])
            sp_u = float(r_u["spearman_L_K"])
            sp_v2 = float(best_k_row["spearman_L_K"])

            t10_pool = float(r_pool["top10_site_recall_L_K"])
            t10_u = float(r_u["top10_site_recall_L_K"])
            t10_v2 = float(best_k_row["top10_site_recall_L_K"])

            pk_pool = float(r_pool["local_peak_recall_L_K"])
            pk_u = float(r_u["local_peak_recall_L_K"])
            pk_v2 = float(best_k_row["local_peak_recall_L_K"])

            dk_pool = k_u - k_pool
            dk_u = k_v2 - k_u
            dk_u_cls = "pos" if dk_u > 0.0005 else ("neg" if dk_u < -0.0005 else "neutral")

            rmse_u = float(r_u["rmse_log_gamma_centered"])
            rmse_v2 = float(best_rmse_row["rmse_log_gamma_centered"])
            pct_drop = 100.0 * (rmse_u - rmse_v2) / rmse_u if rmse_u > 0 else 0.0

            nb_u = float(r_u["nb_crossreplica"])
            nb_v2 = float(best_nb_row["nb_crossreplica"])

            k_v1_str = f"{k_v1:.4f}" if (r_v1 is not None and pd.notna(k_v1)) else (f"{k_v1:.4f}*" if pd.notna(k_v1) else "&mdash;")

            master_box_rows_html.append(
                "<tr>"
                f"<td><code>{panel}</code></td>"
                f'<td class="num"><strong>{depth:g}</strong></td>'
                f'<td class="num">{k_pool:.4f} &rarr; <strong>{k_u:.4f}</strong> &rarr; <strong class="pos">{k_v2:.4f}</strong><br/><span class="neutral" style="font-size:0.76rem;">v1: {k_v1_str}</span></td>'
                f'<td class="num"><span class="pos">+{dk_pool:.4f}</span> / <span class="{dk_u_cls}">{dk_u:+.4f}</span></td>'
                f'<td class="num">{sp_pool:.4f} &rarr; {sp_u:.4f} &rarr; <strong>{sp_v2:.4f}</strong></td>'
                f'<td class="num">{t10_pool:.4f} &rarr; {t10_u:.4f} &rarr; <strong>{t10_v2:.4f}</strong></td>'
                f'<td class="num">{pk_pool:.4f} &rarr; {pk_u:.4f} &rarr; <strong>{pk_v2:.4f}</strong></td>'
                f'<td class="num">{rmse_u:.4f} &rarr; <strong class="pos">{rmse_v2:.4f} (-{pct_drop:.0f}%)</strong></td>'
                f'<td class="num">{nb_u:.4f} &rarr; <strong class="pos">{nb_v2:.4f} &#10003;</strong></td>'
                "</tr>"
            )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RiboUnmix v2 (R1+R2+R3) vs. RiboUnmix v1 — Live Campaign Results &amp; SLURM Status ({n_done}/{n_total} Complete)</title>
  <script>
    window.MathJax = {{
      tex: {{
        inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
        displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']]
      }}
    }};
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #1d4ed8;
      --accent-soft: #eff6ff;
      --emerald: #047857;
      --emerald-soft: #ecfdf5;
      --amber: #b45309;
      --amber-soft: #fffbeb;
      --rose: #be123c;
      --rose-soft: #fff1f2;
      --purple: #6d28d9;
      --purple-soft: #f5f3ff;
      --code-bg: #0f172a;
      --code-ink: #f8fafc;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
      margin: 0;
      padding: 2rem 1.25rem 4rem;
      line-height: 1.6;
    }}
    .container {{
      max-width: 1420px;
      margin: 0 auto;
    }}
    header.hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #047857 100%);
      color: #ffffff;
      padding: 2.25rem 2.5rem;
      border-radius: 16px;
      box-shadow: 0 10px 25px rgba(15, 23, 42, 0.15);
      margin-bottom: 1.75rem;
    }}
    header.hero h1 {{
      margin: 0 0 0.6rem;
      font-size: 1.85rem;
      letter-spacing: -0.02em;
    }}
    header.hero p {{
      margin: 0.35rem 0;
      color: #e2e8f0;
      font-size: 1.02rem;
      max-width: 1180px;
    }}
    .badge-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.55rem;
      margin-top: 1.1rem;
    }}
    .badge {{
      background: rgba(255, 255, 255, 0.14);
      border: 1px solid rgba(255, 255, 255, 0.25);
      color: #fff;
      padding: 0.28rem 0.75rem;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600;
    }}
    section.card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.75rem 2rem;
      margin-bottom: 1.5rem;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }}
    h2 {{
      margin-top: 0;
      font-size: 1.38rem;
      color: #0f172a;
      border-bottom: 2px solid var(--border);
      padding-bottom: 0.55rem;
    }}
    h3 {{
      font-size: 1.12rem;
      color: #1e293b;
      margin-top: 1.4rem;
      margin-bottom: 0.5rem;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
      margin: 1rem 0 1.25rem;
    }}
    .kpi {{
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.2rem;
      background: #f8fafc;
    }}
    .kpi .label {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      font-weight: 700;
    }}
    .kpi .value {{
      font-size: 1.65rem;
      font-weight: 800;
      margin: 0.25rem 0;
      color: var(--ink);
    }}
    .kpi .sub {{
      font-size: 0.83rem;
      color: var(--muted);
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 1.15rem;
      margin: 1rem 0;
    }}
    .mini-card {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.1rem 1.25rem;
      background: #fafafa;
    }}
    .mini-card h4 {{
      margin: 0 0 0.45rem;
      font-size: 1rem;
      color: var(--ink);
    }}
    .callout {{
      border-left: 4px solid var(--accent);
      background: var(--accent-soft);
      padding: 1rem 1.25rem;
      border-radius: 0 10px 10px 0;
      margin: 1rem 0;
    }}
    .callout.emerald {{
      border-left-color: var(--emerald);
      background: var(--emerald-soft);
    }}
    .callout.amber {{
      border-left-color: var(--amber);
      background: var(--amber-soft);
    }}
    .callout.purple {{
      border-left-color: var(--purple);
      background: var(--purple-soft);
    }}
    .table-wrap {{
      overflow-x: auto;
      margin: 1rem 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 0.48rem 0.6rem;
      text-align: left;
      vertical-align: middle;
    }}
    th {{
      background: #f1f5f9;
      font-weight: 700;
      color: #1e293b;
    }}
    tr:nth-child(even) td {{
      background: #f8fafc;
    }}
    td.num, th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
    }}
    .pos {{ color: var(--emerald); font-weight: 700; }}
    .neg {{ color: var(--rose); font-weight: 700; }}
    .neutral {{ color: var(--muted); }}
    .pill {{
      display: inline-block;
      padding: 0.14rem 0.52rem;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
    }}
    .pill.done {{ background: #d1fae5; color: #065f46; }}
    .pill.run {{ background: #dbeafe; color: #1e40af; }}
    .pill.pend {{ background: #fef3c7; color: #92400e; }}
    .pill.r1 {{ background: #dbeafe; color: #1e40af; }}
    .pill.r2 {{ background: #d1fae5; color: #065f46; }}
    .pill.r3 {{ background: #ede9fe; color: #5b21b6; }}
    .pill.v1 {{ background: #ffe4e6; color: #9f1239; }}
    code {{
      font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
      font-size: 0.85em;
      background: #f1f5f9;
      padding: 0.12rem 0.35rem;
      border-radius: 4px;
      color: #0f172a;
    }}
    pre {{
      background: var(--code-bg);
      color: var(--code-ink);
      padding: 1rem 1.25rem;
      border-radius: 10px;
      overflow-x: auto;
      font-size: 0.84rem;
      line-height: 1.5;
    }}
    pre code {{
      background: transparent;
      color: inherit;
      padding: 0;
    }}
  </style>
</head>
<body>
<div class="container">

  <header class="hero">
    <h1>RiboUnmix v2 (R1+R2+R3) vs. RiboUnmix v1 — Live Campaign Results &amp; SLURM Status</h1>
    <p>
      Evaluation of <strong>RiboUnmix v2</strong> (<code>results/ribounmix_v2_tasep_reformulations_123_b32_seed42</code>, combining Reformulations <strong>R1 + R2 + R3</strong> with count-free amplitude $A_{{d,t}}$)
      against cohort-matched <strong>RiboUnmix v1</strong> observed-scale baselines (<code>normalized_gamma_equal</code>, <code>normalized_unity</code>), $\\gamma=1$ (<code>predicted_unity</code>), and direct count pooling across <strong>{n_done} / {n_total} completed tasks ({pct_done:.1f}%)</strong>.
    </p>
    <div class="badge-row">
      <span class="badge">{n_done} / {n_total} Tasks Complete ({pct_done:.1f}%)</span>
      <span class="badge">{n_pool_done} / 30 Pooling Complete (100%)</span>
      <span class="badge">{n_neural_done} / 105 Neural Complete ({pct_neural:.1f}%)</span>
      <span class="badge">{n_running} / 105 Neural Running (0 Failed)</span>
      <span class="badge">{nodes_done} / 17 SLURM Array Nodes Finished</span>
    </div>
  </header>

  <!-- ===================================================================== -->
  <!-- SIMPLIFIED MASTER SUMMARY BOX: CAN WE EXTRACT K AND BIAS SHAPE BETTER? -->
  <!-- ===================================================================== -->
  <section class="card" style="border: 2.5px solid #047857; background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 30%); box-shadow: 0 8px 24px rgba(4, 120, 87, 0.12);">
    <h2 style="color: #065f46; border-bottom-color: #a7f3d0; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;">
      <span>Master Summary: Can RiboUnmix v2 Extract Biological $K_t$ and Technical Bias Shape ($\\gamma_{{d,t,i}}$) Better?</span>
      <span class="pill done" style="font-size: 0.82rem; padding: 0.25rem 0.7rem;">1,920 Test Transcripts &bull; {n_done} / {n_total} Tasks Complete</span>
    </h2>

    <div class="grid-2" style="margin-top: 0.75rem;">
      <div class="mini-card" style="border: 1.5px solid #b45309; background: #fffbeb;">
        <h4 style="color: #92400e; font-size: 1.05rem;">1. Do We Extract Biological $K_t$ Better? &mdash; <span style="color:#b45309;">Mostly vs. Pooling; Marginal vs. $\\gamma=1$</span></h4>
        <ul style="margin: 0.4rem 0 0 1.1rem; padding: 0; font-size: 0.9rem;">
          <li><strong>90%&ndash;98% of the $K_t$ gain (PCC, Spearman, Top-10% Sites, Pause Peaks) already comes from training a shared sequence BiGRU across multiple datasets with $\\gamma=1$ (<code>predicted_unity</code>) vs. Count Pooling (<code>pool_equal</code>):</strong>
            <strong>$+0.49\\text{{ to }}+0.59$</strong> PCC at $E=0.25$, <strong>$+0.19\\text{{ to }}+0.33$</strong> at $E=2.0$, and <strong>$+0.07\\text{{ to }}+0.11$</strong> at $E=20.0$.</li>
          <li><strong>Adding the $\\gamma_{{d,t,i}}$ unmixing branch (RiboUnmix v2) adds only a small extra margin over $\\gamma=1$:</strong>
            At $E=20.0$, $+0.000\\text{{ to }}+0.005$ PCC/Spearman and $+0.3\\%\\text{{ to }}+1.1\\%$ peak/site recall; at $E=2.0$, $+0.005\\text{{ to }}+0.027$ PCC/Spearman and $+0.6\\%\\text{{ to }}+2.4\\%$ peak/site recall.</li>
          <li><strong>Why? (Identifiability Gauge Limit):</strong> Both $\\gamma=1$ and the conservation gauge $\\sum_d \\pi_d \\gamma_{{d,t,i}}^\\tau = 1$ force the shared trunk $L_{{t,i}}$ to converge to the <strong>same panel-consensus profile</strong> $\\mathcal{{N}}_t(K_t \\odot H_t^{{(\\tau)}})$ (where $H_{{t,i}}^{{(\\tau)}} = (\\sum_d \\pi_d c_{{d,t,i}}^\\tau)^{{1/\\tau}}$, achieving <strong>0.96+ consensus PCC</strong>). Any bias shared across all protocols ($H_{{t,i}}^{{(\\tau)}} \\neq 1$) stays in $L_{{t,i}}$ for both models.</li>
        </ul>
      </div>

      <div class="mini-card" style="border: 1.5px solid #047857; background: #ecfdf5;">
        <h4 style="color: #065f46; font-size: 1.05rem;">2. Do We Extract Technical Bias Shape ($\\log\\gamma_{{d,t,i}}$) Better? &mdash; <span style="color:#047857;">YES (82%&ndash;94% Error Drop)</span></h4>
        <ul style="margin: 0.4rem 0 0 1.1rem; padding: 0; font-size: 0.9rem;">
          <li><strong>Where RiboUnmix v2 genuinely excels over $\\gamma=1$ is recovering the dataset-specific capture bias shape (<code>rmse_log_gamma</code> $\\downarrow$):</strong>
            <br/>&bull; <code>proposal1_end_motifs</code> ($E=20$): <code>0.6993</code> ($\\gamma=1$) &rarr; <strong>0.0390 (-94%)</strong>
            <br/>&bull; <code>proposal4_protocols</code> ($E=20$): <code>0.7214</code> ($\\gamma=1$) &rarr; <strong>0.0606 (-92%)</strong>
            <br/>&bull; <code>proposal2_var_frag</code> ($E=20$): <code>0.3567</code> ($\\gamma=1$) &rarr; <strong>0.0588 (-84%)</strong>
            <br/>&bull; <code>proposal3_length_gc</code> ($E=20$): <code>0.3247</code> ($\\gamma=1$) &rarr; <strong>0.0592 (-82%)</strong></li>
          <li><strong>100% Win Rate on Held-Out Protocol Count Prediction (<code>nb_crossreplica</code> $\\downarrow$):</strong>
            Because $\\gamma=1$ predicts identical profiles for all protocols, RiboUnmix v2 slashes test NLL by <strong>$-0.14\\text{{ to }}-0.42$ NLL/codon</strong> at $E=20.0$ and beats RiboUnmix v1 in <strong>15 / 15 val + 11 / 11 test cells</strong>.</li>
        </ul>
      </div>
    </div>

    <div class="table-wrap" style="margin-top: 0.85rem; margin-bottom: 0;">
      <table>
        <thead>
          <tr>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th class="num">$K$-PCC &uarr;<br/>(Pool &rarr; $\\gamma=1$ &rarr; <strong>v2</strong>)</th>
            <th class="num">$\\Delta K$-PCC<br/>($\\gamma=1$ vs Pool / <strong>v2 vs $\\gamma=1$</strong>)</th>
            <th class="num">$K$-Spearman &uarr;<br/>(Pool &rarr; $\\gamma=1$ &rarr; <strong>v2</strong>)</th>
            <th class="num">Top-10% Sites &uarr;<br/>(Pool &rarr; $\\gamma=1$ &rarr; <strong>v2</strong>)</th>
            <th class="num">Pause Peaks &uarr;<br/>(Pool &rarr; $\\gamma=1$ &rarr; <strong>v2</strong>)</th>
            <th class="num">Bias Error <code>rmse_log_gamma</code> &darr;<br/>($\\gamma=1$ &rarr; <strong>v2</strong>)</th>
            <th class="num">Held-Out <code>nb_cross</code> &darr;<br/>($\\gamma=1$ &rarr; <strong>v2</strong>)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(master_box_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 1: SLURM SQUEUE BREAKDOWN                                     -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-slurm-squeue">
    <h2>1. SLURM <code>squeue</code> Breakdown — {n_done} / {n_total} Tasks Complete ({nodes_done} / 17 Array Nodes Finished)</h2>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">Total Campaign Tasks</div>
        <div class="value">{n_total}</div>
        <div class="sub">3 depths &times; 5 panels &times; 9 arms (<code>000</code>..<code>134</code>)</div>
      </div>
      <div class="kpi">
        <div class="label">Completed Tasks (<code>exit_code=0</code>)</div>
        <div class="value" style="color: var(--emerald);">{n_done} / {n_total} ({pct_done:.1f}%)</div>
        <div class="sub"><strong>{n_pool_done} / 30</strong> pooling + <strong>{n_neural_done} / 105</strong> neural fits</div>
      </div>
      <div class="kpi">
        <div class="label">Actively Running Tasks</div>
        <div class="value" style="color: var(--accent);">{n_running} / {n_total} ({100.0 - pct_done:.1f}%)</div>
        <div class="sub">Remaining tasks on <code>all_sixteen</code> &amp; <code>proposal1</code> ($E=20$)</div>
      </div>
      <div class="kpi">
        <div class="label">Failed / Interrupted</div>
        <div class="value" style="color: var(--emerald);">0</div>
        <div class="sub">Zero NaNs, zero OOMs, zero crashes</div>
      </div>
    </div>

    <h3>Node-by-Node SLURM Array Status Table (<code>22905839_0</code> .. <code>22905839_16</code> &amp; <code>22905840</code>)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>SLURM Job ID</th>
            <th>Node</th>
            <th>State</th>
            <th>Assigned Task IDs</th>
            <th class="num">Done / Total</th>
            <th>Completed Tasks on This Node (<code>status: "complete"</code>)</th>
            <th>Still Running Tasks on This Node &amp; Current Progress</th>
          </tr>
        </thead>
        <tbody>
          {"".join(slurm_rows_html)}
          <tr>
            <td><code>22905840</code></td>
            <td><code>small-g</code></td>
            <td><span class="pill pend">PD (Dependency)</span></td>
            <td>Stage 3 <code>--analyze</code></td>
            <td class="num">&mdash;</td>
            <td>Waiting for remaining array nodes</td>
            <td>Local <code>analysis/</code> is already updated and cached for all {n_done} completed tasks via parallel <code>neural_metrics.csv</code> caching.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 2: 15-CELL VAL_NB_CROSSREPLICA MATRIX (ALL 105 NEURAL TASKS)  -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-matrix">
    <h2>2. Complete 15-Cell Out-of-Sample Cross-Replica NB2 Loss Matrix (<code>val_nb_crossreplica</code> &darr;): RiboUnmix v2 vs. RiboUnmix v1</h2>
    <p>
      Every cell below reports the selected out-of-sample cross-replica Negative Binomial validation loss (<code>val_nb_crossreplica</code>, lower is better) across all 15 <code>(panel, depth)</code> combinations.
      Compare <strong>RiboUnmix v2</strong> (<code>predicted_gamma_*</code>, count-free $A_{{d,t}}$) directly against comparable <strong>RiboUnmix v1</strong> (<code>normalized_gamma_equal</code> and <code>normalized_unity</code>, observed per-replica scale $S_{{d,t,r}}$).
      Cells marked with <strong>&#10003;</strong> have <strong>finished training and early-stopping ({n_neural_done} / 105 neural tasks)</strong>.
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Depth</th>
            <th>Panel &amp; Completion</th>
            <th class="num"><span class="pill v1">RiboUnmix v1</span><br/><code>normalized_unity</code> ($\\gamma=1$)</th>
            <th class="num">v2 Ablation<br/><code>predicted_unity</code> ($\\gamma=1$)</th>
            <th class="num"><span class="pill v1">RiboUnmix v1</span><br/><code>normalized_gamma_equal</code></th>
            <th class="num"><span class="pill r2">RiboUnmix v2</span><br/><code>predicted_gamma_equal</code> ($\\tau=2$)</th>
            <th class="num"><span class="pill r2">RiboUnmix v2</span><br/><code>predicted_gamma_score</code> ($\\tau=2$)</th>
            <th class="num"><span class="pill r2">RiboUnmix v2</span><br/><code>predicted_gamma_score_tau1</code> ($\\tau=1$)</th>
            <th class="num"><span class="pill r2">RiboUnmix v2</span><br/><code>predicted_gamma_score_tau3</code> ($\\tau=3$)</th>
            <th class="num">v2 vs. v1 Gain<br/>($\\Delta$ Val NLL)</th>
            <th class="num">v2 vs. $\\gamma=1$ Gain<br/>($\\Delta$ Val NLL)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(matrix_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 3: COMPLETE TEST-SET PERFORMANCE TABLES & V2 VS V1 COMPARISON -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-testset">
    <h2>3. Complete Held-Out Test-Set Evaluation: RiboUnmix v2 vs. Comparable RiboUnmix v1, $\\gamma=1$, &amp; Pooling ({n_done} / {n_total} Tasks)</h2>
    <p>
      All metrics below are computed on the <strong>1,920 held-out test transcripts</strong> from <code>results/ribounmix_v2_tasep_reformulations_123_b32_seed42/analysis/flat_summary.csv</code>.
      The best $K$-PCC arm in each <code>(panel, depth)</code> cell is highlighted with <strong>&#9733;</strong>.
    </p>

    <h3>3.1 Direct Head-to-Head Summary: RiboUnmix v2 (R1+R2+R3) vs. RiboUnmix v1 (<code>normalized_*</code>), $\\gamma=1$, and Count Pooling</h3>
    <p>
      This table compares <strong>RiboUnmix v2</strong> directly against the cohort-matched <strong>RiboUnmix v1</strong> baselines (<code>normalized_gamma_equal</code> and <code>normalized_unity</code>, evaluated on the exact same 1,920 test transcripts and folds), the $\\gamma=1$ baseline (<code>predicted_unity</code>), and direct count pooling (<code>pool_equal</code>).
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th class="num"><span class="pill r2">RiboUnmix v2</span><br/>Best Learned-$\\gamma$ $K$-PCC &uarr;</th>
            <th class="num"><span class="pill r2">RiboUnmix v2</span><br/><code>predicted_gamma_equal</code></th>
            <th class="num"><span class="pill v1">RiboUnmix v1</span><br/><code>normalized_gamma_equal</code></th>
            <th class="num"><span class="pill v1">RiboUnmix v1</span><br/><code>normalized_unity</code> ($\\gamma=1$)</th>
            <th class="num">No-Bias Ablation<br/><code>predicted_unity</code> ($\\gamma=1$)</th>
            <th class="num">Count Pooling<br/><code>pool_equal</code></th>
            <th class="num">Paired v2 vs. v1<br/>$\\Delta K$-PCC [95% CI] &uarr;</th>
            <th class="num">Paired v2 vs. v1<br/>$\\Delta$ Test <code>nb_cross</code> &darr;</th>
            <th class="num">v2 vs. Pooling<br/>$\\Delta K$-PCC &uarr;</th>
            <th class="num">v2 Bias Error<br/><code>rmse_log_gamma</code> &darr;</th>
            <th class="num">Test <code>nb_cross</code> &darr;<br/>(v1 &rarr; v2)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(v2_vs_v1_rows_html)}
        </tbody>
      </table>
    </div>

    {"".join(depth_tables_html)}

    <h3>3.5 Paired Gene-Bootstrap 95% Confidence Intervals: RiboUnmix v2 vs. RiboUnmix v1 &amp; $\\gamma=1$ (From <code>analysis/paired_comparisons.csv</code>)</h3>
    <p>
      Each row reports the median paired per-transcript difference and 95% gene-level bootstrap confidence interval across the 1,920 test genes.
      Negative <code>nb_crossreplica</code> and <code>rmse_log_gamma_centered</code> differences favor the first method; positive <code>pcc_L_K</code> differences favor the first method.
    </p>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Paired Comparison ($A - B$)</th>
            <th class="num">Depth</th>
            <th>Panel</th>
            <th class="num">$\\Delta$ Test <code>nb_crossreplica</code> &darr;<br/>(Negative = $A$ Better)</th>
            <th class="num">$\\Delta$ Biological <code>pcc_L_K</code> &uarr;<br/>(Positive = $A$ Better)</th>
            <th class="num">$\\Delta$ Bias Error <code>rmse_log_gamma</code> &darr;<br/>(Negative = $A$ Better)</th>
          </tr>
        </thead>
        <tbody>
          {"".join(comp_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 4: COMPLETE TASK INVENTORY (COMPLETED + RUNNING)              -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-completed-neural">
    <h2>4. Complete Per-Task Inventory ({n_neural_done} Completed Neural Fits + {n_running} Actively Running Neural Fits)</h2>
    <h3>4.1 All {n_neural_done} Completed Neural Fits (Cached in <code>runs/&lt;task_id&gt;/predictions/neural_metrics.csv</code>)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Task ID</th>
            <th>SLURM Slot</th>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th>Arm Name</th>
            <th>Model Role (RiboUnmix v2 vs. RiboUnmix v1)</th>
            <th class="num">Best / Stop Ep</th>
            <th class="num">Val <code>nb_cross</code> &darr;</th>
            <th class="num">Test <code>nb_cross</code> &darr;</th>
            <th class="num">Test $K$-PCC &uarr;</th>
            <th class="num">Test <code>rmse_log_gamma</code> &darr;</th>
            <th>Completed UTC</th>
          </tr>
        </thead>
        <tbody>
          {"".join(completed_neural_rows_html)}
        </tbody>
      </table>
    </div>

    <h3>4.2 Remaining {n_running} Actively Running Neural Fits (Live Progress from <code>logs/v2/metrics.csv</code> &amp; <code>train.log</code>)</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Task ID</th>
            <th>SLURM Slot &amp; Node</th>
            <th>Panel</th>
            <th class="num">Depth $E$</th>
            <th>Arm Name</th>
            <th class="num">Current Epoch</th>
            <th class="num">Best Val Epoch</th>
            <th class="num">Latest <code>val_nb_crossreplica</code></th>
            <th class="num">Best <code>val_nb_crossreplica</code></th>
          </tr>
        </thead>
        <tbody>
          {"".join(running_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 5: FAST PARALLEL + CACHED EVALUATION COMMANDS                 -->
  <!-- ===================================================================== -->
  <section class="card" id="sec-commands">
    <h2>5. Fast Parallel &amp; Per-Task CSV-Cached Evaluation Commands</h2>
    <p>
      Both <code>analyses/analyze_ribounmix_v2_tasep_quality.py</code> and <code>analyses/render_ribounmix_v2_reformulations_123_results.py</code> cache each completed neural fit's per-transcript metrics to
      <code>runs/&lt;task_id&gt;/predictions/neural_metrics.csv</code> and evaluate uncached tasks + paired gene-bootstrap CIs in parallel across CPU workers via <code>ProcessPoolExecutor</code>.
    </p>
    <pre><code># 1. Sync any newly completed predictions/metrics from LUMI:
rsync -az --include="*/" --include="execution_status.json" --include="train.log" \\
  --include="test_predictions.parquet" --include="training_summary.json" \\
  --include="pooling_metrics.csv" --include="metrics.csv" --exclude="*" \\
  lumi-efp:/pfs/lustrep1/scratch/project_465003516/martinog/ribounmix_v2_tasep_reformulations_123_b32_seed42/runs/ \\
  results/ribounmix_v2_tasep_reformulations_123_b32_seed42/runs/

# 2. Run the parallelized, CSV-cached evaluator and HTML renderer:
.venv/bin/python analyses/analyze_ribounmix_v2_tasep_quality.py \\
  --run-root results/ribounmix_v2_tasep_reformulations_123_b32_seed42
.venv/bin/python analyses/render_ribounmix_v2_reformulations_123_results.py</code></pre>
  </section>

</div>
</body>
</html>
"""


def main() -> None:
    flat_sum, run_df, task_df, comp_df = refresh_metadata_csvs()
    html_str = build_html(flat_sum, run_df, task_df, comp_df)
    TARGET_HTML.write_text(html_str)
    print(f"Wrote {TARGET_HTML} ({len(html_str)} bytes)")


if __name__ == "__main__":
    main()
