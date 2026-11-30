#!/usr/bin/env python3
"""Parallel multi-GPU launcher (for 2x A100 40GB via `nohup python ...`) covering all
missing ICML synthetic ablations:

  1. `balanced_missing` (8 tasks):
     The exact 8 missing tasks in `balanced / proposal4_protocol_families / E=2.0`:
       - predicted_gamma_equal_alpha0p02
       - predicted_gamma_equal_learned_alpha_beta1p0
       - predicted_gamma_score_learned_alpha
       - predicted_gamma_score_learned_alpha_beta{0p2,0p4,0p6,0p8,1p0}

  2. `hek_decision` (20 tasks):
     Compact high-ROI decision slice to select the single best RiboUnmix configuration
     for real HEK293 before launching the full 114-dataset cohort:
       - 12 tasks on `replica_imbalance / all_sixteen / E=2.0` comparing canonical
         (tau=2, fixed alpha=0.10, beta=0), tau=3, beta in {0.4, 0.8, 1.0},
         learned_alpha (beta=0, 0.4, 0.8), and learned_alpha_offset (equal & QC pi).
       - 8 cross-axis interaction tasks (tau=3 x learned_alpha x beta in {0, 0.4, 0.8})
         on `balanced / all_sixteen / E=2.0` and `mixed_depth / all_sixteen / 1/2/1`.

  3. `cross_interactions` (72 tasks):
     All 12 cross-axis interaction arms (6 equal-pi + 6 QC-pi) across Balanced All-16
     (E in {0.25, 2, 20}) and Mixed-Depth All-16 (schedules 1/2/1, 1/1/2, 2/1/1).

  4. `replica_imbalance_all16` (153 neural tasks):
     All 51 neural arms across `replica_imbalance / all_sixteen / E in {0.25, 2, 20}`.

  5. `replica_imbalance_full` (765 neural tasks):
     Every neural arm in `icml_ablations_replica_imbalance_full.yaml` (5 panels x 3 depths).

  6. `recommended` (DEFAULT, 28 tasks): `balanced_missing` + `hek_decision`.
  7. `all` (845 tasks): `balanced_missing` + `cross_interactions` + `replica_imbalance_full`.

Features:
  - Dynamic multi-GPU worker pool (`--gpus 0,1`): both A100 GPUs stay saturated with zero
    stragglers (each GPU pulls the next pending task immediately on completion).
  - Server-local `--prepare`: creates clean manifests under `--results-base` with the
    server's exact paths and code SHA256, avoiding cross-host hash mismatches.
  - 100% resumable: skips any task whose `execution_status.json == "complete"` and
    `predictions/test_predictions.parquet` already exist.
  - Built-in end-of-run evaluation: scores every completed task on N=1,920 test genes
    (PCC with K_t, PCC with q_bar_t, RMSE, Peak Recall, and 95% CI) and prints a ranked
    decision table + writes CSV summary to `<results-base>/missing_ablations_summary.csv`.

Example usage with nohup on a 2x A100 40GB server:
  nohup python -u run_missing_ablations_2gpu.py --suite recommended --gpus 0,1 \
      > logs/missing_ablations_recommended.out 2>&1 &
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BALANCED_MISSING_ARMS = [
    "predicted_gamma_equal_alpha0p02",
    "predicted_gamma_equal_learned_alpha_beta1p0",
    "predicted_gamma_score_learned_alpha",
    "predicted_gamma_score_learned_alpha_beta0p2",
    "predicted_gamma_score_learned_alpha_beta0p4",
    "predicted_gamma_score_learned_alpha_beta0p6",
    "predicted_gamma_score_learned_alpha_beta0p8",
    "predicted_gamma_score_learned_alpha_beta1p0",
]

HEK_DECISION_IMB_ARMS = [
    "predicted_gamma_equal",
    "predicted_gamma_equal_tau3",
    "predicted_gamma_equal_beta0p4",
    "predicted_gamma_equal_beta0p8",
    "predicted_gamma_equal_beta1p0",
    "predicted_gamma_equal_learned_alpha",
    "predicted_gamma_equal_learned_alpha_beta0p4",
    "predicted_gamma_equal_learned_alpha_beta0p8",
    "predicted_gamma_equal_learned_alpha_offset",
    "predicted_gamma_score",
    "predicted_gamma_score_learned_alpha",
    "predicted_gamma_score_learned_alpha_offset",
]

HEK_DECISION_CROSS_ARMS = [
    "predicted_gamma_equal_tau3_learned_alpha",
    "predicted_gamma_equal_tau3_beta0p8",
    "predicted_gamma_equal_tau3_learned_alpha_beta0p4",
    "predicted_gamma_equal_tau3_learned_alpha_beta0p8",
]

ALL_CROSS_ARMS = [
    "predicted_gamma_equal_tau3_learned_alpha",
    "predicted_gamma_equal_tau3_beta0p4",
    "predicted_gamma_equal_tau3_beta0p8",
    "predicted_gamma_equal_tau3_learned_alpha_beta0p4",
    "predicted_gamma_equal_tau3_learned_alpha_beta0p8",
    "predicted_gamma_equal_learned_alpha_composite_pcc",
    "predicted_gamma_score_tau3_learned_alpha",
    "predicted_gamma_score_tau3_beta0p4",
    "predicted_gamma_score_tau3_beta0p8",
    "predicted_gamma_score_tau3_learned_alpha_beta0p4",
    "predicted_gamma_score_tau3_learned_alpha_beta0p8",
    "predicted_gamma_score_learned_alpha_composite_pcc",
]


@dataclass(frozen=True)
class CampaignSlice:
    name: str
    runner: str
    design: str
    output_subdir: str
    panels: tuple[str, ...] | None = None
    depths: tuple[float, ...] | None = None
    arms: tuple[str, ...] | None = None


@dataclass(frozen=True)
class ScheduledTask:
    slice_name: str
    runner: str
    output_root: Path
    task_index: int
    task_id: str
    panel: str
    depth: float
    arm: str


def suite_slices(suite: str) -> list[CampaignSlice]:
    bal_missing = CampaignSlice(
        name="balanced_missing_p4_E2",
        runner="run_ribounmix_tasep_quality.py",
        design="config/experiment_designs/icml_ablations_balanced_full.yaml",
        output_subdir="icml_ablations_balanced_full_b32_seed42",
        panels=("proposal4_protocol_families",),
        depths=(2.0,),
        arms=tuple(BALANCED_MISSING_ARMS),
    )
    hek_imb = CampaignSlice(
        name="hek_decision_replica_imbalance_all16_E2",
        runner="run_ribounmix_tasep_quality.py",
        design="config/experiment_designs/icml_ablations_replica_imbalance_full.yaml",
        output_subdir="icml_ablations_replica_imbalance_full_b32_seed42",
        panels=("all_sixteen",),
        depths=(2.0,),
        arms=tuple(HEK_DECISION_IMB_ARMS),
    )
    hek_cross_bal = CampaignSlice(
        name="hek_decision_cross_bal_all16_E2",
        runner="run_ribounmix_tasep_quality.py",
        design="config/experiment_designs/icml_ablations_cross_interactions_balanced.yaml",
        output_subdir="icml_ablations_cross_interactions_balanced_b32_seed42",
        panels=("all_sixteen",),
        depths=(2.0,),
        arms=tuple(HEK_DECISION_CROSS_ARMS),
    )
    hek_cross_mix = CampaignSlice(
        name="hek_decision_cross_mix_all16_121",
        runner="run_ribounmix_mixed_depth_quality.py",
        design="config/experiment_designs/icml_ablations_cross_interactions_mixed.yaml",
        output_subdir="icml_ablations_cross_interactions_mixed_b32_seed42",
        panels=("all_sixteen",),
        depths=(1.0,),
        arms=tuple(HEK_DECISION_CROSS_ARMS),
    )
    cross_bal_all = CampaignSlice(
        name="cross_interactions_balanced_all16",
        runner="run_ribounmix_tasep_quality.py",
        design="config/experiment_designs/icml_ablations_cross_interactions_balanced.yaml",
        output_subdir="icml_ablations_cross_interactions_balanced_b32_seed42",
        panels=("all_sixteen",),
        depths=(0.25, 2.0, 20.0),
        arms=tuple(ALL_CROSS_ARMS),
    )
    cross_mix_all = CampaignSlice(
        name="cross_interactions_mixed_all16",
        runner="run_ribounmix_mixed_depth_quality.py",
        design="config/experiment_designs/icml_ablations_cross_interactions_mixed.yaml",
        output_subdir="icml_ablations_cross_interactions_mixed_b32_seed42",
        panels=("all_sixteen",),
        depths=(1.0, 2.0, 3.0),
        arms=tuple(ALL_CROSS_ARMS),
    )
    imb_all16 = CampaignSlice(
        name="replica_imbalance_all16",
        runner="run_ribounmix_tasep_quality.py",
        design="config/experiment_designs/icml_ablations_replica_imbalance_full.yaml",
        output_subdir="icml_ablations_replica_imbalance_full_b32_seed42",
        panels=("all_sixteen",),
        depths=(0.25, 2.0, 20.0),
        arms=None,
    )
    imb_full = CampaignSlice(
        name="replica_imbalance_full",
        runner="run_ribounmix_tasep_quality.py",
        design="config/experiment_designs/icml_ablations_replica_imbalance_full.yaml",
        output_subdir="icml_ablations_replica_imbalance_full_b32_seed42",
        panels=None,
        depths=None,
        arms=None,
    )

    mapping = {
        "balanced_missing": [bal_missing],
        "hek_decision": [hek_imb, hek_cross_bal, hek_cross_mix],
        "recommended": [bal_missing, hek_imb, hek_cross_bal, hek_cross_mix],
        "cross_interactions": [cross_bal_all, cross_mix_all],
        "replica_imbalance_all16": [imb_all16],
        "replica_imbalance_full": [imb_full],
        "all": [bal_missing, cross_bal_all, cross_mix_all, imb_full],
    }
    if suite not in mapping:
        raise ValueError(f"Unknown suite {suite!r}; choices: {sorted(mapping)}")
    return mapping[suite]


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def is_task_complete(output_root: Path, task: dict[str, Any]) -> bool:
    tdir = output_root / "runs" / task["task_id"]
    status_p = tdir / "execution_status.json"
    pred_p = tdir / "predictions" / "test_predictions.parquet"
    if not status_p.is_file() or not pred_p.is_file():
        return False
    try:
        st = json.loads(status_p.read_text()).get("status")
    except Exception:
        return False
    return st == "complete"


def ensure_prepared(
    python_exe: str,
    slc: CampaignSlice,
    output_root: Path,
    seed: int,
    log_dir: Path,
) -> Path:
    manifest_p = output_root / "experiment_manifest.json"
    if manifest_p.is_file():
        print(f"[{ts()}] [PREPARE] Reusing existing manifest: {manifest_p}", flush=True)
        return manifest_p

    import yaml

    dcfg = yaml.safe_load((ROOT / slc.design).read_text())
    missing_inputs = []
    for k, rel in (dcfg.get("inputs") or {}).items():
        p = Path(rel)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            missing_inputs.append(f"  - inputs.{k}: {p}")
    if missing_inputs:
        raise FileNotFoundError(
            f"Missing required input data for slice '{slc.name}' ({slc.design}):\n"
            + "\n".join(missing_inputs)
            + "\nEnsure these dataset paths exist on this server before launching."
        )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    prep_log = log_dir / f"prepare__{slc.output_subdir}.log"
    cmd = [
        python_exe,
        "-u",
        str(ROOT / slc.runner),
        "--design",
        str(ROOT / slc.design),
        "--output-root",
        str(output_root),
        "--seed",
        str(seed),
        "--prepare",
    ]
    print(f"[{ts()}] [PREPARE] Running: {' '.join(cmd)}", flush=True)
    with prep_log.open("w") as fh:
        res = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    if res.returncode != 0 or not manifest_p.is_file():
        tail = "\n".join(prep_log.read_text(errors="replace").splitlines()[-30:])
        raise RuntimeError(
            f"Prepare failed for {slc.name} (rc={res.returncode}). Log: {prep_log}\n{tail}"
        )
    print(f"[{ts()}] [PREPARE] Ready: {manifest_p}", flush=True)
    return manifest_p


def collect_pending_tasks(
    slices: list[CampaignSlice],
    results_base: Path,
    python_exe: str,
    seed: int,
    log_dir: Path,
) -> tuple[list[ScheduledTask], list[tuple[str, Path]]]:
    prepared_roots: dict[str, Path] = {}
    pending: list[ScheduledTask] = []
    seen_keys: set[tuple[Path, int]] = set()
    skipped = 0

    for slc in slices:
        out_root = (results_base / slc.output_subdir).resolve()
        if str(out_root) not in prepared_roots:
            ensure_prepared(python_exe, slc, out_root, seed, log_dir)
            prepared_roots[str(out_root)] = out_root

        manifest = json.loads((out_root / "experiment_manifest.json").read_text())
        for task in manifest["tasks"]:
            if task.get("kind") != "training":
                continue
            if slc.panels is not None and task["panel"] not in slc.panels:
                continue
            if slc.depths is not None and not any(np.isclose(float(task["depth"]), d) for d in slc.depths):
                continue
            if slc.arms is not None and task["arm"] not in slc.arms:
                continue
            key = (out_root, int(task["index"]))
            if key in seen_keys:
                continue
            seen_keys.add(key)

            if is_task_complete(out_root, task):
                skipped += 1
                continue

            pending.append(
                ScheduledTask(
                    slice_name=slc.name,
                    runner=slc.runner,
                    output_root=out_root,
                    task_index=int(task["index"]),
                    task_id=str(task["task_id"]),
                    panel=str(task["panel"]),
                    depth=float(task["depth"]),
                    arm=str(task["arm"]),
                )
            )

    print(
        f"[{ts()}] [QUEUE] Pending tasks: {len(pending)} | Already complete (skipped): {skipped}",
        flush=True,
    )
    roots_info = [(slc.name, (results_base / slc.output_subdir).resolve()) for slc in slices]
    return pending, roots_info


def run_one_task_on_gpu(
    task: ScheduledTask,
    gpu_pool: queue.Queue[str],
    python_exe: str,
    log_dir: Path,
    omp_threads: int,
) -> tuple[ScheduledTask, str, int, float, Path]:
    gpu_id = gpu_pool.get()
    t0 = time.monotonic()
    log_path = log_dir / f"{task.slice_name}__idx{task.task_index:03d}__{task.task_id}.log"
    try:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["OMP_NUM_THREADS"] = str(omp_threads)
        env["MKL_NUM_THREADS"] = str(omp_threads)
        env["OPENBLAS_NUM_THREADS"] = str(omp_threads)
        env["PYTHONUNBUFFERED"] = "1"
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        cmd = [
            python_exe,
            "-u",
            str(ROOT / task.runner),
            "--output-root",
            str(task.output_root),
            "--run-task",
            str(task.task_index),
        ]
        print(
            f"[{ts()}] [START GPU={gpu_id}] {task.slice_name} | idx={task.task_index} | "
            f"{task.panel} E={task.depth:g} | {task.arm}",
            flush=True,
        )
        with log_path.open("w") as fh:
            fh.write(f"# Started: {ts()} | GPU={gpu_id}\n# Cmd: {' '.join(cmd)}\n\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - t0
        status = "DONE" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
        print(
            f"[{ts()}] [{status} GPU={gpu_id}] {task.task_id} ({elapsed/60.0:.1f} min) | log={log_path.name}",
            flush=True,
        )
        return task, gpu_id, int(proc.returncode), elapsed, log_path
    finally:
        gpu_pool.put(gpu_id)


def _off_val(col):
    if hasattr(col, "combine_chunks"):
        col = col.combine_chunks()
    return col.offsets.to_numpy(zero_copy_only=False), col.values.to_numpy(zero_copy_only=False)


def _mean_one(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    m = float(v.mean())
    return v / m if m > 0.0 else v


def evaluate_completed_roots(
    slices: list[CampaignSlice],
    results_base: Path,
    out_csv: Path,
) -> pd.DataFrame:
    """Evaluate all completed tasks matching `slices` against evaluation_truth.parquet."""
    from scipy.signal import find_peaks

    rows: list[dict[str, Any]] = []
    truth_cache: dict[Path, dict[str, dict[str, Any]]] = {}
    seen: set[tuple[Path, str]] = set()

    for slc in slices:
        out_root = (results_base / slc.output_subdir).resolve()
        manifest_p = out_root / "experiment_manifest.json"
        if not manifest_p.is_file():
            continue
        if out_root not in truth_cache:
            etbl = pq.read_table(
                out_root / "evaluation_truth.parquet",
                columns=["transcript_id", "K", "q_bar", "profile_mask"],
            )
            tids = etbl.column("transcript_id").to_pylist()
            ko, kv = _off_val(etbl.column("K"))
            qo, qv = _off_val(etbl.column("q_bar"))
            mo, mv = _off_val(etbl.column("profile_mask"))
            kv = np.asarray(kv, dtype=np.float64)
            qv = np.asarray(qv, dtype=np.float64)
            mv = np.asarray(mv, dtype=bool)
            tmap = {}
            for i, t in enumerate(tids):
                m = mv[mo[i] : mo[i + 1]]
                K = _mean_one(kv[ko[i] : ko[i + 1]][m])
                q = _mean_one(qv[qo[i] : qo[i + 1]][m])
                ak = K - K.mean()
                aq = q - q.mean()
                yp = find_peaks(K, height=np.quantile(K, 0.9))[0]
                tmap[t] = {
                    "mask": m,
                    "K": K,
                    "ak": ak,
                    "nk": float(np.linalg.norm(ak)),
                    "aq": aq,
                    "nq": float(np.linalg.norm(aq)),
                    "yp": yp,
                }
            truth_cache[out_root] = tmap

        truth = truth_cache[out_root]
        manifest = json.loads(manifest_p.read_text())
        for task in manifest["tasks"]:
            if task.get("kind") != "training":
                continue
            if slc.panels is not None and task["panel"] not in slc.panels:
                continue
            if slc.depths is not None and not any(np.isclose(float(task["depth"]), d) for d in slc.depths):
                continue
            if slc.arms is not None and task["arm"] not in slc.arms:
                continue
            key = (out_root, task["task_id"])
            if key in seen or not is_task_complete(out_root, task):
                continue
            seen.add(key)

            pred_p = out_root / "runs" / task["task_id"] / "predictions" / "test_predictions.parquet"
            pcc_k, pcc_q, rmse_k, peak_k = [], [], [], []
            seen_t: set[str] = set()
            for batch in pq.ParquetFile(pred_p).iter_batches(batch_size=2048, columns=["transcript_id", "L_bio"]):
                bt = batch.column("transcript_id").to_pylist()
                lo, lv = _off_val(batch.column("L_bio"))
                lv = np.asarray(lv, dtype=np.float64)
                for i, t in enumerate(bt):
                    if t in seen_t or t not in truth:
                        continue
                    seen_t.add(t)
                    ti = truth[t]
                    x = _mean_one(lv[lo[i] : lo[i + 1]][ti["mask"]])
                    ax = x - x.mean()
                    nx = float(np.linalg.norm(ax))
                    rk = float(np.clip((ax @ ti["ak"]) / (nx * ti["nk"]), -1.0, 1.0)) if nx * ti["nk"] > 0 else 0.0
                    rq = float(np.clip((ax @ ti["aq"]) / (nx * ti["nq"]), -1.0, 1.0)) if nx * ti["nq"] > 0 else 0.0
                    pcc_k.append(rk)
                    pcc_q.append(rq)
                    rmse_k.append(float(np.sqrt(np.mean((x - ti["K"]) ** 2))))
                    xp = find_peaks(x, height=np.quantile(x, 0.9))[0]
                    yp = ti["yp"]
                    peak_k.append(sum(bool(np.any(np.abs(xp - p) <= 2)) for p in yp) / len(yp) if len(yp) else np.nan)
                if len(seen_t) == len(truth):
                    break

            n = len(pcc_k)
            rows.append(
                {
                    "slice": slc.name,
                    "campaign_dir": slc.output_subdir,
                    "panel": task["panel"],
                    "depth": float(task["depth"]),
                    "arm": task["arm"],
                    "n_test_genes": n,
                    "pcc_K_mean": float(np.mean(pcc_k)),
                    "pcc_K_ci95": float(1.96 * np.std(pcc_k, ddof=1) / np.sqrt(n)),
                    "pcc_q_mean": float(np.mean(pcc_q)),
                    "pcc_q_ci95": float(1.96 * np.std(pcc_q, ddof=1) / np.sqrt(n)),
                    "rmse_K_mean": float(np.mean(rmse_k)),
                    "peak_rec_K_mean": float(np.nanmean(peak_k)),
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["slice", "panel", "depth", "pcc_K_mean"], ascending=[True, True, True, False])
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"\n[{ts()}] [EVAL] Saved summary to {out_csv}", flush=True)
        for (slc_name, pan, dep), grp in df.groupby(["slice", "panel", "depth"], sort=False):
            print(f"\n=== {slc_name} | {pan} | depth={dep:g} ===")
            print(
                grp[["arm", "pcc_K_mean", "pcc_K_ci95", "pcc_q_mean", "rmse_K_mean", "peak_rec_K_mean"]]
                .round(4)
                .to_string(index=False)
            )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--suite",
        default="recommended",
        choices=[
            "recommended",
            "balanced_missing",
            "hek_decision",
            "cross_interactions",
            "replica_imbalance_all16",
            "replica_imbalance_full",
            "all",
        ],
        help="Which missing ablation suite to execute (default: recommended = 28 tasks).",
    )
    parser.add_argument(
        "--gpus",
        default="0,1",
        help="Comma-separated CUDA GPU IDs to run in parallel (default: 0,1 for 2x A100 40GB).",
    )
    parser.add_argument(
        "--results-base",
        type=Path,
        default=ROOT / "results/a100_missing_ablations",
        help="Base output directory for server-local prepared campaigns and runs.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for per-task logs (default: logs/missing_ablations_2gpu/<suite>).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Training seed (default: 42).")
    parser.add_argument("--omp-threads", type=int, default=4, help="CPU threads per GPU worker (default: 4).")
    parser.add_argument("--dry-run", action="store_true", help="Print planned suites and task counts without running.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate completed tasks.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip automatic post-run evaluation.")
    args = parser.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise ValueError("Must specify at least one GPU ID via --gpus (e.g. --gpus 0,1)")

    slices = suite_slices(args.suite)
    log_dir = (args.log_dir or (ROOT / "logs" / "missing_ablations_2gpu" / args.suite)).resolve()
    results_base = args.results_base.expanduser().resolve()
    python_exe = sys.executable

    print("=" * 78, flush=True)
    print(f"[{ts()}] RiboUnmix Missing Ablations Parallel Multi-GPU Runner", flush=True)
    print(f"  Suite        : {args.suite}", flush=True)
    print(f"  GPUs         : {gpus} ({len(gpus)} parallel workers)", flush=True)
    print(f"  Python       : {python_exe}", flush=True)
    print(f"  Results base : {results_base}", flush=True)
    print(f"  Log dir      : {log_dir}", flush=True)
    print("=" * 78, flush=True)

    if args.dry_run:
        import yaml

        total_est = 0
        for slc in slices:
            dcfg = yaml.safe_load((ROOT / slc.design).read_text())
            pans = slc.panels if slc.panels is not None else tuple(dcfg["panels"])
            deps = slc.depths if slc.depths is not None else tuple(dcfg["depths"])
            arms = slc.arms if slc.arms is not None else tuple(a for a in dcfg["arms"] if a not in ("pool_equal", "pool_score"))
            n_t = len(pans) * len(deps) * len(arms)
            total_est += n_t
            print(f"  [DRY-RUN] {slc.name:42s} | tasks={n_t:3d} | design={slc.design}", flush=True)
            print(f"            panels={list(pans)} | depths={list(deps)} | n_arms={len(arms)}", flush=True)
        print(f"  [DRY-RUN] Total training tasks planned: {total_est}", flush=True)
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    if args.eval_only:
        evaluate_completed_roots(slices, results_base, results_base / f"summary_{args.suite}.csv")
        return

    pending, _ = collect_pending_tasks(slices, results_base, python_exe, args.seed, log_dir)
    failures: list[tuple[ScheduledTask, int, Path]] = []
    if not pending:
        print(f"[{ts()}] All tasks in suite '{args.suite}' are already complete.", flush=True)
    else:
        gpu_pool: queue.Queue[str] = queue.Queue()
        for g in gpus:
            gpu_pool.put(g)

        t_all = time.monotonic()
        done_count = 0

        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futs = [
                ex.submit(run_one_task_on_gpu, task, gpu_pool, python_exe, log_dir, args.omp_threads)
                for task in pending
            ]
            for fut in as_completed(futs):
                task, gpu_id, rc, elapsed, lpath = fut.result()
                done_count += 1
                if rc != 0:
                    failures.append((task, rc, lpath))
                print(
                    f"[{ts()}] [PROGRESS] {done_count}/{len(pending)} finished | failures={len(failures)}",
                    flush=True,
                )

        total_min = (time.monotonic() - t_all) / 60.0
        print(f"\n[{ts()}] Finished {len(pending)} tasks in {total_min:.1f} min ({len(failures)} failures).", flush=True)
        if failures:
            print("Failed tasks:", flush=True)
            for t, rc, lp in failures:
                print(f"  - {t.slice_name} idx={t.task_index} ({t.task_id}) rc={rc} log={lp}", flush=True)

    if not args.skip_eval:
        evaluate_completed_roots(slices, results_base, results_base / f"summary_{args.suite}.csv")

    if pending and failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
