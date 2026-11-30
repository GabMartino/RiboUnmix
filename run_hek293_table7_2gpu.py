#!/usr/bin/env python3
"""Parallel multi-GPU launcher (for 2x A100 40GB via `nohup python ...`) to run the
HEK293 real-data campaign (`run_hek293_icml_real.py`) and fill Table 7 plus
Appendix Tables R1, R2, R3, and R4.

Suites (`--suite`):
  - `table7_and_appendix` (DEFAULT, 28 total tasks; 15 pending if `results_hek293_icml` is synced):
      Runs all remaining R1a (4 balanced disjoint panels), R1b (2 protocol-clash panels),
      and R2/R4 (`all114`) tasks across `ru_equal`, `ru_qc`, `unity`, and `tier1_competitors`.
      Fills 100% of Table 7 AND Appendix Tables R1, R2, R3, and R4.
  - `table7_fast` (21 total tasks; 8 pending if `results_hek293_icml` is synced):
      Runs `ru_equal`, `unity`, and `tier1_competitors` across all 7 panels (skipping `ru_qc`).
      Fills 100% of Table 7, Appendix Table R3, and R2 Panel A in roughly half the GPU time.
      Running `--suite table7_and_appendix` afterward skips everything done and runs only the 7 `ru_qc` fits.
  - `r1_panels` (24 total tasks; 12 pending if synced):
      R1a + R1b panels only (all D=25..31 fits).
  - `all114` (4 total tasks; 3 pending if synced):
      Full 114-dataset cohort only (`ru_equal`, `ru_qc`, `unity`, `tier1_competitors`).

Features:
  - Dynamic multi-GPU worker pool (`--gpus 0,1`) with Longest-Processing-Time-first (`lpt`)
    scheduling so heavy `D=114` fits start immediately alongside panel fits and neither A100 idles.
  - Preflight verification of all 114 HEK293 parquet files, sequence file, conserved stalling sites,
    audited manifest, and encodings before preparing or launching.
  - Portable resume: if you rsync `results_hek293_icml/` from LUMI or your workstation, all 13
    completed tasks (`tier1_competitors` x7 + `unity` x6) are automatically skipped; interrupted
    neural fits automatically resume from `last.ckpt`.
  - Runs `run_hek293_icml_real.py --analyze` at the end (or anytime via `--analyze-only`) to
    populate CSVs and LaTeX tables under `<output-root>/analysis/` and print a Table 7 summary.

Example usage with nohup on a 2x A100 40GB server:
  nohup python -u run_hek293_table7_2gpu.py --suite table7_and_appendix --gpus 0,1 \
      > logs/hek293_table7.out 2>&1 &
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

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DESIGN = ROOT / "config/experiment_designs/hek293_icml_real.yaml"
DEFAULT_OUTPUT_ROOT = ROOT / "results_hek293_icml"


@dataclass(frozen=True)
class HekTask:
    index: int
    task_id: str
    suite: str
    panel: str
    arm: str
    kind: str
    n_datasets: int
    run_rel_dir: str


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def preflight_check_inputs(design_path: Path) -> None:
    """Verify all required HEK293 input files and all 114 dataset parquets exist."""
    if not design_path.is_file():
        raise FileNotFoundError(f"Design file not found: {design_path}")
    design = yaml.safe_load(design_path.read_text(encoding="utf-8"))
    paths_cfg = design.get("paths") or {}

    missing: list[str] = []
    for key in (
        "base_config",
        "dataset_yaml",
        "audited_manifest_tsv",
        "sequences_parquet",
        "conserved_stalling_tsv",
        "encodings_dir",
    ):
        rel = paths_cfg.get(key)
        if not rel:
            missing.append(f"  - paths.{key}: <unset in design>")
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            missing.append(f"  - paths.{key}: {p}")

    enc_dir = ROOT / str(paths_cfg.get("encodings_dir", "Datasets/encodings"))
    for ef in (
        "nt_encoding.yaml",
        "codon2aa.yaml",
        "codon_encoding.yaml",
        "aa_encoding.yaml",
        "dataset_encoding.yaml",
    ):
        ep = enc_dir / ef
        if not ep.is_file():
            missing.append(f"  - encoding: {ep}")

    manifest_tsv = ROOT / str(paths_cfg.get("audited_manifest_tsv", ""))
    missing_parquets: list[str] = []
    if manifest_tsv.is_file():
        mdf = pd.read_csv(manifest_tsv, sep="\t")
        for rel_pq in mdf["parquet_rel_path"].astype(str):
            pp = ROOT / rel_pq
            if not pp.is_file():
                missing_parquets.append(str(pp))

    if missing or missing_parquets:
        lines = [f"Missing required HEK293 inputs on this server ({ROOT}):"]
        lines.extend(missing)
        if missing_parquets:
            lines.append(
                f"  - {len(missing_parquets)}/114 HEK293 dataset parquets missing "
                f"(first 5: {missing_parquets[:5]})"
            )
        lines.append("Rsync the HEK293 input paths to this server before launching.")
        raise FileNotFoundError("\n".join(lines))


def ensure_prepared(
    python_exe: str,
    design_path: Path,
    output_root: Path,
    log_dir: Path,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    manifest_p = output_root / "experiment_manifest.json"
    if manifest_p.is_file():
        print(f"[{ts()}] [PREPARE] Reusing existing portable manifest: {manifest_p}", flush=True)
        return json.loads(manifest_p.read_text(encoding="utf-8"))

    output_root.mkdir(parents=True, exist_ok=True)
    prep_log = log_dir / "prepare__hek293_icml.log"
    cmd = [
        python_exe,
        "-u",
        str(ROOT / "run_hek293_icml_real.py"),
        "--design",
        str(design_path),
        "--output-root",
        str(output_root),
        "--prepare",
    ]
    if smoke:
        cmd.append("--smoke")

    print(f"[{ts()}] [PREPARE] Running: {' '.join(cmd)}", flush=True)
    with prep_log.open("w", encoding="utf-8") as fh:
        res = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    if res.returncode != 0 or not manifest_p.is_file():
        tail = "\n".join(prep_log.read_text(errors="replace").splitlines()[-30:])
        raise RuntimeError(
            f"HEK293 --prepare failed (rc={res.returncode}). Log: {prep_log}\n{tail}"
        )
    print(f"[{ts()}] [PREPARE] Ready: {manifest_p}", flush=True)
    return json.loads(manifest_p.read_text(encoding="utf-8"))


def task_matches_suite(task: dict[str, Any], suite: str) -> bool:
    if suite == "table7_and_appendix":
        return True
    if suite == "table7_fast":
        return str(task["arm"]) in {"ru_equal", "unity", "tier1_competitors"}
    if suite == "r1_panels":
        return str(task["suite"]) in {"r1a_four_panel", "r1b_protocol_clash"}
    if suite == "all114":
        return str(task["suite"]) == "r2_r4_all114"
    raise ValueError(f"Unknown suite {suite!r}")


def is_task_done(output_root: Path, task: dict[str, Any], design: dict[str, Any]) -> bool:
    from run_hek293_icml_real import neural_run_matches_design

    run_dir = output_root / str(task["run_rel_dir"])
    if not (run_dir / "done.json").is_file():
        return False
    if str(task["kind"]) == "neural" and not neural_run_matches_design(run_dir, design):
        return False
    return True


def sort_tasks(tasks: list[HekTask], order: str) -> list[HekTask]:
    """Order pending tasks to maximize 2-GPU utilization and minimize tail latency."""
    if order == "index":
        return sorted(tasks, key=lambda t: t.index)

    # Approximate relative cost: competitors=0, unity=1, ru_equal/ru_qc=2; scaled by N datasets
    def est_cost(t: HekTask) -> tuple[int, int, int]:
        kind_w = 0 if t.kind == "competitors" else (1 if t.arm == "unity" else 2)
        arm_prio = 0 if t.arm == "ru_equal" else (1 if t.arm == "unity" else 2)
        return (t.n_datasets * kind_w, -arm_prio, -t.index)

    if order == "lpt":
        return sorted(tasks, key=est_cost, reverse=True)
    if order == "fast_first":
        return sorted(tasks, key=lambda t: (t.kind != "competitors", t.n_datasets, t.arm != "ru_equal", t.index))
    raise ValueError(f"Unknown order {order!r}")


def build_task_preview_without_prepare(design_path: Path) -> list[dict[str, Any]]:
    """Build deterministic task metadata for --dry-run even before --prepare has been run."""
    design = yaml.safe_load(design_path.read_text(encoding="utf-8"))
    arms_cfg = design["arms"]
    panels_by_suite = [
        ("r1a_four_panel", [("panel_01", 29), ("panel_02", 29), ("panel_03", 28), ("panel_04", 28)]),
        ("r1b_protocol_clash", [("clash_polyA_mnase_skewed", 31), ("clash_ligase_truseq_clean", 25)]),
        ("r2_r4_all114", [("all114", 114)]),
    ]
    tasks: list[dict[str, Any]] = []
    idx = 0
    for suite_name, plist in panels_by_suite:
        for panel_id, n_ds in plist:
            for arm_name, acfg in arms_cfg.items():
                tasks.append({
                    "index": idx,
                    "task_id": f"{suite_name}__{panel_id}__{arm_name}",
                    "suite": suite_name,
                    "panel": panel_id,
                    "arm": arm_name,
                    "kind": str(acfg["kind"]),
                    "N": n_ds,
                    "run_rel_dir": f"runs/{suite_name}/{panel_id}/{arm_name}",
                })
                idx += 1
    return tasks


def run_one_task_on_gpu(
    task: HekTask,
    gpu_pool: queue.Queue[str],
    python_exe: str,
    design_path: Path,
    output_root: Path,
    log_dir: Path,
    omp_threads: int,
    *,
    smoke: bool = False,
    force: bool = False,
) -> tuple[HekTask, str, int, float, Path]:
    gpu_id = gpu_pool.get()
    t0 = time.monotonic()
    log_path = log_dir / f"task{task.index:02d}__{task.task_id}.log"
    try:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["OMP_NUM_THREADS"] = str(omp_threads)
        env["MKL_NUM_THREADS"] = str(omp_threads)
        env["OPENBLAS_NUM_THREADS"] = str(omp_threads)
        env["PYTHONUNBUFFERED"] = "1"
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env["RIBOUNMIX_LOGGER_VERSION"] = f"a100_t{task.index:02d}"

        cmd = [
            python_exe,
            "-u",
            str(ROOT / "run_hek293_icml_real.py"),
            "--design",
            str(design_path),
            "--output-root",
            str(output_root),
            "--run-task",
            str(task.index),
        ]
        if smoke:
            cmd.append("--smoke")
        if force:
            cmd.append("--force")

        print(
            f"[{ts()}] [START GPU={gpu_id}] task={task.index:02d} | {task.task_id} (D={task.n_datasets})",
            flush=True,
        )
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write(f"# Started: {ts()} | GPU={gpu_id}\n# Cmd: {' '.join(cmd)}\n\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)

        elapsed = time.monotonic() - t0
        status = "DONE" if proc.returncode == 0 else f"FAIL(rc={proc.returncode})"
        print(
            f"[{ts()}] [{status} GPU={gpu_id}] task={task.index:02d} | {task.task_id} "
            f"({elapsed / 60.0:.1f} min) | log={log_path.name}",
            flush=True,
        )
        return task, gpu_id, int(proc.returncode), elapsed, log_path
    finally:
        gpu_pool.put(gpu_id)


def run_analysis_and_print_table7(
    python_exe: str,
    design_path: Path,
    output_root: Path,
    log_dir: Path,
    gpu_id: str,
) -> int:
    """Invoke `run_hek293_icml_real.py --analyze` and print a compact Table 7 readout."""
    ana_log = log_dir / "analyze__hek293_icml.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        python_exe,
        "-u",
        str(ROOT / "run_hek293_icml_real.py"),
        "--design",
        str(design_path),
        "--output-root",
        str(output_root),
        "--analyze",
    ]
    print(f"\n[{ts()}] [ANALYZE] Running: {' '.join(cmd)}", flush=True)
    with ana_log.open("w", encoding="utf-8") as fh:
        res = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
    if res.returncode != 0:
        tail = "\n".join(ana_log.read_text(errors="replace").splitlines()[-40:])
        print(f"[{ts()}] [ANALYZE FAILED rc={res.returncode}] Log: {ana_log}\n{tail}", flush=True)
        return int(res.returncode)

    ana_dir = output_root / "analysis"
    print(f"[{ts()}] [ANALYZE] Outputs written to {ana_dir}", flush=True)
    for fname, cols in (
        ("r1a_cross_panel_summary.csv", ["method", "mean_pcc", "ci95_pcc", "mean_rmse", "mean_top10_jaccard"]),
        ("r1b_protocol_clash_summary.csv", ["method", "mean_pcc", "ci95_pcc", "mean_rmse", "mean_top10_jaccard"]),
        ("r2_gauge_alignment_summary.csv", ["panel", "native_pcc_eq_vs_qc", "step1_pcc_eq_vs_qc", "gain_step1_minus_native"]),
        ("r3_thinning_recovery_summary.csv", ["method", "thinning_p", "mean_pcc", "ci95_pcc"]),
        (
            "r4_conserved_stalling_summary.csv",
            ["method", "css_same_codon_excess", "ci95_css_excess", "css_same_codon_auroc", "ci95_css_auroc"],
        ),
    ):
        p = ana_dir / fname
        if p.is_file():
            df = pd.read_csv(p)
            keep = [c for c in cols if c in df.columns]
            if fname == "r3_thinning_recovery_summary.csv" and "thinning_p" in df.columns:
                df = df[df["thinning_p"].isin([0.05, 1.0])]
            print(f"\n=== {fname} ===", flush=True)
            print(df[keep].round(4).to_string(index=False), flush=True)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--suite",
        default="table7_and_appendix",
        choices=["table7_and_appendix", "table7_fast", "r1_panels", "all114"],
        help="Task subset to execute (default: table7_and_appendix = fills Table 7 + Appendix R1-R4).",
    )
    parser.add_argument(
        "--design",
        type=Path,
        default=DEFAULT_DESIGN,
        help="HEK293 design YAML (default: config/experiment_designs/hek293_icml_real.yaml).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Campaign root (default: results_hek293_icml; skips already-completed tasks).",
    )
    parser.add_argument(
        "--gpus",
        default="0,1",
        help="Comma-separated CUDA GPU IDs to run in parallel (default: 0,1 for 2x A100 40GB).",
    )
    parser.add_argument(
        "--order",
        default="lpt",
        choices=["lpt", "fast_first", "index"],
        help="Scheduling order: lpt (longest D=114 first for minimal tail latency), fast_first, or index.",
    )
    parser.add_argument("--omp-threads", type=int, default=4, help="CPU threads per GPU worker (default: 4).")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for per-task logs.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned/pending tasks without running.")
    parser.add_argument("--analyze-only", action="store_true", help="Skip training and only run --analyze.")
    parser.add_argument("--skip-analyze", action="store_true", help="Skip automatic post-run --analyze.")
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke mode for pipeline debugging.")
    parser.add_argument("--force", action="store_true", help="Re-run even tasks with done.json.")
    args = parser.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise ValueError("Specify at least one GPU ID via --gpus (e.g. --gpus 0,1)")

    design_path = args.design.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    log_dir = (args.log_dir or (ROOT / "logs" / "hek293_table7_2gpu" / args.suite)).resolve()
    python_exe = sys.executable

    print("=" * 78, flush=True)
    print(f"[{ts()}] RiboUnmix HEK293 Table 7 Parallel Multi-GPU Runner", flush=True)
    print(f"  Suite       : {args.suite}", flush=True)
    print(f"  Order       : {args.order}", flush=True)
    print(f"  GPUs        : {gpus} ({len(gpus)} parallel workers)", flush=True)
    print(f"  Python      : {python_exe}", flush=True)
    print(f"  Design      : {design_path}", flush=True)
    print(f"  Output root : {output_root}", flush=True)
    print(f"  Log dir     : {log_dir}", flush=True)
    print("=" * 78, flush=True)

    design_cfg = yaml.safe_load(design_path.read_text(encoding="utf-8"))

    if args.dry_run:
        manifest_p = output_root / "experiment_manifest.json"
        if manifest_p.is_file():
            raw_tasks = json.loads(manifest_p.read_text(encoding="utf-8"))["tasks"]
            src_note = f"existing manifest ({manifest_p})"
        else:
            raw_tasks = build_task_preview_without_prepare(design_path)
            src_note = "preview (manifest not yet prepared)"
        selected = [t for t in raw_tasks if task_matches_suite(t, args.suite)]
        pending_objs: list[HekTask] = []
        done_cnt = 0
        for t in selected:
            if not args.force and is_task_done(output_root, t, design_cfg):
                done_cnt += 1
            else:
                pending_objs.append(
                    HekTask(
                        index=int(t["index"]),
                        task_id=str(t["task_id"]),
                        suite=str(t["suite"]),
                        panel=str(t["panel"]),
                        arm=str(t["arm"]),
                        kind=str(t["kind"]),
                        n_datasets=int(t["N"]),
                        run_rel_dir=str(t["run_rel_dir"]),
                    )
                )
        pending_objs = sort_tasks(pending_objs, args.order)
        print(f"  [DRY-RUN] Source: {src_note}", flush=True)
        print(
            f"  [DRY-RUN] Selected: {len(selected)} | Already DONE (skipped): {done_cnt} | "
            f"Pending to run: {len(pending_objs)}",
            flush=True,
        )
        for rank, ht in enumerate(pending_objs, start=1):
            print(
                f"    {rank:2d}. [idx={ht.index:02d}] D={ht.n_datasets:3d} | {ht.kind:11s} | {ht.task_id}",
                flush=True,
            )
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    preflight_check_inputs(design_path)

    if args.analyze_only:
        rc = run_analysis_and_print_table7(python_exe, design_path, output_root, log_dir, gpus[0])
        sys.exit(rc)

    manifest = ensure_prepared(python_exe, design_path, output_root, log_dir, smoke=args.smoke)
    selected = [t for t in manifest["tasks"] if task_matches_suite(t, args.suite)]
    pending: list[HekTask] = []
    skipped = 0
    for t in selected:
        if not args.force and is_task_done(output_root, t, design_cfg):
            skipped += 1
            continue
        pending.append(
            HekTask(
                index=int(t["index"]),
                task_id=str(t["task_id"]),
                suite=str(t["suite"]),
                panel=str(t["panel"]),
                arm=str(t["arm"]),
                kind=str(t["kind"]),
                n_datasets=int(t["N"]),
                run_rel_dir=str(t["run_rel_dir"]),
            )
        )
    pending = sort_tasks(pending, args.order)
    print(
        f"[{ts()}] [QUEUE] Selected: {len(selected)} | Pending: {len(pending)} | "
        f"Already complete (skipped): {skipped}",
        flush=True,
    )
    for rank, ht in enumerate(pending, start=1):
        print(f"    {rank:2d}. [idx={ht.index:02d}] D={ht.n_datasets:3d} | {ht.task_id}", flush=True)

    failures: list[tuple[HekTask, int, Path]] = []
    if not pending:
        print(f"[{ts()}] All selected tasks in suite '{args.suite}' are already complete.", flush=True)
    else:
        gpu_pool: queue.Queue[str] = queue.Queue()
        for g in gpus:
            gpu_pool.put(g)

        t_all = time.monotonic()
        done_count = 0
        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futs = [
                ex.submit(
                    run_one_task_on_gpu,
                    task,
                    gpu_pool,
                    python_exe,
                    design_path,
                    output_root,
                    log_dir,
                    args.omp_threads,
                    smoke=args.smoke,
                    force=args.force,
                )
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
        print(
            f"\n[{ts()}] Finished {len(pending)} HEK293 tasks in {total_min:.1f} min "
            f"({len(failures)} failures).",
            flush=True,
        )
        if failures:
            print("Failed tasks:", flush=True)
            for t, rc, lp in failures:
                print(f"  - idx={t.index:02d} ({t.task_id}) rc={rc} log={lp}", flush=True)

    if not args.skip_analyze:
        ana_rc = run_analysis_and_print_table7(python_exe, design_path, output_root, log_dir, gpus[0])
        if ana_rc != 0 and not failures:
            sys.exit(ana_rc)

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
