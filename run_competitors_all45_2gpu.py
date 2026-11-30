#!/usr/bin/env python3
"""Parallel multi-GPU launcher (for a 2x A100 server via `nohup python -u ...`) to run
all remaining external-competitor benchmark tasks (`run_competitors_tier1_tier2.py`)
across all 45 synthetic cells (Balanced, Mixed Depth, and Replicate Imbalance) and all
6 method arms (`tier1_glm`, `choros_to_bigru`, `riboclette_cond`, `riboformer_anchor`,
`riboformer_pool`, `riboformer_seqonly`).

Suites (`--suite`):
  - `all45` (DEFAULT, 270 total tasks; 202 pending if 68 LUMI tasks are synced):
      Runs every remaining cell across Balanced (15 cells), Mixed Depth (15 cells:
      1/2/1, 1/1/2, 2/1/1), and Replicate Imbalance (15 cells).
  - `balanced` (90 total tasks; 34 pending):
      Completes all 15 balanced cells (P1, P2, P3, P4, All-16 x E in {0.25, 2, 20}).
  - `balanced_and_mix121` (120 total tasks; 52 pending):
      Completes all 15 balanced cells plus all 5 panels of the 1/2/1 mixed-depth slice.
  - `mixed_depth` (90 total tasks; 78 pending):
      Completes all 15 mixed-depth cells (1/2/1, 1/1/2, 2/1/1).
  - `imbalanced` (90 total tasks; 90 pending):
      Completes all 15 replicate-imbalance cells (P1-P4, All-16 x E in {0.25, 2, 20}).

Features:
  - Dynamic 2-GPU (or N-GPU) worker pool (`--gpus 0,1`).
  - Automatic resume/skip: any task with `done.json` in `results_competitors/runs/` is
    skipped automatically (unless `--force`); interrupted neural trainers resume from
    their saved atomic checkpoints.
  - `campaign_priority` order (default): runs all fast `tier1_glm` tasks first (~1 min
    each so `choros_glm_params.npz` is cached for `choros_to_bigru`), then finishes
    Balanced, then Mixed 1/2/1, then Mixed 1/1/2 & 2/1/1, then Replicate Imbalance.
  - Runs `run_competitors_tier1_tier2.py --analyze` at the end (or anytime via
    `--analyze-only`).

Example usage with nohup on a 2x A100 server:
  mkdir -p logs
  nohup .venv/bin/python -u run_competitors_all45_2gpu.py \
      --suite all45 --gpus 0,1 --order campaign_priority \
      > logs/competitors_all45_2gpu.out 2>&1 &
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DESIGN = ROOT / "config/experiment_designs/competitors_tier1_tier2_tasep.yaml"
DEFAULT_OUTPUT_ROOT = ROOT / "results_competitors"


@dataclass(frozen=True)
class CompTask:
    index: int
    task_id: str
    cell_id: str
    campaign: str
    panel: str
    depth: float
    method: str
    tier: int
    run_rel_dir: str


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _task_run_dir(output_root: Path, task: dict[str, Any]) -> Path:
    rel = task.get("run_rel_dir")
    if rel:
        return output_root / str(rel)
    return output_root / "runs" / str(task["campaign"]) / str(task["cell_id"]) / str(task["method"])


def is_task_done(output_root: Path, task: dict[str, Any]) -> bool:
    return (_task_run_dir(output_root, task) / "done.json").is_file()


def task_matches_filters(
    task: dict[str, Any],
    *,
    suite: str,
    campaigns: set[str],
    panels: set[str],
    depths: list[float],
    methods: set[str],
) -> bool:
    camp = str(task["campaign"])
    dep = float(task["depth"])
    if suite == "balanced":
        if camp != "balanced":
            return False
    elif suite == "balanced_and_mix121":
        if not (camp == "balanced" or (camp == "mixed_depth" and math.isclose(dep, 1.0, abs_tol=1e-6))):
            return False
    elif suite == "mixed_depth":
        if camp != "mixed_depth":
            return False
    elif suite == "imbalanced":
        if camp != "imbalanced":
            return False
    elif suite != "all45":
        raise ValueError(f"Unknown suite: {suite!r}")

    if campaigns and camp not in campaigns:
        return False
    if panels and str(task["panel"]) not in panels:
        return False
    if depths and not any(math.isclose(dep, d, rel_tol=1e-6, abs_tol=1e-9) for d in depths):
        return False
    if methods and str(task["method"]) not in methods:
        return False
    return True


def preflight_check_inputs(design_path: Path, needed_campaigns: set[str]) -> None:
    if not design_path.is_file():
        raise FileNotFoundError(f"Design file not found: {design_path}")
    design = yaml.safe_load(design_path.read_text(encoding="utf-8"))
    missing: list[str] = []
    for camp in sorted(needed_campaigns):
        cinfo = (design.get("campaigns") or {}).get(camp)
        if not cinfo:
            missing.append(f"  - campaign {camp!r} not in design YAML")
            continue
        cap_root = ROOT / str(cinfo["capture_root"])
        if not (cap_root / "manifest.json").is_file():
            missing.append(f"  - capture manifest missing for {camp}: {cap_root / 'manifest.json'}")
    if missing:
        raise FileNotFoundError(
            "Missing required synthetic capture inputs on this server:\n" + "\n".join(missing)
        )


def ensure_prepared(
    python_exe: str,
    design_path: Path,
    output_root: Path,
    needed_campaigns: set[str],
    log_dir: Path,
) -> dict[str, Any]:
    manifest_p = output_root / "experiment_manifest.json"
    prep_ok = manifest_p.is_file() and all(
        (output_root / "prepared" / c / "evaluation_truth.parquet").is_file()
        for c in needed_campaigns
    )
    if prep_ok:
        print(f"[{ts()}] [PREPARE] Reusing existing portable manifest & prepared truth: {manifest_p}", flush=True)
        return json.loads(manifest_p.read_text(encoding="utf-8"))

    output_root.mkdir(parents=True, exist_ok=True)
    prep_log = log_dir / "prepare__competitors_all45.log"
    cmd = [
        python_exe,
        "-u",
        str(ROOT / "run_competitors_tier1_tier2.py"),
        "--design",
        str(design_path),
        "--output-root",
        str(output_root),
        "--prepare",
        "--preset",
        "all45",
        "--campaigns",
        ",".join(sorted(needed_campaigns)),
    ]
    print(f"[{ts()}] [PREPARE] Running: {' '.join(cmd)}", flush=True)
    with prep_log.open("w", encoding="utf-8") as fh:
        res = subprocess.run(cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT)
    if res.returncode != 0 or not manifest_p.is_file():
        tail = "\n".join(prep_log.read_text(errors="replace").splitlines()[-30:])
        raise RuntimeError(f"--prepare failed (rc={res.returncode}). Log: {prep_log}\n{tail}")
    print(f"[{ts()}] [PREPARE] Ready: {manifest_p}", flush=True)
    return json.loads(manifest_p.read_text(encoding="utf-8"))


def sort_tasks(tasks: list[CompTask], order: str) -> list[CompTask]:
    method_fast_rank = {
        "tier1_glm": 0,
        "riboformer_seqonly": 1,
        "choros_to_bigru": 2,
        "riboclette_cond": 3,
        "riboformer_anchor": 4,
        "riboformer_pool": 5,
    }
    panel_rank = {
        "proposal1_end_motifs": 0,
        "proposal2_variable_fragments": 1,
        "proposal3_length_gc_pair": 2,
        "proposal4_protocol_families": 3,
        "all_sixteen": 4,
    }

    def wave_rank(t: CompTask) -> int:
        if t.method == "tier1_glm":
            return 0
        if t.campaign == "balanced":
            return 1
        if t.campaign == "mixed_depth" and math.isclose(t.depth, 1.0, abs_tol=1e-6):
            return 2
        if t.campaign == "mixed_depth":
            return 3
        return 4

    if order == "index":
        return sorted(tasks, key=lambda t: t.index)
    if order == "fast_first":
        return sorted(
            tasks,
            key=lambda t: (
                method_fast_rank.get(t.method, 9),
                1 if t.panel == "all_sixteen" else 0,
                wave_rank(t),
                panel_rank.get(t.panel, 9),
                t.depth,
                t.index,
            ),
        )
    if order == "lpt":
        return sorted(
            tasks,
            key=lambda t: (
                0 if t.method == "tier1_glm" else 1,
                0 if t.panel == "all_sixteen" else 1,
                -method_fast_rank.get(t.method, 0),
                wave_rank(t),
                t.index,
            ),
        )
    # Default: campaign_priority (all tier1_glm first, then complete Balanced, then Mix 1/2/1, then Mix rest, then Imbalanced)
    return sorted(
        tasks,
        key=lambda t: (
            wave_rank(t),
            panel_rank.get(t.panel, 9),
            t.depth,
            method_fast_rank.get(t.method, 9),
            t.index,
        ),
    )


def run_one_task_on_gpu(
    task: CompTask,
    gpu_pool: queue.Queue[str],
    python_exe: str,
    design_path: Path,
    output_root: Path,
    log_dir: Path,
    omp_threads: int,
    *,
    smoke: bool,
    force: bool,
) -> tuple[CompTask, str, int, float, Path]:
    gpu_id = gpu_pool.get()
    t0 = time.monotonic()
    log_path = log_dir / f"task{task.index:03d}__{task.task_id}.log"
    try:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["OMP_NUM_THREADS"] = str(omp_threads)
        env["MKL_NUM_THREADS"] = str(omp_threads)
        env["OPENBLAS_NUM_THREADS"] = str(omp_threads)
        env["PYTHONHASHSEED"] = "42"

        cmd = [
            python_exe,
            "-u",
            str(ROOT / "run_competitors_tier1_tier2.py"),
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
            f"[{ts()}] [START] GPU={gpu_id} idx={task.index:03d} | {task.task_id} -> {log_path.name}",
            flush=True,
        )
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write(f"# Started at {ts()} | GPU={gpu_id} | CMD: {' '.join(cmd)}\n")
            fh.flush()
            res = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - t0
        status = "OK" if res.returncode == 0 else f"FAIL(rc={res.returncode})"
        print(
            f"[{ts()}] [{status}] GPU={gpu_id} idx={task.index:03d} | {task.task_id} ({elapsed / 60.0:.1f} min)",
            flush=True,
        )
        return task, gpu_id, int(res.returncode), elapsed, log_path
    finally:
        gpu_pool.put(gpu_id)


def run_analysis(
    python_exe: str,
    design_path: Path,
    output_root: Path,
    log_dir: Path,
    gpu_id: str,
) -> int:
    log_path = log_dir / "analyze__competitors_all45.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = [
        python_exe,
        "-u",
        str(ROOT / "run_competitors_tier1_tier2.py"),
        "--design",
        str(design_path),
        "--output-root",
        str(output_root),
        "--analyze",
    ]
    print(f"[{ts()}] [ANALYZE] Running: {' '.join(cmd)} -> {log_path}", flush=True)
    with log_path.open("w", encoding="utf-8") as fh:
        res = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
    if res.returncode == 0:
        print(f"[{ts()}] [ANALYZE] Completed cleanly. Summary in {output_root / 'analysis'}", flush=True)
    else:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-25:])
        print(f"[{ts()}] [ANALYZE] FAILED (rc={res.returncode}). Log tail:\n{tail}", flush=True)
    return int(res.returncode)


def print_status_table(manifest: dict[str, Any], output_root: Path) -> None:
    panels = [
        ("proposal1_end_motifs", "P1"),
        ("proposal2_variable_fragments", "P2"),
        ("proposal3_length_gc_pair", "P3"),
        ("proposal4_protocol_families", "P4"),
        ("all_sixteen", "All-16"),
    ]
    by_cell: dict[tuple[str, str, float], tuple[int, int]] = {}
    total_done = 0
    for t in manifest["tasks"]:
        key = (str(t["campaign"]), str(t["panel"]), float(t["depth"]))
        d, n = by_cell.get(key, (0, 0))
        done = 1 if is_task_done(output_root, t) else 0
        total_done += done
        by_cell[key] = (d + done, n + 1)

    print(f"\nCompleted {total_done}/{len(manifest['tasks'])} tasks in {output_root}:")
    for camp, depths, labels in [
        ("balanced", [0.25, 2.0, 20.0], ["E=0.25", "E=2", "E=20"]),
        ("mixed_depth", [1.0, 2.0, 3.0], ["1/2/1", "1/1/2", "2/1/1"]),
        ("imbalanced", [0.25, 2.0, 20.0], ["E=0.25", "E=2", "E=20"]),
    ]:
        print(f"\n  [{camp}]")
        print(f"    {'Panel':8s} | {labels[0]:8s} | {labels[1]:8s} | {labels[2]:8s}")
        print("    " + "-" * 39)
        for pfull, pshort in panels:
            cells = []
            for dep in depths:
                d, n = by_cell.get((camp, pfull, dep), (0, 6))
                cells.append(f"{d}/{n}".ljust(8))
            print(f"    {pshort:8s} | " + " | ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parallel 2-GPU launcher for all 45 synthetic external-competitor cells."
    )
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--suite",
        default="all45",
        choices=["all45", "balanced", "balanced_and_mix121", "mixed_depth", "imbalanced"],
        help="Task suite to execute (default: all45).",
    )
    parser.add_argument("--campaigns", default="", help="Optional comma-separated campaign filter.")
    parser.add_argument("--panels", default="", help="Optional comma-separated panel filter.")
    parser.add_argument("--depths", default="", help="Optional comma-separated depth filter.")
    parser.add_argument("--methods", default="", help="Optional comma-separated method filter.")
    parser.add_argument(
        "--gpus",
        default="0,1",
        help="Comma-separated CUDA GPU IDs to run in parallel (default: 0,1).",
    )
    parser.add_argument(
        "--order",
        default="campaign_priority",
        choices=["campaign_priority", "fast_first", "lpt", "index"],
        help="Scheduling order (default: campaign_priority).",
    )
    parser.add_argument("--omp-threads", type=int, default=4, help="CPU threads per GPU worker (default: 4).")
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for per-task logs.")
    parser.add_argument("--status", action="store_true", help="Print completion matrix and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print pending queue without launching.")
    parser.add_argument("--analyze-only", action="store_true", help="Skip training and only run --analyze.")
    parser.add_argument("--skip-analyze", action="store_true", help="Skip automatic post-run --analyze.")
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke mode for debugging.")
    parser.add_argument("--force", action="store_true", help="Re-run even tasks with done.json.")
    args = parser.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        raise ValueError("Specify at least one GPU ID via --gpus (e.g. --gpus 0,1)")

    design_path = args.design.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    log_dir = (args.log_dir or (ROOT / "logs" / "competitors_all45_2gpu" / args.suite)).resolve()
    python_exe = sys.executable

    campaigns_f = {x.strip() for x in args.campaigns.split(",") if x.strip()}
    panels_f = {x.strip() for x in args.panels.split(",") if x.strip()}
    depths_f = [float(x.strip()) for x in args.depths.split(",") if x.strip()]
    methods_f = {x.strip() for x in args.methods.split(",") if x.strip()}

    manifest_p = output_root / "experiment_manifest.json"
    if args.status:
        if not manifest_p.is_file():
            raise FileNotFoundError(f"Manifest not found: {manifest_p}")
        print_status_table(json.loads(manifest_p.read_text(encoding="utf-8")), output_root)
        return

    print("=" * 78, flush=True)
    print(f"[{ts()}] RiboUnmix External Competitors Parallel Multi-GPU Runner", flush=True)
    print(f"  Suite       : {args.suite}", flush=True)
    print(f"  Order       : {args.order}", flush=True)
    print(f"  GPUs        : {gpus} ({len(gpus)} parallel workers)", flush=True)
    print(f"  Python      : {python_exe}", flush=True)
    print(f"  Design      : {design_path}", flush=True)
    print(f"  Output root : {output_root}", flush=True)
    print(f"  Log dir     : {log_dir}", flush=True)
    print("=" * 78, flush=True)

    if args.analyze_only:
        log_dir.mkdir(parents=True, exist_ok=True)
        sys.exit(run_analysis(python_exe, design_path, output_root, log_dir, gpus[0]))

    if args.dry_run:
        from run_competitors_tier1_tier2 import _build_task_manifest

        design_cfg = yaml.safe_load(design_path.read_text(encoding="utf-8"))
        if manifest_p.is_file():
            raw_tasks = json.loads(manifest_p.read_text(encoding="utf-8"))["tasks"]
            src_note = f"existing manifest ({manifest_p})"
        else:
            raw_tasks = _build_task_manifest(design_cfg)
            src_note = "preview (manifest not yet prepared)"
        selected = [
            t
            for t in raw_tasks
            if task_matches_filters(
                t,
                suite=args.suite,
                campaigns=campaigns_f,
                panels=panels_f,
                depths=depths_f,
                methods=methods_f,
            )
        ]
        pending_objs: list[CompTask] = []
        done_cnt = 0
        for t in selected:
            if not args.force and is_task_done(output_root, t):
                done_cnt += 1
                continue
            pending_objs.append(
                CompTask(
                    index=int(t["index"]),
                    task_id=str(t["task_id"]),
                    cell_id=str(t["cell_id"]),
                    campaign=str(t["campaign"]),
                    panel=str(t["panel"]),
                    depth=float(t["depth"]),
                    method=str(t["method"]),
                    tier=int(t["tier"]),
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
        for rank, ct in enumerate(pending_objs[:40], start=1):
            print(f"    {rank:3d}. [idx={ct.index:03d}] {ct.task_id}", flush=True)
        if len(pending_objs) > 40:
            print(f"    ... ({len(pending_objs) - 40} more pending tasks; last: [idx={pending_objs[-1].index:03d}] {pending_objs[-1].task_id})", flush=True)
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    needed_campaigns = {"balanced", "mixed_depth", "imbalanced"}
    if args.suite == "balanced":
        needed_campaigns = {"balanced"}
    elif args.suite == "balanced_and_mix121":
        needed_campaigns = {"balanced", "mixed_depth"}
    elif args.suite == "mixed_depth":
        needed_campaigns = {"mixed_depth"}
    elif args.suite == "imbalanced":
        needed_campaigns = {"imbalanced"}
    if campaigns_f:
        needed_campaigns &= campaigns_f

    preflight_check_inputs(design_path, needed_campaigns)
    manifest = ensure_prepared(python_exe, design_path, output_root, needed_campaigns, log_dir)

    selected = [
        t
        for t in manifest["tasks"]
        if task_matches_filters(
            t,
            suite=args.suite,
            campaigns=campaigns_f,
            panels=panels_f,
            depths=depths_f,
            methods=methods_f,
        )
    ]
    pending: list[CompTask] = []
    skipped = 0
    for t in selected:
        if not args.force and is_task_done(output_root, t):
            skipped += 1
            continue
        pending.append(
            CompTask(
                index=int(t["index"]),
                task_id=str(t["task_id"]),
                cell_id=str(t["cell_id"]),
                campaign=str(t["campaign"]),
                panel=str(t["panel"]),
                depth=float(t["depth"]),
                method=str(t["method"]),
                tier=int(t["tier"]),
                run_rel_dir=str(t["run_rel_dir"]),
            )
        )
    pending = sort_tasks(pending, args.order)
    print(
        f"[{ts()}] [QUEUE] Selected: {len(selected)} | Pending: {len(pending)} | "
        f"Already complete (skipped): {skipped}",
        flush=True,
    )

    failures: list[tuple[CompTask, int, Path]] = []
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

        total_hr = (time.monotonic() - t_all) / 3600.0
        print(
            f"\n[{ts()}] Finished {len(pending)} competitor tasks in {total_hr:.2f} hours "
            f"({len(failures)} failures).",
            flush=True,
        )
        if failures:
            print("Failed tasks:", flush=True)
            for t, rc, lp in failures:
                print(f"  - idx={t.index:03d} ({t.task_id}) rc={rc} log={lp}", flush=True)

    if not args.skip_analyze:
        ana_rc = run_analysis(python_exe, design_path, output_root, log_dir, gpus[0])
        if ana_rc != 0 and not failures:
            sys.exit(ana_rc)

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
