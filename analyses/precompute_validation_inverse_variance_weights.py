#!/usr/bin/env python3
"""Multi-process CUDA precomputation of strictly inductive validation-split
inverse-variance gauge weights ``pi'_d`` across all 75 ``predicted_gamma_*``
checkpoints of the balanced, mixed-depth, and replicate-imbalance campaigns.

Uses ONLY coding sequences ``X_t`` of the 1,920 frozen validation transcripts
(``folds["validation"]``): zero sequencing exposure ``E_d``, zero simulator ground truth,
zero training/validation/test count summaries, and zero test-transcript access.

Speed optimizations:
  - Multi-process CUDA worker pool (2 concurrent workers overlapping CPU checkpoint I/O with GPU SMs)
  - Pre-collated validation sequence batches cached once per worker in pinned/GPU memory
  - ``bf16`` AMP autocast matching training precision (``config_ribounmix_tasep.yaml``)
  - On-GPU ``float64`` double-centred variance accumulation (zero large D2H tensor copies)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pack_padded_sequence

from analyses.evaluate_scope_a_and_b_postprocessing import CAMPAIGNS, OUT_DIR
from analyses.tune_icml_postprocessing_lambda_validation import (
    build_sequence_feature_lookup,
    load_trained_model,
)

DESIGNS = {
    "balanced": ("fixed", ("predicted_gamma_equal", "predicted_gamma_score")),
    "mixed": ("mix", ("predicted_gamma_equal", "predicted_gamma_score")),
    "imbalance": ("imb", ("predicted_gamma_score",)),
}

_WORKER_SEQ_CACHE: dict[str, tuple[list[str], dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}


def _get_gpu_seq_cache(c_root_str: str, device: torch.device) -> tuple[list[str], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    if c_root_str not in _WORKER_SEQ_CACHE:
        c_root = Path(c_root_str)
        folds = json.loads((c_root / "folds.json").read_text())
        val_tids = sorted(folds["validation"])
        raw_lookup = build_sequence_feature_lookup(c_root, set(val_tids))
        # Sort descending by length for efficient packed RNN execution
        val_tids_desc = sorted(val_tids, key=lambda t: len(raw_lookup[t][1]), reverse=True)
        gpu_lookup = {
            t: (
                torch.from_numpy(raw_lookup[t][0]).to(device=device, dtype=torch.float32),
                torch.from_numpy(raw_lookup[t][1]).to(device=device, dtype=torch.long),
            )
            for t in val_tids_desc
        }
        _WORKER_SEQ_CACHE[c_root_str] = (val_tids_desc, gpu_lookup)
    return _WORKER_SEQ_CACHE[c_root_str]


@torch.no_grad()
def _eval_checkpoint_worker(job_spec: tuple[int, int, str, str, str, dict]) -> tuple[str, list[dict]]:
    idx_global, total_jobs, design, tag, c_root_str, task = job_spec
    t_start = time.monotonic()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    c_root = Path(c_root_str)
    val_tids, gpu_lookup = _get_gpu_seq_cache(c_root_str, device)
    run_dir = c_root / "runs" / task["task_id"]
    model, names, ds_ids = load_trained_model(run_dir, c_root, device)
    D = len(ds_ids)
    ds_tensor = torch.tensor(ds_ids, dtype=torch.long, device=device)

    v_sum = torch.zeros(D, dtype=torch.float64, device=device)
    n_total = len(val_tids)
    pos = 0
    max_batch_g = 48
    max_dataset_codons = 64_000

    while pos < n_total:
        max_len = int(gpu_lookup[val_tids[pos]][1].shape[0])
        dyn_g = max(1, min(max_batch_g, max_dataset_codons // max(1, D * max_len)))
        chunk = val_tids[pos : pos + dyn_g]
        pos += len(chunk)
        G = len(chunk)
        lengths = [int(gpu_lookup[t][1].shape[0]) for t in chunk]

        x_pad = torch.zeros((G, max_len, 97), dtype=torch.float32, device=device)
        c_base = torch.zeros((G, max_len), dtype=torch.long, device=device)
        m_base = torch.zeros((G, max_len), dtype=torch.bool, device=device)
        for g_i, tid in enumerate(chunk):
            feat_g, cid_g = gpu_lookup[tid]
            L = lengths[g_i]
            x_pad[g_i, :L] = feat_g
            c_base[g_i, :L] = cid_g
            m_base[g_i, :L] = True

        c_pad = c_base.repeat_interleave(D, dim=0)
        m_pad = m_base.repeat_interleave(D, dim=0)
        id_ds = ds_tensor.repeat(G)
        grp_idx = torch.arange(G, dtype=torch.long, device=device).repeat_interleave(D)
        sample_ids = [tid for tid in chunk for _ in range(D)]
        x_packed = pack_padded_sequence(x_pad, lengths, batch_first=True, enforce_sorted=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            _, _, extra = model(
                x_packed=x_packed,
                codon_ids=c_pad,
                id_datasets=id_ds,
                mask=m_pad,
                profile_mask=m_pad,
                sample_ids=sample_ids,
                transcript_group_index=grp_idx,
            )

        g_all = extra["gamma"].to(torch.float64).clamp_min(1e-12)
        for g_i, L in enumerate(lengths):
            r0 = g_i * D
            log_g = torch.log(g_all[r0 : r0 + D, :L])
            cc = log_g - log_g.mean(dim=1, keepdim=True)
            res = cc - cc.mean(dim=0, keepdim=True)
            v_sum += (res * res).mean(dim=1)

    v_hat = (v_sum / float(n_total)).cpu().numpy()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    eps = 1e-8
    if float(np.max(v_hat)) <= eps:
        pi_prime = np.full(D, 1.0 / float(D), dtype=np.float64)
    else:
        inv_v = 1.0 / np.maximum(v_hat, eps)
        pi_prime = (inv_v / inv_v.sum()).astype(np.float64)

    neff = float(1.0 / np.sum(pi_prime**2))
    msg = (
        f"[{idx_global:2d}/{total_jobs}] [{design:9s}] {task['panel']:28s} "
        f"depth={float(task['depth']):<5g} {task['arm']:22s} | Neff={neff:5.2f} "
        f"({time.monotonic() - t_start:.1f}s)"
    )
    out_rows = [
        {
            "design": design,
            "campaign": tag,
            "task_id": task["task_id"],
            "panel": task["panel"],
            "depth": float(task["depth"]),
            "arm": task["arm"],
            "dataset": ds_name,
            "dataset_pos": d_i,
            "n_val_genes": n_total,
            "v_hat_val": float(v_hat[d_i]),
            "pi_prime_val": float(pi_prime[d_i]),
            "neff_val": neff,
        }
        for d_i, ds_name in enumerate(names)
    ]
    return msg, out_rows


def main() -> None:
    t0 = time.monotonic()
    all_specs: list[tuple[int, int, str, str, str, dict]] = []
    raw_list: list[tuple[str, str, str, dict]] = []
    for design, (tag, arms) in DESIGNS.items():
        c_root = CAMPAIGNS[tag]
        manifest = json.loads((c_root / "experiment_manifest.json").read_text())
        jobs = [t for t in manifest["tasks"] if t["kind"] == "training" and t["arm"] in arms]
        for task in jobs:
            raw_list.append((design, tag, str(c_root), task))

    total = len(raw_list)
    for i, (design, tag, c_str, task) in enumerate(raw_list, 1):
        all_specs.append((i, total, design, tag, c_str, task))

    n_gpu_workers = 2 if torch.cuda.is_available() else min(8, os.cpu_count() or 4)
    print(f"[Validation Inverse-Variance Weights] Launching {n_gpu_workers} worker processes across {total} checkpoints", flush=True)

    rows: list[dict] = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_gpu_workers) as pool:
        for msg, part_rows in pool.imap_unordered(_eval_checkpoint_worker, all_specs):
            print(msg, flush=True)
            rows.extend(part_rows)

    df = pd.DataFrame(rows).sort_values(["design", "panel", "depth", "arm", "dataset_pos"]).reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pq_out = OUT_DIR / "validation_inverse_variance_weights.parquet"
    csv_out = OUT_DIR / "validation_inverse_variance_weights.csv"
    df.to_parquet(pq_out, index=False)
    df.to_csv(csv_out, index=False, float_format="%.8f")
    print(f"Wrote {pq_out} and {csv_out} ({len(df)} rows) in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
