#!/usr/bin/env python3
"""Strictly inductive cross-replicate validation tuning of NB2-MAP prior precision lambda
(GPU-accelerated forward pass + multi-process CPU Newton solver across all cores).

Evaluates candidate lambda values in {0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0}
strictly on the frozen validation split (1,920 transcripts) with ZERO simulator
ground truth (no K_t, no q_bar_t), ZERO exposure metadata E_d, and ZERO test-gene access:
  - Fit K_hat^(1)(lambda) via NB2-MAP on validation replicate 1, score NB2 NLL on replicate 2
  - Fit K_hat^(2)(lambda) via NB2-MAP on validation replicate 2, score NB2 NLL on replicate 1
Saves results to ICML_draft/data/validation_lambda_tuning.csv.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import gammaln
import torch
from torch.nn.utils.rnn import pack_padded_sequence
import yaml

from Models.RiboUnmix import RiboUnmix
from Utils.ribounmix_postprocessing import (
    compute_observable_inverse_variance_weights,
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)
from Utils.ribounmix_source_counts import iter_selected_source_triplets

LAMBDAS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0)


def nb2_nll_mean_numpy(y: np.ndarray, mu: np.ndarray, alpha: float = 0.10) -> float:
    """Mean per-codon exact NB2 negative log-likelihood (including log-factorial constants)."""
    y_f = np.asarray(y, dtype=np.float64)
    mu_f = np.maximum(np.asarray(mu, dtype=np.float64), 1e-12)
    r = 1.0 / float(alpha)
    nll = (
        gammaln(r)
        + gammaln(y_f + 1.0)
        - gammaln(y_f + r)
        + (y_f + r) * np.log1p(alpha * mu_f)
        - y_f * np.log(alpha * mu_f)
    )
    return float(nll.mean())


def _resolve_encoding(raw_path: str, campaign_root: Path) -> Path:
    cand = Path(raw_path)
    if cand.is_file():
        return cand
    local = campaign_root / cand.name
    if local.is_file():
        return local
    return ROOT / "Datasets/encodings" / cand.name


def load_trained_model(run_dir: Path, campaign_root: Path, device: torch.device) -> tuple[RiboUnmix, list[str], list[int]]:
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    ckpt_path = sorted((run_dir / "checkpoints").glob("best-*.ckpt"))[0]
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    enc = {
        k: yaml.safe_load(_resolve_encoding(v, campaign_root).read_text())
        for k, v in cfg["paths"]["encodings"].items()
        if k != "datasets"
    }
    ds_enc = yaml.safe_load((campaign_root / "dataset_encoding.yaml").read_text())
    names = list(cfg["experiment"]["dataset"])
    ids = [int(ds_enc[n]) for n in names]
    explicit = cfg["model"]["gamma_centering"]["reference"].get("explicit_weights") or {}
    weights = [float(explicit.get(n, 1.0 / len(names))) for n in names]

    model = RiboUnmix(
        model_configs=cfg["model"],
        selected_dataset_names=names,
        selected_dataset_ids=ids,
        reference_dataset_names=names,
        reference_dataset_ids=ids,
        reference_dataset_quality_weights=weights,
        nt_encoding=enc["nt"],
        codon_encoding=enc["codon"],
        codon_to_aa_encoding=enc["codon_to_aa"],
        aa_encoding=enc["aa"],
    )
    state = {
        k[len("model.") :]: v
        for k, v in payload["state_dict"].items()
        if k.startswith("model.")
    }
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model, names, ids


def build_sequence_feature_lookup(campaign_root: Path, val_ids: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build exact 97-dim sequence features + codon IDs for validation transcripts."""
    from Models.Competitors.common import load_sequence_tables

    tables = load_sequence_tables()
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for batch in pq.ParquetFile(campaign_root / "sequences.parquet").iter_batches(
        batch_size=256, columns=["transcript_id", "codons"]
    ):
        for row in batch.to_pylist():
            tid = row["transcript_id"]
            if tid not in val_ids:
                continue
            c_ids = np.asarray(
                [tables.codon_to_id[str(c).upper().replace("U", "T")] for c in row["codons"]],
                dtype=np.int64,
            )
            out[tid] = (tables.codon_feature_lut[c_ids], c_ids)
    return out


@torch.no_grad()
def predict_validation_panel(
    model: RiboUnmix,
    ds_ids: list[int],
    gpu_lookup: dict[str, tuple[torch.Tensor, torch.Tensor]],
    tids_desc: list[str],
    device: torch.device,
    max_batch_g: int = 48,
    max_dataset_codons: int = 64_000,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {tid: (L_bio [L], gamma_stack [D, L])} on validation transcripts using GPU-cached sequences."""
    D = len(ds_ids)
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    ds_tensor = torch.tensor(ds_ids, dtype=torch.long, device=device)
    use_amp = device.type == "cuda"
    pos = 0
    n_total = len(tids_desc)

    while pos < n_total:
        max_len = int(gpu_lookup[tids_desc[pos]][1].shape[0])
        dyn_g = max(1, min(max_batch_g, max_dataset_codons // max(1, D * max_len)))
        chunk = tids_desc[pos : pos + dyn_g]
        pos += len(chunk)
        G = len(chunk)
        lengths = [int(gpu_lookup[t][1].shape[0]) for t in chunk]

        x_pad = torch.zeros((G, max_len, 97), dtype=torch.float32, device=device)
        c_base = torch.zeros((G, max_len), dtype=torch.long, device=device)
        m_base = torch.zeros((G, max_len), dtype=torch.bool, device=device)
        for g_idx, tid in enumerate(chunk):
            feat, c_ids = gpu_lookup[tid]
            L = lengths[g_idx]
            x_pad[g_idx, :L] = feat
            c_base[g_idx, :L] = c_ids
            m_base[g_idx, :L] = True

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
        L_out = extra["L_bio"].detach().to(torch.float64).cpu().numpy()
        g_out = extra["gamma"].detach().to(torch.float64).cpu().numpy()
        for g_idx, tid in enumerate(chunk):
            L = lengths[g_idx]
            r0 = g_idx * D
            preds[tid] = (L_out[r0, :L].copy(), g_out[r0 : r0 + D, :L].copy())
    return preds


def _score_gene_chunk_worker(chunk_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
    """Evaluate symmetric cross-replicate NB2 NLL across LAMBDAS for a chunk of validation genes."""
    sums = np.zeros(len(LAMBDAS), dtype=np.float64)
    for L_tilde, g_tilde, y1, y2 in chunk_items:
        D = g_tilde.shape[0]
        s1 = np.maximum(y1.mean(axis=1, keepdims=True), 1e-12)
        s2 = np.maximum(y2.mean(axis=1, keepdims=True), 1e-12)
        for li, lam in enumerate(LAMBDAS):
            k1 = solve_scope_b_nb2_map(L_tilde, g_tilde, y1, alpha=0.10, lam=lam, n_steps=4)
            k2 = solve_scope_b_nb2_map(L_tilde, g_tilde, y2, alpha=0.10, lam=lam, n_steps=4)
            p1 = np.stack([mean_one(k1 * g_tilde[d]) for d in range(D)], axis=0)
            p2 = np.stack([mean_one(k2 * g_tilde[d]) for d in range(D)], axis=0)
            loss_12 = nb2_nll_mean_numpy(y2, s2 * p1, alpha=0.10)
            loss_21 = nb2_nll_mean_numpy(y1, s1 * p2, alpha=0.10)
            sums[li] += 0.5 * (loss_12 + loss_21)
    return sums


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=ROOT / "results/ribounmix_realistic_tasep_reformulations_123_nb_only_b32_seed42",
    )
    parser.add_argument("--arm", type=str, default="predicted_gamma_equal")
    parser.add_argument("--panels", type=str, default="all")
    parser.add_argument("--max-val-genes", type=int, default=0, help="0 = full 1,920 validation cohort")
    parser.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 4))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    c_root = args.campaign_root.resolve()
    manifest = json.loads((c_root / "experiment_manifest.json").read_text())
    folds = json.loads((c_root / "folds.json").read_text())
    val_tids = sorted(folds["validation"])
    if args.max_val_genes > 0:
        val_tids = val_tids[: args.max_val_genes]
    val_set = set(val_tids)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    seq_lookup = build_sequence_feature_lookup(c_root, val_set)
    lengths_map = {t: len(seq_lookup[t][1]) for t in val_tids}
    val_tids_desc = sorted(val_tids, key=lambda t: lengths_map[t], reverse=True)
    gpu_lookup = {
        t: (
            torch.from_numpy(seq_lookup[t][0]).to(device=device, dtype=torch.float32),
            torch.from_numpy(seq_lookup[t][1]).to(device=device, dtype=torch.long),
        )
        for t in val_tids_desc
    }

    capture_root = ROOT / manifest["design"]["inputs"]["capture_root"]
    panel_filter = None if args.panels == "all" else {p.strip() for p in args.panels.split(",") if p.strip()}
    tasks = [
        t for t in manifest["tasks"]
        if t["arm"] == args.arm and (panel_filter is None or t["panel"] in panel_filter)
    ]

    rep_cache: dict[tuple[float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    records: list[dict] = []

    with ProcessPoolExecutor(max_workers=args.workers) as cpu_pool:
        for task in tasks:
            t_cell = time.monotonic()
            depth = float(task["depth"])
            panel = task["panel"]
            names = list(task["datasets"])
            exp_tag = f"exposure_{str(depth).rstrip('0').rstrip('.').replace('.', 'p')}"
            for n in names:
                key = (depth, n)
                if key not in rep_cache:
                    src = capture_root / exp_tag / f"{n}_psite_counts_{exp_tag}.parquet"
                    rep_cache[key] = {
                        tid: (np.asarray(r1, dtype=np.float64), np.asarray(r2, dtype=np.float64))
                        for tid, r1, r2, _ in iter_selected_source_triplets(src, val_set, lengths_map)
                    }

            run_dir = c_root / "runs" / task["task_id"]
            model, _, ds_ids = load_trained_model(run_dir, c_root, device)
            preds = predict_validation_panel(model, ds_ids, gpu_lookup, val_tids_desc, device)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            pi_obs = compute_observable_inverse_variance_weights([preds[tid][1] for tid in val_tids])

            items = []
            for tid in val_tids:
                L_bio, g_stack = preds[tid]
                L_tilde, g_tilde, _ = reanchor_power_gauge(L_bio, g_stack, pi_obs, tau=2.0)
                y1 = np.stack([rep_cache[(depth, n)][tid][0] for n in names], axis=0)
                y2 = np.stack([rep_cache[(depth, n)][tid][1] for n in names], axis=0)
                items.append((L_tilde, g_tilde, y1, y2))

            n_chunks = max(1, args.workers * 2)
            chunks = [items[i::n_chunks] for i in range(n_chunks) if items[i::n_chunks]]
            nll_vec = np.sum(list(cpu_pool.map(_score_gene_chunk_worker, chunks)), axis=0)

            n_val = len(val_tids)
            best_idx = int(np.argmin(nll_vec))
            best_lam = LAMBDAS[best_idx]
            print(
                f"[Val Lambda Tuning] {panel:28s} E={depth:<5g} ({time.monotonic()-t_cell:4.1f}s) | "
                f"best_lambda={best_lam:<4g} | "
                + " ".join(f"{l:g}:{nll_vec[i]/n_val:.4f}" for i, l in enumerate(LAMBDAS)),
                flush=True,
            )
            for i, lam in enumerate(LAMBDAS):
                records.append({
                    "panel": panel,
                    "depth": depth,
                    "arm": args.arm,
                    "n_val_genes": n_val,
                    "lambda": lam,
                    "val_cross_replica_nb2_nll": float(nll_vec[i] / n_val),
                    "is_cell_best": lam == best_lam,
                })

    out_df = pd.DataFrame(records)
    out_csv = ROOT / "ICML_draft/data/validation_lambda_tuning.csv"
    out_df.to_csv(out_csv, index=False, float_format="%.6f")
    global_means = out_df.groupby("lambda")["val_cross_replica_nb2_nll"].mean()
    global_best = float(global_means.idxmin())
    print("\n=== GLOBAL VALIDATION CROSS-REPLICATE NB2 NLL ACROSS CELLS ===")
    print(global_means.to_string())
    print(f"Global validation-optimal lambda* = {global_best:g} (elapsed {time.monotonic() - t0:.1f}s)")
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
