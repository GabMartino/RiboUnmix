"""HEK293 variable-replicate (1..5 BioSamples) Tier-1 baselines & external competitors.

Implements zero-leakage training and evaluation on real HEK293 codon-resolution
parquets (`weighted_HEK_riboseq_codon_replicas/*.parquet`) for:
  1. `average` & `weighted_average`: Raw replica-mean count averaging and
     training-only QC-weighted count averaging (plus unit-mean `average_shape`).
  2. `Choros` (Mok et al., PLOS Comput. Biol. 2023): Per-library NB2 regression GLM
     with E/P/A-site 64-codon parameters and 5'/3' footprint-end 3-mer parameters
     under canonical [u=12, v=15] framing across all positive training pairs and
     raw BioSample replicas (`choros_epa_seq`, `choros_avg`, `choros_eb`).
  3. `Codon-ComBat` (Zhang et al., 2020 ComBat-seq codon-resolution NB2-BatchGLM):
     Shared 64-codon occupancy + library-specific 64-codon batch offsets anchored
     across panel libraries (`codon_combat_seq`, `codon_combat_avg`, `codon_combat_eb`).

All dataset-level quality weights are computed strictly from `train` transcripts
(zero validation or test count leakage). Supports arbitrary count arrays for
Experiment R3 sparse-to-deep binomial thinning recovery.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn

from Models.Competitors.choros import _fast_nb2_nll_up_to_y_const, _SingleLibraryChorosGLM
from Models.Competitors.codon_combat import _CodonComBatGLM
from Models.Competitors.common import (
    SequenceTables,
    extract_canonical_footprint_features,
    load_sequence_tables,
)
from Models.utils.stable_numerics import masked_logmeanexp, require_finite
from Utils.ribounmix_postprocessing import (
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)


@dataclass
class HEK293PanelBundle:
    panel_id: str
    datasets: list[str]
    folds: dict[str, list[str]]               # {'train': [...], 'validation': [...], 'test': [...]}
    train_qc_weights: np.ndarray              # (D,) float64 convex weights from training transcripts ONLY
    train_median_densities: np.ndarray        # (D,) float64 median read density on training transcripts
    tables: SequenceTables
    features_by_tid: dict[str, dict[str, np.ndarray]]
    # replica_counts[dataset_idx][tid] -> float32 ndarray of shape (R_dt, L_t) for positive-weight pairs
    replica_counts: list[dict[str, np.ndarray]]
    # consensus_counts_by_tid[tid] -> float32 ndarray of shape (D, L_t) (0 where absent)
    consensus_counts_by_tid: dict[str, np.ndarray]
    # present_mask_by_tid[tid] -> bool ndarray of shape (D,)
    present_mask_by_tid: dict[str, np.ndarray]


def compute_training_only_panel_qc_weights(
    dataset_paths: Mapping[str, str | Path],
    datasets: Sequence[str],
    train_ids: Sequence[str],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute continuous observable dataset quality weights strictly on `train_ids`.

    Combines rank-normalized training log-read-density, positive-codon coverage,
    transcript support fraction, and within-dataset raw-replica PCC (median-imputed
    for single-BioSample datasets) without touching validation or test transcripts.
    """
    train_set = set(map(str, train_ids))
    n_train_total = max(len(train_set), 1)
    records: list[dict[str, Any]] = []

    for dname in datasets:
        p = Path(dataset_paths[str(dname)])
        df = pd.read_parquet(p, columns=["id", "weight", "ribo", "ribo_cds_replicas"])
        df["id"] = df["id"].astype(str)
        df = df[df["id"].isin(train_set)]
        w = pd.to_numeric(df["weight"], errors="coerce").to_numpy(dtype=np.float64)
        df = df[np.isfinite(w) & (w > 0.0)]

        densities: list[float] = []
        coverages: list[float] = []
        rep_pccs: list[float] = []
        for ribo_cell, rep_cell in zip(df["ribo"], df["ribo_cds_replicas"], strict=False):
            c = np.asarray(ribo_cell, dtype=np.float64)
            s = float(c.sum())
            if c.ndim != 1 or c.size == 0 or not np.isfinite(s) or s <= 0.0:
                continue
            densities.append(s / float(c.size))
            coverages.append(float(np.count_nonzero(c > 0.0)) / float(c.size))
            reps = [np.asarray(r, dtype=np.float64) for r in rep_cell]
            if len(reps) >= 2:
                r0, r1 = reps[0] - reps[0].mean(), reps[1] - reps[1].mean()
                denom = float(np.linalg.norm(r0) * np.linalg.norm(r1))
                if denom > 1e-12:
                    rep_pccs.append(float(np.clip((r0 @ r1) / denom, -1.0, 1.0)))

        if not densities:
            raise ValueError(f"Dataset {dname!r} has zero positive training rows!")
        med_dens = float(np.median(densities))
        records.append({
            "dataset": str(dname),
            "train_positive_transcripts": len(densities),
            "train_support_fraction": float(len(densities)) / float(n_train_total),
            "train_median_density": med_dens,
            "train_log1p_density": float(np.log1p(med_dens)),
            "train_median_coverage": float(np.median(coverages)),
            "train_median_replica_pcc": float(np.median(rep_pccs)) if rep_pccs else np.nan,
        })

    qdf = pd.DataFrame(records)
    if qdf["train_median_replica_pcc"].notna().any():
        fill_val = float(qdf["train_median_replica_pcc"].median())
    else:
        fill_val = 0.0
    qdf["train_replica_pcc_imputed"] = qdf["train_median_replica_pcc"].fillna(fill_val)

    D = len(qdf)
    comp_cols = [
        "train_log1p_density",
        "train_median_coverage",
        "train_support_fraction",
        "train_replica_pcc_imputed",
    ]
    comp_ranks = np.zeros((D, len(comp_cols)), dtype=np.float64)
    for j, col in enumerate(comp_cols):
        vals = qdf[col].to_numpy(dtype=np.float64)
        # Rank 1 = best (largest value)
        order = sorted(range(D), key=lambda idx: (-vals[idx], str(qdf.loc[idx, "dataset"])))
        for rk, idx in enumerate(order, start=1):
            comp_ranks[idx, j] = float(rk)
    mean_rank = comp_ranks.mean(axis=1)
    # Convert rank in [1, D] to positive score in [1/D, 1], squared for contrast
    raw_score = ((float(D) - mean_rank + 1.0) / float(D)) ** 2
    pi_qc = (raw_score / raw_score.sum()).astype(np.float64)
    qdf["train_mean_qc_rank"] = mean_rank
    qdf["train_qc_raw_score"] = raw_score
    qdf["pi_qc"] = pi_qc
    return pi_qc, qdf


def load_hek293_panel_bundle(
    *,
    panel_id: str,
    datasets: Sequence[str],
    dataset_paths: Mapping[str, str | Path],
    sequences_path: str | Path,
    folds: Mapping[str, Sequence[str]],
    encodings_dir: Path | None = None,
    max_train_transcripts: int | None = None,
) -> HEK293PanelBundle:
    """Load sequences, training-only QC weights, and raw BioSample replicas for a HEK293 panel."""
    ds_list = [str(d) for d in datasets]
    D = len(ds_list)
    fold_dict = {k: [str(x) for x in v] for k, v in folds.items()}
    if max_train_transcripts is not None:
        fold_dict["train"] = fold_dict["train"][: int(max_train_transcripts)]
    needed_ids = set().union(*map(set, fold_dict.values()))

    tables = load_sequence_tables(encodings_dir)
    seq_tbl = pq.read_table(sequences_path, columns=["transcript_id", "codons"])
    features_by_tid: dict[str, dict[str, np.ndarray]] = {}
    length_by_id: dict[str, int] = {}
    for tid_raw, cod_raw in zip(
        seq_tbl.column("transcript_id").to_pylist(),
        seq_tbl.column("codons").to_pylist(),
        strict=True,
    ):
        tid = str(tid_raw)
        if tid not in needed_ids:
            continue
        codons = [str(c).upper().replace("U", "T") for c in cod_raw]
        length_by_id[tid] = len(codons)
        features_by_tid[tid] = extract_canonical_footprint_features(codons, tables)

    missing_seq = needed_ids - set(features_by_tid.keys())
    if missing_seq:
        raise KeyError(f"Missing {len(missing_seq)} sequences from {sequences_path}: {sorted(missing_seq)[:5]}")

    pi_qc, qdf = compute_training_only_panel_qc_weights(dataset_paths, ds_list, fold_dict["train"])
    med_dens = qdf.set_index("dataset").loc[ds_list, "train_median_density"].to_numpy(dtype=np.float64)

    replica_counts: list[dict[str, np.ndarray]] = [{} for _ in range(D)]
    eval_ids = set(fold_dict["validation"]) | set(fold_dict["test"])
    consensus_counts_by_tid: dict[str, np.ndarray] = {
        tid: np.zeros((D, length_by_id[tid]), dtype=np.float32) for tid in eval_ids
    }
    present_mask_by_tid: dict[str, np.ndarray] = {
        tid: np.zeros(D, dtype=bool) for tid in eval_ids
    }

    for d_idx, dname in enumerate(ds_list):
        p = Path(dataset_paths[dname])
        df = pd.read_parquet(p, columns=["id", "weight", "ribo", "ribo_cds_replicas"])
        df["id"] = df["id"].astype(str)
        df = df[df["id"].isin(needed_ids)]
        w = pd.to_numeric(df["weight"], errors="coerce").to_numpy(dtype=np.float64)
        df = df[np.isfinite(w) & (w > 0.0)]
        for tid, ribo_cell, rep_cell in zip(df["id"], df["ribo"], df["ribo_cds_replicas"], strict=False):
            L_exp = length_by_id[tid]
            c = np.asarray(ribo_cell, dtype=np.float32)
            if c.shape != (L_exp,) or not np.isfinite(c).all() or float(c.sum()) <= 0.0:
                continue
            reps = np.stack([np.asarray(r, dtype=np.float32) for r in rep_cell], axis=0)
            if reps.ndim != 2 or reps.shape[1] != L_exp:
                continue
            replica_counts[d_idx][tid] = reps
            if tid in consensus_counts_by_tid:
                consensus_counts_by_tid[tid][d_idx] = reps.mean(axis=0)
                present_mask_by_tid[tid][d_idx] = True

    return HEK293PanelBundle(
        panel_id=panel_id,
        datasets=ds_list,
        folds=fold_dict,
        train_qc_weights=pi_qc,
        train_median_densities=med_dens,
        tables=tables,
        features_by_tid=features_by_tid,
        replica_counts=replica_counts,
        consensus_counts_by_tid=consensus_counts_by_tid,
        present_mask_by_tid=present_mask_by_tid,
    )


def compute_hek293_count_averages(
    y_dl: np.ndarray,
    qc_weights: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute `average`, `average_shape`, and `weighted_average` from panel counts `y_dl` (D, L)."""
    arr = np.asarray(y_dl, dtype=np.float64)
    w_qc = np.asarray(qc_weights, dtype=np.float64)
    w_qc = w_qc / w_qc.sum()
    row_means = arr.mean(axis=1)
    pos = row_means > 1e-12

    avg_raw = mean_one(arr.mean(axis=0))
    w_avg_raw = mean_one(w_qc @ arr)
    if np.any(pos):
        shapes = np.stack([mean_one(arr[d]) for d in np.flatnonzero(pos)], axis=0)
        avg_shape = mean_one(shapes.mean(axis=0))
        w_sub = w_qc[pos]
        w_avg_shape = mean_one((w_sub / w_sub.sum()) @ shapes)
    else:
        avg_shape = np.ones(arr.shape[1], dtype=np.float64)
        w_avg_shape = np.ones(arr.shape[1], dtype=np.float64)

    return {
        "average": avg_raw.astype(np.float32),
        "average_shape": avg_shape.astype(np.float32),
        "weighted_average": w_avg_raw.astype(np.float32),
        "weighted_average_shape": w_avg_shape.astype(np.float32),
    }


@dataclass
class HEKChorosFit:
    beta_p: np.ndarray    # (D, 64)
    beta_a: np.ndarray    # (D, 65)
    beta_e: np.ndarray    # (D, 65)
    theta_5: np.ndarray   # (D, 65)
    theta_3: np.ndarray   # (D, 65)
    alpha: np.ndarray     # (D,)
    losses: list[float]
    elapsed_sec: float

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            beta_p=self.beta_p,
            beta_a=self.beta_a,
            beta_e=self.beta_e,
            theta_5=self.theta_5,
            theta_3=self.theta_3,
            alpha=self.alpha,
            losses=np.asarray(self.losses, dtype=np.float64),
            elapsed_sec=np.asarray([self.elapsed_sec], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "HEKChorosFit":
        z = np.load(path, allow_pickle=False)
        return cls(
            beta_p=z["beta_p"],
            beta_a=z["beta_a"],
            beta_e=z["beta_e"],
            theta_5=z["theta_5"],
            theta_3=z["theta_3"],
            alpha=z["alpha"],
            losses=z["losses"].tolist(),
            elapsed_sec=float(z["elapsed_sec"][0]),
        )


def fit_hek293_choros_glm(
    bundle: HEK293PanelBundle,
    *,
    device: torch.device,
    ridge_lambda: float = 1.0e-4,
    adam_steps: int = 180,
    lr: float = 0.08,
    seed: int = 42,
) -> HEKChorosFit:
    """Fit independent Choros NB2 GLMs per HEK293 library across variable BioSample replicas."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    D = len(bundle.datasets)
    train_set = set(bundle.folds["train"])

    beta_p_all = np.zeros((D, 64), dtype=np.float64)
    beta_a_all = np.zeros((D, 65), dtype=np.float64)
    beta_e_all = np.zeros((D, 65), dtype=np.float64)
    theta_5_all = np.zeros((D, 65), dtype=np.float64)
    theta_3_all = np.zeros((D, 65), dtype=np.float64)
    alpha_all = np.zeros(D, dtype=np.float64)
    losses_out: list[float] = []

    for d in range(D):
        d_map = bundle.replica_counts[d]
        d_tids = sorted(
            (tid for tid in d_map if tid in train_set),
            key=lambda t: len(bundle.features_by_tid[t]["codon_ids"]),
        )
        if not d_tids:
            raise ValueError(f"Library {bundle.datasets[d]!r} has no training transcripts")
        n_buckets = max(1, min(48, len(d_tids) // 24))
        edges = np.linspace(0, len(d_tids), n_buckets + 1, dtype=int)
        buckets: list[dict[str, Any]] = []
        total_pos = 0.0
        for b_i in range(n_buckets):
            sub = d_tids[edges[b_i]:edges[b_i + 1]]
            if not sub:
                continue
            # Expand variable replicas into flat rows (row_r, L_max)
            rows_y: list[np.ndarray] = []
            row_gene_idx: list[int] = []
            lens = [len(bundle.features_by_tid[t]["codon_ids"]) for t in sub]
            L_max = max(lens)
            B = len(sub)
            cp = np.zeros((B, L_max), dtype=np.int64)
            ca = np.full((B, L_max), 64, dtype=np.int64)
            ce = np.full((B, L_max), 64, dtype=np.int64)
            m5 = np.full((B, L_max), 64, dtype=np.int64)
            m3 = np.full((B, L_max), 64, dtype=np.int64)
            mask = np.zeros((B, L_max), dtype=bool)
            for g_i, tid in enumerate(sub):
                f = bundle.features_by_tid[tid]
                L = lens[g_i]
                cp[g_i, :L] = f["codon_ids"]
                ca[g_i, :L] = f["a_codon_ids"]
                ce[g_i, :L] = f["e_codon_ids"]
                m5[g_i, :L] = f["m5"]
                m3[g_i, :L] = f["m3"]
                mask[g_i, :L] = True
                reps = d_map[tid]
                for r_row in reps:
                    if float(r_row.sum()) > 0.0:
                        padded = np.zeros(L_max, dtype=np.float32)
                        padded[:L] = r_row
                        rows_y.append(padded)
                        row_gene_idx.append(g_i)
            if not rows_y:
                continue
            y_mat = np.stack(rows_y, axis=0)
            g_idx_arr = np.asarray(row_gene_idx, dtype=np.int64)
            row_lens = np.asarray([lens[g_i] for g_i in row_gene_idx], dtype=np.float32)
            s_vec = y_mat.sum(axis=1) / np.maximum(row_lens, 1.0)
            total_pos += float(len(rows_y))
            buckets.append({
                "cp": torch.as_tensor(cp, device=device, dtype=torch.long),
                "ca": torch.as_tensor(ca, device=device, dtype=torch.long),
                "ce": torch.as_tensor(ce, device=device, dtype=torch.long),
                "m5": torch.as_tensor(m5, device=device, dtype=torch.long),
                "m3": torch.as_tensor(m3, device=device, dtype=torch.long),
                "mask": torch.as_tensor(mask, device=device, dtype=torch.bool),
                "g_idx": torch.as_tensor(g_idx_arr, device=device, dtype=torch.long),
                "y": torch.as_tensor(y_mat, device=device, dtype=torch.float32),
                "log_s": torch.as_tensor(np.log(np.maximum(s_vec, 1e-12))[:, None], device=device, dtype=torch.float32),
                "inv_len": torch.as_tensor((1.0 / np.maximum(row_lens, 1.0))[:, None], device=device, dtype=torch.float32),
                "n_pos": float(len(rows_y)),
            })

        glm = _SingleLibraryChorosGLM(init_alpha=0.10).to(device)
        n_steps = max(int(adam_steps), 2 * len(buckets))
        opt = torch.optim.Adam(glm.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_steps, 1), eta_min=lr * 0.02)
        order: list[int] = []
        for _ in range(n_steps):
            if not order:
                order = rng.permutation(len(buckets)).tolist()
            bk = buckets[order.pop()]
            opt.zero_grad(set_to_none=True)
            bp, ba, be, t5, t3, log_alpha = glm.centered_tables()
            scores = bp[bk["cp"]] + ba[bk["ca"]] + be[bk["ce"]] + t5[bk["m5"]] + t3[bk["m3"]]
            log_p = torch.where(bk["mask"], scores - masked_logmeanexp(scores, bk["mask"]), 0.0)
            row_mask = bk["mask"].index_select(0, bk["g_idx"])
            log_mu = bk["log_s"] + log_p.index_select(0, bk["g_idx"])
            nll = _fast_nb2_nll_up_to_y_const(bk["y"], log_mu, log_alpha)
            tok_term = torch.where(row_mask, nll * bk["inv_len"], 0.0).sum() / bk["n_pos"]
            reg = 0.5 * float(ridge_lambda) * (
                bp.square().sum() + ba[:64].square().sum() + be[:64].square().sum()
                + t5[:64].square().sum() + t3[:64].square().sum()
            )
            loss = tok_term + reg
            require_finite(loss, f"HEK Choros loss lib={d}")
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            bp, ba, be, t5, t3, log_alpha = glm.centered_tables()
            tok_sum = 0.0
            for bk in buckets:
                scores = bp[bk["cp"]] + ba[bk["ca"]] + be[bk["ce"]] + t5[bk["m5"]] + t3[bk["m3"]]
                log_p = torch.where(bk["mask"], scores - masked_logmeanexp(scores, bk["mask"]), 0.0)
                row_mask = bk["mask"].index_select(0, bk["g_idx"])
                log_mu = bk["log_s"] + log_p.index_select(0, bk["g_idx"])
                nll = _fast_nb2_nll_up_to_y_const(bk["y"], log_mu, log_alpha)
                tok_sum += float(torch.where(row_mask, nll * bk["inv_len"], 0.0).sum().item())
            losses_out.append(tok_sum / max(total_pos, 1.0))
            beta_p_all[d] = bp.detach().cpu().numpy().astype(np.float64)
            beta_a_all[d] = ba.detach().cpu().numpy().astype(np.float64)
            beta_e_all[d] = be.detach().cpu().numpy().astype(np.float64)
            theta_5_all[d] = t5.detach().cpu().numpy().astype(np.float64)
            theta_3_all[d] = t3.detach().cpu().numpy().astype(np.float64)
            alpha_all[d] = float(log_alpha.exp().item())

    return HEKChorosFit(
        beta_p=beta_p_all,
        beta_a=beta_a_all,
        beta_e=beta_e_all,
        theta_5=theta_5_all,
        theta_3=theta_3_all,
        alpha=alpha_all,
        losses=losses_out,
        elapsed_sec=time.perf_counter() - t0,
    )


def predict_hek293_choros_for_gene(
    feats: Mapping[str, np.ndarray],
    fit: HEKChorosFit,
    qc_weights: np.ndarray,
    y_dl: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Predict Choros Scope A (`choros_epa_seq`) and Scope B (`choros_avg`, `choros_eb`) for one gene."""
    w = np.asarray(qc_weights, dtype=np.float64)
    w = w / w.sum()
    cp, ca, ce = feats["codon_ids"], feats["a_codon_ids"], feats["e_codon_ids"]
    m5, m3 = feats["m5"], feats["m3"]

    log_epa = fit.beta_p[:, cp] + fit.beta_a[:, ca] + fit.beta_e[:, ce]
    epa_shapes = np.stack([mean_one(np.exp(np.clip(row, -15.0, 15.0))) for row in log_epa], axis=0)
    epa_seq = mean_one(w @ epa_shapes)
    out = {"choros_epa_seq": epa_seq.astype(np.float32)}

    if y_dl is not None:
        y = np.asarray(y_dl, dtype=np.float64)
        bias_dl = np.exp(np.clip(fit.theta_5[:, m5] + fit.theta_3[:, m3], -15.0, 15.0))
        orig_means = y.mean(axis=1, keepdims=True)
        unnorm = y / np.maximum(bias_dl, 1e-12)
        unnorm_means = unnorm.mean(axis=1, keepdims=True)
        corr_dl = np.where(
            (orig_means > 0.0) & (unnorm_means > 1e-20),
            orig_means * (unnorm / np.maximum(unnorm_means, 1e-20)),
            0.0,
        )
        out["choros_avg"] = mean_one(corr_dl.mean(axis=0)).astype(np.float32)
        L_tilde_ch, gamma_tilde_ch, _ = reanchor_power_gauge(epa_seq, bias_dl, w, tau=2.0)
        eb = solve_scope_b_nb2_map(
            L_tilde_ch,
            gamma_tilde_ch,
            y,
            weights=None,
            alpha=0.10,
            lam=2.0,
            n_steps=4,
        )
        out["choros_eb"] = eb.astype(np.float32)
    return out


@dataclass
class HEKCodonComBatFit:
    beta_shared: np.ndarray   # (64,)
    delta_beta: np.ndarray    # (D, 64)
    alpha: np.ndarray         # (D,)
    final_loss: float
    elapsed_sec: float

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            beta_shared=self.beta_shared,
            delta_beta=self.delta_beta,
            alpha=self.alpha,
            final_loss=np.asarray([self.final_loss], dtype=np.float64),
            elapsed_sec=np.asarray([self.elapsed_sec], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "HEKCodonComBatFit":
        z = np.load(path, allow_pickle=False)
        return cls(
            beta_shared=z["beta_shared"],
            delta_beta=z["delta_beta"],
            alpha=z["alpha"],
            final_loss=float(z["final_loss"][0]),
            elapsed_sec=float(z["elapsed_sec"][0]),
        )


def fit_hek293_codon_combat_glm(
    bundle: HEK293PanelBundle,
    *,
    device: torch.device,
    ridge_lambda: float = 1.0e-4,
    adam_steps: int = 200,
    lr: float = 0.08,
    seed: int = 42,
) -> HEKCodonComBatFit:
    """Fit joint 64-codon multiplicative batch NB2 GLM across all D HEK293 panel libraries."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    D = len(bundle.datasets)
    train_tids = sorted(
        bundle.folds["train"],
        key=lambda t: len(bundle.features_by_tid[t]["codon_ids"]),
    )
    n_buckets = max(1, min(60, len(train_tids) // 20))
    edges = np.linspace(0, len(train_tids), n_buckets + 1, dtype=int)

    buckets: list[dict[str, Any]] = []
    for b_i in range(n_buckets):
        sub = train_tids[edges[b_i]:edges[b_i + 1]]
        if not sub:
            continue
        lens = [len(bundle.features_by_tid[t]["codon_ids"]) for t in sub]
        L_max = max(lens)
        B = len(sub)
        cp = np.zeros((B, L_max), dtype=np.int64)
        mask = np.zeros((B, L_max), dtype=bool)
        # Fit against replica-mean count profiles per (d, g) weighted equally across represented libraries
        y_db = np.zeros((D, B, L_max), dtype=np.float32)
        s_db = np.zeros((D, B), dtype=np.float32)
        for g_i, tid in enumerate(sub):
            L = lens[g_i]
            cp[g_i, :L] = bundle.features_by_tid[tid]["codon_ids"]
            mask[g_i, :L] = True
            for d in range(D):
                reps = bundle.replica_counts[d].get(tid)
                if reps is not None:
                    m_prof = reps.mean(axis=0)
                    ms = float(m_prof.sum()) / float(L)
                    if ms > 0.0:
                        y_db[d, g_i, :L] = m_prof
                        s_db[d, g_i] = ms
        pos_db = s_db > 0.0
        if not np.any(pos_db):
            continue
        y_t = torch.as_tensor(y_db, device=device, dtype=torch.float32)
        s_t = torch.as_tensor(s_db, device=device, dtype=torch.float32)
        pos_t = torch.as_tensor(pos_db, device=device, dtype=torch.bool)
        mask_t = torch.as_tensor(mask, device=device, dtype=torch.bool)
        inv_len_t = torch.as_tensor([1.0 / float(L) for L in lens], device=device, dtype=torch.float32)[None, :, None]
        bk_npos = pos_t.sum(dim=1).float().clamp_min(1.0)
        buckets.append({
            "cp": torch.as_tensor(cp, device=device, dtype=torch.long),
            "mask": mask_t,
            "y": y_t,
            "log_s": s_t.clamp_min(1e-12).log()[:, :, None],
            "pos_mask": pos_t[:, :, None] & mask_t[None, :, :],
            "inv_len": inv_len_t,
            "inv_bk_npos_d": 1.0 / (bk_npos * float(D)),
        })

    glm = _CodonComBatGLM(D, bundle.train_qc_weights, init_alpha=0.10).to(device)
    n_steps = max(int(adam_steps), 2 * len(buckets))
    opt = torch.optim.Adam(glm.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_steps, 1), eta_min=lr * 0.02)
    order: list[int] = []

    for _ in range(n_steps):
        if not order:
            order = rng.permutation(len(buckets)).tolist()
        gbk = buckets[order.pop()]
        opt.zero_grad(set_to_none=True)
        b_sh, delta, log_alpha = glm.constrained_params()
        cp = gbk["cp"]
        mask_d = gbk["mask"][None, :, :].expand(D, -1, -1)
        scores = b_sh[cp][None, :, :] + delta[:, cp]
        log_p = torch.where(mask_d, scores - masked_logmeanexp(scores, mask_d), 0.0)
        log_mu = gbk["log_s"] + log_p
        nll = _fast_nb2_nll_up_to_y_const(gbk["y"], log_mu, log_alpha[:, None, None])
        per_d = torch.where(gbk["pos_mask"], nll * gbk["inv_len"], 0.0).sum(dim=(1, 2))
        total_nll = (per_d * gbk["inv_bk_npos_d"]).sum()
        reg = 0.5 * float(ridge_lambda) * (b_sh.square().sum() + delta.square().mean(dim=0).sum())
        loss = total_nll + reg
        require_finite(loss, "HEK Codon-ComBat loss")
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        b_sh, delta, log_alpha = glm.constrained_params()
        loss_sum = 0.0
        for gbk in buckets:
            cp = gbk["cp"]
            mask_d = gbk["mask"][None, :, :].expand(D, -1, -1)
            scores = b_sh[cp][None, :, :] + delta[:, cp]
            log_p = torch.where(mask_d, scores - masked_logmeanexp(scores, mask_d), 0.0)
            log_mu = gbk["log_s"] + log_p
            nll = _fast_nb2_nll_up_to_y_const(gbk["y"], log_mu, log_alpha[:, None, None])
            per_d = torch.where(gbk["pos_mask"], nll * gbk["inv_len"], 0.0).sum(dim=(1, 2))
            loss_sum += float((per_d * gbk["inv_bk_npos_d"]).sum().item())
        final_loss = loss_sum / max(len(buckets), 1)
        return HEKCodonComBatFit(
            beta_shared=b_sh.detach().cpu().numpy().astype(np.float64),
            delta_beta=delta.detach().cpu().numpy().astype(np.float64),
            alpha=log_alpha.exp().detach().cpu().numpy().astype(np.float64),
            final_loss=final_loss,
            elapsed_sec=time.perf_counter() - t0,
        )


def predict_hek293_codon_combat_for_gene(
    feats: Mapping[str, np.ndarray],
    fit: HEKCodonComBatFit,
    qc_weights: np.ndarray,
    y_dl: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Predict Codon-ComBat Scope A (`codon_combat_seq`) and Scope B (`codon_combat_avg`, `codon_combat_eb`)."""
    w = np.asarray(qc_weights, dtype=np.float64)
    w = w / w.sum()
    cp = feats["codon_ids"]
    seq_prior = mean_one(np.exp(np.clip(fit.beta_shared[cp], -15.0, 15.0)))
    out = {"codon_combat_seq": seq_prior.astype(np.float32)}

    if y_dl is not None:
        y = np.asarray(y_dl, dtype=np.float64)
        batch_factors = np.exp(np.clip(fit.delta_beta[:, cp], -15.0, 15.0))
        orig_means = y.mean(axis=1, keepdims=True)
        unnorm = y / np.maximum(batch_factors, 1e-12)
        unnorm_means = unnorm.mean(axis=1, keepdims=True)
        corr_dl = np.where(
            (orig_means > 0.0) & (unnorm_means > 1e-20),
            orig_means * (unnorm / np.maximum(unnorm_means, 1e-20)),
            0.0,
        )
        out["codon_combat_avg"] = mean_one(corr_dl.mean(axis=0)).astype(np.float32)
        L_tilde_cb, gamma_tilde_cb, _ = reanchor_power_gauge(seq_prior, batch_factors, w, tau=2.0)
        eb = solve_scope_b_nb2_map(
            L_tilde_cb,
            gamma_tilde_cb,
            y,
            weights=None,
            alpha=0.10,
            lam=2.0,
            n_steps=4,
        )
        out["codon_combat_eb"] = eb.astype(np.float32)
    return out
