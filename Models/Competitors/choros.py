"""Choros (Mok et al., bioRxiv 2023, doi:10.1101/2023.02.21.529452) baseline suite.

Implements:
1. Tier 1 Parametric Choros NB2 GLM per library (`fit_choros_glm`):
   Models per-codon RPF counts via E/P/A-site codon occupancy parameters plus
   5' and 3' footprint-end 3-mer ligation/nuclease bias parameters under the
   canonical 30-nt Ribo-seq offset [u=12, v=15], with library-specific NB2
   dispersion alpha_d. Vectorized over flat ragged transcript arrays on GPU/CPU.
   Produces four test-set readouts:
     - `choros_epa_seq`      (Scope A: sequence-only E/P/A occupancy ensemble)
     - `choros_pool_equal`   (Scope B: equal-weight debiased count pooling)
     - `choros_pool_expnorm` (Scope B: exposure-normalized debiased count pooling)
     - `choros_eb`           (Scope B: Choros + Empirical-Bayes NB2-MAP unmixing)

2. Tier 1+ Two-Stage `Choros -> Sequence BiGRU` (`train_and_predict_choros_to_bigru`):
   Debiases training and validation counts using the fitted Choros end-motif bias
   factors and trains the exact RiboUnmix v2 biological 2-layer BiGRU encoder
   (`SharedProfileModel`, 97-dim input, hidden_size=256) under cross-replica NB2 NLL
   to produce a context-aware Scope A sequence predictor (`choros_to_bigru`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from Models.Competitors.common import (
    CellDatasetBundle,
    atomic_torch_save,
    maybe_resume_training_state,
)
from Models.RiboUnmix.SharedProfileModel import SharedProfileModel
from Models.utils.stable_numerics import (
    clip_grad_norm_stable,
    masked_logmeanexp,
    masked_mean,
    nb2_nll_from_log_mean,
    require_finite,
)
from Utils.ribounmix_postprocessing import (
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)


def _ragged_logmeanexp(
    scores: torch.Tensor,
    seg_ids: torch.Tensor,
    seg_lengths: torch.Tensor,
) -> torch.Tensor:
    """Exact per-segment log(mean(exp(scores))) on a flat 1D token vector."""
    num_segs = int(seg_lengths.numel())
    s_max = torch.full((num_segs,), -torch.inf, device=scores.device, dtype=scores.dtype)
    s_max.scatter_reduce_(0, seg_ids, scores.detach(), reduce="amax", include_self=False)
    s_max = torch.where(torch.isfinite(s_max), s_max, torch.zeros_like(s_max))
    exp_shifted = torch.exp(scores - s_max[seg_ids])
    sum_exp = torch.zeros(num_segs, device=scores.device, dtype=scores.dtype)
    sum_exp.scatter_add_(0, seg_ids, exp_shifted)
    return s_max + torch.log(sum_exp.clamp_min(1e-30) / seg_lengths)


def build_length_buckets_for_glm(
    bundle: CellDatasetBundle,
    train_tids: list[str],
    device: torch.device,
    *,
    num_buckets: int = 12,
) -> list[dict[str, Any]]:
    """Pack length-sorted training genes into contiguous 2D buckets (~8% padding, zero CUDA atomics)."""
    tids_sorted = sorted(train_tids, key=lambda t: len(bundle.features_by_tid[t]["codon_ids"]))
    n_total = len(tids_sorted)
    n_b = max(1, min(int(num_buckets), n_total))
    edges = np.linspace(0, n_total, n_b + 1, dtype=int)
    D = len(bundle.datasets)
    buckets: list[dict[str, Any]] = []

    for b_idx in range(n_b):
        sub_tids = tids_sorted[edges[b_idx]:edges[b_idx + 1]]
        if not sub_tids:
            continue
        B = len(sub_tids)
        lens = [len(bundle.features_by_tid[t]["codon_ids"]) for t in sub_tids]
        L_max = max(lens)

        cp = np.zeros((B, L_max), dtype=np.int64)
        ca = np.full((B, L_max), 64, dtype=np.int64)
        ce = np.full((B, L_max), 64, dtype=np.int64)
        m5 = np.full((B, L_max), 64, dtype=np.int64)
        m3 = np.full((B, L_max), 64, dtype=np.int64)
        mask = np.zeros((B, L_max), dtype=bool)
        # Keep counts per library on host float32 and move per library on demand so 16-lib VRAM stays <250MB
        y_host = np.zeros((D, B, 2, L_max), dtype=np.float32)
        s_host = np.zeros((D, B, 2), dtype=np.float32)

        for i, tid in enumerate(sub_tids):
            f = bundle.features_by_tid[tid]
            L = lens[i]
            cp[i, :L] = f["codon_ids"]
            ca[i, :L] = f["a_codon_ids"]
            ce[i, :L] = f["e_codon_ids"]
            m5[i, :L] = f["m5"]
            m3[i, :L] = f["m3"]
            mask[i, :L] = True
            cnt = bundle.counts_by_tid[tid]  # (D, 2, L)
            y_host[:, i, :, :L] = cnt
            s_host[:, i, :] = cnt.mean(axis=2)

        buckets.append({
            "B": B,
            "inv_len": torch.as_tensor([1.0 / float(L) for L in lens], device=device, dtype=torch.float32)[:, None],
            "cp": torch.as_tensor(cp, device=device, dtype=torch.long),
            "ca": torch.as_tensor(ca, device=device, dtype=torch.long),
            "ce": torch.as_tensor(ce, device=device, dtype=torch.long),
            "m5": torch.as_tensor(m5, device=device, dtype=torch.long),
            "m3": torch.as_tensor(m3, device=device, dtype=torch.long),
            "mask": torch.as_tensor(mask, device=device, dtype=torch.bool),
            "y_host": y_host,
            "s_host": s_host,
        })
    return buckets


def _fast_nb2_nll_up_to_y_const(
    y: torch.Tensor,
    log_mu: torch.Tensor,
    log_alpha: torch.Tensor,
) -> torch.Tensor:
    """Exact NB2 NLL omitting only parameter-independent ``lgamma(y + 1)`` for fast GLM optimization."""
    r = (-log_alpha).exp()
    z = log_mu + log_alpha
    return torch.lgamma(r) - torch.lgamma(y + r) + r * torch.nn.functional.softplus(z) + y * torch.nn.functional.softplus(-z)


class _SingleLibraryChorosGLM(nn.Module):
    """Per-library Choros NB2 regression model."""

    def __init__(self, init_alpha: float = 0.10):
        super().__init__()
        self.beta_p = nn.Parameter(torch.zeros(64, dtype=torch.float32))
        self.beta_a = nn.Parameter(torch.zeros(64, dtype=torch.float32))
        self.beta_e = nn.Parameter(torch.zeros(64, dtype=torch.float32))
        self.theta_5 = nn.Parameter(torch.zeros(64, dtype=torch.float32))
        self.theta_3 = nn.Parameter(torch.zeros(64, dtype=torch.float32))
        self.raw_log_alpha = nn.Parameter(
            torch.tensor(math.log(max(float(init_alpha), 1e-4)), dtype=torch.float32)
        )

    def centered_tables(self) -> tuple[torch.Tensor, ...]:
        zero = self.beta_p.new_zeros(1)
        bp = self.beta_p - self.beta_p.mean()
        ba = torch.cat([self.beta_a - self.beta_a.mean(), zero], dim=0)
        be = torch.cat([self.beta_e - self.beta_e.mean(), zero], dim=0)
        t5 = torch.cat([self.theta_5 - self.theta_5.mean(), zero], dim=0)
        t3 = torch.cat([self.theta_3 - self.theta_3.mean(), zero], dim=0)
        log_alpha = self.raw_log_alpha.clamp(-5.0, 1.5)
        return bp, ba, be, t5, t3, log_alpha


@dataclass
class ChorosFitResult:
    beta_p: np.ndarray      # (D, 64) float64
    beta_a: np.ndarray      # (D, 65) float64 (index 64 == 0)
    beta_e: np.ndarray      # (D, 65) float64 (index 64 == 0)
    theta_5: np.ndarray     # (D, 65) float64 (index 64 == 0)
    theta_3: np.ndarray     # (D, 65) float64 (index 64 == 0)
    alpha: np.ndarray       # (D,) float64
    train_losses: list[float]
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
            train_losses=np.asarray(self.train_losses, dtype=np.float64),
            elapsed_sec=np.asarray([self.elapsed_sec], dtype=np.float64),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "ChorosFitResult":
        z = np.load(path)
        return cls(
            beta_p=z["beta_p"],
            beta_a=z["beta_a"],
            beta_e=z["beta_e"],
            theta_5=z["theta_5"],
            theta_3=z["theta_3"],
            alpha=z["alpha"],
            train_losses=z["train_losses"].tolist(),
            elapsed_sec=float(z["elapsed_sec"][0]),
        )


def fit_choros_glm(
    bundle: CellDatasetBundle,
    *,
    device: torch.device,
    ridge_lambda: float = 1.0e-4,
    adam_steps: int = 200,
    lbfgs_steps: int = 0,
    lr: float = 0.08,
    max_train_transcripts: int | None = None,
    seed: int = 42,
) -> ChorosFitResult:
    """Fit independent Choros NB2 GLMs for each of the D libraries on training genes."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    train_tids = list(bundle.folds["train"])
    if max_train_transcripts is not None:
        train_tids = train_tids[: int(max_train_transcripts)]

    D = len(bundle.datasets)
    n_buckets = max(1, min(60, len(train_tids) // 16))
    buckets = build_length_buckets_for_glm(bundle, train_tids, device, num_buckets=n_buckets)

    beta_p_all = np.zeros((D, 64), dtype=np.float64)
    beta_a_all = np.zeros((D, 65), dtype=np.float64)
    beta_e_all = np.zeros((D, 65), dtype=np.float64)
    theta_5_all = np.zeros((D, 65), dtype=np.float64)
    theta_3_all = np.zeros((D, 65), dtype=np.float64)
    alpha_all = np.zeros(D, dtype=np.float64)
    losses_out: list[float] = []

    n_steps = max(int(adam_steps), 2 * len(buckets))
    rng = np.random.default_rng(seed)

    for d in range(D):
        d_buckets = []
        total_pos_pairs = 0.0
        for bk in buckets:
            y_d = torch.as_tensor(bk["y_host"][d], device=device, dtype=torch.float32)  # (B, 2, L)
            s_d = torch.as_tensor(bk["s_host"][d], device=device, dtype=torch.float32)  # (B, 2)
            pos_d = s_d > 0.0
            n_bk_pos = float(int(pos_d.sum().item()))
            total_pos_pairs += n_bk_pos
            d_buckets.append({
                "y": y_d,
                "log_s": s_d.clamp_min(1e-12).log()[:, :, None],
                "pos_mask": pos_d[:, :, None] & bk["mask"][:, None, :],
                "inv_len": bk["inv_len"][:, :, None],
                "n_pos": max(n_bk_pos, 1.0),
            })
        total_pos_pairs = max(total_pos_pairs, 1.0)

        glm = _SingleLibraryChorosGLM(init_alpha=0.10).to(device)

        def bucket_loss(b_idx: int) -> torch.Tensor:
            bk = buckets[b_idx]
            dbk = d_buckets[b_idx]
            bp, ba, be, t5, t3, log_alpha = glm.centered_tables()
            mask_b = bk["mask"]
            scores = bp[bk["cp"]] + ba[bk["ca"]] + be[bk["ce"]] + t5[bk["m5"]] + t3[bk["m3"]]
            log_p = torch.where(mask_b, scores - masked_logmeanexp(scores, mask_b), 0.0)
            log_mu = dbk["log_s"] + log_p[:, None, :]
            nll = _fast_nb2_nll_up_to_y_const(dbk["y"], log_mu, log_alpha)
            tok_term = torch.where(dbk["pos_mask"], nll * dbk["inv_len"], 0.0).sum() / dbk["n_pos"]
            reg = 0.5 * float(ridge_lambda) * (
                bp.square().sum()
                + ba[:64].square().sum()
                + be[:64].square().sum()
                + t5[:64].square().sum()
                + t3[:64].square().sum()
            )
            return tok_term + reg

        def full_eval_loss() -> float:
            bp, ba, be, t5, t3, log_alpha = glm.centered_tables()
            tok_sum = 0.0
            for bk, dbk in zip(buckets, d_buckets, strict=True):
                mask_b = bk["mask"]
                scores = bp[bk["cp"]] + ba[bk["ca"]] + be[bk["ce"]] + t5[bk["m5"]] + t3[bk["m3"]]
                log_p = torch.where(mask_b, scores - masked_logmeanexp(scores, mask_b), 0.0)
                log_mu = dbk["log_s"] + log_p[:, None, :]
                nll = _fast_nb2_nll_up_to_y_const(dbk["y"], log_mu, log_alpha)
                tok_sum += float(torch.where(dbk["pos_mask"], nll * dbk["inv_len"], 0.0).sum().item())
            return tok_sum / total_pos_pairs

        opt = torch.optim.Adam(glm.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_steps, 1), eta_min=lr * 0.02)
        order: list[int] = []
        for step_i in range(n_steps):
            if not order:
                order = rng.permutation(len(buckets)).tolist()
            b_idx = order.pop()
            opt.zero_grad(set_to_none=True)
            loss = bucket_loss(b_idx)
            require_finite(loss, f"Choros Adam loss (library {d})")
            loss.backward()
            opt.step()
            sched.step()

        with torch.no_grad():
            final_loss = full_eval_loss()
            bp, ba, be, t5, t3, log_alpha = glm.centered_tables()
            beta_p_all[d] = bp.detach().cpu().numpy().astype(np.float64)
            beta_a_all[d] = ba.detach().cpu().numpy().astype(np.float64)
            beta_e_all[d] = be.detach().cpu().numpy().astype(np.float64)
            theta_5_all[d] = t5.detach().cpu().numpy().astype(np.float64)
            theta_3_all[d] = t3.detach().cpu().numpy().astype(np.float64)
            alpha_all[d] = float(log_alpha.exp().item())
            losses_out.append(final_loss)

    return ChorosFitResult(
        beta_p=beta_p_all,
        beta_a=beta_a_all,
        beta_e=beta_e_all,
        theta_5=theta_5_all,
        theta_3=theta_3_all,
        alpha=alpha_all,
        train_losses=losses_out,
        elapsed_sec=time.perf_counter() - t0,
    )


def debias_transcript_counts_choros(
    counts_drl: np.ndarray,
    feats: dict[str, np.ndarray],
    fit: ChorosFitResult,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(debiased_counts_drl, end_bias_factors_dl)`` for one transcript.

    Preserves each ``(library d, replica r)`` total count ``sum_i Y_{t,d,r,i}``
    while dividing positional relative intensities by ``exp(theta_5[m5] + theta_3[m3])``.
    """
    m5 = feats["m5"]
    m3 = feats["m3"]
    log_bias = fit.theta_5[:, m5] + fit.theta_3[:, m3]            # (D, L)
    bias_factors = np.exp(np.clip(log_bias, -15.0, 15.0))         # (D, L)
    y = np.asarray(counts_drl, dtype=np.float64)                  # (D, 2, L)
    orig_means = y.mean(axis=2, keepdims=True)                    # (D, 2, 1)
    unnorm = y / np.maximum(bias_factors[:, None, :], 1e-12)      # (D, 2, L)
    unnorm_means = unnorm.mean(axis=2, keepdims=True)             # (D, 2, 1)
    corr = np.where(
        (orig_means > 0.0) & (unnorm_means > 1e-20),
        orig_means * (unnorm / np.maximum(unnorm_means, 1e-20)),
        0.0,
    )
    return corr, bias_factors


def predict_choros_glm_readouts(
    bundle: CellDatasetBundle,
    fit: ChorosFitResult,
    *,
    split: str = "test",
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    """Compute Choros Scope A and Scope B readouts on the requested fold."""
    tids = list(bundle.folds[split])
    omega = bundle.yield_weights                                   # (D,)
    inv_exp = 1.0 / np.maximum(bundle.library_exposures, 1e-12)    # (D,)
    inv_exp = inv_exp / inv_exp.sum()

    preds: dict[str, dict[str, np.ndarray]] = {
        "choros_epa_seq": {},
        "choros_pool_equal": {},
        "choros_pool_expnorm": {},
        "choros_eb": {},
    }
    scopes = {
        "choros_epa_seq": "Scope_A_seq_only",
        "choros_pool_equal": "Scope_B_with_counts",
        "choros_pool_expnorm": "Scope_B_with_counts",
        "choros_eb": "Scope_B_with_counts",
    }

    for tid in tids:
        feats = bundle.features_by_tid[tid]
        cp, ca, ce = feats["codon_ids"], feats["a_codon_ids"], feats["e_codon_ids"]
        log_epa = fit.beta_p[:, cp] + fit.beta_a[:, ca] + fit.beta_e[:, ce]  # (D, L)
        epa_shapes = np.stack([mean_one(np.exp(np.clip(row, -15.0, 15.0))) for row in log_epa], axis=0)
        epa_seq = mean_one(omega @ epa_shapes)

        y_drl = bundle.counts_by_tid[tid]
        corr_drl, bias_dl = debias_transcript_counts_choros(y_drl, feats, fit)
        corr_dl = corr_drl.mean(axis=1)                            # (D, L)

        pool_eq = mean_one(corr_dl.mean(axis=0))
        pool_exp = mean_one(inv_exp @ corr_dl)

        # Empirical-Bayes NB2-MAP unmixing using Choros's prior and motif bias factors
        L_tilde_ch, gamma_tilde_ch, _ = reanchor_power_gauge(
            epa_seq,
            bias_dl,
            omega,
            tau=2.0,
        )
        eb_pred = solve_scope_b_nb2_map(
            L_tilde_ch,
            gamma_tilde_ch,
            y_drl,
            weights=None,
            alpha=0.10,
            lam=2.0,
            n_steps=4,
        )

        preds["choros_epa_seq"][tid] = epa_seq.astype(np.float32)
        preds["choros_pool_equal"][tid] = pool_eq.astype(np.float32)
        preds["choros_pool_expnorm"][tid] = pool_exp.astype(np.float32)
        preds["choros_eb"][tid] = eb_pred.astype(np.float32)

    return preds, scopes


# ============================================================================
# Stage 2: Two-stage Choros -> Sequence BiGRU (`choros_to_bigru`, Scope A)
# ============================================================================


class _ChorosStage2BiGRUModule(nn.Module):
    """Exact RiboUnmix v2 SharedProfileModel + sequence amplitude & dispersion heads."""

    def __init__(self):
        super().__init__()
        self.bio = SharedProfileModel({
            "input_size": 97,
            "hidden_size": 256,
            "num_layers": 2,
            "dropout": 0.0,
            "init_local_hazard_factor": 1.0,
            "init_local_hazard_weight_std": 1.0e-2,
        })
        self.amp_head = nn.Sequential(
            nn.Linear(97, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.amp_head[-1].weight)
        nn.init.zeros_(self.amp_head[-1].bias)
        self.raw_log_alpha = nn.Parameter(torch.tensor(math.log(0.10), dtype=torch.float32))

    def forward(
        self,
        seq_padded: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        total_exposure: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        packed = pack_padded_sequence(
            seq_padded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        out = self.bio(packed, mask)
        log_shape = out["log_L_bio"]                               # (B, T)
        mask_f = mask.float()
        pooled = (seq_padded.float() * mask_f[..., None]).sum(1) / mask_f.sum(1, keepdim=True).clamp_min(1.0)
        log_amp = math.log(max(float(total_exposure), 1e-8)) + self.amp_head(pooled).float()  # (B, 1)
        log_mu = torch.where(mask, log_amp + log_shape, 0.0)
        log_alpha = self.raw_log_alpha.clamp(-5.0, 1.0)
        return out["L_bio"], log_shape, log_mu, log_alpha


def _pool_debiased_pseudo_replicates(
    bundle: CellDatasetBundle,
    fit: ChorosFitResult,
    tids: list[str],
) -> dict[str, np.ndarray]:
    """Construct 2 pooled debiased pseudo-replicates ``(2, L)`` per transcript.

    Shape weights libraries inversely to sequencing exposure ``1 / E_d`` so
    mixed-depth schedules are not dominated by deep distorted libraries, while
    preserving total read count ``sum_d sum_i Y_{t,d,r,i}`` per replicate.
    When all ``E_d`` are equal, this equals ``sum_d Y^{corr}_{t,d,r}`` identically.
    """
    inv_exp = (1.0 / np.maximum(bundle.library_exposures, 1e-12))[:, None, None]  # (D, 1, 1)
    out: dict[str, np.ndarray] = {}
    for tid in tids:
        corr_drl, _ = debias_transcript_counts_choros(
            bundle.counts_by_tid[tid],
            bundle.features_by_tid[tid],
            fit,
        )
        total_means = corr_drl.sum(axis=0).mean(axis=1, keepdims=True)            # (2, 1)
        weighted = (inv_exp * corr_drl).sum(axis=0)                               # (2, L)
        w_means = weighted.mean(axis=1, keepdims=True)                            # (2, 1)
        pooled = np.where(
            (total_means > 0.0) & (w_means > 1e-20),
            total_means * (weighted / np.maximum(w_means, 1e-20)),
            0.0,
        )
        out[tid] = pooled.astype(np.float32)
    return out


def _collate_stage2_batch(
    tids: list[str],
    bundle: CellDatasetBundle,
    targets_by_tid: dict[str, np.ndarray] | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    lut = bundle.tables.codon_feature_lut
    lengths_list = [len(bundle.features_by_tid[t]["codon_ids"]) for t in tids]
    B = len(tids)
    T_max = max(lengths_list)
    seq = np.zeros((B, T_max, 97), dtype=np.float32)
    mask = np.zeros((B, T_max), dtype=bool)
    tgt = np.zeros((B, 2, T_max), dtype=np.float32) if targets_by_tid is not None else None
    for b, tid in enumerate(tids):
        cids = bundle.features_by_tid[tid]["codon_ids"]
        L = len(cids)
        seq[b, :L] = lut[cids]
        mask[b, :L] = True
        if tgt is not None and targets_by_tid is not None:
            tgt[b, :, :L] = targets_by_tid[tid]
    return (
        torch.as_tensor(seq, device=device),
        torch.as_tensor(lengths_list, dtype=torch.long),
        torch.as_tensor(mask, device=device),
        torch.as_tensor(tgt, device=device) if tgt is not None else None,
    )


def train_and_predict_choros_to_bigru(
    bundle: CellDatasetBundle,
    fit: ChorosFitResult,
    out_dir: Path,
    *,
    device: torch.device,
    batch_size: int = 32,
    max_epochs: int = 80,
    patience: int = 10,
    lr_bio: float = 5.0e-4,
    lr_rest: float = 1.0e-3,
    weight_decay: float = 1.0e-2,
    max_train_transcripts: int | None = None,
    max_val_transcripts: int | None = None,
    seed: int = 42,
    resume: bool = True,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str], dict[str, Any]]:
    """Train Stage-2 BiGRU on Choros-debiased pooled counts and predict on test genes."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_choros_to_bigru.pt"
    last_ckpt_path = out_dir / "last_choros_to_bigru.pt"
    hist_path = out_dir / "choros_to_bigru_history.json"

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_tids = list(bundle.folds["train"])
    val_tids = list(bundle.folds["validation"])
    if max_train_transcripts is not None:
        train_tids = train_tids[: int(max_train_transcripts)]
    if max_val_transcripts is not None:
        val_tids = val_tids[: int(max_val_transcripts)]

    train_targets = _pool_debiased_pseudo_replicates(bundle, fit, train_tids)
    val_targets = _pool_debiased_pseudo_replicates(bundle, fit, val_tids)
    total_exp = float(bundle.library_exposures.sum())

    model = _ChorosStage2BiGRUModule().to(device)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.bio.parameters()), "lr": lr_bio, "weight_decay": weight_decay},
            {
                "params": list(model.amp_head.parameters()) + [model.raw_log_alpha],
                "lr": lr_rest,
                "weight_decay": weight_decay,
            },
        ]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.95, patience=4, min_lr=1.0e-6
    )

    # Sort validation transcripts by length once for fast low-padding evaluation
    val_sorted = sorted(val_tids, key=lambda t: len(bundle.features_by_tid[t]["codon_ids"]))

    start_epoch, best_val, best_epoch, stale_epochs, history = maybe_resume_training_state(
        tag="Choros->BiGRU",
        best_ckpt_path=ckpt_path,
        last_ckpt_path=last_ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        rng=rng,
        device=device,
        seed=seed,
        resume=resume,
    )

    for epoch in range(start_epoch, int(max_epochs)):
        if stale_epochs >= int(patience):
            break
        ep_t0 = time.perf_counter()
        model.train()
        perm = rng.permutation(len(train_tids))
        train_loss_sum = 0.0
        n_batches = 0

        for start in range(0, len(train_tids), int(batch_size)):
            batch_ids = [train_tids[int(i)] for i in perm[start:start + int(batch_size)]]
            seq, lengths, mask, tgt = _collate_stage2_batch(batch_ids, bundle, train_targets, device)
            assert tgt is not None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, _, log_mu, log_alpha = model(seq, lengths, mask, total_exp)
                nll = nb2_nll_from_log_mean(tgt, log_mu[:, None, :], log_alpha)
                mask_3d = mask[:, None, :].expand_as(tgt)
                per_gene = masked_mean(nll.mean(dim=1), mask, keepdim=False)
                loss = per_gene.mean()
            require_finite(loss, "choros_to_bigru train loss")
            loss.backward()
            clip_grad_norm_stable(list(model.parameters()), 1.0)
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_batches += 1

        # Cross-replica NB2 validation (uses observed cross-replica mean scale when > 0,
        # falling back smoothly to predicted amplitude on empty validation genes)
        model.eval()
        val_vals: list[float] = []
        with torch.no_grad():
            for start in range(0, len(val_sorted), int(batch_size)):
                batch_ids = val_sorted[start:start + int(batch_size)]
                seq, lengths, mask, tgt = _collate_stage2_batch(batch_ids, bundle, val_targets, device)
                assert tgt is not None
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    _, log_shape, log_mu_pred, log_alpha = model(seq, lengths, mask, total_exp)
                    # Cross-replica: rep0 scale scores rep1, rep1 scale scores rep0
                    s0 = masked_mean(tgt[:, 0, :], mask, keepdim=True)
                    s1 = masked_mean(tgt[:, 1, :], mask, keepdim=True)
                    lm_for_1 = torch.where(s0 > 0.0, s0.clamp_min(1e-8).log() + log_shape, log_mu_pred)
                    lm_for_0 = torch.where(s1 > 0.0, s1.clamp_min(1e-8).log() + log_shape, log_mu_pred)
                    nll0 = masked_mean(nb2_nll_from_log_mean(tgt[:, 0, :], lm_for_0, log_alpha), mask, keepdim=False)
                    nll1 = masked_mean(nb2_nll_from_log_mean(tgt[:, 1, :], lm_for_1, log_alpha), mask, keepdim=False)
                    batch_val = 0.5 * (nll0 + nll1)
                val_vals.extend(batch_val.detach().cpu().tolist())

        val_loss = float(np.mean(val_vals))
        train_loss = train_loss_sum / max(n_batches, 1)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_crossrep_nb": val_loss})

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_epoch = epoch
            stale_epochs = 0
            atomic_torch_save(
                {
                    "state_dict": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "rng_state": rng.bit_generator.state,
                    "epoch": epoch,
                    "val_loss": best_val,
                    "history": history,
                },
                ckpt_path,
            )
        else:
            stale_epochs += 1

        atomic_torch_save(
            {
                "state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "rng_state": rng.bit_generator.state,
                "epoch": epoch,
                "best_val": best_val,
                "best_epoch": best_epoch,
                "stale_epochs": stale_epochs,
                "history": history,
            },
            last_ckpt_path,
        )
        hist_path.write_text(
            json.dumps(
                {
                    "meta": {"best_epoch": best_epoch, "best_val_crossrep_nb": best_val, "epochs_ran": len(history)},
                    "history": history,
                },
                indent=2,
            )
        )
        print(
            f"[Choros->BiGRU ep {epoch:03d}/{int(max_epochs):03d}] train={train_loss:.5f} "
            f"val={val_loss:.5f} best={best_val:.5f}@{best_epoch} stale={stale_epochs}/{int(patience)} "
            f"({time.perf_counter() - ep_t0:.1f}s)",
            flush=True,
        )
        if stale_epochs >= int(patience):
            break

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    test_sorted = sorted(bundle.folds["test"], key=lambda t: len(bundle.features_by_tid[t]["codon_ids"]))
    pred_map: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(test_sorted), int(batch_size)):
            batch_ids = test_sorted[start:start + int(batch_size)]
            seq, lengths, mask, _ = _collate_stage2_batch(batch_ids, bundle, None, device)
            L_bio, _, _, _ = model(seq, lengths, mask, total_exp)
            L_np = L_bio.detach().cpu().numpy()
            for b, tid in enumerate(batch_ids):
                L_len = int(lengths[b].item())
                pred_map[tid] = mean_one(L_np[b, :L_len]).astype(np.float32)

    meta = {
        "best_epoch": best_epoch,
        "best_val_crossrep_nb": best_val,
        "epochs_ran": len(history),
        "elapsed_sec": time.perf_counter() - t0,
    }
    hist_path.write_text(json.dumps({"meta": meta, "history": history}, indent=2))
    if last_ckpt_path.is_file():
        last_ckpt_path.unlink()
    return (
        {"choros_to_bigru": pred_map},
        {"choros_to_bigru": "Scope_A_seq_only"},
        meta,
    )
