"""Codon-ComBat / NB2-BatchGLM (Zhang et al., 2020 ComBat-seq / Lopez et al., 2018
scVI codon-resolution multiplicative batch-correction analogue).

Estimates a shared 64-codon basal occupancy vector ``beta_shared[64]`` plus
library-specific 64-codon multiplicative batch offsets ``delta_beta[D, 64]``
constrained by the yield-weighted identifiability gauge
``sum_{d=1}^D omega_hat_d * delta_beta[d, c] = 0`` for every sense codon ``c``,
with library-specific NB2 dispersion ``alpha_d`` on training genes.

Produces test-set readouts:
  - `codon_combat_seq`          (Scope A: pure 64-codon shared basal profile)
  - `codon_combat_pool`         (Scope B: equal-weight batch-corrected count pool)
  - `codon_combat_pool_expnorm` (Scope B: exposure-normalized batch-corrected pool)
  - `codon_combat_eb`           (Scope B: Codon-ComBat + Empirical-Bayes NB2-MAP)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from Models.Competitors.choros import (
    _fast_nb2_nll_up_to_y_const,
    build_length_buckets_for_glm,
)
from Models.Competitors.common import CellDatasetBundle
from Models.utils.stable_numerics import masked_logmeanexp, require_finite
from Utils.ribounmix_postprocessing import (
    mean_one,
    reanchor_power_gauge,
    solve_scope_b_nb2_map,
)


class _CodonComBatGLM(nn.Module):
    def __init__(self, num_datasets: int, yield_weights: np.ndarray, init_alpha: float = 0.10):
        super().__init__()
        self.num_datasets = int(num_datasets)
        self.register_buffer(
            "omega",
            torch.as_tensor(yield_weights / yield_weights.sum(), dtype=torch.float32),
        )
        self.beta_shared = nn.Parameter(torch.zeros(64, dtype=torch.float32))
        self.delta_raw = nn.Parameter(torch.zeros((self.num_datasets, 64), dtype=torch.float32))
        self.raw_log_alpha = nn.Parameter(
            torch.full((self.num_datasets,), math.log(max(float(init_alpha), 1e-4)), dtype=torch.float32)
        )

    def constrained_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_shared = self.beta_shared - self.beta_shared.mean()
        # Center each library across the 64 codons, then enforce sum_d omega_d * delta[d, c] = 0
        d_c = self.delta_raw - self.delta_raw.mean(dim=1, keepdim=True)
        cross_mean = (self.omega[:, None] * d_c).sum(dim=0, keepdim=True)
        delta = d_c - cross_mean
        log_alpha = self.raw_log_alpha.clamp(-5.0, 1.5)
        return b_shared, delta, log_alpha


@dataclass
class CodonComBatFitResult:
    beta_shared: np.ndarray   # (64,) float64
    delta_beta: np.ndarray    # (D, 64) float64
    alpha: np.ndarray         # (D,) float64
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
    def load_npz(cls, path: Path) -> "CodonComBatFitResult":
        z = np.load(path)
        return cls(
            beta_shared=z["beta_shared"],
            delta_beta=z["delta_beta"],
            alpha=z["alpha"],
            final_loss=float(z["final_loss"][0]),
            elapsed_sec=float(z["elapsed_sec"][0]),
        )


def fit_codon_combat_glm(
    bundle: CellDatasetBundle,
    *,
    device: torch.device,
    ridge_lambda: float = 1.0e-4,
    adam_steps: int = 200,
    lbfgs_steps: int = 0,
    lr: float = 0.08,
    max_train_transcripts: int | None = None,
    seed: int = 42,
) -> CodonComBatFitResult:
    """Fit joint 64-codon multiplicative batch NB2 GLM across all D libraries."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    train_tids = list(bundle.folds["train"])
    if max_train_transcripts is not None:
        train_tids = train_tids[: int(max_train_transcripts)]

    D = len(bundle.datasets)
    n_buckets = max(1, min(60, len(train_tids) // 16))
    buckets = build_length_buckets_for_glm(bundle, train_tids, device, num_buckets=n_buckets)
    npos_per_d = np.zeros(D, dtype=np.float64)
    gpu_buckets: list[dict[str, torch.Tensor]] = []
    for bk in buckets:
        y_all = torch.as_tensor(bk["y_host"], device=device, dtype=torch.float32)  # (D, B, 2, L)
        s_all = torch.as_tensor(bk["s_host"], device=device, dtype=torch.float32)  # (D, B, 2)
        pos_all = s_all > 0.0
        bk_npos = pos_all.sum(dim=(1, 2)).float().clamp_min(1.0)
        npos_per_d += pos_all.sum(dim=(1, 2)).detach().cpu().numpy()
        gpu_buckets.append({
            "cp": bk["cp"],
            "mask": bk["mask"],
            "y": y_all,
            "log_s": s_all.clamp_min(1e-12).log()[:, :, :, None],
            "pos_mask": pos_all[:, :, :, None] & bk["mask"][None, :, None, :],
            "inv_len": bk["inv_len"][None, :, :, None],
            "inv_bk_npos_d": 1.0 / (bk_npos * float(D)),
        })
    inv_npos_d = torch.as_tensor(
        1.0 / (np.maximum(npos_per_d, 1.0) * float(D)),
        device=device,
        dtype=torch.float32,
    )

    glm = _CodonComBatGLM(D, bundle.yield_weights, init_alpha=0.10).to(device)
    n_steps = max(int(adam_steps), 2 * len(gpu_buckets))
    rng = np.random.default_rng(seed)

    def bucket_loss(b_idx: int) -> torch.Tensor:
        gbk = gpu_buckets[b_idx]
        b_sh, delta, log_alpha = glm.constrained_params()
        cp = gbk["cp"]
        mask_d = gbk["mask"][None, :, :].expand(D, -1, -1)
        scores = b_sh[cp][None, :, :] + delta[:, cp]
        log_p = torch.where(mask_d, scores - masked_logmeanexp(scores, mask_d), 0.0)
        log_mu = gbk["log_s"] + log_p[:, :, None, :]
        nll = _fast_nb2_nll_up_to_y_const(gbk["y"], log_mu, log_alpha[:, None, None, None])
        per_d = torch.where(gbk["pos_mask"], nll * gbk["inv_len"], 0.0).sum(dim=(1, 2, 3))
        total_nll = (per_d * gbk["inv_bk_npos_d"]).sum()
        reg = 0.5 * float(ridge_lambda) * (b_sh.square().sum() + delta.square().mean(dim=0).sum())
        return total_nll + reg

    def full_eval_loss() -> float:
        b_sh, delta, log_alpha = glm.constrained_params()
        per_d_sum = b_sh.new_zeros(D)
        la_view = log_alpha[:, None, None, None]
        for gbk in gpu_buckets:
            cp = gbk["cp"]
            mask_d = gbk["mask"][None, :, :].expand(D, -1, -1)
            scores = b_sh[cp][None, :, :] + delta[:, cp]
            log_p = torch.where(mask_d, scores - masked_logmeanexp(scores, mask_d), 0.0)
            log_mu = gbk["log_s"] + log_p[:, :, None, :]
            nll = _fast_nb2_nll_up_to_y_const(gbk["y"], log_mu, la_view)
            per_d_sum = per_d_sum + torch.where(gbk["pos_mask"], nll * gbk["inv_len"], 0.0).sum(dim=(1, 2, 3))
        return float((per_d_sum * inv_npos_d).sum().item())

    opt = torch.optim.Adam(glm.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_steps, 1), eta_min=lr * 0.02)
    order: list[int] = []
    for _ in range(n_steps):
        if not order:
            order = rng.permutation(len(gpu_buckets)).tolist()
        b_idx = order.pop()
        opt.zero_grad(set_to_none=True)
        loss = bucket_loss(b_idx)
        require_finite(loss, "Codon-ComBat Adam loss")
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        final_loss = full_eval_loss()
        b_sh, delta, log_alpha = glm.constrained_params()
        return CodonComBatFitResult(
            beta_shared=b_sh.detach().cpu().numpy().astype(np.float64),
            delta_beta=delta.detach().cpu().numpy().astype(np.float64),
            alpha=log_alpha.exp().detach().cpu().numpy().astype(np.float64),
            final_loss=final_loss,
            elapsed_sec=time.perf_counter() - t0,
        )


def predict_codon_combat_readouts(
    bundle: CellDatasetBundle,
    fit: CodonComBatFitResult,
    *,
    split: str = "test",
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    """Compute Scope A and Scope B Codon-ComBat readouts on the requested fold."""
    tids = list(bundle.folds[split])
    omega = bundle.yield_weights
    inv_exp = 1.0 / np.maximum(bundle.library_exposures, 1e-12)
    inv_exp = inv_exp / inv_exp.sum()

    preds: dict[str, dict[str, np.ndarray]] = {
        "codon_combat_seq": {},
        "codon_combat_pool": {},
        "codon_combat_pool_expnorm": {},
        "codon_combat_eb": {},
    }
    scopes = {
        "codon_combat_seq": "Scope_A_seq_only",
        "codon_combat_pool": "Scope_B_with_counts",
        "codon_combat_pool_expnorm": "Scope_B_with_counts",
        "codon_combat_eb": "Scope_B_with_counts",
    }

    for tid in tids:
        cp = bundle.features_by_tid[tid]["codon_ids"]
        seq_prior = mean_one(np.exp(np.clip(fit.beta_shared[cp], -15.0, 15.0)))
        batch_factors = np.exp(np.clip(fit.delta_beta[:, cp], -15.0, 15.0))  # (D, L)

        y_drl = np.asarray(bundle.counts_by_tid[tid], dtype=np.float64)     # (D, 2, L)
        orig_means = y_drl.mean(axis=2, keepdims=True)
        unnorm = y_drl / np.maximum(batch_factors[:, None, :], 1e-12)
        unnorm_means = unnorm.mean(axis=2, keepdims=True)
        corr_drl = np.where(
            (orig_means > 0.0) & (unnorm_means > 1e-20),
            orig_means * (unnorm / np.maximum(unnorm_means, 1e-20)),
            0.0,
        )
        corr_dl = corr_drl.mean(axis=1)

        pool_eq = mean_one(corr_dl.mean(axis=0))
        pool_exp = mean_one(inv_exp @ corr_dl)

        L_tilde_cb, gamma_tilde_cb, _ = reanchor_power_gauge(
            seq_prior,
            batch_factors,
            omega,
            tau=2.0,
        )
        eb_pred = solve_scope_b_nb2_map(
            L_tilde_cb,
            gamma_tilde_cb,
            y_drl,
            weights=None,
            alpha=0.10,
            lam=2.0,
            n_steps=4,
        )

        preds["codon_combat_seq"][tid] = seq_prior.astype(np.float32)
        preds["codon_combat_pool"][tid] = pool_eq.astype(np.float32)
        preds["codon_combat_pool_expnorm"][tid] = pool_exp.astype(np.float64).astype(np.float32)
        preds["codon_combat_eb"][tid] = eb_pred.astype(np.float32)

    return preds, scopes
