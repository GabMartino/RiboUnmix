"""Riboclette-Cond (Nallapareddy et al., Communications Biology 2025) baseline.

Implements Riboclette's shared basal trunk + condition-specific Delta-RPF
architecture matched to RiboUnmix v2's recurrent capacity:
  - Shared sequence trunk: 2-layer BiGRU (97 -> 256*2) -> MLP -> positional
    mean-zero log-profile ``g_tilde_theta(X_t)``.
  - Condition/library Delta-branch: 2-layer BiGRU over codon, nucleotide,
    amino-acid, positional, and dataset embeddings (71 -> 128*2) -> MLP ->
    positional mean-zero condition offset ``delta_tilde_phi(X_t, d)``,
    WITHOUT RiboUnmix's cross-dataset power-mean conservation gauge.
  - Composite condition profile: ``P_hat_{t,d} = N_t(exp(g_tilde + delta_tilde))``.
  - Trained directly on pre-normalized empirical RPF density profiles
    ``Y_tilde_{t,d} = Y_bar_{t,d} / <Y_bar_{t,d}>_t`` using Riboclette's hybrid
    Pearson-correlation + log-SmoothL1 objective over positive-count ``(t, d)`` pairs.

Exports three Scope A (pure sequence-only) test readouts:
  - `riboclette_trunk`     : ``N_t(exp(g_tilde_theta(X_t)))`` (basal trunk)
  - `riboclette_ens_equal` : ``N_t((1/D) sum_d P_hat_{t,d}(X_t))``
  - `riboclette_ens_yield` : ``N_t(sum_d omega_hat_d * P_hat_{t,d}(X_t))``
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from Models.Competitors.common import (
    CellDatasetBundle,
    atomic_torch_save,
    maybe_resume_training_state,
)
from Models.utils.gru_precision import gru_precision_context
from Models.utils.stable_numerics import (
    clip_grad_norm_stable,
    masked_logmeanexp,
    masked_mean,
    require_finite,
    standardized_profile,
)
from Utils.ribounmix_postprocessing import mean_one


def _build_position_features(lengths: list[int], max_len: int) -> np.ndarray:
    """Match RiboUnmix DatasetBiasSubmodel's 3 positional features:
    [rel_pos, exp(-pos/5), exp(-(L-1-pos)/5)].
    """
    B = len(lengths)
    out = np.zeros((B, max_len, 3), dtype=np.float32)
    idx = np.arange(max_len, dtype=np.float32)
    for b, L in enumerate(lengths):
        pos = idx[:L]
        denom = max(float(L - 1), 1.0)
        out[b, :L, 0] = pos / denom
        out[b, :L, 1] = np.exp(-pos / 5.0)
        out[b, :L, 2] = np.exp(-(float(L - 1) - pos) / 5.0)
    return out


class RibocletteCondModel(nn.Module):
    """Shared basal BiGRU trunk + unconstrained condition-specific Delta BiGRU."""

    def __init__(self, num_datasets: int, codon_nt_ids: np.ndarray, codon_aa_ids: np.ndarray):
        super().__init__()
        self.num_datasets = int(num_datasets)
        self.register_buffer("codon_nt_lut", torch.as_tensor(codon_nt_ids, dtype=torch.long))
        self.register_buffer("codon_aa_lut", torch.as_tensor(codon_aa_ids, dtype=torch.long))

        # Shared basal sequence trunk (matched to RiboUnmix SharedProfileModel: 97 -> 2x256 BiGRU)
        self.trunk_gru = nn.GRU(
            input_size=97,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.trunk_head = nn.Sequential(
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Linear(512, 1),
        )
        nn.init.normal_(self.trunk_head[-1].weight, mean=0.0, std=1.0e-2)
        nn.init.zeros_(self.trunk_head[-1].bias)

        # Condition-specific Delta branch (matched to RiboUnmix DatasetBiasSubmodel: 2x128 BiGRU)
        self.codon_emb = nn.Embedding(64, 16)
        self.nt_emb = nn.Embedding(4, 4)
        self.aa_emb = nn.Embedding(21, 8)
        self.dataset_emb = nn.Embedding(self.num_datasets, 32)
        cond_in_dim = 16 + 3 * 4 + 8 + 3 + 32  # 71

        self.delta_gru = nn.GRU(
            input_size=cond_in_dim,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.delta_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)

    def encode_trunk(
        self,
        seq_padded: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return positional mean-zero basal log-profile ``g_tilde`` of shape ``(B, T)``."""
        packed = pack_padded_sequence(
            seq_padded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        with gru_precision_context(self.trunk_gru, packed) as rec_in:
            out_packed, _ = self.trunk_gru(rec_in)
        out, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=mask.shape[1])
        raw = self.trunk_head(out).squeeze(-1).float()
        centered = torch.where(mask, raw - masked_mean(raw, mask), 0.0)
        return centered

    def encode_delta_all_datasets(
        self,
        codon_ids: torch.Tensor,
        pos_feats: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        *,
        max_cond_rows: int = 128,
    ) -> torch.Tensor:
        """Return unconstrained positional mean-zero ``delta_tilde`` of shape ``(B, D, T)``."""
        B, T = codon_ids.shape
        D = self.num_datasets
        c_emb = self.codon_emb(codon_ids)                                  # (B, T, 16)
        nt_ids = self.codon_nt_lut[codon_ids]                              # (B, T, 3)
        nt_emb = self.nt_emb(nt_ids).reshape(B, T, 12)                     # (B, T, 12)
        aa_emb = self.aa_emb(self.codon_aa_lut[codon_ids])                 # (B, T, 8)
        seq_cond = torch.cat([c_emb, nt_emb, aa_emb, pos_feats], dim=-1)   # (B, T, 39)

        # Expand across D datasets and run in memory-bounded chunks of <= max_cond_rows
        total_rows = B * D
        delta_out = seq_cond.new_zeros((total_rows, T), dtype=torch.float32)
        d_all = torch.arange(D, device=codon_ids.device, dtype=torch.long).repeat(B)
        b_idx_all = torch.arange(B, device=codon_ids.device, dtype=torch.long).repeat_interleave(D)

        for start in range(0, total_rows, int(max_cond_rows)):
            end = min(start + int(max_cond_rows), total_rows)
            b_sub = b_idx_all[start:end]
            d_sub = d_all[start:end]
            d_vec = self.dataset_emb(d_sub)[:, None, :].expand(-1, T, -1)
            x_sub = torch.cat([seq_cond[b_sub], d_vec], dim=-1)
            len_sub = lengths[b_sub.cpu()]
            mask_sub = mask[b_sub]
            packed = pack_padded_sequence(
                x_sub,
                len_sub,
                batch_first=True,
                enforce_sorted=False,
            )
            with gru_precision_context(self.delta_gru, packed) as rec_in:
                out_packed, _ = self.delta_gru(rec_in)
            out_sub, _ = pad_packed_sequence(out_packed, batch_first=True, total_length=T)
            raw_sub = 8.0 * torch.tanh(self.delta_head(out_sub).squeeze(-1).float() / 8.0)
            delta_out[start:end] = torch.where(mask_sub, raw_sub - masked_mean(raw_sub, mask_sub), 0.0)

        return delta_out.reshape(B, D, T)

    def forward(
        self,
        seq_padded: torch.Tensor,
        codon_ids: torch.Tensor,
        pos_feats: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        g_tilde = self.encode_trunk(seq_padded, lengths, mask)                    # (B, T)
        delta_tilde = self.encode_delta_all_datasets(codon_ids, pos_feats, lengths, mask)  # (B, D, T)
        mask_bd = mask[:, None, :].expand_as(delta_tilde)
        raw_comp = torch.where(mask_bd, g_tilde[:, None, :] + delta_tilde, 0.0)
        log_P = torch.where(
            mask_bd,
            raw_comp - masked_logmeanexp(raw_comp, mask_bd),
            0.0,
        )
        P_hat = torch.where(mask_bd, log_P.exp(), 0.0)
        log_trunk = torch.where(mask, g_tilde - masked_logmeanexp(g_tilde, mask), 0.0)
        trunk_shape = torch.where(mask, log_trunk.exp(), 0.0)
        return {
            "P_hat": P_hat,                 # (B, D, T)
            "trunk_shape": trunk_shape,     # (B, T)
            "g_tilde": g_tilde,
            "delta_tilde": delta_tilde,
        }


def _riboclette_hybrid_loss(
    P_hat: torch.Tensor,
    y_norm: torch.Tensor,
    pair_valid: torch.Tensor,
    mask: torch.Tensor,
    *,
    log_eps: float = 0.05,
    smooth_l1_weight: float = 0.5,
) -> tuple[torch.Tensor, int]:
    """Riboclette hybrid (1 - PCC) + SmoothL1(log(P + eps), log(Y_tilde + eps)) loss."""
    B, D, T = P_hat.shape
    mask_flat = mask[:, None, :].expand(B, D, T).reshape(B * D, T)
    valid_flat = pair_valid.reshape(B * D)
    n_pos = int(valid_flat.sum().item())
    if n_pos == 0:
        return P_hat.sum() * 0.0, 0

    p_f = P_hat.float().reshape(B * D, T)[valid_flat]
    y_f = y_norm.float().reshape(B * D, T)[valid_flat]
    m_f = mask_flat[valid_flat]

    zp, _ = standardized_profile(p_f, m_f, eps=1.0e-8)
    zy, log_vy = standardized_profile(y_f, m_f, eps=1.0e-8)
    has_var = torch.isfinite(log_vy) & (log_vy > -25.0)
    pcc = masked_mean(zp * zy, m_f, keepdim=False).clamp(-1.0, 1.0)
    one_minus_pcc = torch.where(has_var, 1.0 - pcc, torch.zeros_like(pcc))

    sl1_tok = F.smooth_l1_loss(
        torch.log(p_f.clamp_min(0.0) + float(log_eps)),
        torch.log(y_f.clamp_min(0.0) + float(log_eps)),
        reduction="none",
        beta=0.25,
    )
    sl1 = masked_mean(sl1_tok, m_f, keepdim=False)
    pair_loss = one_minus_pcc + float(smooth_l1_weight) * sl1
    return pair_loss.mean(), n_pos


def _collate_riboclette_batch(
    tids: list[str],
    bundle: CellDatasetBundle,
    device: torch.device,
    *,
    include_targets: bool = True,
) -> dict[str, torch.Tensor]:
    lut = bundle.tables.codon_feature_lut
    D = len(bundle.datasets)
    lengths_list = [len(bundle.features_by_tid[t]["codon_ids"]) for t in tids]
    B = len(tids)
    T_max = max(lengths_list)

    seq = np.zeros((B, T_max, 97), dtype=np.float32)
    cids = np.zeros((B, T_max), dtype=np.int64)
    mask = np.zeros((B, T_max), dtype=bool)
    pos = _build_position_features(lengths_list, T_max)

    y_norm = np.zeros((B, D, T_max), dtype=np.float32) if include_targets else None
    pair_valid = np.zeros((B, D), dtype=bool) if include_targets else None

    for b, tid in enumerate(tids):
        cp = bundle.features_by_tid[tid]["codon_ids"]
        L = len(cp)
        cids[b, :L] = cp
        seq[b, :L] = lut[cp]
        mask[b, :L] = True
        if include_targets and y_norm is not None and pair_valid is not None:
            y_bar = bundle.counts_by_tid[tid].mean(axis=1)     # (D, L)
            means = y_bar.mean(axis=1, keepdims=True)          # (D, 1)
            pos_d = means[:, 0] > 0.0
            pair_valid[b] = pos_d
            y_norm[b, pos_d, :L] = y_bar[pos_d] / np.maximum(means[pos_d], 1e-12)

    out: dict[str, torch.Tensor] = {
        "seq": torch.as_tensor(seq, device=device),
        "cids": torch.as_tensor(cids, device=device, dtype=torch.long),
        "pos": torch.as_tensor(pos, device=device),
        "lengths": torch.as_tensor(lengths_list, dtype=torch.long),
        "mask": torch.as_tensor(mask, device=device),
    }
    if include_targets and y_norm is not None and pair_valid is not None:
        out["y_norm"] = torch.as_tensor(y_norm, device=device)
        out["pair_valid"] = torch.as_tensor(pair_valid, device=device)
    return out


def train_and_predict_riboclette_cond(
    bundle: CellDatasetBundle,
    out_dir: Path,
    *,
    device: torch.device,
    batch_size: int = 32,
    max_epochs: int = 80,
    patience: int = 10,
    lr_trunk: float = 5.0e-4,
    lr_delta: float = 1.0e-3,
    weight_decay: float = 1.0e-2,
    max_train_transcripts: int | None = None,
    max_val_transcripts: int | None = None,
    seed: int = 42,
    resume: bool = True,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str], dict[str, Any]]:
    """Train Riboclette-Cond and export its three Scope A sequence readouts on test genes."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_riboclette_cond.pt"
    last_ckpt_path = out_dir / "last_riboclette_cond.pt"
    hist_path = out_dir / "riboclette_cond_history.json"

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_tids = list(bundle.folds["train"])
    val_tids = list(bundle.folds["validation"])
    if max_train_transcripts is not None:
        train_tids = train_tids[: int(max_train_transcripts)]
    if max_val_transcripts is not None:
        val_tids = val_tids[: int(max_val_transcripts)]

    D = len(bundle.datasets)
    model = RibocletteCondModel(
        D,
        bundle.tables.codon_nt_ids,
        bundle.tables.codon_aa_ids,
    ).to(device)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    trunk_params = list(model.trunk_gru.parameters()) + list(model.trunk_head.parameters())
    trunk_ids = {id(p) for p in trunk_params}
    delta_params = [p for p in model.parameters() if id(p) not in trunk_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": lr_trunk, "weight_decay": weight_decay},
            {"params": delta_params, "lr": lr_delta, "weight_decay": weight_decay},
        ]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.95, patience=4, min_lr=1.0e-6
    )

    # Microbatch transcripts when D > 8 so peak VRAM stays tiny while logical batch stays 32
    micro_bs = 16 if D > 8 and batch_size > 16 else int(batch_size)
    val_sorted = sorted(val_tids, key=lambda t: len(bundle.features_by_tid[t]["codon_ids"]))

    start_epoch, best_val, best_epoch, stale_epochs, history = maybe_resume_training_state(
        tag="Riboclette",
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
        n_steps = 0

        for start in range(0, len(train_tids), int(batch_size)):
            logical_ids = [train_tids[int(i)] for i in perm[start:start + int(batch_size)]]
            optimizer.zero_grad(set_to_none=True)
            chunks = [logical_ids[j:j + micro_bs] for j in range(0, len(logical_ids), micro_bs)]
            step_val = 0.0
            for ch in chunks:
                weight = len(ch) / float(len(logical_ids))
                batch = _collate_riboclette_batch(ch, bundle, device, include_targets=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    out = model(batch["seq"], batch["cids"], batch["pos"], batch["lengths"], batch["mask"])
                    loss_c, _ = _riboclette_hybrid_loss(
                        out["P_hat"],
                        batch["y_norm"],
                        batch["pair_valid"],
                        batch["mask"],
                    )
                    scaled = loss_c * weight
                require_finite(scaled, "Riboclette train loss")
                scaled.backward()
                step_val += float(scaled.item())
            clip_grad_norm_stable(list(model.parameters()), 1.0)
            optimizer.step()
            train_loss_sum += step_val
            n_steps += 1

        model.eval()
        val_pair_sum = 0.0
        val_pair_cnt = 0
        with torch.no_grad():
            for start in range(0, len(val_sorted), micro_bs):
                ch = val_sorted[start:start + micro_bs]
                batch = _collate_riboclette_batch(ch, bundle, device, include_targets=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    out = model(batch["seq"], batch["cids"], batch["pos"], batch["lengths"], batch["mask"])
                    loss_c, n_pos = _riboclette_hybrid_loss(
                        out["P_hat"],
                        batch["y_norm"],
                        batch["pair_valid"],
                        batch["mask"],
                    )
                if n_pos > 0:
                    val_pair_sum += float(loss_c.item()) * n_pos
                    val_pair_cnt += n_pos

        val_loss = val_pair_sum / max(val_pair_cnt, 1)
        train_loss = train_loss_sum / max(n_steps, 1)
        scheduler.step(val_loss)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_hybrid_loss": val_loss})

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
                    "meta": {"best_epoch": best_epoch, "best_val_hybrid_loss": best_val, "epochs_ran": len(history)},
                    "history": history,
                },
                indent=2,
            )
        )
        print(
            f"[Riboclette ep {epoch:03d}/{int(max_epochs):03d}] train={train_loss:.5f} "
            f"val={val_loss:.5f} best={best_val:.5f}@{best_epoch} stale={stale_epochs}/{int(patience)} "
            f"({time.perf_counter() - ep_t0:.1f}s)",
            flush=True,
        )
        if stale_epochs >= int(patience):
            break

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    omega = bundle.yield_weights  # (D,)
    preds: dict[str, dict[str, np.ndarray]] = {
        "riboclette_trunk": {},
        "riboclette_ens_equal": {},
        "riboclette_ens_yield": {},
    }
    scopes = {
        "riboclette_trunk": "Scope_A_seq_only",
        "riboclette_ens_equal": "Scope_A_seq_only",
        "riboclette_ens_yield": "Scope_A_seq_only",
    }

    test_sorted = sorted(bundle.folds["test"], key=lambda t: len(bundle.features_by_tid[t]["codon_ids"]))
    with torch.no_grad():
        for start in range(0, len(test_sorted), micro_bs):
            ch = test_sorted[start:start + micro_bs]
            batch = _collate_riboclette_batch(ch, bundle, device, include_targets=False)
            out = model(batch["seq"], batch["cids"], batch["pos"], batch["lengths"], batch["mask"])
            trunk_np = out["trunk_shape"].detach().cpu().numpy()
            P_np = out["P_hat"].detach().cpu().numpy()
            for b, tid in enumerate(ch):
                L = int(batch["lengths"][b].item())
                tr = mean_one(trunk_np[b, :L])
                p_dl = np.stack([mean_one(P_np[b, d, :L]) for d in range(D)], axis=0)
                preds["riboclette_trunk"][tid] = tr.astype(np.float32)
                preds["riboclette_ens_equal"][tid] = mean_one(p_dl.mean(axis=0)).astype(np.float32)
                preds["riboclette_ens_yield"][tid] = mean_one(omega @ p_dl).astype(np.float32)

    meta = {
        "best_epoch": best_epoch,
        "best_val_hybrid_loss": best_val,
        "epochs_ran": len(history),
        "elapsed_sec": time.perf_counter() - t0,
    }
    hist_path.write_text(json.dumps({"meta": meta, "history": history}, indent=2))
    if last_ckpt_path.is_file():
        last_ckpt_path.unlink()
    return preds, scopes, meta
