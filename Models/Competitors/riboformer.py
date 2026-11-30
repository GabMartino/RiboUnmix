"""Riboformer (Shao et al., Nature Communications 2024) context-aware Ribo-seq
translation & denoising baseline.

Architecture:
  - Multi-scale 1D convolutional stem (kernels 3, 7, 11; padding-masked) capturing
    local footprint & motif context + residual LayerNorm/GELU projection (`d_model=192`).
  - Dynamic sinusoidal positional encoding + 4-layer pre-norm Flash/SDPA Transformer
    encoder (`nhead=6`, `dim_feedforward=512`, `dropout=0.1`) with strict key-padding
    masking and quadratic-token-budget sub-chunking (OOM-proof up to 4,000+ codons).
  - Positive mean-one simplex profile head + sequence-based NB2 amplitude & dispersion
    head for zero-NaN count-based supervision down to `E = 0.25`.

Supports three leak-free supervision/deployment modes:
  1. `anchor` (`riboformer_anchor`, `riboformer_anchor_bestlib` — Scope B):
     Translates observed source library counts `(X_t, Y_{t,d})` into the best-QC
     reference library `d*` selected strictly from training-only `quality_scores.tsv`,
     using cross-replicate supervision (`rep0 -> rep1`, `rep1 -> rep0`) so `d = d*`
     cannot learn a trivial identity copy.
  2. `pool` (`riboformer_pool` — Scope B):
     Translates `(X_t, Y_{t,d})` into cross-replicate exposure-normalized pooled
     panel counts (no single biased anchor privileged).
  3. `seqonly` (`riboformer_seqonly` — Scope A):
     Zeroes source count & dataset channels at both train and test time, testing
     Riboformer's hybrid conv-Transformer backbone as a pure sequence-only predictor.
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

from Models.Competitors.common import (
    CellDatasetBundle,
    atomic_torch_save,
    maybe_resume_training_state,
)
from Models.utils.stable_numerics import (
    clip_grad_norm_stable,
    log_softplus,
    masked_logmeanexp,
    masked_mean,
    nb2_nll_from_log_mean,
    require_finite,
)
from Utils.ribounmix_postprocessing import mean_one


def _sinusoidal_positional_encoding(length: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / float(d_model))
    )
    pe = torch.zeros((length, d_model), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.to(dtype=dtype)


class RiboformerTranslator(nn.Module):
    """Multi-scale 1D Conv + Transformer Encoder for Ribo-seq profile translation."""

    def __init__(
        self,
        num_datasets: int,
        *,
        d_model: int = 192,
        nhead: int = 6,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        seqonly: bool = False,
    ):
        super().__init__()
        self.num_datasets = int(num_datasets)
        self.d_model = int(d_model)
        self.seqonly = bool(seqonly)

        self.dataset_emb = nn.Embedding(self.num_datasets, 16)
        in_dim = 97 + 16 + 2  # sequence(97) + dataset_emb(16) + [log2_rel_density, log2_scale]
        self.in_proj = nn.Linear(in_dim, d_model)

        branch_dim = d_model // 3
        rem_dim = d_model - 2 * branch_dim
        self.conv3 = nn.Conv1d(d_model, branch_dim, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(d_model, branch_dim, kernel_size=7, padding=3)
        self.conv11 = nn.Conv1d(d_model, rem_dim, kernel_size=11, padding=5)
        self.stem_norm = nn.LayerNorm(d_model)
        self.stem_act = nn.GELU()

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.profile_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.normal_(self.profile_head[-1].weight, mean=0.0, std=1.0e-2)
        nn.init.zeros_(self.profile_head[-1].bias)

        self.amp_head = nn.Sequential(
            nn.Linear(97, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.amp_head[-1].weight)
        nn.init.zeros_(self.amp_head[-1].bias)
        self.raw_log_alpha = nn.Parameter(torch.tensor(math.log(0.10), dtype=torch.float32))

    def _forward_subbatch(
        self,
        seq: torch.Tensor,
        src_feats: torch.Tensor,
        dataset_ids: torch.Tensor,
        mask: torch.Tensor,
        target_exposure: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = seq.shape
        mask_b = mask.bool()
        mask_f = mask_b.to(dtype=seq.dtype)[..., None]

        if self.seqonly:
            d_emb = seq.new_zeros((B, T, 16))
            s_ch = seq.new_zeros((B, T, 2))
        else:
            d_emb = self.dataset_emb(dataset_ids)[:, None, :].expand(B, T, 16)
            s_ch = src_feats.to(dtype=seq.dtype)

        x = torch.cat([seq, d_emb, s_ch], dim=-1) * mask_f
        h0 = self.in_proj(x) * mask_f

        ht = h0.transpose(1, 2)  # (B, d_model, T)
        conv_cat = torch.cat([self.conv3(ht), self.conv7(ht), self.conv11(ht)], dim=1).transpose(1, 2)
        h = self.stem_act(self.stem_norm(h0 + conv_cat)) * mask_f

        pe = _sinusoidal_positional_encoding(T, self.d_model, h.device, h.dtype)
        h = (h + pe[None, :, :]) * mask_f

        # PyTorch Transformer src_key_padding_mask: True indicates IGNORED/PADDED tokens
        z = self.encoder(h, src_key_padding_mask=~mask_b)
        raw_score = self.profile_head(z).squeeze(-1)
        log_w = log_softplus(raw_score)
        log_shape = torch.where(mask_b, log_w - masked_logmeanexp(log_w, mask_b), 0.0)
        P_hat = torch.where(mask_b, log_shape.exp(), 0.0)

        mf = mask_b.float()
        pooled_seq = (seq.float() * mf[..., None]).sum(1) / mf.sum(1, keepdim=True).clamp_min(1.0)
        log_amp = math.log(max(float(target_exposure), 1e-8)) + self.amp_head(pooled_seq).float()
        log_mu = torch.where(mask_b, log_amp + log_shape, 0.0)
        log_alpha = self.raw_log_alpha.clamp(-5.0, 1.0)
        return P_hat, log_shape, log_mu, log_alpha

    def forward(
        self,
        seq: torch.Tensor,
        src_feats: torch.Tensor,
        dataset_ids: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        target_exposure: float,
        *,
        max_rows_per_chunk: int = 64,
        max_attn_tokens_sq: int = 16_000_000,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Memory-safe forward that trims sub-chunks to their local max length."""
        N, T_full, _ = seq.shape
        P_out = seq.new_zeros((N, T_full), dtype=torch.float32)
        ls_out = seq.new_zeros((N, T_full), dtype=torch.float32)
        lm_out = seq.new_zeros((N, T_full), dtype=torch.float32)
        log_alpha = self.raw_log_alpha.clamp(-5.0, 1.0)

        # Process in length-local slices so quadratic attention stays bounded
        idx = 0
        len_cpu = lengths.detach().cpu().tolist()
        while idx < N:
            first_L = max(int(len_cpu[idx]), 1)
            dyn_cap = max(1, min(int(max_rows_per_chunk), int(max_attn_tokens_sq // (first_L * first_L + 1))))
            end = min(idx + dyn_cap, N)
            # Re-check with actual max length in [idx:end]
            T_sub = max(int(max(len_cpu[idx:end])), 1)
            while end - idx > 1 and (end - idx) * T_sub * T_sub > max_attn_tokens_sq:
                end = idx + max(1, (end - idx) // 2)
                T_sub = max(int(max(len_cpu[idx:end])), 1)

            p_s, ls_s, lm_s, log_alpha = self._forward_subbatch(
                seq[idx:end, :T_sub],
                src_feats[idx:end, :T_sub],
                dataset_ids[idx:end],
                mask[idx:end, :T_sub],
                target_exposure,
            )
            P_out[idx:end, :T_sub] = p_s
            ls_out[idx:end, :T_sub] = ls_s
            lm_out[idx:end, :T_sub] = lm_s
            idx = end

        return P_out, ls_out, lm_out, log_alpha


def _encode_source_count_channels(y_1d: np.ndarray) -> np.ndarray:
    """Return ``(L, 2)`` float32 channels: ``[log2(y / max(mean(y), 1e-3) + 0.25), log2(1 + mean(y))]``."""
    y = np.maximum(np.asarray(y_1d, dtype=np.float32), 0.0)
    m = float(y.mean())
    rel = y / max(m, 1.0e-3) if m > 0.0 else np.zeros_like(y)
    c0 = np.log2(rel + 0.25) - math.log2(0.25)  # strictly 0 when y == 0 everywhere
    c1 = np.full_like(y, math.log2(1.0 + m))
    return np.stack([c0, c1], axis=-1).astype(np.float32)


def _build_pooled_raw_replicates(bundle: CellDatasetBundle, tids: list[str]) -> dict[str, np.ndarray]:
    """Exposure-normalized pooled counts ``(2, L)`` preserving total replicate count."""
    inv_exp = (1.0 / np.maximum(bundle.library_exposures, 1e-12))[:, None, None]
    out: dict[str, np.ndarray] = {}
    for tid in tids:
        y_drl = np.asarray(bundle.counts_by_tid[tid], dtype=np.float64)   # (D, 2, L)
        total_means = y_drl.sum(axis=0).mean(axis=1, keepdims=True)       # (2, 1)
        weighted = (inv_exp * y_drl).sum(axis=0)                          # (2, L)
        w_means = weighted.mean(axis=1, keepdims=True)
        pooled = np.where(
            (total_means > 0.0) & (w_means > 1e-20),
            total_means * (weighted / np.maximum(w_means, 1e-20)),
            0.0,
        )
        out[tid] = pooled.astype(np.float32)
    return out


def _collate_riboformer_rows(
    rows: list[tuple[str, int, int, int]],
    bundle: CellDatasetBundle,
    pooled_targets: dict[str, np.ndarray] | None,
    mode: str,
    device: torch.device,
    *,
    use_rep_mean_source: bool = False,
    include_target: bool = True,
) -> dict[str, torch.Tensor]:
    """Collate sorted ``(tid, src_d, src_rep, tgt_rep)`` rows."""
    # Sort rows by transcript length ascending so sub-chunking inside forward is tight
    rows_sorted = sorted(rows, key=lambda r: len(bundle.features_by_tid[r[0]]["codon_ids"]))
    lut = bundle.tables.codon_feature_lut
    N = len(rows_sorted)
    lengths_list = [len(bundle.features_by_tid[r[0]]["codon_ids"]) for r in rows_sorted]
    T_max = max(lengths_list)

    seq = np.zeros((N, T_max, 97), dtype=np.float32)
    src_ch = np.zeros((N, T_max, 2), dtype=np.float32)
    d_ids = np.zeros(N, dtype=np.int64)
    mask = np.zeros((N, T_max), dtype=bool)
    tgt = np.zeros((N, T_max), dtype=np.float32) if include_target else None
    tids_out: list[str] = []

    best_d = bundle.best_qc_library_idx

    for i, (tid, src_d, src_rep, tgt_rep) in enumerate(rows_sorted):
        tids_out.append(tid)
        cp = bundle.features_by_tid[tid]["codon_ids"]
        L = len(cp)
        seq[i, :L] = lut[cp]
        mask[i, :L] = True
        d_ids[i] = int(src_d)

        if mode != "seqonly":
            y_src = (
                bundle.counts_by_tid[tid][src_d].mean(axis=0)
                if use_rep_mean_source
                else bundle.counts_by_tid[tid][src_d, src_rep]
            )
            src_ch[i, :L] = _encode_source_count_channels(y_src)

        if include_target and tgt is not None:
            if mode == "anchor":
                tgt[i, :L] = bundle.counts_by_tid[tid][best_d, tgt_rep]
            else:
                assert pooled_targets is not None
                tgt[i, :L] = pooled_targets[tid][tgt_rep]

    out: dict[str, Any] = {
        "tids": tids_out,
        "src_d": [r[1] for r in rows_sorted],
        "seq": torch.as_tensor(seq, device=device),
        "src_ch": torch.as_tensor(src_ch, device=device),
        "d_ids": torch.as_tensor(d_ids, device=device, dtype=torch.long),
        "lengths": torch.as_tensor(lengths_list, dtype=torch.long),
        "mask": torch.as_tensor(mask, device=device),
    }
    if include_target and tgt is not None:
        out["tgt"] = torch.as_tensor(tgt, device=device)
    return out


def train_and_predict_riboformer(
    bundle: CellDatasetBundle,
    out_dir: Path,
    *,
    mode: str,
    device: torch.device,
    batch_size: int = 32,
    max_epochs: int = 60,
    patience: int = 10,
    lr: float = 5.0e-4,
    weight_decay: float = 1.0e-2,
    max_train_transcripts: int | None = None,
    max_val_transcripts: int | None = None,
    seed: int = 42,
    resume: bool = True,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str], dict[str, Any]]:
    """Train Riboformer in ``mode in {'anchor', 'pool', 'seqonly'}`` and predict on test genes."""
    if mode not in {"anchor", "pool", "seqonly"}:
        raise ValueError(f"Unknown Riboformer mode {mode!r}")

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"best_riboformer_{mode}.pt"
    last_ckpt_path = out_dir / f"last_riboformer_{mode}.pt"
    hist_path = out_dir / f"riboformer_{mode}_history.json"

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    train_tids = list(bundle.folds["train"])
    val_tids = list(bundle.folds["validation"])
    if max_train_transcripts is not None:
        train_tids = train_tids[: int(max_train_transcripts)]
    if max_val_transcripts is not None:
        val_tids = val_tids[: int(max_val_transcripts)]

    D = len(bundle.datasets)
    best_d = bundle.best_qc_library_idx
    target_exp = (
        float(bundle.library_exposures[best_d])
        if mode == "anchor"
        else float(bundle.library_exposures.sum())
    )
    pooled_targets = (
        None
        if mode == "anchor"
        else _build_pooled_raw_replicates(bundle, train_tids + val_tids)
    )

    model = RiboformerTranslator(
        D,
        seqonly=(mode == "seqonly"),
    ).to(device)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.95, patience=4, min_lr=1.0e-6
    )

    val_sorted = sorted(val_tids, key=lambda t: len(bundle.features_by_tid[t]["codon_ids"]))
    # For D=16, sample up to 4 random libraries per transcript per epoch so epoch cost matches 4-library panels
    libs_per_gene_epoch = 1 if mode == "seqonly" else min(D, 4)

    start_epoch, best_val, best_epoch, stale_epochs, history = maybe_resume_training_state(
        tag=f"Riboformer:{mode}",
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
            batch_genes = [train_tids[int(i)] for i in perm[start:start + int(batch_size)]]
            rows: list[tuple[str, int, int, int]] = []
            for tid in batch_genes:
                if mode == "seqonly":
                    r_tgt = int(rng.integers(0, 2))
                    rows.append((tid, 0, 0, r_tgt))
                else:
                    chosen_d = (
                        range(D)
                        if D <= libs_per_gene_epoch
                        else rng.choice(D, size=libs_per_gene_epoch, replace=False).tolist()
                    )
                    for d_idx in chosen_d:
                        r_src = int(rng.integers(0, 2))
                        rows.append((tid, int(d_idx), r_src, 1 - r_src))

            optimizer.zero_grad(set_to_none=True)
            batch = _collate_riboformer_rows(rows, bundle, pooled_targets, mode, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, _, log_mu, log_alpha = model(
                    batch["seq"],
                    batch["src_ch"],
                    batch["d_ids"],
                    batch["lengths"],
                    batch["mask"],
                    target_exp,
                )
                nll = masked_mean(
                    nb2_nll_from_log_mean(batch["tgt"], log_mu, log_alpha),
                    batch["mask"],
                    keepdim=False,
                )
                loss = nll.mean()
            require_finite(loss, f"Riboformer ({mode}) train loss")
            loss.backward()
            clip_grad_norm_stable(list(model.parameters()), 1.0)
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_steps += 1

        # Deterministic cross-replicate validation
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            val_gene_bs = max(4, int(batch_size) // max(1, (1 if mode == "seqonly" else min(D, 4))))
            for start in range(0, len(val_sorted), val_gene_bs):
                v_genes = val_sorted[start:start + val_gene_bs]
                v_rows: list[tuple[str, int, int, int]] = []
                for tid in v_genes:
                    if mode == "seqonly":
                        v_rows.append((tid, 0, 0, 0))
                        v_rows.append((tid, 0, 0, 1))
                    else:
                        for d_idx in range(D):
                            v_rows.append((tid, d_idx, 0, 1))
                            v_rows.append((tid, d_idx, 1, 0))
                batch = _collate_riboformer_rows(v_rows, bundle, pooled_targets, mode, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    _, log_shape, log_mu_pred, log_alpha = model(
                        batch["seq"],
                        batch["src_ch"],
                        batch["d_ids"],
                        batch["lengths"],
                        batch["mask"],
                        target_exp,
                    )
                    # Cross-replica scale: target's opposite replicate sets S when > 0
                    opp_rows = [(r[0], r[1], r[2], 1 - r[3]) for r in sorted(
                        v_rows, key=lambda r: len(bundle.features_by_tid[r[0]]["codon_ids"])
                    )]
                    opp_batch = _collate_riboformer_rows(opp_rows, bundle, pooled_targets, mode, device)
                    s_opp = masked_mean(opp_batch["tgt"], batch["mask"], keepdim=True)
                    lm_eval = torch.where(s_opp > 0.0, s_opp.clamp_min(1e-8).log() + log_shape, log_mu_pred)
                    nll = masked_mean(
                        nb2_nll_from_log_mean(batch["tgt"], lm_eval, log_alpha),
                        batch["mask"],
                        keepdim=False,
                    )
                val_losses.extend(nll.detach().cpu().tolist())

        val_loss = float(np.mean(val_losses))
        train_loss = train_loss_sum / max(n_steps, 1)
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
                    "meta": {"mode": mode, "best_epoch": best_epoch, "best_val_crossrep_nb": best_val, "epochs_ran": len(history)},
                    "history": history,
                },
                indent=2,
            )
        )
        print(
            f"[Riboformer:{mode} ep {epoch:03d}/{int(max_epochs):03d}] train={train_loss:.5f} "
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
    omega = bundle.yield_weights

    if mode == "seqonly":
        preds: dict[str, dict[str, np.ndarray]] = {"riboformer_seqonly": {}}
        scopes = {"riboformer_seqonly": "Scope_A_seq_only"}
        with torch.no_grad():
            for start in range(0, len(test_sorted), int(batch_size)):
                t_genes = test_sorted[start:start + int(batch_size)]
                rows = [(tid, 0, 0, 0) for tid in t_genes]
                batch = _collate_riboformer_rows(
                    rows, bundle, None, mode, device, use_rep_mean_source=True, include_target=False
                )
                P_hat, _, _, _ = model(
                    batch["seq"], batch["src_ch"], batch["d_ids"], batch["lengths"], batch["mask"], target_exp
                )
                P_np = P_hat.detach().cpu().numpy()
                for i, tid in enumerate(batch["tids"]):
                    L = int(batch["lengths"][i].item())
                    preds["riboformer_seqonly"][tid] = mean_one(P_np[i, :L]).astype(np.float32)
    else:
        key_main = "riboformer_anchor" if mode == "anchor" else "riboformer_pool"
        preds = {key_main: {}}
        scopes = {key_main: "Scope_B_with_counts"}
        if mode == "anchor":
            preds["riboformer_anchor_bestlib"] = {}
            scopes["riboformer_anchor_bestlib"] = "Scope_B_with_counts"

        test_gene_bs = max(4, int(batch_size) // max(1, min(D, 4)))
        with torch.no_grad():
            for start in range(0, len(test_sorted), test_gene_bs):
                t_genes = test_sorted[start:start + test_gene_bs]
                rows = [(tid, d_idx, 0, 0) for tid in t_genes for d_idx in range(D)]
                batch = _collate_riboformer_rows(
                    rows, bundle, None, mode, device, use_rep_mean_source=True, include_target=False
                )
                P_hat, _, _, _ = model(
                    batch["seq"], batch["src_ch"], batch["d_ids"], batch["lengths"], batch["mask"], target_exp
                )
                P_np = P_hat.detach().cpu().numpy()
                by_gene: dict[str, dict[int, np.ndarray]] = {tid: {} for tid in t_genes}
                for i, (tid, d_idx) in enumerate(zip(batch["tids"], batch["src_d"], strict=True)):
                    L = int(batch["lengths"][i].item())
                    by_gene[tid][d_idx] = mean_one(P_np[i, :L])

                for tid in t_genes:
                    p_dl = np.stack([by_gene[tid][d] for d in range(D)], axis=0)
                    preds[key_main][tid] = mean_one(omega @ p_dl).astype(np.float32)
                    if mode == "anchor":
                        preds["riboformer_anchor_bestlib"][tid] = by_gene[tid][best_d].astype(np.float32)

    meta = {
        "mode": mode,
        "best_qc_library": bundle.best_qc_library_name if mode == "anchor" else None,
        "best_epoch": best_epoch,
        "best_val_crossrep_nb": best_val,
        "epochs_ran": len(history),
        "elapsed_sec": time.perf_counter() - t0,
    }
    hist_path.write_text(json.dumps({"meta": meta, "history": history}, indent=2))
    if last_ckpt_path.is_file():
        last_ckpt_path.unlink()
    return preds, scopes, meta
