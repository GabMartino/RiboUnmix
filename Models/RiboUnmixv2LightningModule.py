"""Replica training and cross-replica count evaluation for RiboUnmix v2."""
from __future__ import annotations

from typing import Any
import math

import lightning as pl
import torch

from Models.RiboUnmixLightningModule import sequence_length_temper_weights
from Models.RiboUnmixv2Model.amplitude import implicit_nb_log_amplitude, profile_nb_amplitude
from Models.utils.stable_numerics import nb2_nll_from_log_mean, nb_vst


def replica_nb_scores(
    counts,
    log_mu,
    log_alpha,
    domain,
    replica_mask,
    *,
    log_shape=None,
    nb_mean_gradient_beta: float = 0.0,
    nb_mean_gradient_max_weight: float | None = None,
    experiment_mode: str = "standard_nb",
    decouple_nb_alpha_gradient: bool = False,
    normalize_nb_mean_gradient_weight: bool = False,
    shape_only_nb_mean_gradient: bool = False,
):
    """Return raw NB2 NLL per pair (or beta-reweighted optimization surrogate when beta > 0)."""
    valid = domain[:, None, :] & replica_mask[:, :, None]
    lm = log_mu[:, None, :] if log_mu.ndim == 2 else log_mu
    la = log_alpha[:, None, :]
    nll = nb2_nll_from_log_mean(counts, lm, la)
    if nb_mean_gradient_beta > 0.0:
        mode = str(experiment_mode).lower()
        decouple_alpha = bool(
            decouple_nb_alpha_gradient
            or mode in {"decoupled_nb_mean_gradient", "domain_normalized_shape_only_nb"}
        )
        normalize_weight = bool(
            normalize_nb_mean_gradient_weight
            or mode == "domain_normalized_shape_only_nb"
        )
        shape_only = bool(
            shape_only_nb_mean_gradient
            or mode == "domain_normalized_shape_only_nb"
        )
        log_weight = float(nb_mean_gradient_beta) * torch.nn.functional.softplus(la.detach() + lm.detach())
        if nb_mean_gradient_max_weight is not None:
            log_weight = log_weight.clamp_max(math.log(float(nb_mean_gradient_max_weight)))
        mean_gradient_weight = torch.exp(log_weight).detach()
        if normalize_weight:
            domain_3d = domain[:, None, :].bool()
            domain_count = domain_3d.sum(dim=2, keepdim=True).clamp_min(1)
            weight_mean = (
                torch.where(domain_3d, mean_gradient_weight, 0.0).sum(dim=2, keepdim=True)
                / domain_count
            ).clamp_min(1e-12)
            mean_gradient_weight = torch.where(
                domain_3d, mean_gradient_weight / weight_mean, 0.0
            ).detach()
        if not bool(torch.isfinite(mean_gradient_weight).all()):
            raise FloatingPointError("Non-finite v2 NB mean-gradient weight")
        if shape_only:
            if log_shape is None:
                raise ValueError("shape_only_nb_mean_gradient requires log_shape")
            ls = log_shape[:, None, :] if log_shape.ndim == 2 else log_shape
            lm_weighted = lm.detach() + (ls - ls.detach())
            lm_unweighted = lm - (ls - ls.detach())
        else:
            lm_weighted = lm
            lm_unweighted = lm.detach()
        if decouple_alpha or shape_only:
            la_weighted = la.detach() if decouple_alpha else la
            la_unweighted = la if decouple_alpha else la.detach()
            nll = (
                mean_gradient_weight * nb2_nll_from_log_mean(counts, lm_weighted, la_weighted)
                + nb2_nll_from_log_mean(counts, lm_unweighted, la_unweighted)
            )
        else:
            nll = mean_gradient_weight * nll
    summed = torch.where(valid, nll, 0.0).sum((1, 2))
    return summed / valid.sum((1, 2)).clamp_min(1)


def profile_pcc(a, b, mask):
    count = mask.sum(1, keepdim=True).clamp_min(1)
    x = a - torch.where(mask, a, 0.0).sum(1, keepdim=True) / count
    y = b - torch.where(mask, b, 0.0).sum(1, keepdim=True) / count
    xx, yy = torch.where(mask, x.square(), 0.0).sum(1), torch.where(mask, y.square(), 0.0).sum(1)
    valid = (xx > 1e-12) & (yy > 1e-12)
    value = torch.where(mask, x * y, 0.0).sum(1) / (xx * yy).clamp_min(1e-24).sqrt()
    return value, valid


def transcript_mean(values, groups, weights):
    """Reliability weights act within transcripts; transcripts vote equally."""
    n = int(groups.max()) + 1
    numerator = values.new_zeros(n).scatter_add(0, groups, values * weights)
    denominator = values.new_zeros(n).scatter_add(0, groups, weights)
    return (numerator / denominator.clamp_min(1e-12)).mean()


class RiboUnmixv2LightningModule(pl.LightningModule):
    def __init__(self, model, config: dict, adapter):
        super().__init__()
        self.model, self.config, self.adapter = model, config, adapter
        execution = config.get("training", {}).get("execution_microbatching", {})
        self.execution_microbatching_enabled = bool(execution.get("enabled", False))
        if self.execution_microbatching_enabled:
            if config["loss"].get("sample_reduction") != "transcript_balanced":
                raise ValueError(
                    "v2 execution microbatching requires transcript_balanced loss reduction"
                )
            if int(config["trainer"].get("accumulate_grad_batches", 1)) != 1:
                raise ValueError(
                    "v2 execution microbatching performs its own exact logical-batch "
                    "accumulation; trainer.accumulate_grad_batches must be 1"
                )
        self.execution_gradient_clip_val = float(
            execution.get("gradient_clip_val", config["trainer"].get("gradient_clip_val", 0.0))
        )
        if self.execution_gradient_clip_val < 0:
            raise ValueError("execution gradient clipping must be non-negative")
        if config["loss"].get("nb_sequence_reduction", "mean") not in {"mean", "length_tempered"}:
            raise ValueError("v2 NB reduction must be mean or length_tempered")
        self.automatic_optimization = not self.execution_microbatching_enabled
        self._active_logical_batch: int | None = None
        self._next_execution_chunk = 0
        self._execution_logical_batches_since_step = 0
        self._execution_has_pending_gradients = False
        self._grouped_batch_logging_enabled = False
        self._grouped_optimizer_batch_plan: dict[str, Any] = {}
        self.save_hyperparameters({"model_version": "RiboUnmixv2Model", "formulation": model.FORMULATION, "config": config})

    def configure_grouped_optimizer_batch_logging(
        self,
        *,
        plan: dict[str, Any],
        enabled: bool = True,
    ) -> None:
        """Attach the pre-Trainer unique-transcript optimizer-batch plan."""
        self._grouped_batch_logging_enabled = bool(enabled)
        self._grouped_optimizer_batch_plan = dict(plan)
        self.hparams["grouped_optimizer_batch_plan"] = dict(plan)

    def _logical_accumulation_factor(self) -> int:
        return max(
            int(
                self._grouped_optimizer_batch_plan.get(
                    "resolved_accumulate_grad_batches", 1
                )
            ),
            1,
        )

    def on_fit_start(self) -> None:
        if not self._grouped_optimizer_batch_plan:
            return
        planned = self._logical_accumulation_factor()
        expected_trainer_value = 1 if self.execution_microbatching_enabled else planned
        actual = int(self.trainer.accumulate_grad_batches)
        if actual != expected_trainer_value:
            raise RuntimeError(
                "Trainer accumulation changed after grouped optimizer-batch "
                f"resolution: planned logical factor={planned}, "
                f"expected Trainer value={expected_trainer_value}, actual={actual}"
            )

    def on_train_epoch_start(self) -> None:
        if not self.execution_microbatching_enabled:
            return
        if (
            self._active_logical_batch is not None
            or self._execution_logical_batches_since_step != 0
            or self._execution_has_pending_gradients
        ):
            raise RuntimeError(
                "A partial execution/optimizer window leaked across epochs"
            )
        self.optimizers().zero_grad()

    def on_before_batch_transfer(self, batch, dataloader_idx):
        return self.adapter(batch)

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("hyper_parameters", {}).get("formulation") != self.model.FORMULATION:
            raise ValueError("Checkpoint formulation differs from relative-only v2; "
                             "do not reinterpret historical shared-s checkpoints.")

    def _batch_replica_log_offsets(self, batch) -> torch.Tensor | None:
        """Return optional [B, 2] library-replica log exposure offsets on batch device."""
        if "replica_log_offsets" in batch and batch["replica_log_offsets"] is not None:
            return batch["replica_log_offsets"].to(device=batch["mask"].device, dtype=torch.float32)
        v2_cfg = self.config.get("model", {}).get("v2", {})
        offset_mode = str(v2_cfg.get("replica_exposure_offset", "none")).lower()
        if offset_mode in {"none", "false", ""}:
            return None
        if offset_mode not in {"auto", "training_qc"}:
            raise ValueError(f"Unknown v2.replica_exposure_offset: {offset_mode!r}")
        table = self.config.get("v2_data", {}).get("replica_log_offsets_by_dataset_id")
        if not table:
            return None
        device = batch["mask"].device
        ds_ids = batch["id_datasets"].detach().cpu().tolist()
        rows = [table[str(int(d))] if str(int(d)) in table else table[int(d)] for d in ds_ids]
        return torch.tensor(rows, device=device, dtype=torch.float32)

    def forward_batch(self, batch):
        kwargs = {k: v for k, v in batch.items()
                  if k not in {"sample_weights", "execution_microbatch_metadata", "replica_log_offsets"}}
        kwargs["exposure"] = torch.full((len(batch["sample_ids"]), 1), float(self.config["v2_data"]["depth"]), device=batch["mask"].device)
        return self.model(**kwargs)

    def objective(self, batch, output):
        mu, log_alpha, extra = output
        log_mu = extra["log_mu"]
        if self.model.amplitude_mode == "observed_mean_normalized":
            # Reproduce the v1 count equation separately for every replica.
            domain = extra["profile_mask"][:, None, :]
            S = torch.where(domain, batch["replica_profiles"], 0.0).sum(2) / domain.sum(2)
            log_mu = S.clamp_min(self.model.min_amplitude).log()[:, :, None] + extra["log_shape"][:, None, :]
        elif self.model.amplitude_mode == "profiled_nb_per_replica":
            domain = extra["profile_mask"]
            n_rep = batch["replica_profiles"].shape[1]
            log_A_list = [
                profile_nb_amplitude(
                    extra["log_shape"],
                    batch["replica_profiles"][:, r:r + 1],
                    domain,
                    batch["replica_mask"][:, r:r + 1],
                    log_alpha,
                    min_amplitude=self.model.min_amplitude,
                )["log_amplitude"]
                for r in range(n_rep)
            ]
            log_mu = torch.stack(log_A_list, dim=1) + extra["log_shape"][:, None, :]
        else:
            rep_offsets = self._batch_replica_log_offsets(batch)
            if rep_offsets is not None:
                log_mu = extra["log_mu"][:, None, :] + rep_offsets[:, :, None]
        pair = replica_nb_scores(batch["replica_profiles"], log_mu, log_alpha,
                                 extra["profile_mask"], batch["replica_mask"])
        loss_cfg = self.config["loss"]
        beta = float(loss_cfg.get("nb_mean_gradient_beta", 0.0))
        if not (0.0 <= beta <= 1.0):
            raise ValueError(f"loss.nb_mean_gradient_beta must be in [0, 1], got {beta}")
        decouple_alpha = bool(loss_cfg.get("decouple_nb_alpha_gradient", False))
        normalize_weight = bool(loss_cfg.get("normalize_nb_mean_gradient_weight", False))
        shape_only = bool(loss_cfg.get("shape_only_nb_mean_gradient", False))
        if self.training and beta > 0.0:
            opt_pair = replica_nb_scores(
                batch["replica_profiles"],
                log_mu,
                log_alpha,
                extra["profile_mask"],
                batch["replica_mask"],
                log_shape=extra["log_shape"],
                nb_mean_gradient_beta=beta,
                nb_mean_gradient_max_weight=loss_cfg.get("nb_mean_gradient_max_weight"),
                experiment_mode=str(loss_cfg.get("experiment_mode", "mean_gradient_reweighted_nb")).lower(),
                decouple_nb_alpha_gradient=decouple_alpha,
                normalize_nb_mean_gradient_weight=normalize_weight,
                shape_only_nb_mean_gradient=shape_only,
            )
        else:
            opt_pair = pair
        objective = opt_pair * float(loss_cfg.get("replica_nb_weight", 1.0))
        if loss_cfg.get("nb_sequence_reduction", "mean") == "length_tempered":
            # v1 weighting of the per-position mean; pair stays untempered for reporting.
            objective = objective * sequence_length_temper_weights(
                extra["profile_mask"], gamma=float(loss_cfg["nb_length_temper_gamma"]),
                length_ref=float(loss_cfg["nb_length_temper_ref"]),
                min_weight=float(loss_cfg["nb_length_temper_min_weight"]),
                max_weight=float(loss_cfg["nb_length_temper_max_weight"]))
        valid_r = batch["replica_mask"].float()
        consensus = (batch["replica_profiles"] * valid_r[..., None]).sum(1) / valid_r.sum(1, keepdim=True)
        for key, transformed in (("consensus_raw_pcc_weight", False), ("consensus_nb_vst_pcc_weight", True)):
            weight = float(loss_cfg.get(key, 0))
            if weight:
                p, y = mu, consensus
                if transformed:
                    if self.model.amplitude_mode in {"profiled_nb", "profiled_nb_per_replica"}:
                        log_A = implicit_nb_log_amplitude(extra["amplitude_diagnostics"], extra["log_shape"],
                            batch["replica_profiles"], extra["profile_mask"], batch["replica_mask"], log_alpha)
                        p = (log_A + extra["log_shape"]).exp()
                    alpha = log_alpha.detach().exp()
                    p, y = nb_vst(p, alpha, 1e-8), nb_vst(y, alpha, 1e-8)
                corr, valid = profile_pcc(p, y, extra["profile_mask"])
                objective = objective + weight * torch.where(valid, 1 - corr, 0.0)
        reg = float(loss_cfg.get("gamma_reg_weight", 0))
        if reg:
            g2 = torch.where(extra["profile_mask"], extra["log_gamma"].square(), 0.0)
            objective = objective + reg * g2.sum(1) / extra["profile_mask"].sum(1)
        loss = transcript_mean(objective, batch["transcript_group_index"], batch["sample_weights"])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("Nonfinite v2 training objective")
        return loss, pair

    def cross_replica(self, batch, output):
        """Calibrate with one replica and score the other, in both directions."""
        _, la, extra = output
        y, rm, domain = batch["replica_profiles"], batch["replica_mask"], extra["profile_mask"]
        if y.shape[1] != 2 or not bool(rm.all()):
            raise ValueError("This v2 evaluation protocol requires exactly two replicas")
        scale_mode = str(
            self.config.get("model", {}).get("v2", {}).get("cross_replica_scale_mode", "raw_transfer")
        ).lower()
        if scale_mode not in {
            "raw_transfer",
            "target_replica",
            "library_ratio_transfer",
            "target_replica_observed_mean",
        }:
            raise ValueError(f"Unknown v2.cross_replica_scale_mode: {scale_mode!r}")
        rep_offsets = self._batch_replica_log_offsets(batch)
        scores, logs, totals = [], [], []
        for calibration in (0, 1):
            other = 1 - calibration
            scale_idx = other if scale_mode in {"target_replica", "target_replica_observed_mean"} else calibration
            if scale_mode == "target_replica_observed_mean":
                S = torch.where(domain, y[:, other], 0.0).sum(1) / domain.sum(1)
                log_A = S.clamp_min(self.model.min_amplitude).log()[:, None]
            elif self.model.amplitude_mode in {"profiled_nb", "profiled_nb_per_replica"}:
                fit = profile_nb_amplitude(extra["log_shape"], y[:, scale_idx:scale_idx + 1], domain,
                    rm[:, scale_idx:scale_idx + 1], la, min_amplitude=self.model.min_amplitude)
                log_A = fit["log_amplitude"]
            elif self.model.amplitude_mode == "observed_mean_normalized":
                S = torch.where(domain, y[:, scale_idx], 0.0).sum(1) / domain.sum(1)
                log_A = S.clamp_min(self.model.min_amplitude).log()[:, None]
            else:
                log_A = extra["log_amplitude"]
                if scale_mode in {"target_replica", "library_ratio_transfer"} and rep_offsets is not None:
                    log_A = log_A + rep_offsets[:, other:other + 1]
            if (
                scale_mode == "library_ratio_transfer"
                and self.model.amplitude_mode in {"profiled_nb", "profiled_nb_per_replica", "observed_mean_normalized"}
                and rep_offsets is not None
            ):
                log_A = log_A + (rep_offsets[:, other:other + 1] - rep_offsets[:, calibration:calibration + 1])
            lm = log_A + extra["log_shape"]
            scores.append(replica_nb_scores(y[:, other:other + 1], lm, la, domain, rm[:, other:other + 1]))
            logs.append(log_A[:, 0])
            totals.append(torch.where(domain, lm.exp(), 0.0).sum(1))
        return torch.stack(scores, 1).mean(1), torch.stack(logs, 1), torch.stack(totals, 1)

    @staticmethod
    def _execution_metadata(batch) -> dict[str, int] | None:
        value = batch.get("execution_microbatch_metadata")
        if value is None:
            return None
        required = {
            "logical_batch_index", "execution_chunk_index",
            "execution_chunk_count", "logical_group_count",
            "execution_group_count", "logical_pair_count",
        }
        missing = required.difference(value)
        if missing:
            raise ValueError(f"Execution metadata misses {sorted(missing)}")
        metadata = {key: int(value[key]) for key in required}
        if (metadata["logical_group_count"] < 1 or
                not 1 <= metadata["execution_group_count"] <= metadata["logical_group_count"] or
                not 0 <= metadata["execution_chunk_index"] < metadata["execution_chunk_count"]):
            raise ValueError(f"Invalid execution metadata: {metadata}")
        return metadata

    def _begin_or_check_execution_chunk(self, metadata: dict[str, int]) -> None:
        logical = metadata["logical_batch_index"]
        chunk = metadata["execution_chunk_index"]
        if chunk == 0:
            if self._active_logical_batch is not None:
                raise RuntimeError("A new logical batch started before the previous one finished")
            # Keep gradients from earlier logical batches when the grouped
            # resolver selected an accumulation factor greater than one.
            if not self._execution_has_pending_gradients:
                self.optimizers().zero_grad()
            self._active_logical_batch = logical
            self._next_execution_chunk = 0
        if (self._active_logical_batch != logical or
                self._next_execution_chunk != chunk):
            raise RuntimeError(
                "Execution chunks are missing, duplicated, or out of order: "
                f"active={self._active_logical_batch}, expected_chunk={self._next_execution_chunk}, "
                f"received={metadata}"
            )

    def _execution_optimizer_step(self) -> None:
        """Clip and update once for the resolved logical optimizer window."""
        optimizer = self.optimizers()
        if self.execution_gradient_clip_val > 0:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=self.execution_gradient_clip_val,
                gradient_clip_algorithm="norm",
            )
        optimizer.step()
        optimizer.zero_grad()
        self._execution_logical_batches_since_step = 0
        self._execution_has_pending_gradients = False

    def _finish_execution_chunk(self, metadata: dict[str, int]) -> None:
        self._execution_has_pending_gradients = True
        self._next_execution_chunk += 1
        if self._next_execution_chunk != metadata["execution_chunk_count"]:
            return
        self._active_logical_batch = None
        self._next_execution_chunk = 0
        self._execution_logical_batches_since_step += 1
        # A final partial window steps here, like fixed-factor Lightning
        # accumulation (each logical loss keeps its 1/A scaling): before the
        # epoch's validation and inside Lightning's step count, which an
        # epoch-end step misses, so ModelCheckpoint would never save.
        if (self._execution_logical_batches_since_step >= self._logical_accumulation_factor()
                or self.trainer.is_last_batch):
            self._execution_optimizer_step()

    def training_step(self, batch, batch_idx):
        out = self.forward_batch(batch)
        loss, nb = self.objective(batch, out)
        metadata = self._execution_metadata(batch)
        transcript_count = (metadata["execution_group_count"] if metadata is not None
                            else int(batch["transcript_group_index"].max()) + 1)
        self.log("train_loss", loss, on_step=True, on_epoch=True, batch_size=transcript_count)
        self.log("train_nb_reconstruction", nb.mean(), on_step=False, on_epoch=True, batch_size=len(nb))
        every = int(self.config["trainer"].get("log_every_n_steps", 25))
        if batch_idx % every == 0:
            print(f"[v2] epoch={self.current_epoch} batch={batch_idx} loss={float(loss.detach()):.6f} "
                  f"mean_amplitude={float(out[2]['amplitude'].detach().mean()):.5g}"
                  + ("" if metadata is None else
                     f" logical={metadata['logical_batch_index']} "
                     f"chunk={metadata['execution_chunk_index'] + 1}/{metadata['execution_chunk_count']}"),
                  flush=True)
        if not self.execution_microbatching_enabled:
            return loss
        if metadata is None:
            raise RuntimeError(
                "Execution microbatching is enabled, but the sampler supplied no metadata"
            )
        self._begin_or_check_execution_chunk(metadata)
        # The chunk objective is the mean of its complete transcript losses.
        # Weighting by G_chunk/G_logical makes the sum of chunk gradients equal
        # to the original logical-batch gradient. Division by the resolved
        # factor then averages complete logical batches in one optimizer step.
        gradient_loss = loss * (
            float(metadata["execution_group_count"])
            / float(metadata["logical_group_count"])
            / float(self._logical_accumulation_factor())
        )
        self.manual_backward(gradient_loss)
        self._finish_execution_chunk(metadata)
        return loss.detach()

    def on_train_epoch_end(self):
        if self._active_logical_batch is not None:
            raise RuntimeError(
                "Training epoch ended inside an execution-split logical batch"
            )
        if self.execution_microbatching_enabled and self._execution_has_pending_gradients:
            raise RuntimeError("Pending v2 gradients remained after epoch finalization")

    def validation_step(self, batch, batch_idx):
        out = self.forward_batch(batch)
        loss, nb = self.objective(batch, out)
        cv, _, _ = self.cross_replica(batch, out)
        for key, value in (("val_loss", loss), ("val_nb_reconstruction", nb.mean()), ("val_nb_crossreplica", cv.mean())):
            self.log(key, value, on_epoch=True, on_step=False, batch_size=len(nb))

    def on_validation_epoch_end(self):
        value = self.trainer.callback_metrics.get("val_nb_crossreplica")
        if value is not None:
            print(f"[v2 validation] epoch={self.current_epoch} cross_replica_NB={float(value):.6f}", flush=True)
            if self.execution_microbatching_enabled and not self.trainer.sanity_checking:
                # Lightning leaves scheduler stepping to manual-optimization modules.
                self.lr_schedulers().step(value)

    def predict_step(self, batch, batch_idx):
        output = self.forward_batch(batch)
        mu, la, extra = output
        _, nb = self.objective(batch, output)
        cv, log_cv_A, cv_totals = self.cross_replica(batch, output)
        rep_offsets = self._batch_replica_log_offsets(batch)
        rows = []
        for i, tid in enumerate(batch["sample_ids"]):
            n = int(batch["mask"][i].sum())
            domain = extra["profile_mask"][i, :n]
            base_total = float(mu[i, :n][domain].sum())
            if rep_offsets is not None and self.model.amplitude_mode == "predicted":
                rep_scales = rep_offsets[i].detach().exp().cpu()
                pred_rep_totals = [base_total * float(s) for s in rep_scales]
            else:
                pred_rep_totals = [base_total, base_total]
            row = {"transcript_id": tid, "dataset_id": int(batch["id_datasets"][i]),
                   "codon_ids": batch["codon_ids"][i, :n].cpu().tolist(),
                   "profile_mask": domain.cpu().tolist(), "model_version": "RiboUnmixv2Model",
                   "formulation": self.model.FORMULATION,
                   "amplitude": float(extra["amplitude"][i, 0]),
                   "calibration_log_amplitudes": log_cv_A[i].cpu().tolist(),
                   "nb_reconstruction": float(nb[i]), "nb_crossreplica": float(cv[i]),
                   "predicted_total": base_total,
                   "predicted_replica_totals": pred_rep_totals,
                   "predicted_totals_crossreplica": cv_totals[i].cpu().tolist(),
                   "observed_totals": batch["replica_profiles"][i, :, :n][:, domain].sum(1).cpu().tolist()}
            diagnostics = extra["amplitude_diagnostics"]
            row["amplitude_score"] = float(diagnostics["score"][i]) if diagnostics else None
            row["amplitude_at_lower_bound"] = bool(diagnostics["at_lower_bound"][i]) if diagnostics else None
            for key in ("L_bio", "log_shape", "gamma", "log_gamma_relative"):
                row[key] = extra[key][i, :n].cpu().tolist()
            row["alpha"] = la[i, :n].exp().cpu().tolist()
            rows.append(row)
        return rows

    def configure_optimizers(self):
        cfg = self.config["optim"]
        bio = list(self.model.biological_model.parameters()) + list(self.model.biological_linear.parameters())
        bio_ids = {id(p) for p in bio}
        rest = [p for p in self.model.parameters() if id(p) not in bio_ids and p.requires_grad]
        optimizer = torch.optim.AdamW([
            {"params": [p for p in bio if p.requires_grad], "lr": float(cfg["lr_biological"]), "weight_decay": float(cfg["weight_decay_bio"])},
            {"params": rest, "lr": float(cfg["lr_rest"]), "weight_decay": float(cfg["weight_decay_rest"])}])
        schedule = cfg["scheduler"]
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=schedule["mode"], factor=float(schedule["factor"]),
            patience=int(schedule["patience"]), min_lr=float(schedule["min_lr"]))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_nb_crossreplica"}}
