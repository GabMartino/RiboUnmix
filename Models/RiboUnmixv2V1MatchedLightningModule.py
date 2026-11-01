"""V1 training with one precisely isolated change: shared predicted A_td."""
from __future__ import annotations

import torch

from Models.RiboUnmixLightningModule import RiboUnmixLightningModule
from Models.RiboUnmixv2Model.V1MatchedModel import RiboUnmixv2V1MatchedModel


class V1MatchedExportMixin:
    """Small prediction schema shared by observed-scale and predicted-scale arms."""

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        out = self._forward_batch(batch)
        extras = out["extras"]
        mu, L, gamma = (x.detach().float().cpu().numpy() for x in
                        (out["mu"], extras["L_bio"], extras["gamma"]))
        scales = extras["scale_dt"].detach().float().cpu().numpy().reshape(-1)
        dataset_ids = out["dataset_ids"].detach().cpu().tolist()
        lengths = out["mask"].sum(1).detach().cpu().tolist()
        return [{"transcript_id": str(tid), "dataset": self.dataset_id_to_name[did],
                 "L": L[j, :n].tolist(), "gamma": gamma[j, :n].tolist(),
                 "mu": mu[j, :n].tolist(), "amplitude": float(scales[j])}
                for j, (tid, did, n) in enumerate(zip(out["ids"], dataset_ids, lengths, strict=True))]


class V1MatchedReferenceModule(V1MatchedExportMixin, RiboUnmixLightningModule):
    """Original v1 objective/optimizer, with campaign-format exports only."""


class RiboUnmixv2V1MatchedLightningModule(V1MatchedReferenceModule):
    """All v1 loss terms are inherited; only replica amplitude differs."""

    def __init__(self, torch_model, config, dataset_encoding):
        if not isinstance(torch_model, RiboUnmixv2V1MatchedModel):
            raise TypeError("Predicted-scale replica likelihood needs the matched-v2 model")
        super().__init__(torch_model, config, dataset_encoding)

    def _forward_batch(self, batch):
        out = super()._forward_batch(batch)
        # Measured targets enter diagnostics and the inherited loss, NEVER
        # the model's predicted A/L/gamma. Keep v1 log labels truthful:
        # target_mean is the observed consensus mean, not predicted A.
        with torch.no_grad():
            observed = self.model._target_scale_dt(
                out["target"], out["mask"], out["mu"].dtype, out["mu"].device)[:, 0]
            out["extras"]["target_mean"] = observed
            out["extras"]["mean_ratio"] = out["extras"]["mu_mean"].detach() / observed
        return out

    def _replica_scale_dt(self, target_clean, valid_pos, out):
        A = out["extras"]["amplitude"]
        if A.shape != (target_clean.shape[0], 1):
            raise ValueError("Predicted A must have shape [pair, 1], shared across replicas")
        return A.expand(-1, target_clean.shape[1])
