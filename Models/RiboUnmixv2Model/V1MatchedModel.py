"""Opt-in scale-only v2: exact v1 positional forward, plus predicted A_td.

Historical RiboUnmixv2Model/checkpoints are deliberately not reinterpreted.
No count, simulator exposure, kinetic target or auxiliary annotation is an
input to this model. A has count-per-codon units and is shared by replicas.
"""
from __future__ import annotations

import copy
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pad_packed_sequence

from Models.RiboUnmixModel import RiboUnmixModel
from Models.utils.stable_numerics import masked_mean, require_finite


class RiboUnmixv2V1MatchedModel(RiboUnmixModel):
    """Unmodified v1 encoders, alpha and gauges; replace S by predicted A.

    The amplitude MLP consumes mean pooled CDS encodings and a categorical
    dataset embedding. Its final layer starts at zero: A=1 for every row,
    irrespective of simulation depth. No hard equality of predicted and
    observed totals is imposed. Only full valid-CDS normalization is supported,
    matching the v1 synthetic configuration.
    """

    FORMULATION = "v1_matched_predicted_scale_20261013"

    def __init__(self, model_configs: dict, **kwargs: Any):
        cfg = copy.deepcopy(model_configs)
        if cfg.get("mass_conservation", True):
            raise ValueError("Scale-only campaign requires v1 synthetic mass_conservation=false")
        if cfg.get("gamma_centering", {}).get("mode") != "fixed_reference":
            raise ValueError("Scale-only campaign requires fixed_reference centering")
        if any(s.get("route", "none") != "none" for s in cfg.get("additional_sequence_features", {}).values()):
            raise ValueError("This experiment permits CDS and dataset ID only")
        super().__init__(cfg, **kwargs)
        # Isolate new parameter initialization from the shared v1 RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.amplitude_embedding = nn.Embedding(cfg["dataset_bias_params"]["num_datasets"], 16)
            self.amplitude_head = nn.Sequential(
                nn.Linear(self.biological_model.input_size + 16, 64),
                nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.amplitude_head[-1].weight)
            nn.init.zeros_(self.amplitude_head[-1].bias)

    def forward(
        self, x_packed, codon_ids: torch.Tensor, id_datasets: torch.Tensor,
        mask: torch.Tensor, target: torch.Tensor | None = None,
        sample_ids=None, transcript_group_index=None,
        dataset_bias_sequence_features=None, dataset_quality_weights=None,
        validated_transcript_metadata=None,
    ):
        # Do NOT pass measured targets to the inherited observation decoder.
        # With a unit dummy, its mean is precisely the unchanged v1 L*gamma.
        _, log_alpha, extras = super().forward(
            x_packed=x_packed, codon_ids=codon_ids, id_datasets=id_datasets,
            mask=mask, target=torch.ones_like(mask, dtype=torch.float32),
            sample_ids=sample_ids, transcript_group_index=transcript_group_index,
            dataset_bias_sequence_features=dataset_bias_sequence_features,
            dataset_quality_weights=dataset_quality_weights,
            validated_transcript_metadata=validated_transcript_metadata)
        sequence, lengths = pad_packed_sequence(x_packed, batch_first=True)
        # Pool at the unique-transcript level before expanding dataset rows.
        pooled = sequence.float().sum(1) / lengths.to(sequence.device)[:, None]
        if transcript_group_index is not None:
            pooled = pooled.index_select(0, transcript_group_index)
        log_A = self.amplitude_head(torch.cat(
            (pooled, self.amplitude_embedding(id_datasets)), dim=-1)).float()
        require_finite(log_A, "matched-v2 log amplitude")
        A = log_A.exp()
        require_finite(A, "matched-v2 amplitude")
        if bool((A <= 0).any()):
            raise FloatingPointError("Predicted amplitude underflowed; no silent clipping")
        log_mu = torch.where(mask.bool(), log_A + extras["log_normalized_shape"], 0.0)
        mu = log_mu.exp()
        require_finite(mu, "matched-v2 mean")
        extras.update(mu=mu, log_mu=log_mu, amplitude=A, log_amplitude=log_A,
                      scale_dt=A[:, 0], target_mean=A[:, 0],
                      mu_mean=masked_mean(mu, mask.bool(), keepdim=False),
                      amplitude_uses_calibration_counts=False)
        # Inherited mean_ratio is a scale-relative diagnostic, not a claim
        # about the observed total. Count targets remain in the Lightning loss.
        extras["mean_ratio"] = extras["mu_mean"] / A[:, 0]
        return mu, log_alpha, extras
