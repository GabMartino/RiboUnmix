"""Versioned decoder; the original RiboUnmixModel is never altered.

Primary mean: mu = A * P, where P = (L * gamma) / mean_domain(L * gamma).
L has arithmetic mean one on the valid codon domain.
- Reformulation 1 (reference_gauge="arithmetic", reference_power_tau=1.0):
  raw dataset scores are positionally centered on the valid codon domain and
  projected across the fixed reference panel via log-sum-exp so that
  sum_d pi_d * gamma_{d,t,i} = 1 pointwise at every codon i.
- Reformulation 2 (shape_orthogonalization=True, default):
  the composite profile P_{d,t} = (L_t * gamma_{d,t}) / <L_t * gamma_{d,t}>_domain
  is projected onto the mean-one codon simplex in all amplitude modes
  (including predicted and profiled_nb), guaranteeing <P_{d,t}>_domain == 1 and
  exact tangent-space orthogonality between transcript scale A_{d,t} and
  positional shape (L_t, gamma_{d,t}).
- Reformulation 3 (reference_gauge="power_mean" or reference_power_tau > 0):
  generalizes the pointwise reference conservation law to the tau-power
  (soft upper-envelope) gauge sum_d pi_d * (gamma_{d,t,i})^tau = 1, aligning
  L_bio with the high-retention capture envelope across protocols while strictly
  bounding 0 < gamma_{d,t,i} < pi_d^(-1/tau) without hard tanh saturation.
The legacy geometric log-centering gauge remains available via
reference_gauge="geometric".
"""
from __future__ import annotations

import copy
import math
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pad_packed_sequence

from Models.RiboUnmixModel import RiboUnmixModel
from Models.RiboUnmixv2Model.amplitude import profile_nb_amplitude
from Models.utils.stable_numerics import masked_logmeanexp, masked_mean, require_finite


class RiboUnmixv2Model(RiboUnmixModel):
    """Reuse v1 encoders/reference evaluation with a separate v2 forward.

    ``target`` is optional and only used by the explicit normalized reference.
    Profiled amplitude requires calibration counts; the predicted mode uses
    sequence, dataset ID and a supplied exposure, with no count input.
    """

    FORMULATION = "relative_only_v2_20261010"

    def __init__(self, model_configs: dict, **kwargs: Any):
        cfg = copy.deepcopy(model_configs)
        if cfg.get("v2", {}).get("shared_technical", False):
            raise ValueError("shared_technical=True belongs to the retired v2 formulation; "
                             "use the separate TASEP quality-score campaign. Old checkpoints "
                             "must not be silently reinterpreted as relative-only models.")
        cfg["mass_conservation"] = False
        super().__init__(cfg, **kwargs)
        v2 = dict(cfg.get("v2", {}))
        self.amplitude_mode = v2.get("amplitude_mode", "predicted")
        if self.amplitude_mode not in {"profiled_nb", "profiled_nb_per_replica", "predicted", "supplied", "observed_mean_normalized"}:
            raise ValueError("Unknown v2 amplitude mode")
        self.correction_mode = v2.get("correction_mode", "learned")
        if self.correction_mode not in {"learned", "unity", "known_capture"}:
            raise ValueError("Unknown v2 correction mode")
        if self.correction_mode == "learned" and self.gamma_centering_mode != "fixed_reference":
            raise ValueError("v2 learned corrections require deterministic fixed_reference centering")
        self.reference_gauge = str(v2.get("reference_gauge", "arithmetic"))
        if self.reference_gauge not in {"arithmetic", "power_mean", "geometric"}:
            raise ValueError("Unknown v2 reference_gauge; expected 'arithmetic', 'power_mean', or 'geometric'")
        self.reference_power_tau = float(v2.get("reference_power_tau", 1.0))
        if not math.isfinite(self.reference_power_tau) or self.reference_power_tau <= 0.0:
            raise ValueError("reference_power_tau must be finite and strictly positive")
        self.shape_orthogonalization = bool(v2.get("shape_orthogonalization", True))
        self.biological_architecture = v2.get("biological_architecture", "gru")
        self.relative_architecture = v2.get("relative_architecture", "gru")
        if self.biological_architecture not in {"gru", "linear_features"} or self.relative_architecture not in {"gru", "linear_features"}:
            raise ValueError("Unknown v2 positional architecture")
        self.min_amplitude = float(v2.get("min_amplitude", 1e-8))
        if self.min_amplitude <= 0:
            raise ValueError("min_amplitude must be positive")
        self.log_alpha_min = float(v2.get("log_alpha_min", -5.0))
        self.log_alpha_max = float(v2.get("log_alpha_max", 1.0))
        if self.log_alpha_min >= self.log_alpha_max:
            raise ValueError("Invalid learned-dispersion bounds")
        bio_dim, tech_dim = int(v2.get("biological_feature_dim", 2)), int(v2.get("technical_feature_dim", 2))
        self.biological_linear = nn.Linear(bio_dim, 1, bias=False)
        self.relative_linear = nn.Embedding(int(cfg["dataset_bias_params"]["num_datasets"]), tech_dim)
        nn.init.zeros_(self.biological_linear.weight)
        nn.init.zeros_(self.relative_linear.weight)
        self.biological_linear.requires_grad_(self.biological_architecture == "linear_features")
        self.relative_linear.requires_grad_(self.relative_architecture == "linear_features" and self.correction_mode == "learned")
        if self.biological_architecture != "gru":
            self.biological_model.requires_grad_(False)
        if self.correction_mode != "learned" or self.relative_architecture != "gru":
            if self.alpha_mode == "fixed":
                self.dataset_bias_model.requires_grad_(False)
        self.amplitude_embedding = nn.Embedding(int(cfg["dataset_bias_params"]["num_datasets"]), 16)
        self.amplitude_head = nn.Sequential(nn.Linear(self.biological_model.input_size + 16, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.amplitude_head[-1].weight)
        nn.init.zeros_(self.amplitude_head[-1].bias)
        self.amplitude_head.requires_grad_(self.amplitude_mode == "predicted")
        self.amplitude_embedding.requires_grad_(self.amplitude_mode == "predicted")

    def _center_log_gamma_arithmetic_fixed_reference(
        self,
        log_gamma_raw: torch.Tensor,
        *,
        sequence_mask: torch.Tensor,
        domain: torch.Tensor,
        sample_ids,
        id_datasets: torch.Tensor,
        codon_ids: torch.Tensor,
        position_features: torch.Tensor,
        dataset_bias_sequence_features: torch.Tensor | None,
        biological_sequence_features: torch.Tensor | None,
        validated_transcript_metadata=None,
    ) -> dict[str, torch.Tensor]:
        """Reformulations 1 & 3: Pointwise arithmetic (tau=1) or tau-power conservation gauge.

        1. Within-transcript positional centering on ``domain``:
           ``tilde_a[d,t,i] = a[d,t,i] - mean_{j in domain} a[d,t,j]``
        2. Pointwise pi-weighted tau-power log-sum-exp across the fixed reference panel R:
           ``c_tau[t,i] = (1 / tau) * log( sum_{e in R} pi[e] * exp(tau * tilde_a[e,t,i]) )``
           ``log_gamma[d,t,i] = tilde_a[d,t,i] - c_tau[t,i]``

        This guarantees ``sum_{e in R} pi[e] * (gamma[e,t,i])^tau == 1`` at every valid
        codon ``i``, making ``L_bio[t,i]`` natively equal to the tau-power (or arithmetic
        for tau=1) consensus profile ``(sum_{e in R} pi[e] * (L_bio[t,i] * gamma[e,t,i])^tau)^(1/tau)``.
        """
        B, T = log_gamma_raw.shape
        device = log_gamma_raw.device
        sequence_mask = sequence_mask.bool()
        domain = domain.bool() & sequence_mask
        accum_dtype = torch.float64 if log_gamma_raw.dtype == torch.float64 else torch.float32
        mask_f = sequence_mask.to(dtype=accum_dtype)
        raw_requested_f = log_gamma_raw.to(dtype=accum_dtype) + float(self.gamma_log_init)
        tilde_requested_f = torch.where(
            sequence_mask,
            raw_requested_f - masked_mean(raw_requested_f, domain),
            0.0,
        )
        zeros = torch.zeros(B, T, device=device, dtype=accum_dtype)
        reference_ids = self.gamma_reference_dataset_ids.to(device=device)
        reference_weights = self.gamma_reference_weights.to(device=device, dtype=accum_dtype)
        reference_count = int(reference_ids.numel())

        if (
            not self.gamma_cross_dataset_centering_enabled
            or reference_count < self.gamma_reference_minimum_datasets
        ):
            return {
                "log_gamma": tilde_requested_f * mask_f,
                "centered_logit": tilde_requested_f * mask_f,
                "gamma_center": zeros,
            }
        if reference_weights.numel() != reference_count:
            raise RuntimeError("Checkpoint gamma reference IDs and weights have different lengths.")
        if not bool((torch.isfinite(reference_weights) & (reference_weights > 0.0)).all()):
            raise RuntimeError("Gamma reference weights must be finite and positive.")

        if validated_transcript_metadata is not None:
            rows_by_transcript = validated_transcript_metadata.rows_by_transcript
            canonical_rows = validated_transcript_metadata.canonical_rows
            group_index_by_row = torch.as_tensor(
                validated_transcript_metadata.group_indices,
                device=device,
                dtype=torch.long,
            )
        else:
            sample_id_list = self._normalize_sample_ids(sample_ids, B)
            if sample_id_list is None:
                sample_id_list = [f"__gamma_reference_row_{index}" for index in range(B)]
            grouped_rows: dict[str, list[int]] = {}
            for row_index, sample_id in enumerate(sample_id_list):
                grouped_rows.setdefault(sample_id, []).append(row_index)
            rows_by_transcript = tuple(grouped_rows.values())
            canonical_rows = [indices[0] for indices in rows_by_transcript]
            group_index_by_row = torch.empty(B, device=device, dtype=torch.long)
            for group_index, indices in enumerate(rows_by_transcript):
                self._assert_transcript_tensor_consistency(
                    name="codon IDs", tensor=codon_ids, row_indices=indices
                )
                self._assert_transcript_tensor_consistency(
                    name="valid-position mask", tensor=sequence_mask, row_indices=indices
                )
                self._assert_transcript_tensor_consistency(
                    name="position features", tensor=position_features, row_indices=indices
                )
                self._assert_transcript_tensor_consistency(
                    name="dataset-bias optional sequence features",
                    tensor=dataset_bias_sequence_features,
                    row_indices=indices,
                )
                self._assert_transcript_tensor_consistency(
                    name="biological sequence features",
                    tensor=biological_sequence_features,
                    row_indices=indices,
                )
                group_index_by_row[indices] = group_index

        canonical_index = torch.as_tensor(canonical_rows, device=device, dtype=torch.long)
        canonical_mask = sequence_mask.index_select(0, canonical_index)
        canonical_domain = domain.index_select(0, canonical_index)
        canonical_codons = codon_ids.index_select(0, canonical_index)
        canonical_position = position_features.index_select(0, canonical_index)
        canonical_optional = (
            None
            if dataset_bias_sequence_features is None
            else dataset_bias_sequence_features.index_select(0, canonical_index)
        )
        num_transcripts = len(canonical_rows)
        weight_sum = reference_weights.sum().clamp_min(self.eps)
        pi = reference_weights / weight_sum
        log_pi = pi.log()
        tau = float(self.reference_power_tau)
        chunk_size = min(self.gamma_reference_chunk_size, reference_count)
        requested_ids = id_datasets.reshape(-1).to(device=device, dtype=torch.long)

        reusable_reference_rows: list[list[int]] = []
        can_reuse_requested_reference = not self.training
        if can_reuse_requested_reference:
            reference_id_list = reference_ids.tolist()
            requested_id_list = requested_ids.tolist()
            for indices in rows_by_transcript:
                row_by_dataset: dict[int, int] = {}
                for row_index in indices:
                    dataset_id = requested_id_list[row_index]
                    if dataset_id in row_by_dataset:
                        can_reuse_requested_reference = False
                        break
                    row_by_dataset[dataset_id] = int(row_index)
                if not can_reuse_requested_reference or any(
                    dataset_id not in row_by_dataset for dataset_id in reference_id_list
                ):
                    can_reuse_requested_reference = False
                    break
                reusable_reference_rows.append(
                    [row_by_dataset[dataset_id] for dataset_id in reference_id_list]
                )

        if can_reuse_requested_reference:
            row_matrix = torch.as_tensor(
                reusable_reference_rows, device=device, dtype=torch.long
            )
            tilde_reference = tilde_requested_f.index_select(
                0, row_matrix.reshape(-1)
            ).reshape(num_transcripts, reference_count, T)
            scaled_reference = tilde_reference if tau == 1.0 else tau * tilde_reference
            lse_by_transcript = torch.logsumexp(
                scaled_reference + log_pi.reshape(1, reference_count, 1),
                dim=1,
            )
            center_by_transcript = (
                lse_by_transcript if tau == 1.0 else (1.0 / tau) * lse_by_transcript
            )
            linear_center_by_transcript = (
                tilde_reference * pi.reshape(1, reference_count, 1)
            ).sum(dim=1)
        else:
            running_lse = torch.full(
                (num_transcripts, T), -torch.inf, device=device, dtype=accum_dtype
            )
            linear_center_by_transcript = torch.zeros(
                num_transcripts, T, device=device, dtype=accum_dtype
            )
            for start in range(0, reference_count, chunk_size):
                stop = min(start + chunk_size, reference_count)
                ids_chunk = reference_ids[start:stop]
                pi_chunk = pi[start:stop]
                log_pi_chunk = log_pi[start:stop]
                chunk_count = int(ids_chunk.numel())
                synthetic_ids = ids_chunk.repeat(num_transcripts)
                synthetic_mask = canonical_mask.repeat_interleave(chunk_count, dim=0)
                synthetic_codons = canonical_codons.repeat_interleave(chunk_count, dim=0)
                synthetic_position = canonical_position.repeat_interleave(chunk_count, dim=0)
                synthetic_optional = (
                    None
                    if canonical_optional is None
                    else canonical_optional.repeat_interleave(chunk_count, dim=0)
                )
                length_kwargs = (
                    {
                        "cpu_lengths": tuple(
                            length
                            for length in validated_transcript_metadata.unique_lengths
                            for _ in range(chunk_count)
                        )
                    }
                    if validated_transcript_metadata is not None
                    else {}
                )
                raw_reference = self.dataset_bias_model(
                    dataset_ids=synthetic_ids,
                    mask=synthetic_mask,
                    codon_ids=synthetic_codons,
                    position_features=synthetic_position,
                    sequence_features=synthetic_optional,
                    compute_log_sigma=False,
                    embedding_center_ids=self.gamma_selected_dataset_ids,
                    **length_kwargs,
                )["gamma_raw"]
                raw_reference = (
                    raw_reference.to(device=device, dtype=accum_dtype)
                    + float(self.gamma_log_init)
                ).reshape(num_transcripts, chunk_count, T)
                tilde_chunk = torch.where(
                    canonical_mask[:, None, :],
                    raw_reference - masked_mean(raw_reference, canonical_domain[:, None, :]),
                    0.0,
                )
                scaled_chunk = tilde_chunk if tau == 1.0 else tau * tilde_chunk
                chunk_lse = torch.logsumexp(
                    scaled_chunk + log_pi_chunk.reshape(1, chunk_count, 1),
                    dim=1,
                )
                running_lse = torch.logaddexp(running_lse, chunk_lse)
                linear_center_by_transcript = linear_center_by_transcript + (
                    tilde_chunk * pi_chunk.reshape(1, chunk_count, 1)
                ).sum(dim=1)
            center_by_transcript = (
                running_lse if tau == 1.0 else (1.0 / tau) * running_lse
            )

        center_by_transcript = torch.where(canonical_mask, center_by_transcript, 0.0)
        linear_center_by_transcript = torch.where(
            canonical_mask, linear_center_by_transcript, 0.0
        )
        require_finite(center_by_transcript, "reference-panel arithmetic log-gamma center")
        center = center_by_transcript.index_select(0, group_index_by_row)
        linear_center = linear_center_by_transcript.index_select(0, group_index_by_row)
        applied = sequence_mask & torch.isfinite(log_gamma_raw)
        log_gamma = torch.where(applied, tilde_requested_f - center, zeros) * mask_f
        centered_logit = torch.where(
            applied, tilde_requested_f - linear_center, zeros
        ) * mask_f
        return {
            "log_gamma": log_gamma,
            "centered_logit": centered_logit,
            "gamma_center": torch.where(applied, center, zeros) * mask_f,
        }

    def forward(
        self, x_packed, codon_ids: torch.Tensor, id_datasets: torch.Tensor,
        mask: torch.Tensor, target: torch.Tensor | None = None,
        sample_ids=None, transcript_group_index=None,
        dataset_bias_sequence_features=None, dataset_quality_weights=None,
        validated_transcript_metadata=None, *, profile_mask=None,
        replica_profiles=None, replica_mask=None, known_capture=None,
        biological_features=None, technical_features=None,
        supplied_amplitude=None, exposure=None,
    ):
        sequence_mask = mask.bool()
        domain = sequence_mask if profile_mask is None else profile_mask.bool() & sequence_mask
        if not bool(domain.any(dim=1).all()):
            raise ValueError("Every profile needs a nonempty normalization domain")
        if transcript_group_index is not None:
            # Positional centering preserves the reference gauge only when
            # every library of a transcript uses the same positions.
            first = torch.full((int(transcript_group_index.max()) + 1,), domain.shape[0],
                               dtype=torch.long, device=domain.device)
            first.scatter_reduce_(0, transcript_group_index,
                                  torch.arange(domain.shape[0], device=domain.device),
                                  reduce="amin", include_self=True)
            shared_domain = domain.index_select(0, first.index_select(0, transcript_group_index))
            if not torch.equal(domain, shared_domain):
                raise ValueError("All libraries of a transcript must use the same profile_mask")
        if self.biological_architecture == "linear_features":
            if biological_features is None:
                raise ValueError("Linear biology requires biological_features")
            sequence, _ = pad_packed_sequence(x_packed, batch_first=True, total_length=mask.shape[1])
            if transcript_group_index is not None:
                sequence = sequence.index_select(0, transcript_group_index)
            raw_bio = self.biological_linear(biological_features).squeeze(-1).float()
        else:
            bio, sequence = self._forward_biological_unique_transcripts(
                x_packed=x_packed, mask_b=sequence_mask,
                transcript_group_index=transcript_group_index,
                validated_transcript_metadata=validated_transcript_metadata)
            raw_bio = bio["log_L_bio"]
        log_L = raw_bio - masked_logmeanexp(raw_bio, domain)
        log_L = torch.where(sequence_mask, log_L, 0.0)
        position = self.make_position_features(sequence_mask, log_L.dtype)
        # Avoid evaluating the mean correction encoder in exact-unity/oracle arms.
        need_bias = (self.correction_mode == "learned" and self.relative_architecture == "gru") or self.alpha_mode == "learned"
        bias = {}
        if need_bias:
            lengths = {"cpu_lengths": validated_transcript_metadata.lengths} if validated_transcript_metadata else {}
            bias = self.dataset_bias_model(dataset_ids=id_datasets, mask=sequence_mask,
                codon_ids=codon_ids, position_features=position,
                sequence_features=dataset_bias_sequence_features,
                embedding_center_ids=self.gamma_selected_dataset_ids,
                compute_log_sigma=self.alpha_mode == "learned", **lengths)
        log_alpha = bias["log_sigma"].float().clamp(self.log_alpha_min, self.log_alpha_max) if self.alpha_mode == "learned" else self.fixed_log_alpha.expand_as(log_L)
        delta = torch.zeros_like(log_L)
        centered_logit = torch.zeros_like(log_L)
        if self.correction_mode == "learned":
            if self.reference_gauge in {"arithmetic", "power_mean"}:
                if self.relative_architecture == "linear_features":
                    if technical_features is None:
                        raise ValueError("Linear correction requires technical_features")
                    tf = technical_features.float()
                    raw_req = (tf * self.relative_linear(id_datasets).float()[:, None, :]).sum(-1)
                    tilde_req = torch.where(sequence_mask, raw_req - masked_mean(raw_req, domain), 0.0)
                    raw_ref = torch.einsum(
                        "btd,rd->brt",
                        tf,
                        self.relative_linear(self.gamma_reference_dataset_ids).float(),
                    )
                    tilde_ref = torch.where(
                        sequence_mask[:, None, :],
                        raw_ref - masked_mean(raw_ref, domain[:, None, :]),
                        0.0,
                    )
                    pi = (self.gamma_reference_weights / self.gamma_reference_weights.sum()).float()
                    log_pi = pi.log()
                    tau = float(self.reference_power_tau)
                    scaled_ref = tilde_ref if tau == 1.0 else tau * tilde_ref
                    lse_ref = torch.logsumexp(scaled_ref + log_pi[None, :, None], dim=1)
                    c_arith = lse_ref if tau == 1.0 else (1.0 / tau) * lse_ref
                    delta = torch.where(sequence_mask, tilde_req - c_arith, 0.0)
                    centered_logit = torch.where(
                        sequence_mask,
                        tilde_req - (tilde_ref * pi[None, :, None]).sum(dim=1),
                        0.0,
                    )
                else:
                    raw = bias["gamma_raw"].float()
                    centered = self._center_log_gamma_arithmetic_fixed_reference(
                        raw,
                        sequence_mask=sequence_mask,
                        domain=domain,
                        sample_ids=sample_ids,
                        id_datasets=id_datasets,
                        codon_ids=codon_ids,
                        position_features=position,
                        dataset_bias_sequence_features=dataset_bias_sequence_features,
                        biological_sequence_features=sequence,
                        validated_transcript_metadata=validated_transcript_metadata,
                    )
                    delta = centered["log_gamma"]
                    centered_logit = centered["centered_logit"]
            else:
                if self.relative_architecture == "linear_features":
                    if technical_features is None:
                        raise ValueError("Linear correction requires technical_features")
                    reference = self.relative_linear(self.gamma_reference_dataset_ids)
                    pi = self.gamma_reference_weights / self.gamma_reference_weights.sum()
                    coefficient = self.relative_linear(id_datasets) - (reference * pi[:, None]).sum(0)
                    delta = (technical_features.float() * coefficient[:, None, :]).sum(-1)
                else:
                    raw = bias["gamma_raw"].float()
                    centered = self._center_log_gamma_fixed_reference(raw,
                        mask_b=sequence_mask, sample_ids=sample_ids, id_datasets=id_datasets,
                        codon_ids=codon_ids, position_features=position,
                        dataset_bias_sequence_features=dataset_bias_sequence_features,
                        biological_sequence_features=sequence,
                        validated_transcript_metadata=validated_transcript_metadata)
                    delta = centered["log_gamma"]
                delta = delta - masked_mean(delta, domain)
                centered_logit = torch.where(sequence_mask, delta, 0.0)
        total_correction = delta
        if self.correction_mode == "known_capture":
            if known_capture is None or known_capture.shape != log_L.shape:
                raise ValueError("Known capture must have shape [B,T]")
            c = known_capture[sequence_mask]
            if not bool(torch.isfinite(c).all()) or bool(((c <= 0) | (c > 1)).any()):
                raise ValueError("Physical capture probabilities must lie in (0,1]")
            total_correction = known_capture.clamp_min(torch.finfo(log_L.dtype).tiny).log()
        delta = torch.where(sequence_mask, delta, 0.0)
        centered_logit = torch.where(sequence_mask, centered_logit, 0.0)
        total_correction = torch.where(sequence_mask, total_correction, 0.0)
        log_shape_raw = torch.where(sequence_mask, log_L + total_correction, 0.0)
        log_shape_norm = masked_logmeanexp(log_shape_raw, domain)
        if self.shape_orthogonalization or self.amplitude_mode == "observed_mean_normalized":
            log_shape = torch.where(sequence_mask, log_shape_raw - log_shape_norm, 0.0)
        else:
            log_shape = log_shape_raw
        solver = {}
        if self.amplitude_mode in {"profiled_nb", "profiled_nb_per_replica"}:
            if replica_profiles is None or replica_mask is None:
                raise ValueError("Profiled amplitude needs explicit calibration replicas")
            solver = profile_nb_amplitude(log_shape, replica_profiles, domain, replica_mask,
                                          log_alpha, min_amplitude=self.min_amplitude)
            log_A = solver["log_amplitude"]
        elif self.amplitude_mode == "predicted":
            if exposure is None:
                raise ValueError("Predicted amplitude requires a supplied positive exposure")
            exposure = torch.as_tensor(exposure, device=log_L.device, dtype=log_L.dtype).reshape(-1, 1)
            if not bool(torch.isfinite(exposure).all()) or bool((exposure <= 0).any()):
                raise ValueError("Exposure must be positive and finite")
            pooled = (sequence.float() * sequence_mask[..., None]).sum(1) / sequence_mask.sum(1, keepdim=True)
            log_A = exposure.log() + self.amplitude_head(torch.cat((pooled, self.amplitude_embedding(id_datasets)), -1)).float()
        elif self.amplitude_mode == "supplied":
            if supplied_amplitude is None:
                raise ValueError("Supplied mode requires an explicit amplitude")
            value = torch.as_tensor(supplied_amplitude, device=log_L.device, dtype=log_L.dtype).reshape(-1, 1)
            if not bool(torch.isfinite(value).all()) or bool((value <= 0).any()):
                raise ValueError("Supplied amplitude must be positive and finite")
            log_A = value.log()
        else:
            if replica_profiles is None or replica_mask is None:
                raise ValueError("Normalized reference requires calibration replicas")
            valid = replica_mask[..., None] & domain[:, None, :]
            S = torch.where(valid, replica_profiles, 0.0).sum((1, 2)) / valid.sum((1, 2))
            log_A = S.clamp_min(self.min_amplitude).log()[:, None]
        log_mu = torch.where(sequence_mask, log_A + log_shape, 0.0)
        mu = log_mu.exp()
        require_finite(mu, "v2 observation mean")
        log_gamma_effective = torch.where(
            sequence_mask,
            total_correction - (log_shape_norm if (self.shape_orthogonalization or self.amplitude_mode == "observed_mean_normalized") else 0.0),
            0.0,
        )
        extras = {"L_bio": torch.where(sequence_mask, log_L.exp(), 0.0),
                  "log_L_bio": log_L, "log_shape": log_shape, "log_shape_raw": log_shape_raw,
                  "log_shape_norm": log_shape_norm.squeeze(-1), "log_mu": log_mu,
                  "log_gamma": total_correction, "gamma": total_correction.exp(),
                  "log_gamma_effective": log_gamma_effective,
                  "gamma_effective": torch.where(sequence_mask, log_gamma_effective.exp(), 0.0),
                  "log_gamma_relative": delta,
                  "log_gamma_centered_logit": centered_logit,
                  "reference_gauge": self.reference_gauge,
                  "reference_power_tau": self.reference_power_tau,
                  "shape_orthogonalization": self.shape_orthogonalization,
                  "log_amplitude": log_A, "amplitude": log_A.exp(),
                  "profile_mask": domain, "amplitude_diagnostics": solver,
                  "amplitude_uses_calibration_counts": self.amplitude_mode in {"profiled_nb", "profiled_nb_per_replica", "observed_mean_normalized"}}
        return mu, log_alpha, extras
