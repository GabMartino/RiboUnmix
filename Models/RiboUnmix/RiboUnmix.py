"""RiboUnmix: multi-dataset ribosome-profiling decomposition model.

Primary observation mean:
    mu_{t,d} = S_{t,d} * P_{t,d},    P_{t,d} = N(L_t * gamma_{t,d}),

where:
- L_t has arithmetic mean one over the valid codon domain and depends solely
  on the coding sequence X_t (dataset-blind shared encoder).
- gamma_{t,d} is a strictly positive dataset-conditioned multiplicative
  correction anchored across a fixed reference panel R with weights pi_d
  (sum_{e in R} pi_e = 1):
    * power_mean (default, tau=2.0) / arithmetic (tau=1.0):
        g_{t,d,i} = a^{raw}_{t,d,i} - <a^{raw}_{t,d}>_domain
        c_{t,i}   = (1 / tau) * log( sum_{e in R} pi_e * exp(tau * g_{t,e,i}) )
        gamma_{t,d,i} = exp(g_{t,d,i} - c_{t,i}),
      guaranteeing sum_{e in R} pi_e * gamma_{t,e,i}^tau == 1 pointwise.
    * geometric (tau -> 0 limit):
        sum_{e in R} pi_e * log(gamma_{t,e,i}) == 0 and <log gamma_{t,d}> == 0.
- P_{t,d} = (L_t * gamma_{t,d}) / <L_t * gamma_{t,d}>_domain lies on the
  mean-one codon simplex (shape_orthogonalization=True), cleanly separating
  positional shape from transcript count scale S_{t,d}.
- S_{t,d} > 0 is the expected count per codon (predicted from pooled sequence
  features, dataset embedding and exposure by default; also supports profiled
  NB2, observed-mean, or explicitly supplied scales).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
import math
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from Models.RiboUnmix.DatasetBiasSubmodel import DatasetBiasSubmodel
from Models.RiboUnmix.SharedProfileModel import SharedProfileModel
from Models.RiboUnmix.amplitude import profile_nb_amplitude
from Models.utils.stable_numerics import masked_logmeanexp, masked_mean, require_finite
from Utils.transcript_batch_metadata import ValidatedTranscriptMetadata


def build_bias_sequence_embedding_tables(
    *,
    nt_encoding: Mapping[str, Sequence[float]],
    codon_to_aa_encoding: Mapping[str, str],
    codon_encoding: Mapping[str, int],
    aa_encoding: Mapping[str, int],
) -> dict[str, object]:
    """Build codon -> nucleotide/amino-acid token lookup tables."""
    num_codons = len(codon_encoding)
    nt_base_to_id = {
        str(base).upper(): int(torch.as_tensor(value).argmax().item())
        for base, value in nt_encoding.items()
    }
    num_nucleotides = len(nt_base_to_id)

    codon_nucleotide_ids = [[0, 0, 0] for _ in range(num_codons)]
    codon_amino_acid_ids = [0 for _ in range(num_codons)]
    for codon, raw_id in codon_encoding.items():
        codon = str(codon).upper().replace("U", "T")
        codon_id = int(raw_id)
        amino_acid_id = int(aa_encoding[str(codon_to_aa_encoding[codon])])
        codon_nucleotide_ids[codon_id] = [nt_base_to_id[base] for base in codon]
        codon_amino_acid_ids[codon_id] = amino_acid_id
    return {
        "num_nucleotides": num_nucleotides,
        "num_amino_acids": len(aa_encoding),
        "codon_nucleotide_ids": codon_nucleotide_ids,
        "codon_amino_acid_ids": codon_amino_acid_ids,
    }


class RiboUnmix(nn.Module):
    """Canonical RiboUnmix decoder with normalized shape and power-mean gauge."""

    # Retained for byte-compatible loading of existing trained checkpoints.
    FORMULATION = "relative_only_v2_20261010"

    def __init__(
        self,
        model_configs: dict,
        *,
        eps: float = 1.0e-8,
        selected_dataset_names: Sequence[str] | None = None,
        selected_dataset_ids: Sequence[int] | None = None,
        reference_dataset_names: Sequence[str] | None = None,
        reference_dataset_ids: Sequence[int] | None = None,
        reference_dataset_quality_weights: Sequence[float] | None = None,
        nt_encoding: Mapping[str, Sequence[float]] | None = None,
        codon_to_aa_encoding: Mapping[str, str] | None = None,
        codon_encoding: Mapping[str, int] | None = None,
        aa_encoding: Mapping[str, int] | None = None,
    ):
        super().__init__()
        if hasattr(model_configs, "_metadata"):
            from omegaconf import OmegaConf

            cfg = OmegaConf.to_container(model_configs, resolve=True)
        else:
            cfg = copy.deepcopy(dict(model_configs))
        decoder_cfg = dict(cfg.get("ribounmix", cfg.get("v2", {})) or {})
        if decoder_cfg.get("shared_technical", False):
            raise ValueError(
                "shared_technical=True belongs to a retired experimental formulation and is unsupported."
            )

        self.eps = float(eps)
        self.selected_dataset_names = tuple(str(x) for x in (selected_dataset_names or ()))
        self.selected_dataset_ids = tuple(int(x) for x in (selected_dataset_ids or ()))
        self.init_gamma = float(cfg.get("init_gamma", 1.0))
        self.gamma_log_init = math.log(self.init_gamma)

        self._configure_gamma_centering(
            cfg,
            reference_dataset_names=reference_dataset_names,
            reference_dataset_ids=reference_dataset_ids,
            reference_dataset_quality_weights=reference_dataset_quality_weights,
        )

        # Decoder options
        self.amplitude_mode = str(decoder_cfg.get("amplitude_mode", "predicted"))
        if self.amplitude_mode not in {
            "profiled_nb",
            "profiled_nb_per_replica",
            "predicted",
            "supplied",
            "observed_mean_normalized",
        }:
            raise ValueError(f"Unknown RiboUnmix amplitude_mode: {self.amplitude_mode!r}")

        default_correction = str(cfg.get("mean_correction", "learned"))
        self.correction_mode = str(decoder_cfg.get("correction_mode", default_correction))
        if self.correction_mode not in {"learned", "unity", "known_capture"}:
            raise ValueError(f"Unknown RiboUnmix correction_mode: {self.correction_mode!r}")
        self.mean_correction = "unity" if self.correction_mode == "unity" else "learned"

        if self.correction_mode == "learned" and self.gamma_centering_mode != "fixed_reference":
            raise ValueError("RiboUnmix learned corrections require deterministic fixed_reference centering")

        self.reference_gauge = str(decoder_cfg.get("reference_gauge", "power_mean"))
        if self.reference_gauge not in {"arithmetic", "power_mean", "geometric", "ungauged"}:
            raise ValueError(
                "Unknown RiboUnmix reference_gauge; expected 'power_mean', 'arithmetic', 'geometric', or 'ungauged'"
            )
        default_tau = 1.0 if self.reference_gauge == "arithmetic" else 2.0
        self.reference_power_tau = float(decoder_cfg.get("reference_power_tau", default_tau))
        if not math.isfinite(self.reference_power_tau) or self.reference_power_tau <= 0.0:
            raise ValueError("reference_power_tau must be finite and strictly positive")

        self.shape_orthogonalization = bool(decoder_cfg.get("shape_orthogonalization", True))
        self.biological_architecture = str(decoder_cfg.get("biological_architecture", "gru"))
        self.relative_architecture = str(decoder_cfg.get("relative_architecture", "gru"))
        if self.biological_architecture not in {"gru", "linear_features"} or self.relative_architecture not in {
            "gru",
            "linear_features",
        }:
            raise ValueError("Unknown RiboUnmix positional architecture")

        self.min_amplitude = float(decoder_cfg.get("min_amplitude", 1e-8))
        if self.min_amplitude <= 0.0:
            raise ValueError("min_amplitude must be positive")

        self.alpha_mode = str(cfg.get("alpha_mode", "fixed")).lower()
        if self.alpha_mode not in {"learned", "fixed"}:
            raise ValueError("model.alpha_mode must be 'learned' or 'fixed'.")
        self.fixed_alpha = float(cfg.get("fixed_alpha", 0.1))
        if not math.isfinite(self.fixed_alpha) or self.fixed_alpha <= 0.0:
            raise ValueError("model.fixed_alpha must be finite and strictly positive.")
        self.log_alpha_min = float(decoder_cfg.get("log_alpha_min", -5.0))
        self.log_alpha_max = float(decoder_cfg.get("log_alpha_max", 1.0))
        if self.log_alpha_min >= self.log_alpha_max:
            raise ValueError("Invalid learned-dispersion bounds")

        # Additional optional sequence features
        feature_config = cfg.get("additional_sequence_features", {}) or {}
        biological_extra_dim = 0
        dataset_bias_extra_dim = 0
        allowed_feature_routes = {"none", "biological", "dataset_bias", "both"}
        for feature_name, raw_spec in feature_config.items():
            spec = dict(raw_spec or {})
            route = str(spec.get("route", "none")).lower()
            if route not in allowed_feature_routes:
                raise ValueError(
                    f"Invalid route {route!r} for sequence feature {feature_name!r}; "
                    f"expected one of {sorted(allowed_feature_routes)}."
                )
            if route == "none":
                continue
            dimension = int(spec.get("dimension", 1))
            if dimension <= 0:
                raise ValueError(f"Feature {feature_name!r} must have a positive dimension.")
            if route in {"biological", "both"}:
                biological_extra_dim += dimension
            if route in {"dataset_bias", "both"}:
                dataset_bias_extra_dim += dimension

        # Shared sequence encoder f_theta
        biological_params = dict(cfg["biological_params"])
        biological_params["input_size"] = int(biological_params["input_size"]) + biological_extra_dim
        biological_params.setdefault("eps", self.eps)
        self.biological_model = SharedProfileModel(config_params=biological_params)

        # Dataset-conditioned encoder psi_phi + dispersion head
        dataset_bias_params = dict(cfg["dataset_bias_params"])
        dataset_bias_params["additional_sequence_feature_dim"] = dataset_bias_extra_dim
        if bool(dataset_bias_params.get("use_nucleotide_amino_acid_embeddings", False)):
            tables = build_bias_sequence_embedding_tables(
                nt_encoding=nt_encoding,
                codon_to_aa_encoding=codon_to_aa_encoding,
                codon_encoding=codon_encoding,
                aa_encoding=aa_encoding,
            )
            dataset_bias_params.update(tables)
        self.position_features = list(dataset_bias_params["position_features"])
        self.position_scale = float(dataset_bias_params.get("position_scale", 5000.0))
        self.position_edge_tau = float(dataset_bias_params.get("position_edge_tau", 30.0))

        self.dataset_bias_model = DatasetBiasSubmodel(config_params=dataset_bias_params)
        if self.alpha_mode == "fixed":
            self.dataset_bias_model.log_sigma_head.requires_grad_(False)
        self.register_buffer(
            "fixed_log_alpha",
            torch.tensor(math.log(self.fixed_alpha), dtype=torch.float32),
            persistent=False,
        )

        # Optional linear diagnostic heads (for synthetic linear-feature controls)
        bio_dim = int(decoder_cfg.get("biological_feature_dim", 2))
        tech_dim = int(decoder_cfg.get("technical_feature_dim", 2))
        num_datasets = int(cfg["dataset_bias_params"]["num_datasets"])
        self.biological_linear = nn.Linear(bio_dim, 1, bias=False)
        self.relative_linear = nn.Embedding(num_datasets, tech_dim)
        nn.init.zeros_(self.biological_linear.weight)
        nn.init.zeros_(self.relative_linear.weight)
        self.biological_linear.requires_grad_(self.biological_architecture == "linear_features")
        self.relative_linear.requires_grad_(
            self.relative_architecture == "linear_features" and self.correction_mode == "learned"
        )
        if self.biological_architecture != "gru":
            self.biological_model.requires_grad_(False)
        if (self.correction_mode != "learned" or self.relative_architecture != "gru") and self.alpha_mode == "fixed":
            self.dataset_bias_model.requires_grad_(False)

        # Predicted count-scale head a_omega
        self.amplitude_embedding = nn.Embedding(num_datasets, 16)
        self.amplitude_head = nn.Sequential(
            nn.Linear(self.biological_model.input_size + 16, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.amplitude_head[-1].weight)
        nn.init.zeros_(self.amplitude_head[-1].bias)
        self.amplitude_head.requires_grad_(self.amplitude_mode == "predicted")
        self.amplitude_embedding.requires_grad_(self.amplitude_mode == "predicted")

    # ============================================================
    # Fixed-reference gauge configuration & checkpoint state
    # ============================================================

    def _configure_gamma_centering(
        self,
        model_configs: dict,
        *,
        reference_dataset_names: Sequence[str] | None,
        reference_dataset_ids: Sequence[int] | None,
        reference_dataset_quality_weights: Sequence[float] | None,
    ) -> None:
        cfg = dict(model_configs.get("gamma_centering", {}) or {})
        mode = str(cfg.get("mode", "fixed_reference")).lower()
        if mode not in {"fixed_reference", "disabled"}:
            raise ValueError("gamma_centering.mode must be 'fixed_reference' or 'disabled'.")
        dataset_constant_scale_gauge = str(
            cfg.get("dataset_constant_scale_gauge", "geometric_mean_one")
        ).lower()
        if dataset_constant_scale_gauge not in {"geometric_mean_one", "disabled"}:
            raise ValueError(
                "gamma_centering.dataset_constant_scale_gauge must be 'geometric_mean_one' or 'disabled'."
            )

        reference_cfg = dict(cfg.get("reference", {}) or {})
        weighting = str(reference_cfg.get("weighting", "equal")).lower()
        if weighting not in {"equal", "quality_rank", "explicit"}:
            raise ValueError("gamma_centering weighting must be 'equal', 'quality_rank', or 'explicit'.")
        quality_rank_power = float(reference_cfg.get("quality_rank_power", 1.0))
        if not math.isfinite(quality_rank_power) or quality_rank_power < 0.0:
            raise ValueError("gamma_centering.quality_rank_power must be finite and nonnegative.")

        chunk_size = int(reference_cfg.get("chunk_size", 32))
        minimum_datasets = int(reference_cfg.get("minimum_datasets", 2))
        if chunk_size <= 0:
            raise ValueError("gamma_centering.reference.chunk_size must be positive.")
        if minimum_datasets < 1:
            raise ValueError("gamma_centering.reference.minimum_datasets must be at least one.")

        names = tuple(str(x) for x in (reference_dataset_names or ()))
        ids = tuple(int(x) for x in (reference_dataset_ids or ()))
        quality = tuple(float(x) for x in (reference_dataset_quality_weights or ()))
        if len(self.selected_dataset_names) != len(self.selected_dataset_ids):
            raise ValueError("Selected experiment dataset names and IDs must have equal length.")
        if len(set(self.selected_dataset_ids)) != len(self.selected_dataset_ids):
            raise ValueError("Duplicate selected experiment dataset IDs are not allowed.")
        if len(names) != len(ids):
            raise ValueError("Resolved gamma reference dataset names and IDs must have equal length.")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate gamma reference dataset IDs are not allowed.")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate gamma reference dataset names are not allowed.")
        if mode == "fixed_reference" and not self.selected_dataset_ids:
            raise ValueError("fixed_reference gamma centering requires selected experiment IDs.")
        inactive_ids = sorted(set(ids) - set(self.selected_dataset_ids))
        if inactive_ids:
            raise ValueError(
                f"Gamma reference IDs must be selected in the current experiment; inactive IDs: {inactive_ids}."
            )
        if quality and len(quality) != len(ids):
            raise ValueError("Resolved gamma reference quality weights must match the reference IDs.")
        if any((not math.isfinite(x)) or x <= 0.0 for x in quality):
            raise ValueError("Resolved gamma reference quality weights must be finite and positive.")
        if mode == "fixed_reference" and not ids:
            raise ValueError("fixed_reference gamma centering requires a resolved reference panel.")

        if weighting == "explicit":
            explicit = dict(reference_cfg.get("explicit_weights", {}) or {})
            if mode != "fixed_reference" or set(explicit) != set(names):
                raise ValueError("Explicit weights must cover exactly the fixed reference dataset identities.")
            final_weights = torch.tensor([float(explicit[name]) for name in names], dtype=torch.float64)
            if not torch.isfinite(final_weights).all() or not (final_weights > 0).all():
                raise ValueError("Explicit reference weights must be finite and strictly positive.")
            if quality_rank_power != 1.0:
                raise ValueError("Explicit reference weights are used as supplied, with power one.")
        elif weighting == "quality_rank" and quality:
            final_weights = torch.as_tensor(quality, dtype=torch.float64).pow(quality_rank_power)
        else:
            final_weights = torch.ones(len(ids), dtype=torch.float64)

        manifest = {
            "dataset_names": list(names),
            "dataset_ids": list(ids),
            "weights": [float(x) for x in final_weights.tolist()],
            "weighting": weighting,
            "quality_rank_power": quality_rank_power,
        }
        manifest_hash = hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        self.gamma_centering_mode = mode
        self.gamma_cross_dataset_centering_enabled = mode != "disabled"
        self.gamma_dataset_constant_scale_gauge = dataset_constant_scale_gauge
        self.gamma_centering_weighting = weighting
        self.gamma_centering_quality_rank_power = quality_rank_power
        self.gamma_reference_chunk_size = chunk_size
        self.gamma_reference_chunk_size_override_on_load = bool(
            reference_cfg.get("chunk_size_override_on_load", False)
        )
        self.gamma_reference_minimum_datasets = minimum_datasets
        self.gamma_reference_dataset_names = names
        self.gamma_reference_manifest_hash = manifest_hash
        self.register_buffer(
            "gamma_reference_dataset_ids",
            torch.as_tensor(ids, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "gamma_selected_dataset_ids",
            torch.as_tensor(self.selected_dataset_ids, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "gamma_reference_weights",
            final_weights.to(dtype=torch.float32),
            persistent=True,
        )

    def set_gamma_centering_mode(self, mode: str) -> None:
        key = str(mode).lower()
        if key not in {"fixed_reference", "disabled"}:
            raise ValueError(f"Unknown gamma-centering mode: {mode!r}.")
        if key == "fixed_reference" and self.gamma_reference_dataset_ids.numel() == 0:
            raise ValueError("Cannot enable fixed_reference without a reference panel.")
        self.gamma_centering_mode = key
        self.gamma_cross_dataset_centering_enabled = key != "disabled"

    def get_extra_state(self) -> dict:
        return {
            "version": 5,
            "mean_correction": self.mean_correction,
            "alpha_mode": self.alpha_mode,
            "fixed_alpha": self.fixed_alpha,
            "raw_log_gamma_bound": self.dataset_bias_model.raw_log_gamma_bound,
            "gamma_centering_mode": self.gamma_centering_mode,
            "gamma_dataset_constant_scale_gauge": self.gamma_dataset_constant_scale_gauge,
            "gamma_reference_dataset_names": list(self.gamma_reference_dataset_names),
            "gamma_reference_manifest_hash": self.gamma_reference_manifest_hash,
            "gamma_centering_weighting": self.gamma_centering_weighting,
            "gamma_centering_quality_rank_power": self.gamma_centering_quality_rank_power,
            "gamma_reference_chunk_size": self.gamma_reference_chunk_size,
            "gamma_reference_minimum_datasets": self.gamma_reference_minimum_datasets,
            "selected_dataset_names": list(self.selected_dataset_names),
            "selected_dataset_ids": list(self.selected_dataset_ids),
        }

    def set_extra_state(self, state: dict | None) -> None:
        if not state:
            return
        self.mean_correction = str(
            state.get("mean_correction", getattr(self, "mean_correction", "learned"))
        )
        if self.mean_correction not in {"learned", "unity"}:
            raise ValueError("Unknown checkpoint mean-correction intervention.")
        current_correction_mode = getattr(self, "correction_mode", "learned")
        if self.mean_correction == "unity":
            self.correction_mode = "unity"
        elif current_correction_mode == "unity":
            self.correction_mode = "learned"
        self.alpha_mode = str(state.get("alpha_mode", self.alpha_mode))
        self.fixed_alpha = float(state.get("fixed_alpha", self.fixed_alpha))
        self.fixed_log_alpha.fill_(math.log(self.fixed_alpha))
        raw_log_gamma_bound = state.get(
            "raw_log_gamma_bound", self.dataset_bias_model.raw_log_gamma_bound
        )
        self.dataset_bias_model.raw_log_gamma_bound = (
            None if raw_log_gamma_bound is None else float(raw_log_gamma_bound)
        )
        if self.dataset_bias_model.raw_log_gamma_bound is not None and (
            not math.isfinite(self.dataset_bias_model.raw_log_gamma_bound)
            or self.dataset_bias_model.raw_log_gamma_bound <= 0.0
        ):
            raise ValueError("Checkpoint raw_log_gamma_bound must be null or finite and positive.")
        self.gamma_centering_mode = str(state.get("gamma_centering_mode", self.gamma_centering_mode))
        self.gamma_cross_dataset_centering_enabled = self.gamma_centering_mode != "disabled"
        self.gamma_dataset_constant_scale_gauge = str(
            state.get("gamma_dataset_constant_scale_gauge", self.gamma_dataset_constant_scale_gauge)
        )
        self.gamma_reference_dataset_names = tuple(
            str(x) for x in state.get("gamma_reference_dataset_names", self.gamma_reference_dataset_names)
        )
        self.gamma_reference_manifest_hash = str(
            state.get("gamma_reference_manifest_hash", self.gamma_reference_manifest_hash)
        )
        self.gamma_centering_weighting = str(
            state.get("gamma_centering_weighting", self.gamma_centering_weighting)
        )
        self.gamma_centering_quality_rank_power = float(
            state.get("gamma_centering_quality_rank_power", self.gamma_centering_quality_rank_power)
        )
        if not getattr(self, "gamma_reference_chunk_size_override_on_load", False):
            self.gamma_reference_chunk_size = int(
                state.get("gamma_reference_chunk_size", self.gamma_reference_chunk_size)
            )
        self.gamma_reference_minimum_datasets = int(
            state.get("gamma_reference_minimum_datasets", self.gamma_reference_minimum_datasets)
        )
        self.selected_dataset_names = tuple(
            str(x) for x in state.get("selected_dataset_names", self.selected_dataset_names)
        )
        self.selected_dataset_ids = tuple(
            int(x) for x in state.get("selected_dataset_ids", self.selected_dataset_ids)
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        for buffer_name in (
            "gamma_reference_dataset_ids",
            "gamma_reference_weights",
            "gamma_selected_dataset_ids",
        ):
            key = prefix + buffer_name
            if key in state_dict:
                setattr(self, buffer_name, state_dict[key].detach().clone())
        selected_ids = self.gamma_selected_dataset_ids.tolist()
        if len(set(selected_ids)) != len(selected_ids):
            raise ValueError("Duplicate selected experiment dataset IDs are not allowed.")
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    # ============================================================
    # Transcript grouping & positional features
    # ============================================================

    @staticmethod
    def _normalize_sample_ids(
        sample_ids: Sequence[str] | torch.Tensor | None,
        batch_size: int,
    ) -> list[str] | None:
        if sample_ids is None:
            return None
        if torch.is_tensor(sample_ids):
            values = sample_ids.detach().cpu().reshape(-1).tolist()
        else:
            values = list(sample_ids)
        if len(values) != int(batch_size):
            raise ValueError(f"Expected {batch_size} sample IDs, got {len(values)}.")
        return [str(value) for value in values]

    @staticmethod
    def _assert_transcript_tensor_consistency(
        *,
        name: str,
        tensor: torch.Tensor | None,
        row_indices: list[int],
    ) -> None:
        if tensor is None or len(row_indices) < 2:
            return
        reference = tensor[row_indices[0]]
        for row_index in row_indices[1:]:
            candidate = tensor[row_index]
            if torch.is_floating_point(reference):
                same = torch.allclose(reference, candidate, rtol=0.0, atol=0.0, equal_nan=True)
            else:
                same = torch.equal(reference, candidate)
            if not same:
                raise ValueError(
                    "Fixed-reference gamma centering requires transcript-invariant "
                    f"{name}, but repeated rows for one transcript differ "
                    f"(rows {row_indices[0]} and {row_index})."
                )

    def make_position_features(self, mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        mask_b = mask.bool()
        B, T = mask_b.shape
        device = mask_b.device

        pos = torch.arange(T, device=device, dtype=dtype).unsqueeze(0).expand(B, T)
        lengths = mask_b.sum(dim=1, keepdim=True).to(dtype=dtype).clamp_min(1.0)
        last_pos = (lengths - 1.0).clamp_min(1.0)
        tau = max(float(self.position_edge_tau), 1.0e-6)

        rel_pos = pos / last_pos
        dist_start = pos
        dist_stop = (lengths - 1.0 - pos).clamp_min(0.0)

        feature_map = {
            "rel_pos": rel_pos,
            "abs_pos": pos / float(self.position_scale),
            "abs_pos_log": torch.log1p(pos)
            / torch.log1p(torch.full((), float(self.position_scale), device=device, dtype=dtype)),
            "start_window": torch.exp(-dist_start / tau),
            "stop_window": torch.exp(-dist_stop / tau),
            "dist_to_start": rel_pos,
            "dist_to_stop": 1.0 - rel_pos,
        }
        missing = [n for n in self.position_features if n not in feature_map]
        if missing:
            raise KeyError(f"Unknown position feature(s): {missing}")

        x_pos = torch.stack([feature_map[n] for n in self.position_features], dim=-1)
        return x_pos * mask_b.unsqueeze(-1).to(dtype=dtype)

    @staticmethod
    def _canonical_transcript_rows(
        transcript_group_index: torch.Tensor,
        *,
        batch_size: int,
    ) -> tuple[torch.Tensor, int]:
        groups = transcript_group_index.reshape(-1).long()
        if groups.numel() != int(batch_size):
            raise ValueError(
                f"transcript_group_index must contain one entry per pair row; got {groups.numel()} for {batch_size}."
            )
        if groups.numel() == 0 or bool(torch.any(groups < 0)):
            raise ValueError("transcript_group_index must be nonempty and nonnegative.")
        unique_groups = torch.unique(groups, sorted=True)
        expected = torch.arange(unique_groups.numel(), device=groups.device, dtype=groups.dtype)
        if not torch.equal(unique_groups, expected):
            raise ValueError("transcript_group_index must be contiguous from zero within each batch.")
        canonical_rows = torch.stack(
            [torch.nonzero(groups == group, as_tuple=False)[0, 0] for group in unique_groups]
        )
        return canonical_rows, int(unique_groups.numel())

    def _forward_biological_unique_transcripts(
        self,
        *,
        x_packed,
        mask_b: torch.Tensor,
        transcript_group_index: torch.Tensor | None,
        validated_transcript_metadata: ValidatedTranscriptMetadata | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        batch_size, maximum_length = mask_b.shape
        if transcript_group_index is None:
            padded, _ = pad_packed_sequence(x_packed, batch_first=True, total_length=maximum_length)
            if padded.shape[0] != batch_size:
                raise ValueError(
                    f"Expected one biological sequence per pair row; got {padded.shape[0]} for {batch_size}."
                )
            return self.biological_model(x_packed, mask_b), padded

        groups = transcript_group_index.to(device=mask_b.device, dtype=torch.long)
        if validated_transcript_metadata is None:
            canonical_rows, unique_count = self._canonical_transcript_rows(groups, batch_size=batch_size)
        else:
            canonical_rows = torch.as_tensor(
                validated_transcript_metadata.canonical_rows, device=mask_b.device, dtype=torch.long
            )
            unique_count = len(validated_transcript_metadata.rows_by_transcript)
        unique_mask = mask_b.index_select(0, canonical_rows)
        unique_padded, _ = pad_packed_sequence(x_packed, batch_first=True, total_length=maximum_length)
        if unique_padded.shape[0] != unique_count:
            raise ValueError(
                f"Expected one biological sequence per transcript group; got {unique_padded.shape[0]} for {unique_count}."
            )

        pair_padded = unique_padded.index_select(0, groups)
        if self.training and float(self.biological_model.dropout) > 0.0:
            pair_lengths = (
                validated_transcript_metadata.lengths
                if validated_transcript_metadata is not None
                else mask_b.sum(dim=1).clamp_min(1).to("cpu")
            )
            pair_packed = pack_padded_sequence(
                pair_padded, pair_lengths, batch_first=True, enforce_sorted=False
            )
            return self.biological_model(pair_packed, mask_b), pair_padded

        biological_unique = self.biological_model(x_packed, unique_mask)
        biological_pairs: dict[str, torch.Tensor] = {}
        for name, value in biological_unique.items():
            biological_pairs[name] = (
                value.index_select(1, groups) if name == "h_n" else value.index_select(0, groups)
            )
        return biological_pairs, pair_padded

    # ============================================================
    # Fixed-reference gamma gauges (power_mean / arithmetic / geometric)
    # ============================================================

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
        """Pointwise pi-weighted tau-power (or arithmetic, tau=1) conservation gauge."""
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
                self._assert_transcript_tensor_consistency(name="codon IDs", tensor=codon_ids, row_indices=indices)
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
            row_matrix = torch.as_tensor(reusable_reference_rows, device=device, dtype=torch.long)
            tilde_reference = tilde_requested_f.index_select(0, row_matrix.reshape(-1)).reshape(
                num_transcripts, reference_count, T
            )
            scaled_reference = tilde_reference if tau == 1.0 else tau * tilde_reference
            lse_by_transcript = torch.logsumexp(
                scaled_reference + log_pi.reshape(1, reference_count, 1), dim=1
            )
            center_by_transcript = (
                lse_by_transcript if tau == 1.0 else (1.0 / tau) * lse_by_transcript
            )
            linear_center_by_transcript = (
                tilde_reference * pi.reshape(1, reference_count, 1)
            ).sum(dim=1)
        else:
            running_lse = torch.full((num_transcripts, T), -torch.inf, device=device, dtype=accum_dtype)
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
                    raw_reference.to(device=device, dtype=accum_dtype) + float(self.gamma_log_init)
                ).reshape(num_transcripts, chunk_count, T)
                tilde_chunk = torch.where(
                    canonical_mask[:, None, :],
                    raw_reference - masked_mean(raw_reference, canonical_domain[:, None, :]),
                    0.0,
                )
                scaled_chunk = tilde_chunk if tau == 1.0 else tau * tilde_chunk
                chunk_lse = torch.logsumexp(
                    scaled_chunk + log_pi_chunk.reshape(1, chunk_count, 1), dim=1
                )
                running_lse = torch.logaddexp(running_lse, chunk_lse)
                linear_center_by_transcript = linear_center_by_transcript + (
                    tilde_chunk * pi_chunk.reshape(1, chunk_count, 1)
                ).sum(dim=1)
            center_by_transcript = running_lse if tau == 1.0 else (1.0 / tau) * running_lse

        center_by_transcript = torch.where(canonical_mask, center_by_transcript, 0.0)
        linear_center_by_transcript = torch.where(canonical_mask, linear_center_by_transcript, 0.0)
        require_finite(center_by_transcript, "reference-panel power-mean log-gamma center")
        center = center_by_transcript.index_select(0, group_index_by_row)
        linear_center = linear_center_by_transcript.index_select(0, group_index_by_row)
        applied = sequence_mask & torch.isfinite(log_gamma_raw)
        log_gamma = torch.where(applied, tilde_requested_f - center, zeros) * mask_f
        centered_logit = torch.where(applied, tilde_requested_f - linear_center, zeros) * mask_f
        return {
            "log_gamma": log_gamma,
            "centered_logit": centered_logit,
            "gamma_center": torch.where(applied, center, zeros) * mask_f,
        }

    def _center_log_gamma_fixed_reference(
        self,
        log_gamma_raw: torch.Tensor,
        *,
        mask_b: torch.Tensor,
        sample_ids: Sequence[str] | torch.Tensor | None,
        id_datasets: torch.Tensor,
        codon_ids: torch.Tensor,
        position_features: torch.Tensor,
        dataset_bias_sequence_features: torch.Tensor | None,
        biological_sequence_features: torch.Tensor | None,
        validated_transcript_metadata: ValidatedTranscriptMetadata | None = None,
    ) -> dict[str, torch.Tensor]:
        """Geometric (tau -> 0) fixed-reference gauge: sum_e pi_e log(gamma_{t,e,i}) = 0."""
        B, T = log_gamma_raw.shape
        device = log_gamma_raw.device
        mask_b = mask_b.bool()
        accum_dtype = torch.float32
        mask_f = mask_b.to(dtype=accum_dtype)
        raw_requested_f = log_gamma_raw.to(dtype=accum_dtype)
        zeros = torch.zeros(B, T, device=device, dtype=accum_dtype)
        reference_ids = self.gamma_reference_dataset_ids.to(device=device)
        reference_weights = self.gamma_reference_weights.to(device=device, dtype=accum_dtype)
        reference_count = int(reference_ids.numel())

        if (
            not self.gamma_cross_dataset_centering_enabled
            or reference_count < self.gamma_reference_minimum_datasets
        ):
            return {"log_gamma": raw_requested_f * mask_f, "gamma_center": zeros}
        if reference_weights.numel() != reference_count:
            raise RuntimeError("Checkpoint gamma reference IDs and weights have different lengths.")
        if not bool((torch.isfinite(reference_weights) & (reference_weights > 0.0)).all()):
            raise RuntimeError("Gamma reference weights must be finite and positive.")

        if validated_transcript_metadata is not None:
            rows_by_transcript = validated_transcript_metadata.rows_by_transcript
            canonical_rows = validated_transcript_metadata.canonical_rows
            group_index_by_row = torch.as_tensor(
                validated_transcript_metadata.group_indices, device=device, dtype=torch.long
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
                self._assert_transcript_tensor_consistency(name="codon IDs", tensor=codon_ids, row_indices=indices)
                self._assert_transcript_tensor_consistency(
                    name="valid-position mask", tensor=mask_b, row_indices=indices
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
        canonical_mask = mask_b.index_select(0, canonical_index)
        canonical_codons = codon_ids.index_select(0, canonical_index)
        canonical_position = position_features.index_select(0, canonical_index)
        canonical_optional = (
            None
            if dataset_bias_sequence_features is None
            else dataset_bias_sequence_features.index_select(0, canonical_index)
        )
        num_transcripts = len(canonical_rows)
        weighted_sum = torch.zeros(num_transcripts, T, device=device, dtype=accum_dtype)
        weighted_positional_mean_sum = torch.zeros(num_transcripts, device=device, dtype=accum_dtype)
        weight_sum = reference_weights.sum()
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

        reference_mask = canonical_mask.to(dtype=accum_dtype).unsqueeze(1)
        reference_valid_len = reference_mask.sum(dim=2).clamp_min(1.0)
        if can_reuse_requested_reference:
            row_matrix = torch.as_tensor(reusable_reference_rows, device=device, dtype=torch.long)
            raw_reference = raw_requested_f.index_select(0, row_matrix.reshape(-1)).reshape(
                num_transcripts, reference_count, T
            )
            weighted_sum = (raw_reference * reference_weights.reshape(1, reference_count, 1)).sum(dim=1)
            reference_positional_mean = (raw_reference * reference_mask).sum(dim=2) / reference_valid_len
            weighted_positional_mean_sum = (
                reference_positional_mean * reference_weights.reshape(1, reference_count)
            ).sum(dim=1)
        else:
            for start in range(0, reference_count, chunk_size):
                stop = min(start + chunk_size, reference_count)
                ids_chunk = reference_ids[start:stop]
                weights_chunk = reference_weights[start:stop]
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
                    raw_reference.to(device=device, dtype=accum_dtype) + float(self.gamma_log_init)
                ).reshape(num_transcripts, chunk_count, T)
                weighted_sum = weighted_sum + (
                    raw_reference * weights_chunk.reshape(1, chunk_count, 1)
                ).sum(dim=1)
                reference_positional_mean = (raw_reference * reference_mask).sum(dim=2) / reference_valid_len
                weighted_positional_mean_sum = weighted_positional_mean_sum + (
                    reference_positional_mean * weights_chunk.reshape(1, chunk_count)
                ).sum(dim=1)

        require_finite(weighted_sum, "reference-panel log-gamma sum")
        center_by_transcript = weighted_sum / weight_sum.clamp_min(self.eps)
        a_bar_by_transcript = weighted_positional_mean_sum / weight_sum.clamp_min(self.eps)
        center = center_by_transcript.index_select(0, group_index_by_row)
        applied = mask_b & torch.isfinite(log_gamma_raw)
        requested_valid_len = mask_f.sum(dim=1).clamp_min(1.0)
        requested_positional_mean = (
            torch.where(applied, raw_requested_f, zeros) * mask_f
        ).sum(dim=1) / requested_valid_len
        a_bar = a_bar_by_transcript.index_select(0, group_index_by_row)
        positional_shift = (
            requested_positional_mean - a_bar
            if self.gamma_dataset_constant_scale_gauge == "geometric_mean_one"
            else torch.zeros_like(requested_positional_mean)
        )
        positional_shift_2d = positional_shift.reshape(-1, 1).expand(B, T)
        log_gamma = torch.where(applied, raw_requested_f - center - positional_shift_2d, zeros) * mask_f
        return {
            "log_gamma": log_gamma,
            "gamma_center": torch.where(applied, center, zeros) * mask_f,
        }

    # ============================================================
    # Forward pass
    # ============================================================

    def forward(
        self,
        x_packed,
        codon_ids: torch.Tensor,
        id_datasets: torch.Tensor,
        mask: torch.Tensor,
        target: torch.Tensor | None = None,
        sample_ids=None,
        transcript_group_index=None,
        dataset_bias_sequence_features=None,
        dataset_quality_weights=None,
        validated_transcript_metadata=None,
        *,
        profile_mask=None,
        replica_profiles=None,
        replica_mask=None,
        known_capture=None,
        biological_features=None,
        technical_features=None,
        supplied_amplitude=None,
        exposure=None,
    ):
        sequence_mask = mask.bool()
        domain = sequence_mask if profile_mask is None else profile_mask.bool() & sequence_mask
        if not bool(domain.any(dim=1).all()):
            raise ValueError("Every profile needs a nonempty normalization domain")
        if transcript_group_index is not None:
            first = torch.full(
                (int(transcript_group_index.max()) + 1,),
                domain.shape[0],
                dtype=torch.long,
                device=domain.device,
            )
            first.scatter_reduce_(
                0,
                transcript_group_index,
                torch.arange(domain.shape[0], device=domain.device),
                reduce="amin",
                include_self=True,
            )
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
                x_packed=x_packed,
                mask_b=sequence_mask,
                transcript_group_index=transcript_group_index,
                validated_transcript_metadata=validated_transcript_metadata,
            )
            raw_bio = bio["log_L_bio"]

        log_L = raw_bio - masked_logmeanexp(raw_bio, domain)
        log_L = torch.where(sequence_mask, log_L, 0.0)
        position = self.make_position_features(sequence_mask, log_L.dtype)

        need_bias = (
            self.correction_mode == "learned" and self.relative_architecture == "gru"
        ) or self.alpha_mode == "learned"
        bias = {}
        if need_bias:
            lengths = {"cpu_lengths": validated_transcript_metadata.lengths} if validated_transcript_metadata else {}
            bias = self.dataset_bias_model(
                dataset_ids=id_datasets,
                mask=sequence_mask,
                codon_ids=codon_ids,
                position_features=position,
                sequence_features=dataset_bias_sequence_features,
                embedding_center_ids=self.gamma_selected_dataset_ids,
                compute_log_sigma=self.alpha_mode == "learned",
                **lengths,
            )

        log_alpha = (
            bias["log_sigma"].float().clamp(self.log_alpha_min, self.log_alpha_max)
            if self.alpha_mode == "learned"
            else self.fixed_log_alpha.expand_as(log_L)
        )

        delta = torch.zeros_like(log_L)
        centered_logit = torch.zeros_like(log_L)
        if self.correction_mode == "learned":
            if self.reference_gauge == "ungauged":
                # Diagnostic NB2-loss ungauged trunk control: keeps identical dual-branch
                # architecture, NB2 loss, and shape orthogonalization, but omits all
                # cross-dataset gauge centering c_{t,i} (retaining only invisible
                # per-transcript log mean zero).
                if self.relative_architecture == "linear_features":
                    if technical_features is None:
                        raise ValueError("Linear correction requires technical_features")
                    tf = technical_features.float()
                    raw_req = (tf * self.relative_linear(id_datasets).float()[:, None, :]).sum(-1)
                    tilde_req = torch.where(sequence_mask, raw_req - masked_mean(raw_req, domain), 0.0)
                else:
                    raw = bias["gamma_raw"].float() + float(self.gamma_log_init)
                    tilde_req = torch.where(sequence_mask, raw - masked_mean(raw, domain), 0.0)
                delta = tilde_req
                centered_logit = tilde_req
            elif self.reference_gauge in {"arithmetic", "power_mean"}:
                if self.relative_architecture == "linear_features":
                    if technical_features is None:
                        raise ValueError("Linear correction requires technical_features")
                    tf = technical_features.float()
                    raw_req = (tf * self.relative_linear(id_datasets).float()[:, None, :]).sum(-1)
                    tilde_req = torch.where(sequence_mask, raw_req - masked_mean(raw_req, domain), 0.0)
                    raw_ref = torch.einsum(
                        "btd,rd->brt", tf, self.relative_linear(self.gamma_reference_dataset_ids).float()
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
                        sequence_mask, tilde_req - (tilde_ref * pi[None, :, None]).sum(dim=1), 0.0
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
                    centered = self._center_log_gamma_fixed_reference(
                        raw,
                        mask_b=sequence_mask,
                        sample_ids=sample_ids,
                        id_datasets=id_datasets,
                        codon_ids=codon_ids,
                        position_features=position,
                        dataset_bias_sequence_features=dataset_bias_sequence_features,
                        biological_sequence_features=sequence,
                        validated_transcript_metadata=validated_transcript_metadata,
                    )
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
            solver = profile_nb_amplitude(
                log_shape,
                replica_profiles,
                domain,
                replica_mask,
                log_alpha,
                min_amplitude=self.min_amplitude,
            )
            log_A = solver["log_amplitude"]
        elif self.amplitude_mode == "predicted":
            if exposure is None:
                exposure = torch.ones((log_L.shape[0], 1), device=log_L.device, dtype=log_L.dtype)
            exposure = torch.as_tensor(exposure, device=log_L.device, dtype=log_L.dtype).reshape(-1, 1)
            if not bool(torch.isfinite(exposure).all()) or bool((exposure <= 0).any()):
                raise ValueError("Exposure must be positive and finite")
            pooled = (sequence.float() * sequence_mask[..., None]).sum(1) / sequence_mask.sum(1, keepdim=True)
            log_A = exposure.log() + self.amplitude_head(
                torch.cat((pooled, self.amplitude_embedding(id_datasets)), -1)
            ).float()
        elif self.amplitude_mode == "supplied":
            if supplied_amplitude is None:
                raise ValueError("Supplied mode requires an explicit amplitude")
            value = torch.as_tensor(supplied_amplitude, device=log_L.device, dtype=log_L.dtype).reshape(-1, 1)
            if not bool(torch.isfinite(value).all()) or bool((value <= 0).any()):
                raise ValueError("Supplied amplitude must be positive and finite")
            log_A = value.log()
        else:
            if replica_profiles is None and target is not None:
                replica_profiles = target[:, None, :] if target.ndim == 2 else target
                replica_mask = torch.ones(
                    (replica_profiles.shape[0], replica_profiles.shape[1]),
                    device=log_L.device,
                    dtype=torch.bool,
                )
            if replica_profiles is None or replica_mask is None:
                raise ValueError("Normalized reference requires calibration replicas")
            valid = replica_mask[..., None] & domain[:, None, :]
            S = torch.where(valid, replica_profiles, 0.0).sum((1, 2)) / valid.sum((1, 2))
            log_A = S.clamp_min(self.min_amplitude).log()[:, None]

        log_mu = torch.where(sequence_mask, log_A + log_shape, 0.0)
        mu = log_mu.exp()
        require_finite(mu, "RiboUnmix observation mean")
        log_gamma_effective = torch.where(
            sequence_mask,
            total_correction
            - (log_shape_norm if (self.shape_orthogonalization or self.amplitude_mode == "observed_mean_normalized") else 0.0),
            0.0,
        )
        extras = {
            "L_bio": torch.where(sequence_mask, log_L.exp(), 0.0),
            "log_L_bio": log_L,
            "log_shape": log_shape,
            "log_shape_raw": log_shape_raw,
            "log_shape_norm": log_shape_norm.squeeze(-1),
            "log_mu": log_mu,
            "log_gamma": total_correction,
            "gamma": total_correction.exp(),
            "log_gamma_effective": log_gamma_effective,
            "gamma_effective": torch.where(sequence_mask, log_gamma_effective.exp(), 0.0),
            "log_gamma_relative": delta,
            "log_gamma_centered_logit": centered_logit,
            "reference_gauge": self.reference_gauge,
            "reference_power_tau": self.reference_power_tau,
            "shape_orthogonalization": self.shape_orthogonalization,
            "log_amplitude": log_A,
            "amplitude": log_A.exp(),
            "profile_mask": domain,
            "amplitude_diagnostics": solver,
            "amplitude_uses_calibration_counts": self.amplitude_mode
            in {"profiled_nb", "profiled_nb_per_replica", "observed_mean_normalized"},
        }
        return mu, log_alpha, extras
