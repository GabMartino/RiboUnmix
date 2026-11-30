from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from Models.utils.stable_numerics import require_finite
from Models.utils.gru_failure_capture import begin_gru_capture, attach_gru_capture
from Models.utils.gru_tbptt import gru_tbptt
from Models.utils.gru_precision import gru_precision_context

from Models.RiboUnmix.submodels.DatasetLogSigmaHead import DatasetLogSigmaHead
from Models.RiboUnmix.submodels.DatasetMultiplicativeAllocationBiasHead import (
    DatasetMultiplicativeAllocationBiasHead,
)


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(int(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class BiGRUContextEncoder(nn.Module):
    """
    Bidirectional GRU context encoder for the dataset-bias branch.

    It maps [B, C_in, T] -> [B, C_out, T]. This is a *separate* encoder from
    the biological BiGRU on purpose: gamma must stay an independent function
    of (sequence, dataset_id), so an XAI attribution on gamma resolves to the
    sequence directly and never flows through biology-derived features. That
    keeps `L_bio <- GRU_bio(seq)` and `gamma <- GRU_bias(seq, dataset)` cleanly
    separable at interpretation time.

    Padding is handled with packed sequences: a bidirectional GRU run on padded
    input would let the backward pass integrate padding into the valid region.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        precision: str = "inherit",
        failure_capture_dir: str | None = None,
        tbptt_window: int = 0,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.out_channels = 2 * self.hidden_size  # bidirectional
        self.precision = str(precision).strip().lower()
        self.failure_capture_dir = failure_capture_dir
        self.tbptt_window = int(tbptt_window)
        if self.tbptt_window != tbptt_window or self.tbptt_window < 0:
            raise ValueError("context_gru_tbptt_window must be a non-negative integer (0 = full BPTT).")
        if self.precision not in {"inherit", "float32"}:
            raise ValueError(
                "dataset_bias_params.context_gru_precision must be 'inherit' "
                "or 'float32'."
            )

        self.rnn = nn.GRU(
            input_size=self.in_channels,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=float(dropout) if self.num_layers > 1 else 0.0,
        )
        self.output_norm = ChannelLayerNorm(self.out_channels)
        if self.tbptt_window and self.rnn.dropout:
            raise ValueError("Bias GRU TBPTT requires context_gru_dropout=0; head dropout is unchanged.")
        if self.tbptt_window and self.failure_capture_dir:
            raise ValueError("Whole-GRU failure capture is not compatible with TBPTT window states.")

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        cpu_lengths: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        # CUDA AMP is protected even for legacy precision='inherit'. Cover
        # full BPTT, TBPTT, reference-panel calls, and the output LayerNorm.
        with gru_precision_context(
            self.rnn, x, force_float32=self.precision == "float32"
        ) as recurrent_input:
            return self._forward_impl(recurrent_input, mask, cpu_lengths)

    def _run_rnn_single_chunk(
        self,
        seq: torch.Tensor,
        mask_b: torch.Tensor | None,
        lengths: tuple[int, ...] | torch.Tensor,
        *,
        truncated: bool,
    ) -> torch.Tensor:
        T = seq.shape[1]
        if truncated and T > self.tbptt_window:
            return gru_tbptt(self.rnn, seq, lengths, self.tbptt_window)
        if mask_b is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                seq, lengths, batch_first=True, enforce_sorted=False
            )
            capture = bool(self.failure_capture_dir and self.training and torch.is_grad_enabled())
            before = begin_gru_capture(self.rnn, packed) if capture else None
            out_packed, _ = self.rnn(packed)
            if capture:
                attach_gru_capture(self.rnn, packed, out_packed, before, self.failure_capture_dir)
            out, _ = nn.utils.rnn.pad_packed_sequence(
                out_packed, batch_first=True, total_length=T
            )
            return out
        if self.failure_capture_dir and self.training and torch.is_grad_enabled():
            raise ValueError("GRU failure capture requires a mask/packed-sequence input.")
        out, _ = self.rnn(seq)
        return out

    def _forward_impl(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        cpu_lengths: tuple[int, ...] | None,
    ) -> torch.Tensor:
        # x: [B, C_in, T] -> GRU wants [B, T, C_in]
        seq = x.transpose(1, 2)
        B, T, _ = seq.shape

        truncated = self.tbptt_window > 0 and self.training and torch.is_grad_enabled()
        if mask is not None:
            mask_b = mask.bool()
            lengths = (
                cpu_lengths
                if cpu_lengths is not None
                else mask_b.sum(dim=1).clamp_min(1).to("cpu")
            )
        else:
            mask_b = None
            lengths = (T,) * B

        # Guard AMD ROCm / MIOpen's signed int32 RNN reserve-space limit (~262k tokens
        # for a 2-layer bidirectional hidden=128 GRU, which otherwise throws
        # `MIOpen Error: tensor.cpp:96: Lengths must be > 0 / miopenStatusBadParm`).
        # Splitting along batch rows is 100% mathematically identical in forward & backward.
        max_rnn_tokens = 96_000
        if B > 1 and (B * max(T, 1)) > max_rnn_tokens:
            chunk_b = max(1, max_rnn_tokens // max(T, 1))
            out_chunks = []
            for start in range(0, B, chunk_b):
                stop = min(start + chunk_b, B)
                seq_c = seq[start:stop]
                mask_c = None if mask_b is None else mask_b[start:stop]
                lengths_c = lengths[start:stop]
                out_chunks.append(
                    self._run_rnn_single_chunk(seq_c, mask_c, lengths_c, truncated=truncated)
                )
            out = torch.cat(out_chunks, dim=0)
        else:
            out = self._run_rnn_single_chunk(seq, mask_b, lengths, truncated=truncated)

        out = out.transpose(1, 2)  # [B, C_out, T]
        out = self.output_norm(out)
        if mask_b is not None:
            out = out * mask_b.to(dtype=out.dtype).unsqueeze(1)
        return out


class DatasetBiasSubmodel(nn.Module):

    def __init__(
        self,
        config_params: dict,
    ):
        super().__init__()

        self.position_features = list(config_params["position_features"])
        self.position_dim = len(self.position_features)

        self.codon_embeddings_size = int(config_params["codon_embeddings_size"])
        self.use_nucleotide_amino_acid_embeddings = bool(
            config_params.get("use_nucleotide_amino_acid_embeddings", False)
        )
        self.dataset_embeddings_size = int(config_params["dataset_embeddings_size"])
        self.num_datasets = int(config_params["num_datasets"])
        self.num_codons = int(config_params["num_codons"])
        self.additional_sequence_feature_dim = int(
            config_params.get("additional_sequence_feature_dim", 0)
        )
        raw_log_gamma_bound = config_params.get("raw_log_gamma_bound")
        self.raw_log_gamma_bound = (
            None
            if raw_log_gamma_bound is None
            else float(raw_log_gamma_bound)
        )
        if self.raw_log_gamma_bound is not None and (
            not math.isfinite(self.raw_log_gamma_bound)
            or self.raw_log_gamma_bound <= 0.0
        ):
            raise ValueError(
                "dataset_bias_params.raw_log_gamma_bound must be null or a "
                "finite, strictly positive number."
            )
        self.dataset_embedding = nn.Embedding(
            self.num_datasets,
            self.dataset_embeddings_size,
        )

        self.codon_embedding = nn.Embedding(
            self.num_codons,
            self.codon_embeddings_size,
        )

        nucleotide_feature_dim = 0
        amino_acid_feature_dim = 0
        if self.use_nucleotide_amino_acid_embeddings:
            nucleotide_embeddings_size = int(config_params["nucleotide_embeddings_size"])
            amino_acid_embeddings_size = int(config_params["amino_acid_embeddings_size"])
            num_nucleotides = int(config_params["num_nucleotides"])
            num_amino_acids = int(config_params["num_amino_acids"])
            codon_nucleotide_ids = torch.as_tensor(
                config_params["codon_nucleotide_ids"], dtype=torch.long
            )
            codon_amino_acid_ids = torch.as_tensor(
                config_params["codon_amino_acid_ids"], dtype=torch.long
            )
            self.nucleotide_embedding = nn.Embedding(
                num_nucleotides,
                nucleotide_embeddings_size,
            )
            self.amino_acid_embedding = nn.Embedding(
                num_amino_acids,
                amino_acid_embeddings_size,
            )
            self.register_buffer("codon_nucleotide_ids", codon_nucleotide_ids)
            self.register_buffer("codon_amino_acid_ids", codon_amino_acid_ids)
            nucleotide_feature_dim = 3 * nucleotide_embeddings_size
            amino_acid_feature_dim = amino_acid_embeddings_size

        # This branch deliberately owns a GRU separate from the biological GRU,
        # preserving gamma as a function of only (sequence, dataset_id).
        encoder_in = (
            self.codon_embeddings_size
            + nucleotide_feature_dim
            + amino_acid_feature_dim
            + self.dataset_embeddings_size
            + self.additional_sequence_feature_dim
        )
        self.local_context_gru = BiGRUContextEncoder(
            in_channels=encoder_in,
            hidden_size=int(config_params.get("context_gru_hidden_size", 128)),
            num_layers=int(config_params.get("context_gru_num_layers", 2)),
            dropout=float(config_params.get("context_gru_dropout", 0.0)),
            precision=config_params.get("context_gru_precision", "inherit"),
            failure_capture_dir=config_params.get("context_gru_failure_capture_dir"),
            tbptt_window=config_params.get("context_gru_tbptt_window", 0),
        )
        self.context_dim = self.local_context_gru.out_channels

        head_input_size = (
            self.dataset_embeddings_size
            + self.context_dim
            + self.position_dim
        )
        self.observation_bias_head = DatasetMultiplicativeAllocationBiasHead(
            config_params=config_params.get(
            "dataset_multiplicative_allocation_bias_submodule_params"),
            input_size=head_input_size,
        )

        log_sigma_cfg = dict(config_params["dataset_log_sigma_submodule_params"])
        self.log_sigma_head = DatasetLogSigmaHead(config_params=log_sigma_cfg, input_size=head_input_size)

    def forward(
        self,
        dataset_ids: torch.Tensor,
        mask: torch.Tensor,
        codon_ids: torch.Tensor,
        position_features: torch.Tensor,
        sequence_features: torch.Tensor | None = None,
        compute_log_sigma: bool = True,
        embedding_center_ids: torch.Tensor | None = None,
        cpu_lengths: tuple[int, ...] | None = None,
    ) -> dict[str, torch.Tensor]:
        B, T = codon_ids.shape

        device = codon_ids.device
        # Do not round the trainable embeddings to BF16 and then cast back
        # inside the GRU: that would leave a low-precision edge in backward.
        # The observation/alpha heads below still follow the outer AMP context.
        dtype = (
            torch.float32
            if self.local_context_gru.precision == "float32"
            else position_features.dtype
        )
        mask_b = mask.bool()
        mask_f = mask_b.to(dtype=dtype)

        dataset_ids = dataset_ids.to(device=device, dtype=torch.long)
        dataset_weight = self.dataset_embedding.weight
        if embedding_center_ids is None:
            embedding_center = dataset_weight.mean(dim=0, keepdim=True)
        else:
            embedding_center_ids = embedding_center_ids.to(
                device=dataset_weight.device,
                dtype=torch.long,
            ).reshape(-1)
            if embedding_center_ids.numel() == 0:
                raise ValueError("embedding_center_ids cannot be empty when provided.")
            # Distinctness is validated on the host when the selected-ID buffer
            # is built; re-checking here cost one GPU sync per call.
            embedding_center = dataset_weight.index_select(
                0, embedding_center_ids
            ).mean(dim=0, keepdim=True)
        dataset_weight = dataset_weight - embedding_center
        dataset_emb = F.embedding(dataset_ids, dataset_weight).to(dtype=dtype)
        dataset_emb = dataset_emb.unsqueeze(1).expand(B, T, -1)

        codon_ids = codon_ids.to(device=device, dtype=torch.long)
        codon_emb = self.codon_embedding(codon_ids).to(dtype=dtype)
        codon_emb = codon_emb * mask_f.unsqueeze(-1)

        encoder_features = [dataset_emb, codon_emb]
        if self.use_nucleotide_amino_acid_embeddings:
            nucleotide_ids = self.codon_nucleotide_ids[codon_ids]
            nucleotide_emb = self.nucleotide_embedding(nucleotide_ids).reshape(B, T, -1)
            amino_acid_ids = self.codon_amino_acid_ids[codon_ids]
            amino_acid_emb = self.amino_acid_embedding(amino_acid_ids)
            encoder_features.extend(
                [
                    nucleotide_emb.to(dtype=dtype) * mask_f.unsqueeze(-1),
                    amino_acid_emb.to(dtype=dtype) * mask_f.unsqueeze(-1),
                ]
            )
        if self.additional_sequence_feature_dim > 0:
            if sequence_features is None:
                raise ValueError(
                    "The dataset-bias branch expects additional sequence features "
                    f"with dimension {self.additional_sequence_feature_dim}, but none "
                    "were provided."
                )
            if sequence_features.shape != (
                B,
                T,
                self.additional_sequence_feature_dim,
            ):
                raise ValueError(
                    "Unexpected dataset-bias sequence feature shape: got "
                    f"{tuple(sequence_features.shape)}, expected "
                    f"{(B, T, self.additional_sequence_feature_dim)}."
                )
            sequence_features = sequence_features.to(device=device, dtype=dtype)
            sequence_features = sequence_features * mask_f.unsqueeze(-1)
            encoder_features.append(sequence_features)
        encoder_input = torch.cat(encoder_features, dim=-1).transpose(1, 2)
        local_context = self.local_context_gru(
            encoder_input,
            mask=mask_b,
            cpu_lengths=cpu_lengths,
        ).transpose(1, 2)
        features = [dataset_emb, local_context, position_features]
        x = torch.cat(features, dim=-1)
        x = x * mask_f.unsqueeze(-1)

        out = self.observation_bias_head(
            x=x,
            mask=mask_b,
        )
        # The head already zeroes padded positions, and clamping keeps them at 0.
        raw_log_gamma = out["gamma_raw"]
        require_finite(raw_log_gamma, "unbounded dataset log-gamma scores")
        if self.raw_log_gamma_bound is None:
            bounded_log_gamma = raw_log_gamma
            bound_active = torch.zeros_like(mask_b)
        else:
            bound = float(self.raw_log_gamma_bound)
            bounded_log_gamma = raw_log_gamma.clamp(min=-bound, max=bound)
            bound_active = mask_b & (raw_log_gamma.abs() > bound)
        out["gamma_raw"] = bounded_log_gamma
        out["gamma_raw_bound_active_fraction"] = (
            bound_active.to(dtype=dtype).sum(dim=1)
            / mask_f.sum(dim=1).clamp_min(1.0)
        )

        if compute_log_sigma:
            # Dispersion sees the exact same dataset-conditioned context values,
            # but its NB2 gradients stop here. The alpha-specific head remains
            # fully trainable; gamma keeps the attached `x` path above.
            log_sigma_out = self.log_sigma_head(
                x=x.detach(),
                mask=mask_b,
            )
            log_sigma = log_sigma_out["log_sigma"]  # [B, T]
            log_sigma = torch.where(mask_b, log_sigma, torch.zeros_like(log_sigma))
            out["log_sigma"] = log_sigma

        return out
