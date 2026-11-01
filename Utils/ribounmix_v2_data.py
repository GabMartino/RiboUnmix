"""Sequence-only v2 controls and adapter for the existing replica dataloader."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from Utils.synthetic_capture_features import capture_effects, fragment_features
from Utils.transcript_batch_metadata import ValidatedTranscriptMetadata


def control_features(codons: list[str], design: dict, *, overlap: bool = False):
    """Two planted biological and two technical features, plus exact support.

    Biology uses the next (A-site) codon. Technical features use a fixed
    fragment's 5' motif and GC fraction. These are constructed controls;
    their interpretation is not a general exclusion of biological GC effects.
    """
    features = fragment_features(codons, design)
    n = len(codons)
    bio = np.zeros((n, 2), dtype=np.float64)
    for i, codon in enumerate(codons[1:]):
        bio[i] = (float(codon[0] == "A"), float(codon[2] in "GC"))
    tech = np.zeros((n, 2), dtype=np.float64)
    positions = features["complete_fragment_mask"]
    m5, _, gc = features["fields"][tuple(design["fixed_boundary"])]
    tech[positions, 0] = (m5 // 16 == 0).astype(float)
    tech[positions, 1] = 2 * gc - 1
    if overlap:
        tech[:, 0] = bio[:, 0]
    return bio, tech, features


def balanced_log_bias(technical: np.ndarray, support: np.ndarray) -> np.ndarray:
    value = technical @ np.array([0.9, -0.5])
    value = value - value[support].mean()
    return np.where(support, value, 0.0)


def structured_capture(technical: np.ndarray, support: np.ndarray):
    """Planted shared and relative log effects for four structured libraries."""
    shared = technical @ np.array([0.55, -0.4])
    shared -= shared[support].mean()
    relative = np.array([[0.5, 0.2], [-0.5, -0.2], [0.2, -0.5], [-0.2, 0.5]]) @ technical.T
    relative -= relative[:, support].mean(axis=1, keepdims=True)
    shared = np.where(support, shared, 0.0)
    relative = np.where(support[None, :], relative, 0.0)
    capture = np.exp(shared[None, :] + relative - 4.0)
    if np.any(capture > 1):
        raise ValueError("Structured capture exceeds physical probability one")
    return capture, shared, relative


class RiboUnmixv2BatchAdapter:
    """Attach features without routing K, expected means, or counts to encoders.

    Physical capture uses generating coefficients only in the named oracle
    arm. Other arms receive deterministic features from sequence alone.
    """
    def __init__(self, codon_encoding: dict, dataset_encoding: dict,
                 capture_design: dict, coefficients: dict, panel: str,
                 support: str = "complete_fragments", known_capture: bool = False):
        if support not in {"complete_fragments", "full_cds"}:
            raise ValueError(f"Unknown v2 support: {support}")
        self.codons = {int(v): k for k, v in codon_encoding.items()}
        self.datasets = {int(v): k for k, v in dataset_encoding.items()}
        self.design, self.coefficients, self.panel = capture_design, coefficients, panel
        self.support, self.known_capture = support, known_capture

    def __call__(self, raw: tuple | dict) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        dataset_ids, ids, packed, target, lengths, mask, codon_ids, css, weights, ranks, quality, groups = raw[:12]
        tail = list(raw[12:])
        execution = None
        if tail and (tail[-1] is None or isinstance(tail[-1], dict)):
            execution = tail.pop()
        metadata = tail.pop() if tail and isinstance(tail[-1], ValidatedTranscriptMetadata) else None
        bias_features = tail.pop(0) if len(tail) == 3 else None
        if len(tail) != 2:
            raise ValueError("Expected raw replica tensors in v2 batch")
        replicas, replica_mask = tail
        B, T = mask.shape
        bio = torch.zeros(B, T, 2)
        tech = torch.zeros(B, T, 2)
        domain = torch.zeros_like(mask, dtype=torch.bool)
        capture = torch.ones(B, T)
        cached = {}
        for row, tid in enumerate(ids):
            if tid not in cached:
                sequence = [self.codons[int(i)] for i in codon_ids[row, :int(lengths[row])]]
                b, t, f = control_features(sequence, self.design, overlap=self.panel == "shared_overlap")
                cached[tid] = (b, t, f, {})
            b, t, f, captures = cached[tid]
            n = len(b)
            support = f["complete_fragment_mask"] if self.support == "complete_fragments" else np.ones(n, dtype=bool)
            if not support.any():
                raise ValueError(f"No eligible v2 positions for {tid}")
            bio[row, :n] = torch.from_numpy(b).float()
            tech[row, :n] = torch.from_numpy(t).float()
            domain[row, :n] = torch.from_numpy(support)
            if self.known_capture:
                name = self.datasets[int(dataset_ids[row])]
                if self.panel == "balanced_capture":
                    u = balanced_log_bias(t, f["complete_fragment_mask"])
                    sign = 1 if name.endswith("positive") else -1
                    c = np.exp(sign * u - 2.0)
                elif self.panel in {"shared_separated", "shared_overlap"}:
                    c = structured_capture(t, f["complete_fragment_mask"])[0][int(name.rsplit("_", 1)[1])]
                elif name == "artificial_ground_truth":
                    c = np.ones(n)
                else:
                    matched = [(m, j) for m in self.design["mechanisms"] for j, lib in enumerate(self.design["libraries"])
                               if name == f"artificial_{m['name']}_{lib['name']}"]
                    if len(matched) != 1:
                        raise ValueError(f"Unknown generating library {name}")
                    mechanism, library = matched[0]
                    if mechanism["name"] not in captures:
                        captures[mechanism["name"]] = capture_effects(f, mechanism, self.design, self.coefficients)[0]
                    c = captures[mechanism["name"]][library]
                capture[row, :n] = torch.from_numpy(c).float()
        return {"id_datasets": dataset_ids, "sample_ids": ids, "x_packed": packed,
                "target": target, "mask": mask, "codon_ids": codon_ids,
                "transcript_group_index": groups, "dataset_quality_weights": quality,
                "dataset_bias_sequence_features": bias_features,
                "validated_transcript_metadata": metadata, "replica_profiles": replicas,
                "replica_mask": replica_mask, "profile_mask": domain,
                "known_capture": capture if self.known_capture else None,
                "biological_features": bio, "technical_features": tech,
                "sample_weights": weights,
                "execution_microbatch_metadata": execution}
