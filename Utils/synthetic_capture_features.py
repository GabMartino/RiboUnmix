"""Sequence-visible fragment capture; no observations or oracle q enter features."""
from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any

import numpy as np
from scipy.special import expit, log_expit


def stable_seed(*items: Any) -> int:
    """128-bit, typed JSON address; independent of paths, ordering and Python hash."""
    address = json.dumps(items, separators=(",", ":"), ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(address).digest()[:16], "little")


def motif_names(length: int) -> list[str]:
    return ["".join(m) for m in itertools.product("ACGT", repeat=length)]


def make_coefficients(design: dict[str, Any], frequencies: dict[str, float]) -> dict[str, Any]:
    D, M = len(design["libraries"]), 4 ** int(design["motif_length"])
    r = design["retention"]
    seed = int(design["coefficient_seed"])
    families = sorted({lib["family"] for lib in design["libraries"]})

    def normal(label: str, shape: tuple[int, ...], sd: float) -> list:
        rng = np.random.Generator(np.random.PCG64(stable_seed(seed, "coefficients", label)))
        return rng.normal(0.0, sd, size=shape).tolist()

    rng = np.random.Generator(np.random.PCG64(stable_seed(seed, "coefficients", "mixtures")))
    mixtures = rng.dirichlet(np.full(len(design["candidate_boundaries"]), r["mixture_concentration"]), size=D)
    return {
        "schema_version": 1,
        "calibration_status": "constructed stress settings; not empirical protocol efficiencies",
        "coefficient_seed": seed,
        "motif_order": motif_names(int(design["motif_length"])),
        "library_order": [lib["name"] for lib in design["libraries"]],
        "family_order": families,
        "theta5": normal("theta5", (D, M), r["motif_sd"]),
        "theta3": normal("theta3", (D, M), r["motif_sd"]),
        "length5": normal("length5", (D, M), r["length_motif_sd"]),
        "length3": normal("length3", (D, M), r["length_motif_sd"]),
        "gc": normal("gc", (D, 3), r["gc_sd"]),
        "pair5": normal("pair5", (D, r["pair_rank"], M), r["pair_sd"]),
        "pair3": normal("pair3", (D, r["pair_rank"], M), r["pair_sd"]),
        "family5": normal("family5", (len(families), M), 1.0),
        "mixtures": mixtures.tolist(),
        "feature_frequencies": frequencies,
    }


def fragment_features(codons: list[str], design: dict[str, Any]) -> dict[str, Any]:
    """Complete CDS fragments only; shared boundary support across mechanisms."""
    if not codons or any(len(c) != 3 or set(c) - set("ACGT") for c in codons):
        raise ValueError("Expected nonempty canonical DNA sense codons")
    # Caller removes the terminal stop. Preserve internal TGA positions in the
    # source CDS; the existing K is aligned to these coordinates. Do not
    # truncate or reinterpret those triplets.
    sequence = "".join(codons)
    boundaries = [tuple(p) for p in design["candidate_boundaries"]]
    fixed = tuple(design["fixed_boundary"])
    all_boundaries = list(dict.fromkeys(boundaries + [fixed]))
    indices = np.arange(len(codons), dtype=np.int32)
    valid = np.ones(len(codons), dtype=bool)
    for u, v in all_boundaries:
        valid &= (3 * indices - u >= 0) & (3 * indices + 3 + v <= len(sequence))
    take = indices[valid]
    alphabet = {c: i for i, c in enumerate("ACGT")}
    k = int(design["motif_length"])

    def encode(fragment: str) -> int:
        result = 0
        for base in fragment:
            result = 4 * result + alphabet[base]
        return result

    fields = {}
    for u, v in all_boundaries:
        fragments = [sequence[3 * i - u:3 * i + 3 + v] for i in take]
        if any(len(f) != u + 3 + v for f in fragments):
            raise AssertionError("A fragment was truncated")
        fields[(u, v)] = (
            np.array([encode(f[:k]) for f in fragments], dtype=np.int32),
            np.array([encode(f[-k:]) for f in fragments], dtype=np.int32),
            np.array([(f.count("G") + f.count("C")) / len(f) for f in fragments]),
        )
    return {"positions": indices, "complete_fragment_mask": valid, "fields": fields,
            "gc_third": np.array([c[2] in "GC" for c in codons], dtype=float),
            "a_first": np.array([c[0] == "A" for c in codons], dtype=float)}


def capture_effects(features: dict[str, Any], mechanism: dict[str, Any],
                    design: dict[str, Any], coefficients: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return physical capture probabilities and relative unbalanced log effects.

    Incomplete fragments get the zero-score baseline efficiency, hence zero
    relative effect. They are retained, not cropped or assigned invented UTRs.
    """
    D, n = len(design["libraries"]), len(features["positions"])
    valid, kind = features["complete_fragment_mask"], mechanism["kind"]
    r, strength = design["retention"], float(design["strength"])
    if kind == "no_bias":
        return np.ones((D, n)), np.zeros((D, n))
    fixed = tuple(design["fixed_boundary"])
    boundaries = [fixed] if kind in {"end_motifs", "protocol_families"} else [tuple(p) for p in design["candidate_boundaries"]]
    theta5, theta3 = np.asarray(coefficients["theta5"]), np.asarray(coefficients["theta3"])
    eta5, eta3, eta = float(r["eta_5prime"]), float(r["eta_3prime"]), float(r["eta_joint"])
    baseline_log = float(log_expit(eta)) if kind == "interactions" else float(log_expit(eta5) + log_expit(eta3))
    probability = np.zeros((D, int(valid.sum())))
    mixtures = np.asarray(coefficients["mixtures"])
    for index, (u, v) in enumerate(boundaries):
        m5, m3, gc = features["fields"][(u, v)]
        if kind == "interactions":
            length = u + 3 + v
            t = (length - 29.5) / 1.5
            score = theta5[:, m5] + theta3[:, m3]
            score += t * (np.asarray(coefficients["length5"])[:, m5] + np.asarray(coefficients["length3"])[:, m3])
            if mechanism.get("gc", False):
                x = 2 * gc - 1
                basis = np.stack([x, x ** 2, x ** 3])
                score += np.asarray(coefficients["gc"]) @ basis
            if mechanism.get("pair", False):
                a, b = np.asarray(coefficients["pair5"]), np.asarray(coefficients["pair3"])
                score += (a[:, :, m5] * b[:, :, m3]).sum(axis=1)
            retained = expit(eta + strength * score)
        else:
            retained = expit(eta5 + strength * theta5[:, m5]) * expit(eta3 + strength * theta3[:, m3])
        weight = np.ones(D) if len(boundaries) == 1 else mixtures[:, index]
        probability += weight[:, None] * retained
    capture = np.full((D, n), np.exp(baseline_log))
    capture[:, valid] = probability
    if kind == "protocol_families":
        p = coefficients["feature_frequencies"]["a_first"]
        common_score = strength * r["shared_strength"] * (features["a_first"][valid] - p) / np.sqrt(p * (1 - p))
        common_retention = expit(common_score)
        family_indices = [coefficients["family_order"].index(lib["family"]) for lib in design["libraries"]]
        m5 = features["fields"][fixed][0]
        family_score = np.asarray(coefficients["family5"])[family_indices][:, m5]
        family_retention = expit(strength * r["family_strength"] * family_score)
        capture[:, valid] *= common_retention[None, :] * family_retention
        baseline_log += 2 * float(log_expit(0.0))
        capture[:, ~valid] = np.exp(baseline_log)
    if np.any(capture <= 0) or np.any(capture > 1) or not np.isfinite(capture).all():
        raise ValueError("Capture probability must be finite and in (0,1]")
    logs = np.log(capture) - baseline_log
    if not np.allclose(logs[:, ~valid], 0, atol=1e-14):
        raise AssertionError("Neutral boundary convention failed")
    return capture, logs


def mean_one(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if not np.isfinite(v).all() or np.any(v <= 0):
        raise ValueError("Oracle shapes must be strictly positive and finite")
    return v / v.mean(axis=-1, keepdims=True)


def sample_nb2(mu: np.ndarray, alpha: float, seed: int) -> np.ndarray:
    if alpha <= 0 or not np.isfinite(alpha) or np.any(mu <= 0) or not np.isfinite(mu).all():
        raise ValueError("NB2 means and dispersion must be finite and positive")
    size = 1 / alpha
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = rng.negative_binomial(size, size / (size + mu))
    if counts.max(initial=0) > np.iinfo(np.int32).max:
        raise OverflowError("Count does not fit int32")
    return counts.astype(np.int32)
