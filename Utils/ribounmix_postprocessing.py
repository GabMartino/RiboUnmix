"""Canonical Zero-Retraining Two-Readout Post-Processing for RiboUnmix.

Implements the two deployment-ready post-hoc readouts for frozen RiboUnmix
checkpoints using strictly observable quantities—without retraining, simulator
exposure metadata ``E_d``, ground-truth supervision, or test-set leakage:

1. Canonical Scope A (`scope_a_L_tilde`, ``A7_canonical_L_tilde``):
   Observable inverse-variance gauge re-weighting of the pure sequence
   prediction ``(L_bio, gamma)``, closing Proposition 2 post hoc. Double-centres
   ``log gamma_{t,d,i}`` across codons and datasets,
       ``r_{t,d,i} = (log gamma_{t,d,i} - <log gamma_{t,d}>) - D^{-1} sum_e (log gamma_{t,e,i} - <log gamma_{t,e}>)``,
   which is algebraically invariant to the training gauge ``pi``, the power
   exponent ``tau``, and any shared pan-library bias ``sigma_t``. Estimates each
   library's distortion variance ``v_hat_d = mean_t <r_{t,d}^2>`` on held-out
   validation coding sequences, and sets the post-hoc reference weights to the
   simplex minimizer of Proposition 2's residual bias variance
   ``sum_d (pi'_d)^2 v_hat_d``:
       ``pi'_d = v_hat_d^{-1} / sum_e v_hat_e^{-1}``
   (reducing smoothly to ``1 / D`` when ``gamma == 1``). Preserves every
   library's composite simplex shape ``P_{t,d} = N(L'_t * gamma'_{t,d}) = N(L_t * gamma_{t,d})``
   and NB2 training likelihood identically.

2. Canonical Scope B (`scope_b_K_map`, ``B10_canonical_nb2_map``):
   Empirical-Bayes NB2-MAP codon-simplex unmixing when noisy Ribo-seq counts
   ``Y_t`` are observed on the target gene (same input data regime as count
   averaging ``average`` / ``weighted-average``). Solves a 4-step diagonal-Fisher
   Newton update in the zero-sum simplex tangent space around the inverse-variance
   re-weighted prior ``L'_t`` and debiased protocol factors ``gamma'_{t,d}`` with
   observed library scales ``S_bar_{t,d} = mean_i(Y_bar_{t,d,i})`` and uniform
   library likelihood multiplicity ``1 / D``. Guarantees ``K_hat_t -> L'_t``
   smoothly as count depth ``S_bar_{t,d} -> 0``.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def mean_one(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize a 1D nonnegative profile ``x`` to unit arithmetic mean over codons."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"mean_one expects a non-empty 1D array, got shape {arr.shape}")
    m = float(arr.mean())
    if not np.isfinite(m) or m <= eps:
        return np.ones_like(arr, dtype=np.float64)
    return arr / m


def compute_observable_inverse_variance_weights(
    gamma_stacks: Sequence[np.ndarray] | np.ndarray,
    *,
    eps: float = 1e-8,
    return_variances: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute purely observable Proposition-2 inverse-variance gauge weights ``pi'_d``.

    For each transcript's learned correction stack ``gamma_{t,d}`` (shape ``(D, L_t)``),
    computes the double-centred log-distortion residual across codons and libraries:
        g_{t,d,i} = log gamma_{t,d,i} - mean_j(log gamma_{t,d,j})
        r_{t,d,i} = g_{t,d,i} - (1 / D) sum_{e=1}^D g_{t,e,i}.
    Because any gauge shift ``c_{t,i}`` and any shared pan-library bias ``sigma_{t,i}``
    are dataset-invariant at codon ``i``, ``r_{t,d,i} = u_{t,d,i} - u_bar_{t,i}`` is an
    exact algebraic invariant of the pre-training reference weights ``pi`` and exponent
    ``tau``. Estimates each library's distortion variance across transcripts:
        v_hat_d = (1 / |T|) sum_{t in T} mean_i(r_{t,d,i}^2)
    and returns the unique simplex minimizer of Proposition 2's residual
    dataset-specific bias variance ``sum_{d=1}^D (pi'_d)^2 v_hat_d``:
        pi'_d = v_hat_d^{-1} / sum_{e=1}^D v_hat_e^{-1}.

    Uses zero sequencing exposure ``E_d``, zero count QC metadata, zero test-gene
    counts, and zero free tuning hyperparameters. When ``max_d v_hat_d <= eps``
    (e.g. the uncorrected ``gamma == 1`` ablation), returns uniform ``1 / D``.
    """
    if eps <= 0.0 or not np.isfinite(eps):
        raise ValueError(f"eps must be finite and strictly positive, got {eps}")

    if isinstance(gamma_stacks, np.ndarray) and gamma_stacks.ndim == 2:
        stacks_iter: list[np.ndarray] = [gamma_stacks]
    else:
        stacks_iter = list(gamma_stacks)
    if not stacks_iter:
        raise ValueError("gamma_stacks must contain at least one transcript (D, L_t) array")

    first = np.asarray(stacks_iter[0], dtype=np.float64)
    if first.ndim != 2 or first.shape[0] == 0 or first.shape[1] == 0:
        raise ValueError(f"Each gamma_stack must have 2D non-empty shape (D, L_t), got {first.shape}")
    D = first.shape[0]

    v_sum = np.zeros(D, dtype=np.float64)
    n_valid = 0

    for g_raw in stacks_iter:
        g_arr = np.asarray(g_raw, dtype=np.float64)
        if g_arr.ndim != 2 or g_arr.shape[0] != D or g_arr.shape[1] == 0:
            raise ValueError(f"Incompatible gamma_stack shape {g_arr.shape}; expected ({D}, L_t) with L_t > 0")
        if not np.isfinite(g_arr).all():
            raise ValueError("gamma_stack entries must be finite")
        log_g = np.log(np.maximum(g_arr, 1e-12))
        codon_centered = log_g - log_g.mean(axis=1, keepdims=True)
        residual = codon_centered - codon_centered.mean(axis=0, keepdims=True)
        v_sum += np.mean(residual * residual, axis=1)
        n_valid += 1

    v_hat = v_sum / float(n_valid)
    if float(np.max(v_hat)) <= float(eps):
        pi_prime = np.full(D, 1.0 / float(D), dtype=np.float64)
    else:
        inv_v = 1.0 / np.maximum(v_hat, float(eps))
        pi_prime = (inv_v / inv_v.sum()).astype(np.float64)

    if return_variances:
        return pi_prime, v_hat
    return pi_prime


def compute_exposure_normalized_yield_weights(
    quality_df: pd.DataFrame,
    datasets: Sequence[str],
    exposure_key: float | None = None,
    *,
    depth_col: str = "depth",
) -> np.ndarray:
    """[ORACLE DIAGNOSTIC ONLY] Simulator-exposure-normalized yield weights ``M_bar_d / E_d``.

    Retained strictly as an offline synthetic-benchmark diagnostic baseline because
    ``E_d`` (pre-capture library sequencing exposure) is a simulator parameter that
    is not observable in real multi-laboratory Ribo-seq compendia without spike-in
    calibration. Production RiboUnmix post-processing uses
    :func:`compute_observable_inverse_variance_weights` instead.
    """
    names = list(datasets)
    if not names or len(names) != len(set(names)):
        raise ValueError("datasets must be a non-empty sequence of unique library names")
    if "dataset" not in quality_df.columns or depth_col not in quality_df.columns:
        raise ValueError(f"quality_df must contain 'dataset' and {depth_col!r} columns")

    sub = quality_df
    if exposure_key is not None and "exposure" in quality_df.columns:
        mask = np.isclose(
            pd.to_numeric(quality_df["exposure"], errors="raise").to_numpy(dtype=np.float64),
            float(exposure_key),
        )
        sub = quality_df.loc[mask]

    indexed = sub.set_index("dataset")
    if indexed.index.has_duplicates or not set(names) <= set(indexed.index):
        raise ValueError("Missing or duplicate dataset rows in quality_df for requested panel")

    depths = pd.to_numeric(indexed.loc[names, depth_col], errors="raise").to_numpy(dtype=np.float64)
    if "library_exposure" in indexed.columns:
        exposures = pd.to_numeric(indexed.loc[names, "library_exposure"], errors="raise").to_numpy(dtype=np.float64)
    elif "exposure" in indexed.columns:
        exposures = pd.to_numeric(indexed.loc[names, "exposure"], errors="raise").to_numpy(dtype=np.float64)
    else:
        exposures = np.ones(len(names), dtype=np.float64)

    if not np.isfinite(depths).all() or np.any(depths <= 0.0):
        raise ValueError("Training QC depths must be finite and strictly positive")
    if not np.isfinite(exposures).all() or np.any(exposures <= 0.0):
        raise ValueError("Library exposures must be finite and strictly positive")

    eta_hat = depths / exposures
    omega_hat = eta_hat / eta_hat.sum()
    return omega_hat.astype(np.float64)


def compute_yield_weights_from_amplitudes(
    amp_matrix: np.ndarray,
    library_exposures: np.ndarray | None = None,
) -> np.ndarray:
    """Fallback yield-weight estimator from predicted amplitudes ``A_hat_{t,d}``.

    Because RiboUnmix v2 parameterizes ``log A_hat_{t,d} = log E_d + a_omega(X_t, d)``,
    the exposure-normalized ratio ``A_hat_{t,d} / E_d = exp(a_omega(X_t, d))``
    estimates protocol capture efficiency directly from sequence predictions
    without requiring an external QC table or observed test counts.
    """
    amps = np.asarray(amp_matrix, dtype=np.float64)
    if amps.ndim == 1:
        amps = amps[None, :]
    if amps.ndim != 2 or amps.shape[0] == 0 or amps.shape[1] == 0:
        raise ValueError(f"amp_matrix must have shape (N, D) or (D,), got {amps.shape}")
    D = amps.shape[1]
    if library_exposures is None:
        exp_vec = np.ones(D, dtype=np.float64)
    else:
        exp_vec = np.asarray(library_exposures, dtype=np.float64)
        if exp_vec.shape != (D,) or not np.isfinite(exp_vec).all() or np.any(exp_vec <= 0.0):
            raise ValueError("library_exposures must be a positive finite vector of shape (D,)")

    ratios = amps / exp_vec[None, :]
    eta_hat = np.median(ratios, axis=0)
    if not np.isfinite(eta_hat).all() or np.any(eta_hat <= 0.0):
        raise ValueError("Predicted amplitude ratios must be finite and strictly positive")
    return (eta_hat / eta_hat.sum()).astype(np.float64)


def reanchor_power_gauge(
    L_bio: np.ndarray,
    gamma_stack: np.ndarray,
    target_weights: np.ndarray,
    *,
    tau: float = 2.0,
    verify: bool = False,
    atol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ``(L_bio, gamma_stack)`` onto the target power-mean gauge ``target_weights``.

    Parameters
    ----------
    L_bio : np.ndarray, shape (L,)
        Native sequence-predicted biological profile ``L_t``.
    gamma_stack : np.ndarray, shape (D, L)
        Native sequence-predicted relative capture factors ``gamma_{t,d}``.
    target_weights : np.ndarray, shape (D,)
        Positive convex weights ``omega_hat_d`` (summing to 1) defining the
        yield-consistent canonical gauge ``sum_d omega_hat_d * gamma_tilde_{t,d,i}^tau = 1``.
    tau : float, default 2.0
        Power-mean gauge exponent (``tau = 2.0`` is the v2 RMS canonical gauge).
    verify : bool, default False
        If True, verifies exact composite-shape invariance and target gauge satisfaction.

    Returns
    -------
    L_tilde : np.ndarray, shape (L,)
        Yield-reanchored Scope A biological profile ``N(L_bio * c_t)``.
    gamma_tilde : np.ndarray, shape (D, L)
        Corresponding re-anchored capture factors ``gamma_stack / c_t``.
    c_t : np.ndarray, shape (L,)
        Codon-wise multiplicative gauge shift ``(sum_d omega_hat_d * gamma_{t,d}^tau)^{1/tau}``.
    """
    L_arr = mean_one(L_bio)
    g_arr = np.asarray(gamma_stack, dtype=np.float64)
    if g_arr.ndim != 2 or g_arr.shape[1] != L_arr.shape[0]:
        raise ValueError(f"gamma_stack shape {g_arr.shape} incompatible with L_bio shape {L_arr.shape}")
    D = g_arr.shape[0]
    w = np.asarray(target_weights, dtype=np.float64)
    if w.shape != (D,) or not np.isfinite(w).all() or np.any(w < 0.0) or w.sum() <= 0.0:
        raise ValueError("target_weights must be finite, nonnegative, and have positive sum")
    if tau <= 0.0 or not np.isfinite(tau):
        raise ValueError(f"tau must be finite and strictly positive, got {tau}")

    w = w / w.sum()
    g_safe = np.maximum(g_arr, 1e-12)
    c_t = np.power(w @ np.power(g_safe, float(tau)), 1.0 / float(tau))
    c_t = np.maximum(c_t, 1e-12)

    L_tilde = mean_one(L_arr * c_t)
    gamma_tilde = g_safe / c_t[None, :]

    if verify:
        orig_P = np.stack([mean_one(L_arr * g_safe[d]) for d in range(D)], axis=0)
        new_P = np.stack([mean_one(L_tilde * gamma_tilde[d]) for d in range(D)], axis=0)
        max_shape_err = float(np.max(np.abs(orig_P - new_P)))
        gauge_residual = float(np.max(np.abs((w @ np.power(gamma_tilde, float(tau))) - 1.0)))
        if max_shape_err > atol:
            raise AssertionError(f"Gauge invariance violated: max |P_tilde - P| = {max_shape_err:.3e}")
        if gauge_residual > atol:
            raise AssertionError(f"Target gauge residual too large: {gauge_residual:.3e}")

    return L_tilde, gamma_tilde, c_t


def solve_scope_b_nb2_map(
    prior_shape: np.ndarray,
    gamma_stack: np.ndarray,
    y_obs: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    alpha: float = 0.10,
    lam: float = 2.0,
    n_steps: int = 4,
    step_clip: float = 1.5,
    z_clip: float = 8.0,
) -> np.ndarray:
    """Empirical-Bayes NB2-MAP unmixing solver on the codon simplex (Scope B).

    Minimizes the penalized negative-binomial objective in zero-sum log-deviation
    coordinates ``z in R^L`` (``sum_i z_i = 0``) around ``prior_shape = L_tilde_t``
    and ``gamma_stack = gamma_tilde_{t,d}``:

        J_t(z) = sum_{d=1}^D w_d * (1/L) sum_{i=1}^L ell_NB2(Y_{t,d,i}; mu_{t,d,i}(z), alpha)
                 + (lam / (2L)) * ||z||_2^2

    where ``P_{t,d}(z) = N(L_tilde_t * gamma_tilde_{t,d} * exp(z))`` and
    ``mu_{t,d,i}(z) = S_{t,d} * P_{t,d,i}(z)`` with observed count scale
    ``S_{t,d} = mean_i(Y_{t,d,i})``.

    Parameters
    ----------
    prior_shape : np.ndarray, shape (L,)
        Yield-reanchored sequence prior ``L_tilde_t`` (unit mean).
    gamma_stack : np.ndarray, shape (D, L)
        Corresponding re-anchored capture factors ``gamma_tilde_{t,d}``.
    y_obs : np.ndarray, shape (D, L) or (D, R, L)
        Observed replicate-mean count profiles ``Y_bar_{t,d,i}`` of shape ``(D, L)``
        or explicit replicate count profiles ``Y_{t,d,r,i}`` of shape ``(D, R, L)``.
    weights : np.ndarray | None, shape (D,), optional
        Library likelihood multiplicities ``w_d`` (normalized to sum to 1).
        Defaults to uniform ``w_d = 1 / D`` (true joint log-likelihood up to 1/D,
        allowing observed scales ``S_{t,d}`` to weight libraries automatically by
        exact NB2 Fisher information).
    alpha : float, default 0.10
        NB2 dispersion parameter ``alpha >= 0`` in ``Var(Y) = mu + alpha * mu^2``.
    lam : float, default 2.0
        Gaussian prior precision ``lambda > 0`` on log-shape deviations ``z_i``.
    n_steps : int, default 4
        Number of damped diagonal-Fisher simplex-tangent Newton iterations.
    """
    prior = mean_one(prior_shape)
    g_arr = np.maximum(np.asarray(gamma_stack, dtype=np.float64), 1e-12)
    if g_arr.ndim != 2 or g_arr.shape[1] != prior.shape[0]:
        raise ValueError(f"gamma_stack shape {g_arr.shape} incompatible with prior_shape {prior.shape}")
    D, L = g_arr.shape

    y_arr = np.asarray(y_obs, dtype=np.float64)
    if y_arr.ndim == 2:
        if y_arr.shape != (D, L):
            raise ValueError(f"2D y_obs shape {y_arr.shape} must match (D, L) = {(D, L)}")
        y_rep = y_arr[:, None, :]  # (D, 1, L)
    elif y_arr.ndim == 3:
        if y_arr.shape[0] != D or y_arr.shape[2] != L:
            raise ValueError(f"3D y_obs shape {y_arr.shape} incompatible with (D, R, L) for D={D}, L={L}")
        y_rep = y_arr
    else:
        raise ValueError(f"y_obs must be 2D (D, L) or 3D (D, R, L), got shape {y_arr.shape}")

    R = y_rep.shape[1]
    if weights is None:
        w_d = np.full((D, 1, 1), 1.0 / D, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (D,) or not np.isfinite(w).all() or np.any(w < 0.0) or w.sum() <= 0.0:
            raise ValueError("weights must be finite, nonnegative, and have positive sum")
        w_d = (w / w.sum())[:, None, None]

    # Exact zero-count short-circuit: when S_{t,d,r} == 0 everywhere, MAP == prior.
    S_dr = np.maximum(y_rep.mean(axis=2, keepdims=True), 0.0)  # (D, R, 1)
    if float(S_dr.max()) <= 0.0:
        return prior.copy()

    w_dr = w_d / float(R)
    z = np.zeros(L, dtype=np.float64)

    for _ in range(int(n_steps)):
        ez = np.exp(np.clip(z, -z_clip, z_clip))
        ug = prior[None, :] * g_arr * ez[None, :]                # (D, L)
        ug_mean = np.maximum(ug.mean(axis=1, keepdims=True), 1e-12)
        P_d = (ug / ug_mean)[:, None, :]                         # (D, 1, L)
        mu_dr = S_dr * P_d                                       # (D, R, L)
        denom = 1.0 + float(alpha) * mu_dr                       # (D, R, L)
        raw_score = (mu_dr - y_rep) / denom                      # (D, R, L)
        # Project score onto the zero-sum simplex tangent space per (d, r):
        proj_score = raw_score - P_d * raw_score.mean(axis=2, keepdims=True)
        grad = (w_dr * proj_score).sum(axis=(0, 1)) + float(lam) * z
        fisher = (w_dr * (mu_dr / denom)).sum(axis=(0, 1)) + float(lam)
        step = np.clip(grad / np.maximum(fisher, 1e-8), -step_clip, step_clip)
        z = z - step
        z = z - z.mean()

    return mean_one(prior * np.exp(np.clip(z, -z_clip, z_clip)))


def canonical_two_readouts(
    L_bio: np.ndarray,
    gamma_stack: np.ndarray,
    target_weights: np.ndarray,
    y_obs: np.ndarray | None = None,
    *,
    tau: float = 2.0,
    alpha: float = 0.10,
    lam: float = 2.0,
    n_steps: int = 4,
    verify_gauge: bool = False,
) -> dict[str, np.ndarray]:
    """Compute the Canonical Two-Readout Standard ``(L_tilde_t, K_hat_t^{MAP})``."""
    L_tilde, gamma_tilde, c_t = reanchor_power_gauge(
        L_bio,
        gamma_stack,
        target_weights,
        tau=tau,
        verify=verify_gauge,
    )
    out: dict[str, np.ndarray] = {
        "scope_a_L_tilde": L_tilde,
        "gamma_tilde": gamma_tilde,
        "gauge_shift": c_t,
        "yield_weights": np.asarray(target_weights, dtype=np.float64) / np.sum(target_weights),
    }
    if y_obs is not None:
        out["scope_b_K_map"] = solve_scope_b_nb2_map(
            L_tilde,
            gamma_tilde,
            y_obs,
            weights=None,
            alpha=alpha,
            lam=lam,
            n_steps=n_steps,
        )
    return out
