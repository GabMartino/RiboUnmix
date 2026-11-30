"""Likelihood estimation of a positive amplitude shared by count replicas."""
from __future__ import annotations

import torch


def implicit_nb_log_amplitude(
    solution: dict[str, torch.Tensor],
    log_shape: torch.Tensor,
    counts: torch.Tensor,
    profile_mask: torch.Tensor,
    replica_mask: torch.Tensor,
    log_alpha: torch.Tensor,
) -> torch.Tensor:
    """Attach the first derivative of the fitted NB2 log amplitude.

    NB NLL uses the envelope derivative and needs no such graph. A downstream
    non-scale-invariant term (NB-VST PCC) does need d eta / d theta, however.
    At an interior stationary point this is -score_theta / score_eta.
    The expression below has the same forward value as the solver, and the
    correct first derivative. It is not a higher-order derivative operator.
    """
    valid = profile_mask[:, None, :].bool() & replica_mask[:, :, None].bool()
    eta = solution["log_amplitude"].detach().double()[:, 0]
    la = log_alpha.double()[:, None, :]
    z = eta[:, None, None] + log_shape.double()[:, None, :] + la
    y = counts.detach().double()
    inv = torch.sigmoid(-z)
    mean_term = torch.sigmoid(z) * (-la).exp()
    score = torch.where(valid, mean_term - y * inv, 0.0).sum((1, 2))
    curvature = torch.where(valid, mean_term * inv * (1 + la.exp() * y), 0.0).sum((1, 2))
    implicit = eta - (score - score.detach()) / curvature.detach().clamp_min(torch.finfo(torch.float64).tiny)
    implicit = torch.where(solution["at_lower_bound"], eta, implicit)
    return implicit.to(log_shape.dtype)[:, None]


@torch.no_grad()
def profile_nb_amplitude(
    log_shape: torch.Tensor,
    counts: torch.Tensor,
    profile_mask: torch.Tensor,
    replica_mask: torch.Tensor,
    log_alpha: torch.Tensor,
    *,
    min_amplitude: float = 1e-8,
    iterations: int = 48,
    tolerance: float = 1e-9,
) -> dict[str, torch.Tensor]:
    """Solve the strictly convex NB2 amplitude problem in log amplitude.

    Shapes: log_shape/log_alpha/mask [B,T], counts [B,R,T], replica_mask [B,R].
    The score is sum((mu-y)/(1+alpha*mu)), over valid positions and replicas.
    A safeguarded Newton solve uses FP64, then verifies score convergence.
    The solution is detached: the envelope derivative of the profiled NLL
    uses the original, differentiable shape/dispersion at this solution.

    All-zero cells attain the explicitly constrained minimum amplitude.
    No count pseudocount is introduced. Supplied counts must be raw counts.
    """
    if min_amplitude <= 0 or iterations < 1 or tolerance <= 0:
        raise ValueError("Invalid amplitude solver settings")
    if counts.ndim != 3 or counts.shape[::2] != log_shape.shape:
        raise ValueError("Expected counts [B,R,T] and log_shape [B,T]")
    if replica_mask.shape != counts.shape[:2] or profile_mask.shape != log_shape.shape:
        raise ValueError("Amplitude masks have incompatible shapes")
    valid = replica_mask.bool().unsqueeze(-1) & profile_mask.bool().unsqueeze(1)
    if not bool(valid.any(dim=(1, 2)).all()):
        raise ValueError("Each amplitude needs at least one valid replica and position")
    y = counts.detach().double()
    if not bool(torch.isfinite(y[valid]).all()) or bool((y[valid] < 0).any()):
        raise ValueError("Amplitude estimation requires finite nonnegative counts")
    shape = log_shape.detach().double()
    la = log_alpha.detach().double().expand_as(shape)
    if not bool(torch.isfinite(shape[profile_mask]).all() & torch.isfinite(la[profile_mask]).all()):
        raise FloatingPointError("Nonfinite amplitude shape or dispersion")
    floor = shape.new_tensor(min_amplitude).log()
    total_y = torch.where(valid, y, 0.0).sum(dim=(1, 2))
    zero = total_y == 0
    # The Poisson estimate is an initialization, not an imposed total equality.
    log_sum_shape = torch.logsumexp(shape.masked_fill(~profile_mask.bool(), -torch.inf), dim=1)
    log_r = replica_mask.sum(dim=1).double().log()
    initial = (total_y.clamp_min(min_amplitude).log() - log_sum_shape - log_r).clamp_min(floor)

    def score(eta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lm = eta[:, None, None] + shape[:, None, :]
        z = lm + la[:, None, :]
        # mu/(1+alpha*mu) = sigmoid(z)/alpha avoids materializing large mu.
        inv = torch.sigmoid(-z)
        mean_term = torch.sigmoid(z) * (-la[:, None, :]).exp()
        residual = mean_term - y * inv
        curvature = mean_term * inv * (1 + la[:, None, :].exp() * y)
        return (torch.where(valid, residual, 0.0).sum(dim=(1, 2)),
                torch.where(valid, curvature, 0.0).sum(dim=(1, 2)))

    lo = floor.expand_as(initial).clone()
    hi = initial + 16.0
    low_score, _ = score(lo)
    at_floor = zero | (low_score >= 0)
    for _ in range(8):
        hs, _ = score(hi)
        hi = torch.where(hs < 0, hi + 16.0, hi)
    if bool((score(hi)[0] < 0).any()):
        raise FloatingPointError("Could not bracket the NB amplitude optimum")
    eta = torch.minimum(torch.maximum(initial, lo), hi)
    for _ in range(iterations):
        sc, curv = score(eta)
        converged = sc.abs() <= tolerance * (1 + total_y)
        lo = torch.where((sc < 0) & ~converged, eta, lo)
        hi = torch.where((sc >= 0) & ~converged, eta, hi)
        candidate = eta - sc / curv.clamp_min(torch.finfo(curv.dtype).tiny)
        inside = torch.isfinite(candidate) & (candidate > lo) & (candidate < hi)
        eta = torch.where(converged, eta, torch.where(inside, candidate, (lo + hi) / 2))
    eta = torch.where(at_floor, floor, eta)
    sc, _ = score(eta)
    if bool(((sc.abs() > tolerance * (1 + total_y)) & ~at_floor).any()):
        raise FloatingPointError("NB amplitude solve did not converge")
    return {"log_amplitude": eta.to(log_shape.dtype).unsqueeze(1),
            "score": sc, "at_lower_bound": at_floor}
