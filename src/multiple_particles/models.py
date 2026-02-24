"""Social-force model utilities and gradients for multi-particle simulation.

This module provides:
- Distance helpers with numerical safeguards
- Isotropic pairwise social penalties and gradients
- Anisotropic (velocity-dependent) social penalty and gradient
- Convenience routines for summing social gradients for one particle

Notation:
- xi, xj: particle positions in R^2
- vi: particle i velocity in R^2
- r = xi - xj
- d = ||r||
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional

import numpy as np
from numpy.typing import NDArray

Array2 = NDArray[np.float64]


# -----------------------------
# Basic geometry / numerics
# -----------------------------


def _as_vec2(x: NDArray[np.floating]) -> Array2:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.shape[0] != 2:
        raise ValueError(f"Expected a 2D vector, got shape {arr.shape}.")
    return arr


def safe_norm(v: NDArray[np.floating], eps: float = 1e-12) -> float:
    """Return ||v|| with lower bound eps to avoid division by zero."""
    vv = np.asarray(v, dtype=np.float64).reshape(-1)
    return float(max(np.linalg.norm(vv), eps))


def unit(v: NDArray[np.floating], eps: float = 1e-12) -> Array2:
    """Return normalized vector v / ||v|| with safeguard."""
    vv = _as_vec2(v)
    n = safe_norm(vv, eps=eps)
    return vv / n


# -----------------------------
# Isotropic scalar penalties φ(d)
# -----------------------------


def phi_inverse_distance(d: float, p: int = 2, eps: float = 1e-3) -> float:
    """φ(d) = 1 / (d + eps)^p  for p in {1, 2, ...}."""
    if p < 1:
        raise ValueError("p must be >= 1")
    return float(1.0 / ((d + eps) ** p))


def dphi_dd_inverse_distance(d: float, p: int = 2, eps: float = 1e-3) -> float:
    """dφ/dd for inverse-distance penalty."""
    if p < 1:
        raise ValueError("p must be >= 1")
    return float(-p / ((d + eps) ** (p + 1)))


def phi_exponential(d: float, A: float = 1.0, B: float = 0.5) -> float:
    """φ(d) = A * exp(-d / B), B > 0."""
    if B <= 0:
        raise ValueError("B must be > 0")
    return float(A * np.exp(-d / B))


def dphi_dd_exponential(d: float, A: float = 1.0, B: float = 0.5) -> float:
    """dφ/dd for exponential penalty."""
    if B <= 0:
        raise ValueError("B must be > 0")
    return float(-(A / B) * np.exp(-d / B))


def phi_quadratic_personal_space(d: float, R: float = 0.6) -> float:
    """φ(d) = 0.5 * (R - d)^2 if d <= R else 0."""
    if R <= 0:
        raise ValueError("R must be > 0")
    if d <= R:
        return float(0.5 * (R - d) ** 2)
    return 0.0


def dphi_dd_quadratic_personal_space(d: float, R: float = 0.6) -> float:
    """dφ/dd for quadratic personal-space penalty."""
    if R <= 0:
        raise ValueError("R must be > 0")
    if d <= R:
        # d/d(d) [0.5 (R-d)^2] = -(R-d)
        return float(-(R - d))
    return 0.0


# -----------------------------
# Isotropic pairwise costs
# -----------------------------


def social_cost_isotropic(
    xi: NDArray[np.floating],
    xj: NDArray[np.floating],
    *,
    model: Literal["inverse", "exponential", "quadratic"] = "exponential",
    p: int = 2,
    eps: float = 1e-3,
    A: float = 1.0,
    B: float = 0.5,
    R: float = 0.6,
) -> float:
    """Pairwise isotropic social cost C_ij = φ(||xi - xj||)."""
    xi2, xj2 = _as_vec2(xi), _as_vec2(xj)
    d = safe_norm(xi2 - xj2, eps=eps)

    if model == "inverse":
        return phi_inverse_distance(d, p=p, eps=eps)
    if model == "exponential":
        return phi_exponential(d, A=A, B=B)
    if model == "quadratic":
        return phi_quadratic_personal_space(d, R=R)

    raise ValueError(f"Unknown isotropic model '{model}'.")


def social_grad_isotropic_wrt_xi(
    xi: NDArray[np.floating],
    xj: NDArray[np.floating],
    *,
    model: Literal["inverse", "exponential", "quadratic"] = "exponential",
    p: int = 2,
    eps: float = 1e-3,
    A: float = 1.0,
    B: float = 0.5,
    R: float = 0.6,
) -> Array2:
    """Gradient ∇_{xi} C_ij for isotropic cost C_ij = φ(d), d = ||xi-xj||.

    ∇_{xi} C_ij = (dφ/dd) * (xi - xj)/d
    """
    xi2, xj2 = _as_vec2(xi), _as_vec2(xj)
    r = xi2 - xj2
    d = safe_norm(r, eps=eps)
    rhat = r / d

    if model == "inverse":
        dphi = dphi_dd_inverse_distance(d, p=p, eps=eps)
    elif model == "exponential":
        dphi = dphi_dd_exponential(d, A=A, B=B)
    elif model == "quadratic":
        dphi = dphi_dd_quadratic_personal_space(d, R=R)
    else:
        raise ValueError(f"Unknown isotropic model '{model}'.")

    return np.asarray(dphi * rhat, dtype=np.float64)


# -----------------------------
# Anisotropic pairwise costs
# -----------------------------


@dataclass(frozen=True)
class AnisotropicParams:
    """Parameters for anisotropic social model."""

    beta: float = 1.0
    eps: float = 1e-3

    # Underlying isotropic φ(d) model
    base_model: Literal["inverse", "exponential", "quadratic"] = "exponential"
    p: int = 2
    A: float = 1.0
    B: float = 0.5
    R: float = 0.6


def _base_phi_and_dphi(
    d: float,
    *,
    base_model: Literal["inverse", "exponential", "quadratic"],
    p: int,
    eps: float,
    A: float,
    B: float,
    R: float,
) -> tuple[float, float]:
    if base_model == "inverse":
        return phi_inverse_distance(d, p=p, eps=eps), dphi_dd_inverse_distance(d, p=p, eps=eps)
    if base_model == "exponential":
        return phi_exponential(d, A=A, B=B), dphi_dd_exponential(d, A=A, B=B)
    if base_model == "quadratic":
        return phi_quadratic_personal_space(d, R=R), dphi_dd_quadratic_personal_space(d, R=R)
    raise ValueError(f"Unknown base_model '{base_model}'.")


def social_cost_anisotropic(
    xi: NDArray[np.floating],
    xj: NDArray[np.floating],
    vi: NDArray[np.floating],
    params: Optional[AnisotropicParams] = None,
) -> float:
    """Anisotropic pairwise cost:

        C_ani(i,j) = [1 + beta * max(0, vhat_i · rhat_ij)] * φ(d_ij)

    where rhat_ij points from i to j.
    """
    if params is None:
        params = AnisotropicParams()

    xi2, xj2, vi2 = _as_vec2(xi), _as_vec2(xj), _as_vec2(vi)
    eps = params.eps

    r_ij = xj2 - xi2
    d = safe_norm(r_ij, eps=eps)
    rhat_ij = r_ij / d
    vhat_i = unit(vi2, eps=eps)

    phi, _ = _base_phi_and_dphi(
        d,
        base_model=params.base_model,
        p=params.p,
        eps=params.eps,
        A=params.A,
        B=params.B,
        R=params.R,
    )

    directional = float(np.dot(vhat_i, rhat_ij))
    g = max(0.0, directional)  # front-only sensitivity
    w = 1.0 + params.beta * g
    return float(w * phi)


def social_grad_anisotropic_wrt_xi(
    xi: NDArray[np.floating],
    xj: NDArray[np.floating],
    vi: NDArray[np.floating],
    params: Optional[AnisotropicParams] = None,
) -> Array2:
    """Gradient ∇_{xi} C_ani(i,j), treating vi as fixed for this step.

    C = w * φ(d)
    w = 1 + beta * max(0, s), s = vhat · rhat_ij, rhat_ij=(xj-xi)/d

    ∇C = (∇w) φ + w ∇φ
    with:
      ∇φ = (dφ/dd) * (xi-xj)/d
      If s <= 0: ∇w = 0
      If s >  0: ∇w = beta * ∇s
                ∇s = -(I - rhat rhat^T) vhat / d
    """
    if params is None:
        params = AnisotropicParams()

    xi2, xj2, vi2 = _as_vec2(xi), _as_vec2(xj), _as_vec2(vi)
    eps = params.eps

    r = xi2 - xj2
    d = safe_norm(r, eps=eps)
    rhat = r / d  # from j -> i
    rhat_ij = -rhat  # from i -> j
    vhat = unit(vi2, eps=eps)

    phi, dphi = _base_phi_and_dphi(
        d,
        base_model=params.base_model,
        p=params.p,
        eps=params.eps,
        A=params.A,
        B=params.B,
        R=params.R,
    )

    # isotropic part
    grad_phi = dphi * rhat

    # directional weight
    s = float(np.dot(vhat, rhat_ij))
    if s <= 0.0 or params.beta == 0.0:
        w = 1.0
        grad_w = np.zeros(2, dtype=np.float64)
    else:
        w = 1.0 + params.beta * s
        I = np.eye(2, dtype=np.float64)
        # ds/dxi = -(I - rhat_ij rhat_ij^T) vhat / d
        proj = I - np.outer(rhat_ij, rhat_ij)
        grad_s = -(proj @ vhat) / d
        grad_w = params.beta * grad_s

    grad = grad_w * phi + w * grad_phi
    return np.asarray(grad, dtype=np.float64)


# -----------------------------
# Aggregate social terms
# -----------------------------


def total_social_cost_for_i(
    i: int,
    X: NDArray[np.floating],
    V: Optional[NDArray[np.floating]] = None,
    *,
    mode: Literal["isotropic", "anisotropic"] = "isotropic",
    isotropic_model: Literal["inverse", "exponential", "quadratic"] = "exponential",
    p: int = 2,
    eps: float = 1e-3,
    A: float = 1.0,
    B: float = 0.5,
    R: float = 0.6,
    anisotropic_params: Optional[AnisotropicParams] = None,
) -> float:
    """Sum of pairwise social costs for particle i: Σ_{j!=i} C(i,j)."""
    X2 = np.asarray(X, dtype=np.float64)
    if X2.ndim != 2 or X2.shape[1] != 2:
        raise ValueError("X must have shape (N, 2).")
    n = X2.shape[0]
    if not (0 <= i < n):
        raise IndexError("i out of bounds.")

    total = 0.0
    xi = X2[i]

    if mode == "isotropic":
        for j in range(n):
            if j == i:
                continue
            total += social_cost_isotropic(
                xi,
                X2[j],
                model=isotropic_model,
                p=p,
                eps=eps,
                A=A,
                B=B,
                R=R,
            )
        return float(total)

    if mode == "anisotropic":
        if V is None:
            raise ValueError("V is required for anisotropic mode.")
        V2 = np.asarray(V, dtype=np.float64)
        if V2.shape != X2.shape:
            raise ValueError("V must have same shape as X: (N, 2).")
        if anisotropic_params is None:
            anisotropic_params = AnisotropicParams(
                beta=1.0,
                eps=eps,
                base_model=isotropic_model,
                p=p,
                A=A,
                B=B,
                R=R,
            )
        for j in range(n):
            if j == i:
                continue
            total += social_cost_anisotropic(xi, X2[j], V2[i], anisotropic_params)
        return float(total)

    raise ValueError(f"Unknown mode '{mode}'.")


def total_social_grad_for_i(
    i: int,
    X: NDArray[np.floating],
    V: Optional[NDArray[np.floating]] = None,
    *,
    mode: Literal["isotropic", "anisotropic"] = "isotropic",
    isotropic_model: Literal["inverse", "exponential", "quadratic"] = "exponential",
    p: int = 2,
    eps: float = 1e-3,
    A: float = 1.0,
    B: float = 0.5,
    R: float = 0.6,
    anisotropic_params: Optional[AnisotropicParams] = None,
) -> Array2:
    """Gradient of summed social cost for particle i:
    ∇_{xi} Σ_{j!=i} C(i,j).
    """
    X2 = np.asarray(X, dtype=np.float64)
    if X2.ndim != 2 or X2.shape[1] != 2:
        raise ValueError("X must have shape (N, 2).")
    n = X2.shape[0]
    if not (0 <= i < n):
        raise IndexError("i out of bounds.")

    xi = X2[i]
    g = np.zeros(2, dtype=np.float64)

    if mode == "isotropic":
        for j in range(n):
            if j == i:
                continue
            g += social_grad_isotropic_wrt_xi(
                xi,
                X2[j],
                model=isotropic_model,
                p=p,
                eps=eps,
                A=A,
                B=B,
                R=R,
            )
        return g

    if mode == "anisotropic":
        if V is None:
            raise ValueError("V is required for anisotropic mode.")
        V2 = np.asarray(V, dtype=np.float64)
        if V2.shape != X2.shape:
            raise ValueError("V must have same shape as X: (N, 2).")
        if anisotropic_params is None:
            anisotropic_params = AnisotropicParams(
                beta=1.0,
                eps=eps,
                base_model=isotropic_model,
                p=p,
                A=A,
                B=B,
                R=R,
            )
        for j in range(n):
            if j == i:
                continue
            g += social_grad_anisotropic_wrt_xi(xi, X2[j], V2[i], anisotropic_params)
        return g

    raise ValueError(f"Unknown mode '{mode}'.")
