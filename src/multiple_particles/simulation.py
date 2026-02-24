from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


@dataclass
class SimulationConfig:
    """Configuration for multi-particle gradient-descent simulation."""

    step_size: float = 0.05
    steps: int = 400
    clamp_gradient_norm: Optional[float] = 10.0
    stop_if_converged: bool = False
    convergence_tol: float = 1e-4


@dataclass
class SimulationResult:
    """Container for simulation outputs."""

    positions: Array  # shape: (T+1, N, 2)
    velocities: Array  # shape: (T+1, N, 2), v[0] = 0
    per_step_cost: Optional[Array] = None  # shape: (T+1, N) if available
    converged_step: Optional[int] = None


# ---- Type signatures for injectable model functions ----

# total_cost_fn:
#   Given all particle positions X (N,2), goals G (N,2), wall data and optional velocities V (N,2),
#   return per-particle scalar costs (N,)
TotalCostFn = Callable[[Array, Array, object, Optional[Array]], Array]

# grad_fn:
#   Given all particle positions X (N,2), goals G (N,2), wall data and optional velocities V (N,2),
#   return gradient wrt each particle position (N,2)
GradientFn = Callable[[Array, Array, object, Optional[Array]], Array]


def _validate_positions(name: str, arr: Array) -> None:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy array.")
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2), got {arr.shape}.")


def _clip_gradients(grads: Array, max_norm: Optional[float]) -> Array:
    """Clip per-particle gradient vectors to a maximum norm."""
    if max_norm is None:
        return grads
    if max_norm <= 0:
        raise ValueError("clamp_gradient_norm must be > 0 when provided.")

    norms = np.linalg.norm(grads, axis=1, keepdims=True)
    scale = np.ones_like(norms)
    mask = norms > max_norm
    scale[mask] = max_norm / (norms[mask] + 1e-12)
    return grads * scale


def run_simulation(
    x0: Array,
    goals: Array,
    walls: object,
    gradient_fn: GradientFn,
    total_cost_fn: Optional[TotalCostFn] = None,
    config: Optional[SimulationConfig] = None,
    use_velocity_in_model: bool = True,
) -> SimulationResult:
    """
    Run a synchronous multi-particle simulation with gradient-descent updates.

    Update rule:
        x_i^{k+1} = x_i^k - alpha * grad_i(X^k, ...)

    All particles are updated simultaneously at each step (no in-place sequential updates).

    Parameters
    ----------
    x0:
        Initial particle positions, shape (N, 2).
    goals:
        Goal positions, shape (N, 2) (or shared goal repeated N times).
    walls:
        Any wall representation consumed by `gradient_fn`/`total_cost_fn`.
    gradient_fn:
        Callable returning per-particle gradients, shape (N, 2).
    total_cost_fn:
        Optional callable returning per-particle costs, shape (N,).
    config:
        Simulation settings.
    use_velocity_in_model:
        If True, passes current velocity estimate to model functions
        (useful for anisotropic/social direction-dependent terms).

    Returns
    -------
    SimulationResult
        positions trajectory, velocity trajectory, optional per-step costs.
    """
    if config is None:
        config = SimulationConfig()

    _validate_positions("x0", x0)
    _validate_positions("goals", goals)

    if x0.shape[0] != goals.shape[0]:
        raise ValueError(f"x0 and goals must have same N. Got {x0.shape[0]} and {goals.shape[0]}.")
    if config.steps < 1:
        raise ValueError("config.steps must be >= 1.")
    if config.step_size <= 0:
        raise ValueError("config.step_size must be > 0.")

    n = x0.shape[0]
    t_max = config.steps

    positions = np.zeros((t_max + 1, n, 2), dtype=float)
    velocities = np.zeros((t_max + 1, n, 2), dtype=float)
    costs = np.zeros((t_max + 1, n), dtype=float) if total_cost_fn is not None else None

    positions[0] = x0.astype(float, copy=True)
    current_x = positions[0].copy()
    current_v = np.zeros((n, 2), dtype=float)

    if total_cost_fn is not None:
        costs[0] = total_cost_fn(
            current_x, goals, walls, current_v if use_velocity_in_model else None
        )

    converged_step: Optional[int] = None

    for k in range(t_max):
        model_v = current_v if use_velocity_in_model else None
        grads = gradient_fn(current_x, goals, walls, model_v)
        _validate_positions("gradient_fn output", grads)

        grads = _clip_gradients(grads, config.clamp_gradient_norm)
        next_x = current_x - config.step_size * grads
        next_v = next_x - current_x

        positions[k + 1] = next_x
        velocities[k + 1] = next_v

        if total_cost_fn is not None:
            next_model_v = next_v if use_velocity_in_model else None
            costs[k + 1] = total_cost_fn(next_x, goals, walls, next_model_v)

        if config.stop_if_converged:
            mean_step_norm = float(np.mean(np.linalg.norm(next_v, axis=1)))
            if mean_step_norm < config.convergence_tol:
                converged_step = k + 1
                # Trim arrays to the actual horizon and return early.
                positions = positions[: converged_step + 1]
                velocities = velocities[: converged_step + 1]
                if costs is not None:
                    costs = costs[: converged_step + 1]
                return SimulationResult(
                    positions=positions,
                    velocities=velocities,
                    per_step_cost=costs,
                    converged_step=converged_step,
                )

        current_x = next_x
        current_v = next_v

    return SimulationResult(
        positions=positions,
        velocities=velocities,
        per_step_cost=costs,
        converged_step=converged_step,
    )


def rollout_trajectories(
    x0: Array,
    goals: Array,
    walls: object,
    gradient_fn: GradientFn,
    *,
    step_size: float = 0.05,
    steps: int = 400,
    clamp_gradient_norm: Optional[float] = 10.0,
    use_velocity_in_model: bool = True,
) -> Array:
    """
    Convenience wrapper returning only position trajectories of shape (T+1, N, 2).
    """
    result = run_simulation(
        x0=x0,
        goals=goals,
        walls=walls,
        gradient_fn=gradient_fn,
        total_cost_fn=None,
        config=SimulationConfig(
            step_size=step_size,
            steps=steps,
            clamp_gradient_norm=clamp_gradient_norm,
            stop_if_converged=False,
        ),
        use_velocity_in_model=use_velocity_in_model,
    )
    return result.positions


def finite_difference_gradient(
    total_cost_fn: TotalCostFn,
    x: Array,
    goals: Array,
    walls: object,
    velocities: Optional[Array] = None,
    eps: float = 1e-5,
) -> Array:
    """
    Numerical gradient helper for quick prototyping/debugging.

    Computes grad_i = dC_i/dx_i with centered differences (2D per particle).

    This is slower than analytical gradients but useful for validating model code.
    """
    _validate_positions("x", x)
    _validate_positions("goals", goals)
    if x.shape[0] != goals.shape[0]:
        raise ValueError("x and goals must have same number of particles.")

    n = x.shape[0]
    grads = np.zeros_like(x, dtype=float)

    # Base costs are not strictly needed for centered differences.
    for i in range(n):
        for d in range(2):
            xp = x.copy()
            xm = x.copy()
            xp[i, d] += eps
            xm[i, d] -= eps

            cp = total_cost_fn(xp, goals, walls, velocities)
            cm = total_cost_fn(xm, goals, walls, velocities)

            # We only need derivative of particle i's own cost wrt its own coordinates.
            grads[i, d] = (cp[i] - cm[i]) / (2.0 * eps)

    return grads
