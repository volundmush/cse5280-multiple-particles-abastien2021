"""Metrics utilities for multi-particle social-force simulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

Array = np.ndarray


@dataclass(frozen=True)
class MetricsResult:
    """Container for computed metrics."""

    mean_goal_progress: float
    near_contacts: int
    heading_flips: int
    heading_flip_rate: float


def _validate_trajectory(positions: Array) -> None:
    if not isinstance(positions, np.ndarray):
        raise TypeError("positions must be a numpy array.")
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("positions must have shape (T, N, 2).")


def _validate_goals(goals: Array, n_particles: int) -> None:
    if not isinstance(goals, np.ndarray):
        raise TypeError("goals must be a numpy array.")
    if goals.ndim != 2 or goals.shape[1] != 2:
        raise ValueError("goals must have shape (N, 2) or (1, 2).")
    if goals.shape[0] not in (1, n_particles):
        raise ValueError("goals must have shape (N, 2) or (1, 2).")


def mean_goal_progress(positions: Array, goals: Array) -> float:
    """Compute average reduction in goal distance from start to end."""
    _validate_trajectory(positions)
    n_particles = positions.shape[1]
    _validate_goals(goals, n_particles)

    goals_use = goals if goals.shape[0] == n_particles else np.repeat(goals, n_particles, axis=0)

    start = positions[0]
    end = positions[-1]

    d0 = np.linalg.norm(start - goals_use, axis=1).mean()
    d1 = np.linalg.norm(end - goals_use, axis=1).mean()
    return float(d0 - d1)


def near_contacts(positions: Array, threshold: float = 0.25) -> int:
    """Count total near-contact events over time (pairwise distances < threshold)."""
    _validate_trajectory(positions)
    if threshold <= 0:
        raise ValueError("threshold must be > 0.")

    total = 0
    for t in range(positions.shape[0]):
        Xt = positions[t]
        dists = np.linalg.norm(Xt[:, None, :] - Xt[None, :, :], axis=2)
        mask = (dists < threshold) & (dists > 0.0)
        # count pairs once
        total += int(np.sum(mask) // 2)
    return total


def heading_flip_rate(positions: Array) -> tuple[int, float]:
    """Count how often particle heading flips (velocity dot product changes sign)."""
    _validate_trajectory(positions)
    if positions.shape[0] < 3:
        return 0, 0.0

    velocities = np.diff(positions, axis=0)
    flips = 0
    total_checks = 0

    for t in range(1, velocities.shape[0]):
        v_prev = velocities[t - 1]
        v_curr = velocities[t]
        dots = np.sum(v_prev * v_curr, axis=1)
        flip_mask = dots < 0
        flips += int(np.sum(flip_mask))
        total_checks += len(dots)

    rate = float(flips / total_checks) if total_checks > 0 else 0.0
    return flips, rate


def summarize_metrics(
    positions: Array,
    goals: Array,
    *,
    near_threshold: float = 0.25,
) -> MetricsResult:
    """Compute all metrics in one call."""
    progress = mean_goal_progress(positions, goals)
    contacts = near_contacts(positions, threshold=near_threshold)
    flips, flip_rate = heading_flip_rate(positions)
    return MetricsResult(
        mean_goal_progress=progress,
        near_contacts=contacts,
        heading_flips=flips,
        heading_flip_rate=flip_rate,
    )


__all__ = [
    "MetricsResult",
    "mean_goal_progress",
    "near_contacts",
    "heading_flip_rate",
    "summarize_metrics",
]
