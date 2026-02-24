"""Scenario helpers for multi-particle social-force simulations.

This module provides reusable environment and initialization presets, with a focus on
a default corridor setup that is useful for isotropic vs anisotropic comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

Vec2 = np.ndarray
Wall = Tuple[Tuple[float, float], Tuple[float, float]]


@dataclass
class Scenario:
    """Container for simulation-ready scenario data."""

    name: str
    bounds: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
    walls: List[Wall]
    x0: np.ndarray  # shape: (N, 2)
    goals: np.ndarray  # shape: (N, 2)
    dt: float = 0.05
    steps: int = 400
    metadata: Optional[Dict[str, float]] = None

    @property
    def n_particles(self) -> int:
        return int(self.x0.shape[0])


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def _as_array(points: List[Tuple[float, float]]) -> np.ndarray:
    return np.asarray(points, dtype=float)


def corridor_walls(
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    corridor_half_height: float,
    include_end_caps: bool = False,
) -> List[Wall]:
    """Build horizontal corridor walls centered at y=0.

    The "corridor" is represented by two long horizontal walls at:
      y = -corridor_half_height and y = +corridor_half_height

    Optional end caps can be added at x=xmin and x=xmax to create a closed box.
    """
    if corridor_half_height <= 0:
        raise ValueError("corridor_half_height must be > 0")
    if xmin >= xmax:
        raise ValueError("xmin must be < xmax")
    if ymin >= ymax:
        raise ValueError("ymin must be < ymax")

    y_lo = -corridor_half_height
    y_hi = +corridor_half_height

    walls: List[Wall] = [
        ((xmin, y_lo), (xmax, y_lo)),
        ((xmin, y_hi), (xmax, y_hi)),
    ]

    if include_end_caps:
        walls.extend(
            [
                ((xmin, y_lo), (xmin, y_hi)),
                ((xmax, y_lo), (xmax, y_hi)),
            ]
        )

    # Optional outer bounds (if corridor is embedded in larger scene)
    walls.extend(
        [
            ((xmin, ymin), (xmax, ymin)),
            ((xmin, ymax), (xmax, ymax)),
        ]
    )

    return walls


def initialize_bi_directional_stream(
    *,
    n_particles: int,
    xmin: float,
    xmax: float,
    corridor_half_height: float,
    margin_x: float = 1.5,
    jitter_y: float = 0.2,
    seed: Optional[int] = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize a two-way flow in a corridor.

    Half of the particles start near the left side and aim right.
    The other half start near the right side and aim left.
    """
    if n_particles < 2:
        raise ValueError("n_particles must be >= 2 for bi-directional setup")
    if margin_x <= 0:
        raise ValueError("margin_x must be > 0")
    if jitter_y < 0:
        raise ValueError("jitter_y must be >= 0")

    rg = _rng(seed)
    n_left = n_particles // 2
    n_right = n_particles - n_left

    x_left = rg.uniform(xmin + 0.3, xmin + margin_x, size=n_left)
    x_right = rg.uniform(xmax - margin_x, xmax - 0.3, size=n_right)

    y_span = max(corridor_half_height - 0.15, 0.05)
    y_left = rg.uniform(-y_span, y_span, size=n_left)
    y_right = rg.uniform(-y_span, y_span, size=n_right)

    if jitter_y > 0:
        y_left += rg.normal(0.0, jitter_y, size=n_left)
        y_right += rg.normal(0.0, jitter_y, size=n_right)

    y_left = np.clip(y_left, -corridor_half_height + 0.05, corridor_half_height - 0.05)
    y_right = np.clip(y_right, -corridor_half_height + 0.05, corridor_half_height - 0.05)

    x0_left = np.column_stack([x_left, y_left])
    x0_right = np.column_stack([x_right, y_right])
    x0 = np.vstack([x0_left, x0_right])

    goals_left = np.column_stack(
        [
            np.full(n_left, xmax - 0.4),
            rg.uniform(-y_span, y_span, size=n_left),
        ]
    )
    goals_right = np.column_stack(
        [
            np.full(n_right, xmin + 0.4),
            rg.uniform(-y_span, y_span, size=n_right),
        ]
    )
    goals = np.vstack([goals_left, goals_right])

    return x0.astype(float), goals.astype(float)


def initialize_same_direction_stream(
    *,
    n_particles: int,
    xmin: float,
    xmax: float,
    corridor_half_height: float,
    lane_y: float = 0.0,
    spread_x: float = 2.0,
    spread_y: float = 0.3,
    seed: Optional[int] = 11,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize particles moving in the same direction (left -> right)."""
    if n_particles < 1:
        raise ValueError("n_particles must be >= 1")
    rg = _rng(seed)

    x0 = np.column_stack(
        [
            rg.uniform(xmin + 0.3, xmin + spread_x, size=n_particles),
            lane_y + rg.normal(0.0, spread_y, size=n_particles),
        ]
    )
    x0[:, 1] = np.clip(
        x0[:, 1],
        -corridor_half_height + 0.05,
        corridor_half_height - 0.05,
    )

    goals = np.column_stack(
        [
            np.full(n_particles, xmax - 0.4),
            lane_y + rg.normal(0.0, spread_y, size=n_particles),
        ]
    )
    goals[:, 1] = np.clip(
        goals[:, 1],
        -corridor_half_height + 0.05,
        corridor_half_height - 0.05,
    )

    return x0.astype(float), goals.astype(float)


def default_corridor_scenario(
    *,
    n_particles: int = 24,
    length: float = 14.0,
    corridor_half_height: float = 1.2,
    outside_margin_y: float = 2.0,
    mode: str = "bi_directional",
    dt: float = 0.05,
    steps: int = 500,
    seed: Optional[int] = 7,
) -> Scenario:
    """Create a default corridor scenario for assignment experiments.

    Modes:
      - "bi_directional": two opposing streams (good for deadlock/oscillation tests)
      - "same_direction": one stream moving left->right
    """
    if length <= 2.0:
        raise ValueError("length must be > 2.0")
    if corridor_half_height <= 0.2:
        raise ValueError("corridor_half_height must be > 0.2")

    xmin = -length / 2.0
    xmax = +length / 2.0
    ymin = -outside_margin_y
    ymax = +outside_margin_y

    walls = corridor_walls(
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        corridor_half_height=corridor_half_height,
        include_end_caps=False,
    )

    if mode == "bi_directional":
        x0, goals = initialize_bi_directional_stream(
            n_particles=n_particles,
            xmin=xmin,
            xmax=xmax,
            corridor_half_height=corridor_half_height,
            seed=seed,
        )
    elif mode == "same_direction":
        x0, goals = initialize_same_direction_stream(
            n_particles=n_particles,
            xmin=xmin,
            xmax=xmax,
            corridor_half_height=corridor_half_height,
            seed=seed,
        )
    else:
        raise ValueError("mode must be one of {'bi_directional', 'same_direction'}")

    return Scenario(
        name=f"default_corridor_{mode}",
        bounds=(xmin, xmax, ymin, ymax),
        walls=walls,
        x0=x0,
        goals=goals,
        dt=dt,
        steps=steps,
        metadata={
            "length": float(length),
            "corridor_half_height": float(corridor_half_height),
            "outside_margin_y": float(outside_margin_y),
        },
    )


def single_obstacle_scenario(
    *,
    n_particles: int = 18,
    length: float = 14.0,
    corridor_half_height: float = 1.4,
    obstacle_x: float = 0.0,
    obstacle_half_height: float = 0.45,
    dt: float = 0.05,
    steps: int = 550,
    seed: Optional[int] = 21,
) -> Scenario:
    """Corridor with a central bottleneck obstacle for congestion studies."""
    xmin = -length / 2.0
    xmax = +length / 2.0
    ymin = -2.2
    ymax = +2.2

    walls = corridor_walls(
        xmin=xmin,
        xmax=xmax,
        ymin=ymin,
        ymax=ymax,
        corridor_half_height=corridor_half_height,
        include_end_caps=False,
    )

    # Add vertical obstacle segment centered at obstacle_x
    walls.append(((obstacle_x, -obstacle_half_height), (obstacle_x, +obstacle_half_height)))

    x0, goals = initialize_bi_directional_stream(
        n_particles=n_particles,
        xmin=xmin,
        xmax=xmax,
        corridor_half_height=corridor_half_height,
        seed=seed,
    )

    return Scenario(
        name="corridor_with_bottleneck_obstacle",
        bounds=(xmin, xmax, ymin, ymax),
        walls=walls,
        x0=x0,
        goals=goals,
        dt=dt,
        steps=steps,
        metadata={
            "length": float(length),
            "corridor_half_height": float(corridor_half_height),
            "obstacle_x": float(obstacle_x),
            "obstacle_half_height": float(obstacle_half_height),
        },
    )


def make_open_space_scenario(
    *,
    n_particles: int = 24,
    bounds: Tuple[float, float, float, float] = (-4.0, 4.0, -4.0, 4.0),
    dt: float = 0.05,
    steps: int = 400,
    seed: Optional[int] = 7,
) -> Scenario:
    """Create an open-space scenario with opposing goals across the full bounds."""
    xmin, xmax, ymin, ymax = bounds
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("bounds must satisfy xmin < xmax and ymin < ymax")

    rg = _rng(seed)
    n_left = n_particles // 2
    n_right = n_particles - n_left

    x_left = rg.uniform(xmin + 0.4, xmin + (xmax - xmin) * 0.35, size=n_left)
    x_right = rg.uniform(xmax - (xmax - xmin) * 0.35, xmax - 0.4, size=n_right)
    y_left = rg.uniform(ymin + 0.4, ymax - 0.4, size=n_left)
    y_right = rg.uniform(ymin + 0.4, ymax - 0.4, size=n_right)

    x0 = np.vstack(
        [
            np.column_stack([x_left, y_left]),
            np.column_stack([x_right, y_right]),
        ]
    )

    goals_left = np.column_stack(
        [
            np.full(n_left, xmax - 0.6),
            rg.uniform(ymin + 0.3, ymax - 0.3, size=n_left),
        ]
    )
    goals_right = np.column_stack(
        [
            np.full(n_right, xmin + 0.6),
            rg.uniform(ymin + 0.3, ymax - 0.3, size=n_right),
        ]
    )
    goals = np.vstack([goals_left, goals_right])

    return Scenario(
        name="open_space",
        bounds=bounds,
        walls=[],
        x0=x0.astype(float),
        goals=goals.astype(float),
        dt=dt,
        steps=steps,
        metadata={"type": "open_space", "mode": "bi_directional"},
    )


def make_corridor_scenario(
    *,
    n_particles: int = 28,
    length: float = 14.0,
    corridor_half_height: float = 1.2,
    outside_margin_y: float = 2.0,
    mode: str = "bi_directional",
    dt: float = 0.05,
    steps: int = 500,
    seed: Optional[int] = 7,
) -> Scenario:
    """Create a corridor scenario (wrapper around default_corridor_scenario)."""
    return default_corridor_scenario(
        n_particles=n_particles,
        length=length,
        corridor_half_height=corridor_half_height,
        outside_margin_y=outside_margin_y,
        mode=mode,
        dt=dt,
        steps=steps,
        seed=seed,
    )


def make_bottleneck_scenario(
    *,
    n_particles: int = 22,
    length: float = 14.0,
    corridor_half_height: float = 1.4,
    obstacle_x: float = 0.0,
    obstacle_half_height: float = 0.45,
    dt: float = 0.05,
    steps: int = 550,
    seed: Optional[int] = 21,
) -> Scenario:
    """Create a bottleneck scenario with a central obstacle."""
    return single_obstacle_scenario(
        n_particles=n_particles,
        length=length,
        corridor_half_height=corridor_half_height,
        obstacle_x=obstacle_x,
        obstacle_half_height=obstacle_half_height,
        dt=dt,
        steps=steps,
        seed=seed,
    )


__all__ = [
    "Scenario",
    "Wall",
    "corridor_walls",
    "initialize_bi_directional_stream",
    "initialize_same_direction_stream",
    "default_corridor_scenario",
    "single_obstacle_scenario",
    "make_open_space_scenario",
    "make_corridor_scenario",
    "make_bottleneck_scenario",
]
