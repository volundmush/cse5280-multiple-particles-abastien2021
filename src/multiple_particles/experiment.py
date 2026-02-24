from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .models import AnisotropicParams, total_social_grad_for_i
from .render import RenderConfig, render_and_export
from .scenarios import (
    Scenario,
    make_bottleneck_scenario,
    make_corridor_scenario,
    make_open_space_scenario,
)
from .simulation import SimulationConfig, SimulationResult, run_simulation

Array = np.ndarray
Wall = Tuple[Tuple[float, float], Tuple[float, float]]


@dataclass
class ExperimentConfig:
    """High-level experiment configuration for running batch scenarios."""

    step_size: float = 0.03
    steps: int = 450
    goal_weight: float = 1.0
    wall_weight: float = 0.12
    social_weight: float = 1.2
    clamp_gradient_norm: Optional[float] = 10.0
    eps: float = 1e-3
    isotropic_model: str = "exponential"
    anisotropic_beta: float = 2.5
    exp_A: float = 1.0
    exp_B: float = 0.7
    inv_p: int = 2
    personal_space_R: float = 0.6


@dataclass
class ExperimentResult:
    scenario: Scenario
    model_name: str
    simulation: SimulationResult


def _ensure_2d(arr: Array) -> Array:
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected shape (N,2), got {arr.shape}")
    return arr


def _compute_wall_gradient(
    xi: Array, walls: Iterable[Wall], wall_weight: float, eps: float
) -> Array:
    """Simple inverse-square repulsion from line segments."""
    g = np.zeros(2, dtype=float)
    for p1, p2 in walls:
        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        v = p2 - p1
        vv = float(np.dot(v, v))
        if vv < 1e-12:
            r = xi - p1
            d = np.linalg.norm(r) + eps
            g += (r / d) * (1.0 / (d**2))
            continue
        t = float(np.clip(np.dot(xi - p1, v) / vv, 0.0, 1.0))
        proj = p1 + t * v
        r = xi - proj
        d = np.linalg.norm(r) + eps
        if d > 0:
            g += (r / d) * (1.0 / (d**2))
    return wall_weight * g


def make_default_scenarios() -> List[Scenario]:
    """Return a reasonable set of scenarios for comparison."""
    return [
        make_open_space_scenario(n_particles=24, steps=420, seed=7),
        make_corridor_scenario(n_particles=34, steps=600, mode="bi_directional", seed=11),
        make_bottleneck_scenario(n_particles=30, steps=650, seed=21),
    ]


def build_gradient_fn(
    *,
    cfg: ExperimentConfig,
    mode: str,
) -> Callable[[Array, Array, object, Optional[Array]], Array]:
    """
    Build a gradient function compatible with `run_simulation`.

    mode:
      - "isotropic"
      - "anisotropic"
    """
    if mode not in {"isotropic", "anisotropic"}:
        raise ValueError("mode must be 'isotropic' or 'anisotropic'")

    def gradient_fn(X: Array, G: Array, walls: object, V: Optional[Array]) -> Array:
        X = _ensure_2d(X)
        G = _ensure_2d(G)
        walls_list: List[Wall] = list(walls) if walls is not None else []
        V = np.zeros_like(X) if V is None else _ensure_2d(V)

        n = X.shape[0]
        grads = np.zeros_like(X, dtype=float)

        anisotropic_params = AnisotropicParams(
            beta=cfg.anisotropic_beta,
            eps=cfg.eps,
            base_model=cfg.isotropic_model,  # reuse same base
            p=cfg.inv_p,
            A=cfg.exp_A,
            B=cfg.exp_B,
            R=cfg.personal_space_R,
        )

        for i in range(n):
            xi = X[i]
            gi = cfg.goal_weight * (xi - G[i])
            gi += _compute_wall_gradient(xi, walls_list, cfg.wall_weight, cfg.eps)

            gi += cfg.social_weight * total_social_grad_for_i(
                i,
                X,
                V,
                mode="anisotropic" if mode == "anisotropic" else "isotropic",
                isotropic_model=cfg.isotropic_model,
                p=cfg.inv_p,
                eps=cfg.eps,
                A=cfg.exp_A,
                B=cfg.exp_B,
                R=cfg.personal_space_R,
                anisotropic_params=anisotropic_params,
            )

            grads[i] = gi

        return grads

    return gradient_fn


def run_single(
    scenario: Scenario,
    mode: str,
    cfg: Optional[ExperimentConfig] = None,
) -> ExperimentResult:
    """Run a single scenario with the specified model mode."""
    cfg = cfg or ExperimentConfig()
    grad_fn = build_gradient_fn(cfg=cfg, mode=mode)

    sim_cfg = SimulationConfig(
        step_size=cfg.step_size,
        steps=scenario.steps if scenario.steps else cfg.steps,
        clamp_gradient_norm=cfg.clamp_gradient_norm,
    )

    sim = run_simulation(
        x0=scenario.x0,
        goals=scenario.goals,
        walls=scenario.walls,
        gradient_fn=grad_fn,
        total_cost_fn=None,
        config=sim_cfg,
        use_velocity_in_model=True,
    )

    return ExperimentResult(scenario=scenario, model_name=mode, simulation=sim)


def plot_trajectories(
    scenario: Scenario,
    result: ExperimentResult,
    *,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> Optional[Path]:
    """Plot 2D trajectories using matplotlib."""
    import matplotlib.pyplot as plt

    traj = result.simulation.positions
    goals = scenario.goals

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for i in range(traj.shape[1]):
        ax.plot(traj[:, i, 0], traj[:, i, 1], lw=1.0, alpha=0.85)
        ax.scatter(traj[0, i, 0], traj[0, i, 1], s=14, c="black", alpha=0.6)
        ax.scatter(traj[-1, i, 0], traj[-1, i, 1], s=18, marker="^", alpha=0.7)

    ax.scatter(goals[:, 0], goals[:, 1], c="red", marker="x", s=30, label="Goals")

    for p1, p2 in scenario.walls:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], c="black", lw=2)

    xmin, xmax, ymin, ymax = scenario.bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{scenario.name} — {result.model_name}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return save_path


def render_video(
    scenario: Scenario,
    result: ExperimentResult,
    *,
    output_path: Path,
    cfg: Optional[RenderConfig] = None,
) -> Path:
    """Render a video for a scenario using vedo + ffmpeg."""
    cfg = cfg or RenderConfig()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_and_export(
        trajectories=result.simulation.positions,
        goals=scenario.goals,
        walls=scenario.walls,
        mp4_path=output_path,
        cfg=cfg,
        file_prefix=f"{scenario.name}_{result.model_name}",
    )
    return output_path


def run_batch(
    scenarios: Iterable[Scenario],
    *,
    cfg: Optional[ExperimentConfig] = None,
    plot_dir: Optional[Path] = None,
    video_dir: Optional[Path] = None,
) -> Dict[str, List[ExperimentResult]]:
    """Run all scenarios for isotropic and anisotropic models."""
    cfg = cfg or ExperimentConfig()
    plot_dir = Path(plot_dir) if plot_dir is not None else None
    video_dir = Path(video_dir) if video_dir is not None else None

    results: Dict[str, List[ExperimentResult]] = {}
    for scenario in scenarios:
        results[scenario.name] = []
        for mode in ("isotropic", "anisotropic"):
            result = run_single(scenario, mode, cfg=cfg)
            results[scenario.name].append(result)

            if plot_dir is not None:
                plot_path = plot_dir / f"{scenario.name}_{mode}.png"
                plot_trajectories(scenario, result, save_path=plot_path, show=False)

            if video_dir is not None:
                video_path = video_dir / f"{scenario.name}_{mode}.mp4"
                render_video(scenario, result, output_path=video_path)

    return results
