from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import multiple_particles.models as models  # noqa: E402
import multiple_particles.render as render  # noqa: E402
import multiple_particles.scenarios as scenarios  # noqa: E402
import multiple_particles.simulation as simulation  # noqa: E402


@dataclass(frozen=True)
class SocialParams:
    model: str  # "isotropic" or "anisotropic"
    isotropic_model: str = "exponential"
    p: int = 2
    eps: float = 1e-3
    A: float = 1.0
    B: float = 0.6
    beta: float = 2.0


@dataclass(frozen=True)
class WeightParams:
    goal: float = 1.0
    wall: float = 0.2
    social: float = 1.0


@dataclass(frozen=True)
class ScenarioRun:
    name: str
    scenario: scenarios.Scenario
    step_size: float
    weights: WeightParams
    social: SocialParams


OUTPUT_ROOT = Path("outputs")
PLOTS_DIR = OUTPUT_ROOT / "plots"
VIDEOS_DIR = OUTPUT_ROOT / "videos"
METRICS_DIR = OUTPUT_ROOT / "metrics"
FRAMES_DIR = OUTPUT_ROOT / "frames"


def ensure_output_dirs() -> None:
    for path in (PLOTS_DIR, VIDEOS_DIR, METRICS_DIR, FRAMES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def segment_distance_and_grad(
    x: np.ndarray, p1: np.ndarray, p2: np.ndarray, eps: float = 1e-9
) -> tuple[float, np.ndarray]:
    """Distance from point to line segment and gradient wrt x."""
    v = p2 - p1
    vv = float(np.dot(v, v))
    if vv < eps:
        r = x - p1
        d = float(np.linalg.norm(r)) + eps
        return d, r / d
    t = float(np.clip(np.dot(x - p1, v) / vv, 0.0, 1.0))
    proj = p1 + t * v
    r = x - proj
    d = float(np.linalg.norm(r)) + eps
    return d, r / d


def wall_gradient(
    x: np.ndarray,
    wall_segments: Iterable[scenarios.Wall],
    wall_margin: float,
    eps: float,
) -> np.ndarray:
    """Soft wall penalty gradient using inverse-square proximity."""
    g = np.zeros(2, dtype=float)
    for p1, p2 in wall_segments:
        d, dhat = segment_distance_and_grad(x, np.asarray(p1), np.asarray(p2))
        if d < wall_margin:
            g += -1.0 / ((d + eps) ** 2) * dhat
    return g


def make_gradient_fn(
    *,
    weights: WeightParams,
    social_params: SocialParams,
    wall_margin: float = 0.35,
) -> simulation.GradientFn:
    def gradient_fn(
        X: np.ndarray,
        goals: np.ndarray,
        walls: object,
        velocities: Optional[np.ndarray],
    ) -> np.ndarray:
        n = X.shape[0]
        grads = np.zeros_like(X, dtype=float)

        v = velocities if velocities is not None else np.zeros_like(X)
        anisotropic_params = models.AnisotropicParams(
            beta=social_params.beta,
            eps=social_params.eps,
            base_model=social_params.isotropic_model,
            p=social_params.p,
            A=social_params.A,
            B=social_params.B,
        )

        wall_segments = walls if isinstance(walls, list) else []
        for i in range(n):
            xi = X[i]
            gi = goals[i]
            grad_goal = xi - gi

            grad_wall = (
                wall_gradient(xi, wall_segments, wall_margin, social_params.eps)
                if wall_segments
                else np.zeros(2, dtype=float)
            )

            if social_params.model == "anisotropic":
                grad_social = models.total_social_grad_for_i(
                    i,
                    X,
                    V=v,
                    mode="anisotropic",
                    isotropic_model=social_params.isotropic_model,
                    p=social_params.p,
                    eps=social_params.eps,
                    A=social_params.A,
                    B=social_params.B,
                    anisotropic_params=anisotropic_params,
                )
            else:
                grad_social = models.total_social_grad_for_i(
                    i,
                    X,
                    V=None,
                    mode="isotropic",
                    isotropic_model=social_params.isotropic_model,
                    p=social_params.p,
                    eps=social_params.eps,
                    A=social_params.A,
                    B=social_params.B,
                )

            grads[i] = (
                weights.goal * grad_goal + weights.wall * grad_wall + weights.social * grad_social
            )

        return grads

    return gradient_fn


def mean_goal_progress(positions: np.ndarray, goals: np.ndarray) -> float:
    start = positions[0]
    end = positions[-1]
    d0 = np.linalg.norm(start - goals, axis=1).mean()
    d1 = np.linalg.norm(end - goals, axis=1).mean()
    return float(d0 - d1)


def near_contact_count(positions: np.ndarray, threshold: float = 0.22, step_stride: int = 1) -> int:
    total = 0
    for t in range(0, positions.shape[0], step_stride):
        Xt = positions[t]
        diffs = Xt[:, None, :] - Xt[None, :, :]
        D = np.linalg.norm(diffs, axis=2)
        total += int(np.sum((D < threshold) & (D > 0))) // 2
    return total


def heading_flip_rate(velocities: np.ndarray, speed_eps: float = 1e-4) -> float:
    flips = 0
    count = 0
    for t in range(1, velocities.shape[0]):
        v0 = velocities[t - 1]
        v1 = velocities[t]
        s0 = np.linalg.norm(v0, axis=1)
        s1 = np.linalg.norm(v1, axis=1)
        valid = (s0 > speed_eps) & (s1 > speed_eps)
        if not np.any(valid):
            continue
        dots = np.einsum("ij,ij->i", v0[valid], v1[valid])
        flips += int(np.sum(dots < 0))
        count += int(np.sum(valid))
    return float(flips / max(count, 1))


def plot_trajectories(
    scenario_name: str,
    positions: np.ndarray,
    goals: np.ndarray,
    walls: list[scenarios.Wall],
    out_path: Path,
    bounds: tuple[float, float, float, float],
    padding: float = 0.6,
) -> None:
    plt.figure(figsize=(6.5, 6.5))
    for i in range(positions.shape[1]):
        plt.plot(positions[:, i, 0], positions[:, i, 1], lw=1.0, alpha=0.85)
        plt.scatter(positions[0, i, 0], positions[0, i, 1], s=12)
        plt.scatter(positions[-1, i, 0], positions[-1, i, 1], s=14, marker="^")
    plt.scatter(goals[:, 0], goals[:, 1], c="red", marker="x", s=28, label="Goals")

    for p1, p2 in walls:
        plt.plot([p1[0], p2[0]], [p1[1], p2[1]], c="black", lw=2)

    xmin, xmax, ymin, ymax = bounds
    plt.xlim(xmin - padding, xmax + padding)
    plt.ylim(ymin - padding, ymax + padding)

    plt.title(scenario_name)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(alpha=0.25)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.legend(loc="upper right")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def run_scenario(run: ScenarioRun) -> dict:
    gradient_fn = make_gradient_fn(weights=run.weights, social_params=run.social, wall_margin=0.35)
    cfg = simulation.SimulationConfig(
        step_size=run.step_size,
        steps=run.scenario.steps,
        clamp_gradient_norm=12.0,
        stop_if_converged=False,
    )

    result = simulation.run_simulation(
        x0=run.scenario.x0,
        goals=run.scenario.goals,
        walls=run.scenario.walls,
        gradient_fn=gradient_fn,
        total_cost_fn=None,
        config=cfg,
        use_velocity_in_model=True,
    )

    return {
        "positions": result.positions,
        "velocities": result.velocities,
        "goals": run.scenario.goals,
        "walls": run.scenario.walls,
    }


def encode_video(
    positions: np.ndarray,
    goals: np.ndarray,
    walls: list[scenarios.Wall],
    out_mp4: Path,
    title: str,
    bounds: tuple[float, float, float, float],
) -> None:
    cfg = render.RenderConfig(
        window_size=(960, 720),
        title=title,
        fps=30,
        axes=False,
    )
    xmin, xmax, ymin, ymax = bounds
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    extent = max(xmax - xmin, ymax - ymin)
    camera = {
        "position": (cx, cy, extent * 2.2),
        "focal_point": (cx, cy, 0.0),
        "view_up": (0.0, 1.0, 0.0),
    }

    frames_dir = FRAMES_DIR / out_mp4.stem
    render.render_and_export(
        trajectories=positions,
        goals=goals,
        walls=walls,
        frames_dir=str(frames_dir),
        mp4_path=str(out_mp4),
        file_prefix="frame",
        cfg=cfg,
        camera=camera,
    )


def build_runs() -> list[ScenarioRun]:
    open_space = scenarios.make_open_space_scenario(
        n_particles=24,
        steps=420,
        bounds=(-6.0, 6.0, -6.0, 6.0),
        seed=7,
    )
    corridor = scenarios.make_corridor_scenario(
        n_particles=36, steps=600, corridor_half_height=1.1, mode="bi_directional", seed=11
    )
    bottleneck = scenarios.make_bottleneck_scenario(
        n_particles=40, steps=700, corridor_half_height=1.2, obstacle_half_height=0.4, seed=13
    )
    dense = scenarios.make_corridor_scenario(
        n_particles=56, steps=800, corridor_half_height=1.0, mode="bi_directional", seed=17
    )

    runs = [
        ScenarioRun(
            name="open_space",
            scenario=open_space,
            step_size=0.03,
            weights=WeightParams(goal=1.0, wall=0.0, social=1.2),
            social=SocialParams(model="isotropic", B=0.7, beta=1.2),
        ),
        ScenarioRun(
            name="open_space",
            scenario=open_space,
            step_size=0.03,
            weights=WeightParams(goal=1.0, wall=0.0, social=1.2),
            social=SocialParams(model="anisotropic", B=0.7, beta=1.2),
        ),
        ScenarioRun(
            name="corridor_bidirectional",
            scenario=corridor,
            step_size=0.02,
            weights=WeightParams(goal=0.6, wall=0.25, social=2.0),
            social=SocialParams(model="isotropic", B=0.6, beta=3.0),
        ),
        ScenarioRun(
            name="corridor_bidirectional",
            scenario=corridor,
            step_size=0.02,
            weights=WeightParams(goal=0.6, wall=0.25, social=2.0),
            social=SocialParams(model="anisotropic", B=0.6, beta=3.0),
        ),
        ScenarioRun(
            name="bottleneck",
            scenario=bottleneck,
            step_size=0.02,
            weights=WeightParams(goal=0.55, wall=0.28, social=2.2),
            social=SocialParams(model="isotropic", B=0.55, beta=3.2),
        ),
        ScenarioRun(
            name="bottleneck",
            scenario=bottleneck,
            step_size=0.02,
            weights=WeightParams(goal=0.55, wall=0.28, social=2.2),
            social=SocialParams(model="anisotropic", B=0.55, beta=3.2),
        ),
        ScenarioRun(
            name="dense_bidirectional",
            scenario=dense,
            step_size=0.018,
            weights=WeightParams(goal=0.5, wall=0.3, social=2.4),
            social=SocialParams(model="isotropic", B=0.5, beta=3.5),
        ),
        ScenarioRun(
            name="dense_bidirectional",
            scenario=dense,
            step_size=0.018,
            weights=WeightParams(goal=0.5, wall=0.3, social=2.4),
            social=SocialParams(model="anisotropic", B=0.5, beta=3.5),
        ),
    ]
    return runs


def write_summary(summary_rows: list[dict]) -> None:
    csv_path = METRICS_DIR / "summary.csv"
    md_path = METRICS_DIR / "summary.md"

    if not summary_rows:
        return

    headers = list(summary_rows[0].keys())

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    with md_path.open("w") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join(["---"] * len(headers)) + " |\n")
        for row in summary_rows:
            f.write("| " + " | ".join(str(row[h]) for h in headers) + " |\n")


def main() -> None:
    ensure_output_dirs()
    runs = build_runs()

    summary_rows: list[dict] = []

    for run in runs:
        model_tag = "anisotropic" if run.social.model == "anisotropic" else "isotropic"
        run_name = f"{run.name}_{model_tag}"

        print(f"Running: {run_name}")
        out = run_scenario(run)

        plot_path = PLOTS_DIR / f"{run_name}.png"
        plot_trajectories(
            run_name,
            out["positions"],
            out["goals"],
            out["walls"],
            plot_path,
            bounds=run.scenario.bounds,
        )

        video_path = VIDEOS_DIR / f"{run_name}.mp4"
        encode_video(
            out["positions"],
            out["goals"],
            out["walls"],
            video_path,
            run_name,
            bounds=run.scenario.bounds,
        )

        progress = mean_goal_progress(out["positions"], out["goals"])
        near_contacts = near_contact_count(out["positions"], threshold=0.22, step_stride=1)
        flip_rate = heading_flip_rate(out["velocities"])

        summary_rows.append(
            {
                "scenario": run.name,
                "model": model_tag,
                "mean_goal_progress": round(progress, 4),
                "near_contacts": near_contacts,
                "heading_flip_rate": round(flip_rate, 4),
                "plot": str(plot_path),
                "video": str(video_path),
            }
        )

    write_summary(summary_rows)
    print(f"Summary written to: {METRICS_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
