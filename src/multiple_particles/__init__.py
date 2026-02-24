"""Core package for the CSE5280 multiple-particle social-force assignment."""

from .experiment import (
    ExperimentConfig,
    ExperimentResult,
    build_gradient_fn,
    make_default_scenarios,
    plot_trajectories,
    render_video,
    run_batch,
    run_single,
)
from .metrics import (
    MetricsResult,
    heading_flip_rate,
    mean_goal_progress,
    near_contacts,
    summarize_metrics,
)
from .models import (
    AnisotropicParams,
    social_cost_anisotropic,
    social_cost_isotropic,
    social_grad_anisotropic_wrt_xi,
    social_grad_isotropic_wrt_xi,
    total_social_cost_for_i,
    total_social_grad_for_i,
)
from .scenarios import (
    Scenario,
    Wall,
    corridor_walls,
    default_corridor_scenario,
    initialize_bi_directional_stream,
    initialize_same_direction_stream,
    make_bottleneck_scenario,
    make_corridor_scenario,
    make_open_space_scenario,
    single_obstacle_scenario,
)
from .simulation import (
    SimulationConfig,
    SimulationResult,
    finite_difference_gradient,
    rollout_trajectories,
    run_simulation,
)

__all__ = [
    # experiment
    "ExperimentConfig",
    "ExperimentResult",
    "build_gradient_fn",
    "make_default_scenarios",
    "plot_trajectories",
    "render_video",
    "run_batch",
    "run_single",
    # metrics
    "MetricsResult",
    "mean_goal_progress",
    "near_contacts",
    "heading_flip_rate",
    "summarize_metrics",
    # models
    "AnisotropicParams",
    "social_cost_isotropic",
    "social_grad_isotropic_wrt_xi",
    "social_cost_anisotropic",
    "social_grad_anisotropic_wrt_xi",
    "total_social_cost_for_i",
    "total_social_grad_for_i",
    # scenarios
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
    # simulation
    "SimulationConfig",
    "SimulationResult",
    "run_simulation",
    "rollout_trajectories",
    "finite_difference_gradient",
]
