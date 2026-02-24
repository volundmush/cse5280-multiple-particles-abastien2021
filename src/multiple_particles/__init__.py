"""Core package for the CSE5280 multiple-particle social-force assignment."""

from .models import (
    anisotropic_weight,
    grad_social_exponential,
    grad_social_inverse_distance,
    social_exponential,
    social_inverse_distance,
)
from .scenarios import (
    make_corridor_scenario,
    make_open_space_scenario,
)
from .simulation import (
    SimulationConfig,
    SimulationResult,
    run_simulation,
)

__all__ = [
    "SimulationConfig",
    "SimulationResult",
    "run_simulation",
    "social_inverse_distance",
    "grad_social_inverse_distance",
    "social_exponential",
    "grad_social_exponential",
    "anisotropic_weight",
    "make_open_space_scenario",
    "make_corridor_scenario",
]
