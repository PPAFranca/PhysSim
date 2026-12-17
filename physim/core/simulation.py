"""Simulation engine: advance a physical system in time with an integrator."""

import numpy as np
import math
from physim.integrators.base import Integrator
from physim.physics.base import PhysicalSystem
from physim.core.config import SimulationConfig
from physim.core.state import SimulationResult


MAX_STEPS = 10000000  # sanity check to avoid infinite loops and MemoryErrorsin case of bad config

def run_simulation(system: PhysicalSystem, integrator: Integrator, config: SimulationConfig) -> SimulationResult:
    """Integrate a physical system over the interval described by config.

    The step size is fixed. The time grid is t_k = t_start + k*dt for
    k = 0..n, with n = (t_end - t_start) / dt, and the state at t_(k+1) is
    obtained from the state at t_k with integrator.step. The engine uses only the
    PhysicalSystem and Integrator interfaces and contains no model-specific
    physics. config is not modified.

    Args:
        system: The physical system to integrate.
        integrator: The numerical method that advances the state by one step.
        config: Time interval, step size and initial state.

    Returns:
        SimulationResult: n + 1 time points, starting at t_start, and the
        corresponding states. The first row of y equals config.y0. The last time
        point can differ from t_end by floating-point rounding.

    Raises:
        ValueError: If len(config.y0) differs from the number of state variables
            of system, or if (t_end - t_start) / dt is not a whole number of
            steps. The check uses a relative tolerance of 1e-9, so 0.3 / 0.1
            is accepted as 3 steps.
    """
    if len(config.y0) != len(system.state_labels):
        raise ValueError("Initial conditions do not match system state labels")

    ratio = (config.t_end - config.t_start) / config.dt
    n = round(ratio)
    if n > MAX_STEPS:
        raise ValueError(f"Too many steps: {n} = t/dt > {MAX_STEPS}")
    if not math.isclose(ratio, n, rel_tol=1e-9):
        raise ValueError("Simulation time steps do not align with the specified time step size")

    t = config.t_start + config.dt * np.arange(n + 1)
    out = np.zeros((n + 1, len(system.state_labels)))
    out[0] = config.y0
    for i in range(n):
        out[i + 1] = integrator.step(system, t[i], out[i], config.dt)
    return SimulationResult(t=t, y=out, state_labels=system.state_labels)
