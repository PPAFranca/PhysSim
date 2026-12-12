from physim.integrators.base import Integrator
from physim.physics.base import PhysicalSystem
from physim.core.config import SimulationConfig
from physim.core.state import SimulationResult

import numpy as np
import math

def run_simulation(system: PhysicalSystem, integrator: Integrator, config: SimulationConfig) -> SimulationResult:
    if len(config.y0) != len(system.state_labels):
        raise ValueError("Initial conditions do not match system state labels")

    ratio = (config.t_end - config.t_start) / config.dt
    n = round(ratio)
    if not math.isclose(ratio, n, rel_tol=1e-9):
        raise ValueError("Simulation time steps do not align with the specified time step size")

    t = config.t_start + config.dt * np.arange(n + 1)
    out = np.zeros((n + 1, len(system.state_labels)))
    out[0] = config.y0
    for i in range(n):
        out[i + 1] = integrator.step(system, t[i], out[i], config.dt)
    return SimulationResult(t=t, y=out, state_labels=system.state_labels)
