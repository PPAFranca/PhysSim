import numpy as np

from physim.core.config import SimulationConfig
from physim.core.state import SimulationResult
from physim.physics.base import PhysicalSystem


def print_summary(system: PhysicalSystem, integrator_name: str,
                  config: SimulationConfig, result: SimulationResult) -> None:
    """Print final state, error against the analytical solution, and energy drift."""
    n_steps = len(result.t) - 1
    print(f"\nIntegrator: {integrator_name}")
    print(f"Interval: [{config.t_start}, {config.t_end}], dt = {config.dt}, steps = {n_steps}")

    print("Final state:")
    for label, value in zip(result.state_labels, result.y[-1]):
        print(f"  {label}: {value:.6f}")

    try:
        exact = system.analytical_solution(result.t, config.y0)
    except NotImplementedError:
        pass
    else:
        errors = np.max(np.abs(result.y - exact), axis=0)
        print("Maximum absolute error vs analytical solution:")
        for label, error in zip(result.state_labels, errors):
            print(f"  {label}: {error:.6f}")

    try:
        energy = np.array([system.energy(ti, yi) for ti, yi in zip(result.t, result.y)])
    except NotImplementedError:
        pass
    else:
        if energy[0] != 0:
            print(f"Energy ratio E_final / E_initial: {energy[-1] / energy[0]:.6f}")
