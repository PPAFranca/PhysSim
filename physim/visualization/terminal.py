"""Plain-text presentation of simulation results in the terminal."""

import numpy as np

from physim.core.config import SimulationConfig
from physim.core.state import SimulationResult
from physim.physics.base import PhysicalSystem
from physim.analysis.errors import compute_error
from physim.analysis.energy import compute_energy_drift

def print_summary(system: PhysicalSystem, integrator_name: str,
                  config: SimulationConfig, result: SimulationResult) -> None:
    """Print a plain-text summary of a finished simulation.

    The output has up to four parts:
        1. Integrator name, interval, dt and number of steps.
        2. The final state, one line per state label.
        3. The maximum absolute error of each component against
           system.analytical_solution, if the system provides one.
        4. The ratio E_final / E_initial computed from system.energy, if the
           system provides an energy and E_initial is not zero.

    Parts 3 and 4 are skipped when the system raises NotImplementedError for
    them. Numbers are printed with six decimals.

    Args:
        system: The simulated system.
        integrator_name: Name shown in the header (display only).
        config: The configuration the simulation was run with.
        result: The simulation output.
    """
    n_steps = len(result.t) - 1
    print(f"\nSystem: {type(system).__name__}")
    print(f"\nIntegrator: {integrator_name}")
    print(f"Interval: [{config.t_start}, {config.t_end}], dt = {config.dt}, steps = {n_steps}")
    print("Final state:")

    for label, value in zip(result.state_labels, result.y[-1]):
        print(f"  {label}: {value:.6f}")

    try:
        exact = system.analytical_solution(result.t - config.t_start, config.y0)
    except NotImplementedError:
        pass
    else:
        print_errors(result, exact)

    try:
        print_energy_drift(system, result)
    except (NotImplementedError, ValueError):
        pass


def print_errors(result: SimulationResult, exact: np.ndarray) -> None:
    """Print error metrics for each state variable."""
    errors = compute_error(result, exact)

    print("Error metrics vs analytical solution:")

    for i, label in enumerate(result.state_labels):
        print(f"  {label}:")
        print(f"    Maximum absolute error: {errors['maximum'][i]:.6f}")
        print(f"    Mean absolute error:    {errors['mean'][i]:.6f}")
        print(f"    RMS absolute error:     {errors['rms'][i]:.6f}")


def print_energy_drift(system: PhysicalSystem, result: SimulationResult) -> None:
    """Print the maximum relativeenergy drift of a simulation result."""
    try:
        drift = compute_energy_drift(system, result)
        print(f"Maximum relative energy drift: {drift:.6f}")
    except (NotImplementedError, ValueError) as e:
        print(f"Error computing energy drift: {e}")