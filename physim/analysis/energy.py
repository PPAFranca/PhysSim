"""Energy-conservation metrics for simulation results."""

import numpy as np

from physim.physics.base import PhysicalSystem
from physim.core.state import SimulationResult

def compute_energy_drift(system: PhysicalSystem, result: SimulationResult) -> float:
    """Return the maximum relative energy drift, max|E(t) - E0| / |E0|.

    The maximum is taken over all time points, so an error that grows and then
    returns to E0 by the final time is still reported. |E0| is used because
    total energy can be negative (e.g. a bound gravitational orbit).

    Raises:
        NotImplementedError: If the system defines no energy.
        ValueError: If E0 is zero, where a relative drift is undefined.
    """
    energy = np.array([system.energy(t, y) for t, y in zip(result.t, result.y)])

    if energy[0] == 0:
        raise ValueError("Initial energy is zero.")

    return float(np.max(np.abs(energy - energy[0])) / abs(energy[0]))
