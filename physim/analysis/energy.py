import numpy as np

from physim.physics.base import PhysicalSystem
from physim.core.state import SimulationResult

def compute_energy_drift(system: PhysicalSystem, result: SimulationResult) -> float:
    """Compute the energy drift of a simulation result."""
    if not hasattr(system, "energy"):
        raise NotImplementedError("System does not provide energy computation.")

    energy = np.array([system.energy(t, y) for t, y in zip(result.t, result.y)])
    
    if energy[0] == 0:
        raise ValueError("Initial energy is zero.")

    return np.max(np.abs(energy - energy[0])) / energy[0]

def print_energy_drift(system: PhysicalSystem, result: SimulationResult) -> None:
    """Print the maximum relativeenergy drift of a simulation result."""
    try:
        drift = compute_energy_drift(system, result)
        print(f"Maximum relative energy drift: {drift:.6f}")
    except (NotImplementedError, ValueError) as e:
        print(f"Error computing energy drift: {e}")