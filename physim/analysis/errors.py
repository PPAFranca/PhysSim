"""Calculate the errors between simulation and exact solution for every state label"""
import numpy as np

from physim.core.state import SimulationResult

def compute_error(result: SimulationResult, exact: np.ndarray = None) -> dict:
    """Calculate error metrics between simulation result and exact solution."""
    difference = np.abs(result.y - exact)

    return {
        "maximum": difference.max(axis=0),
        "mean": difference.mean(axis=0),
        "rms": np.sqrt(np.mean(difference**2, axis=0))
    }

