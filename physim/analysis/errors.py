"""Calculate the errors between simulation and exact solution for every state label"""
import numpy as np

from physim.core.state import SimulationResult

def compute_error(result: SimulationResult, exact: np.ndarray) -> dict:
    """Calculate error metrics between simulation result and exact solution."""
    # Without this check NumPy could broadcast a wrong shape and return nonsense.
    if np.shape(exact) != result.y.shape:
        raise ValueError("exact must have the same shape as result.y")

    difference = np.abs(result.y - exact)

    return {
        "maximum": difference.max(axis=0),
        "mean": difference.mean(axis=0),
        "rms": np.sqrt(np.mean(difference**2, axis=0))
    }
