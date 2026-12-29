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

def print_errors(result: SimulationResult, exact: np.ndarray) -> None:
    """Print error metrics for each state variable."""
    errors = compute_error(result, exact)

    print("Error metrics vs analytical solution:")

    for i, label in enumerate(result.state_labels):
        print(f"  {label}:")
        print(f"    Maximum absolute error: {errors['maximum'][i]:.6f}")
        print(f"    Mean absolute error:    {errors['mean'][i]:.6f}")
        print(f"    RMS absolute error:     {errors['rms'][i]:.6f}")
