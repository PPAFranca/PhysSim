"""Read simulation results from CSV files.

Provides functionality for importing CSV files and reconstructing
SimulationResult objects containing time points and labeled state variables.
"""

import pandas as pd
from physim.core.state import SimulationResult

def read_results_from_csv(filename: str) -> SimulationResult:
    """Read simulation results from a CSV file.

    Args:
        filename: Name of the CSV file to read.

    Returns:
        SimulationResult object containing time points, state values, and state labels.
    """
    # Read the CSV file into a DataFrame
    df = pd.read_csv(filename)

    # Extract time points
    t = df.pop("time").to_numpy()

    # Extract state values and labels
    state_labels = list(df.columns)
    y = df.to_numpy()

    return SimulationResult(t=t, y=y, state_labels=state_labels)
