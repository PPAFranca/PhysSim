"""Read simulation results from CSV files.

Provides functionality for importing CSV files and reconstructing
SimulationResult objects containing time points and labeled state variables.
"""

import os
import pandas as pd
from physim.core.state import SimulationResult

def read_results_from_csv(filename: str | os.PathLike) -> SimulationResult:
    """Read simulation results from a CSV file.

    Args:
        filename: Name of the CSV file to read.

    Returns:
        SimulationResult object containing time points, state values, and state labels.
    """
    # Read the CSV file into a DataFrame
    df = pd.read_csv(filename)

    if "time" not in df.columns:
        raise ValueError("CSV must contain a 'time' column")
    
    # Extract time points
    t = df.pop("time").to_numpy()

    if df.shape[1] == 0:
        raise ValueError("CSV file contains no state variables")

    # Extract state values and labels
    state_labels = list(df.columns)
    y = df.to_numpy()

    return SimulationResult(t=t, y=y, state_labels=state_labels)
