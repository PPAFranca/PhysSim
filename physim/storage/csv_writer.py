"""Write simulation results to CSV files.

Provides functionality for exporting SimulationResult objects to CSV format,
including time points and labeled state variables.
"""
import os 
import pandas as pd
from physim.core.state import SimulationResult

def write_results_to_csv(result: SimulationResult, filename: str | os.PathLike) -> None:
    """Write simulation results to a CSV file.

    Args:
        result: SimulationResult object containing time points, state values, and state labels.
        filename: Name of the CSV file to write the results to.
    """
    # Create a DataFrame from the simulation results
    df = pd.DataFrame(result.y, columns=result.state_labels)
    if "time" not in df.columns:
        df.insert(0, 'time', result.t)

    # Write the DataFrame to a CSV file
    df.to_csv(filename, index=False, float_format="%.17g")
