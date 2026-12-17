"""Tests for CSV export functionality."""

import pandas as pd
import numpy as np

from physim.core.state import SimulationResult
from physim.storage.csv_writer import write_results_to_csv
from physim.storage.csv_reader import read_results_from_csv

def test_write_results_to_csv(tmp_path):
    """Test that simulation results are correctly written to CSV."""
    result = SimulationResult(
        t=np.array([0.0, 0.1, 0.2]),
        y=np.array([
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2]
        ]),
        state_labels=["position", "velocity"]
    )

    filename = tmp_path / "results.csv"

    write_results_to_csv(result, filename)

    df = pd.read_csv(filename)

    assert list(df.columns) == ["time", "position", "velocity"]
    assert len(df) == 3

    np.testing.assert_array_equal(df["time"], result.t)
    np.testing.assert_array_equal(
        df[["position", "velocity"]].to_numpy(),
        result.y
    )


def test_read_results_from_csv(tmp_path):
    """Test that simulation results are correctly reconstructed from CSV."""
    data = {
        "time": [0.0, 0.1, 0.2],
        "position": [1.0, 0.9, 0.8],
        "velocity": [0.0, 0.1, 0.2]
    }

    filename = tmp_path / "results.csv"
    pd.DataFrame(data).to_csv(filename, index=False)

    result = read_results_from_csv(filename)

    assert isinstance(result, SimulationResult)
    assert result.state_labels == ["position", "velocity"]

    np.testing.assert_array_equal(
        result.t,
        np.array([0.0, 0.1, 0.2])
    )

    np.testing.assert_array_equal(
        result.y,
        np.array([
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2]
        ])
    )