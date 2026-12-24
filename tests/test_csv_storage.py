# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for CSV export functionality."""

import pandas as pd
import numpy as np
import pytest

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

# AI-assisted: the tests below were written with Claude (Anthropic), Dec 2026.

def test_round_trip_is_exact(tmp_path):
    """Writing then reading returns bit-for-bit the same floats and labels."""
    original = SimulationResult(
        t=[0.0, 0.1, 3 * 0.1],
        y=[[1 / 3, -2 / 7], [1e-300, 1e300], [np.pi, np.nextafter(1.0, 2.0)]],
        state_labels=["position", "velocity"],
    )
    filename = str(tmp_path / "results.csv")      # str paths work too

    write_results_to_csv(original, filename)
    loaded = read_results_from_csv(filename)

    np.testing.assert_array_equal(loaded.t, original.t)
    np.testing.assert_array_equal(loaded.y, original.y)
    assert loaded.state_labels == original.state_labels


@pytest.mark.parametrize("content, message", [
    ("position,velocity\n1.0,0.0\n", "time"),
    ("time\n0.0\n", "no state variables"),
])
def test_read_rejects_bad_columns(tmp_path, content, message):
    filename = tmp_path / "bad.csv"
    filename.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_results_from_csv(filename)


def test_read_rejects_non_numeric_values(tmp_path):
    filename = tmp_path / "bad.csv"
    filename.write_text("time,position\n0.0,abc\n")
    with pytest.raises(ValueError):
        read_results_from_csv(filename)