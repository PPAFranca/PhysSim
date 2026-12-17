# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for SimulationResult: field storage, normalization and shape validation."""

import numpy as np
import pytest
from physim.core.state import SimulationResult


def test_valid_result_stores_fields():
    """Test that a valid simulation result retains its fields."""
    t = np.array([0.0, 0.1, 0.2])
    y = np.array([[1.0, 0.0], [0.9, -0.1], [0.8, -0.2]])
    result = SimulationResult(t=t, y=y, state_labels=["position", "velocity"])
    np.testing.assert_array_equal(result.t, t)
    np.testing.assert_array_equal(result.y, y)
    assert result.state_labels == ["position", "velocity"]


def test_lists_are_converted_to_float_arrays():
    """Plain nested lists of ints are normalized to float ndarrays."""
    result = SimulationResult(t=[0, 1], y=[[1, 0], [0, 1]], state_labels=["x", "v"])
    assert isinstance(result.t, np.ndarray) and result.t.dtype == float
    assert isinstance(result.y, np.ndarray) and result.y.dtype == float


def test_y_rows_correspond_to_time_points():
    """Row i of y is the state at t[i]."""
    result = SimulationResult(
        t=[0.0, 1.0, 2.0],
        y=[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        state_labels=["x", "v"],
    )
    np.testing.assert_array_equal(result.y[:, 0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("t", [0.0, [[0.0, 1.0]]])  # 0-D scalar, 2-D matrix
def test_non_1d_t_raises(t):
    """Test that time arrays with invalid dimensionality raise an error."""
    with pytest.raises(ValueError):
        SimulationResult(t=t, y=[[1.0, 0.0]], state_labels=["x", "v"])


@pytest.mark.parametrize("y", [[1.0, 0.0], [[[1.0, 0.0]]]])  # 1-D, 3-D
def test_non_2d_y_raises(y):
    """Test that state arrays with invalid dimensionality raise an error."""
    with pytest.raises(ValueError):
        SimulationResult(t=[0.0], y=y, state_labels=["x", "v"])


def test_time_and_state_length_mismatch_raises():
    """t has 3 points but y has only 2 rows."""
    with pytest.raises(ValueError):
        SimulationResult(
            t=[0.0, 1.0, 2.0],
            y=[[1.0, 0.0], [2.0, 0.0]],
            state_labels=["x", "v"],
        )


def test_label_count_mismatch_raises():
    """y has 2 state variables but only 1 label is given."""
    with pytest.raises(ValueError):
        SimulationResult(t=[0.0, 1.0], y=[[1.0, 0.0], [2.0, 0.0]], state_labels=["x"])
