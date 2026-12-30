# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for compute_error."""

import numpy as np
import pytest

from physim.analysis.errors import compute_error
from physim.core.state import SimulationResult


@pytest.fixture
def result():
    return SimulationResult(t=[0.0, 1.0], y=[[1.0, 10.0], [2.0, 20.0]],
                            state_labels=["position", "velocity"])


def test_known_values_per_column(result):
    """Position errors are 3 and 4; velocity errors are 0 and 2."""
    exact = np.array([[4.0, 10.0], [-2.0, 22.0]])
    errors = compute_error(result, exact)
    np.testing.assert_allclose(errors["maximum"], [4.0, 2.0])
    np.testing.assert_allclose(errors["mean"], [3.5, 1.0])
    np.testing.assert_allclose(errors["rms"], [np.sqrt(12.5), np.sqrt(2.0)])


def test_identical_solution_has_zero_error(result):
    errors = compute_error(result, result.y.copy())
    for values in errors.values():
        np.testing.assert_array_equal(values, [0.0, 0.0])


def test_wrong_shape_raises(result):
    """A single row would otherwise broadcast silently."""
    with pytest.raises(ValueError):
        compute_error(result, result.y[:1])
