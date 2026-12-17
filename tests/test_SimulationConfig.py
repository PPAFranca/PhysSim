"""Tests for SimulationConfig: stored fields, y0 normalization and validation."""

import numpy as np
import pytest
from physim.core.config import SimulationConfig


def test_valid_config_stores_fields():
    """A valid configuration keeps t_start, t_end and dt unchanged."""
    config = SimulationConfig(t_start=0.0, t_end=10.0, dt=0.01, y0=[1.0, 0.0])
    assert config.t_start == 0.0
    assert config.t_end == 10.0
    assert config.dt == 0.01


def test_list_y0_is_converted_to_float_array():
    """A plain list of ints is normalized to a float ndarray."""
    config = SimulationConfig(t_start=0.0, t_end=1.0, dt=0.1, y0=[1, 0])
    assert isinstance(config.y0, np.ndarray)
    assert config.y0.dtype == float
    np.testing.assert_array_equal(config.y0, [1.0, 0.0])


@pytest.mark.parametrize("t_start, t_end", [(1.0, 1.0), (2.0, 1.0)])
def test_invalid_time_interval_raises(t_start, t_end):
    """The interval must satisfy t_start < t_end (empty or reversed is invalid)."""
    with pytest.raises(ValueError):
        SimulationConfig(t_start=t_start, t_end=t_end, dt=0.1, y0=[1.0, 0.0])


@pytest.mark.parametrize("dt", [0.0, -0.1])
def test_non_positive_dt_raises(dt):
    """dt must be strictly positive: zero and negative steps are rejected."""
    with pytest.raises(ValueError):
        SimulationConfig(t_start=0.0, t_end=1.0, dt=dt, y0=[1.0, 0.0])


@pytest.mark.parametrize("y0", [1.0, [[1.0, 0.0]]])  # 0-D scalar, 2-D matrix
def test_non_1d_y0_raises(y0):
    """y0 must be one-dimensional: a scalar or a matrix is rejected."""
    with pytest.raises(ValueError):
        SimulationConfig(t_start=0.0, t_end=1.0, dt=0.1, y0=y0)