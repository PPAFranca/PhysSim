# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for run_simulation: output shapes, time grid, initial condition and
error handling.
"""

import numpy as np
import pytest
from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.integrators.euler import ForwardEuler
from physim.physics.base import PhysicalSystem
from physim.physics.mechanics.oscillator import HarmonicOscillator


class _ConstantRate(PhysicalSystem):
    """dy/dt = c, so Euler is exact: y(t) = y0 + c*t."""
    def __init__(self, c):
        """Store the constant derivative c."""
        self.c = np.asarray(c, dtype=float)

    @property
    def state_labels(self):
        """Return two component labels."""
        return ["a", "b"]

    def derivative(self, t, y):
        """Return c, whatever t and y are."""
        return self.c


def _oscillator_run(dt=0.1, t_end=1.0):
    """Run Forward Euler on an m=2, k=3 oscillator from y0 = [0.7, -0.4].

    Returns:
        tuple: (oscillator, config, result).
    """
    osc = HarmonicOscillator(m=2.0, k=3.0)
    config = SimulationConfig(t_start=0.0, t_end=t_end, dt=dt, y0=[0.7, -0.4])
    return osc, config, run_simulation(osc, ForwardEuler(), config)


def test_result_shapes_and_labels():
    """n steps give n + 1 rows, and the result carries the system's labels."""
    osc, _, result = _oscillator_run(dt=0.1, t_end=1.0)
    assert result.t.shape == (11,)          # 10 steps -> 11 points
    assert result.y.shape == (11, 2)
    assert result.state_labels == osc.state_labels


def test_time_grid_endpoints_and_uniform_spacing():
    """The grid starts at t_start, ends at t_end and is uniformly spaced by dt."""
    _, _, result = _oscillator_run(dt=0.1, t_end=1.0)
    assert result.t[0] == 0.0
    assert result.t[-1] == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(np.diff(result.t), 0.1, atol=1e-12)


def test_first_row_is_initial_condition():
    """The first row of the result equals y0."""
    _, config, result = _oscillator_run()
    np.testing.assert_array_equal(result.y[0], config.y0)


def test_config_y0_is_not_modified():
    """Running a simulation leaves config.y0 untouched."""
    _, config, _ = _oscillator_run()
    np.testing.assert_array_equal(config.y0, [0.7, -0.4])


def test_matches_manual_euler_loop():
    """The engine must be equivalent to calling step() in a plain loop."""
    osc, config, result = _oscillator_run(dt=0.05, t_end=1.0)
    euler = ForwardEuler()
    y = config.y0.copy()
    for i in range(20):
        y = euler.step(osc, i * 0.05, y, 0.05)
    np.testing.assert_allclose(result.y[-1], y, rtol=1e-12)


def test_constant_rate_system_is_exact():
    """dy/dt = c gives y = y0 + c*(t - t_start), here with t_start = 1."""
    config = SimulationConfig(t_start=1.0, t_end=3.0, dt=0.5, y0=[1.0, 1.0])
    result = run_simulation(_ConstantRate([2.0, -1.0]), ForwardEuler(), config)
    expected = np.array([1.0, 1.0]) + np.array([2.0, -1.0]) * (result.t[:, None] - 1.0)
    np.testing.assert_allclose(result.y, expected, atol=1e-12)


def test_nonzero_t_start_is_respected():
    """With t_start = 1 the time grid runs from 1 to 3."""
    config = SimulationConfig(t_start=1.0, t_end=3.0, dt=0.5, y0=[1.0, 1.0])
    result = run_simulation(_ConstantRate([0.0, 0.0]), ForwardEuler(), config)
    assert result.t[0] == 1.0
    assert result.t[-1] == pytest.approx(3.0, abs=1e-12)


def test_dt_with_floating_point_ratio_is_accepted():
    """0.3 / 0.1 == 2.9999999999999996 in floating point; must still be 3 steps."""
    config = SimulationConfig(t_start=0.0, t_end=0.3, dt=0.1, y0=[1.0, 0.0])
    result = run_simulation(HarmonicOscillator(1.0, 1.0), ForwardEuler(), config)
    assert len(result.t) == 4


def test_dt_not_dividing_interval_raises():
    """A step that does not divide the interval (1.0 / 0.3) raises ValueError."""
    config = SimulationConfig(t_start=0.0, t_end=1.0, dt=0.3, y0=[1.0, 0.0])
    with pytest.raises(ValueError):
        run_simulation(HarmonicOscillator(1.0, 1.0), ForwardEuler(), config)


def test_y0_dimension_mismatch_raises():
    """A 3-component y0 for a 2-component system raises ValueError."""
    config = SimulationConfig(t_start=0.0, t_end=1.0, dt=0.1, y0=[1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        run_simulation(HarmonicOscillator(1.0, 1.0), ForwardEuler(), config)