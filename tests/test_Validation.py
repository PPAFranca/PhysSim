# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Validation of Forward Euler against the analytical solution of the harmonic
oscillator: accuracy, observed order and energy growth.
"""

import numpy as np
import pytest
from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.integrators.euler import ForwardEuler
from physim.physics.mechanics.oscillator import HarmonicOscillator


def _run(dt, t_end=1.0, m=1.0, k=4.0, y0=(1.0, 0.0)):
    """Run Forward Euler on the oscillator; return (osc, config, result)."""
    osc = HarmonicOscillator(m=m, k=k)
    config = SimulationConfig(t_start=0.0, t_end=t_end, dt=dt, y0=list(y0))
    return osc, config, run_simulation(osc, ForwardEuler(), config)


def _max_position_error(dt):
    """Max |x_numerical - x_exact| over all time points."""
    osc, config, result = _run(dt)
    exact = osc.analytical_solution(result.t, config.y0)
    return np.max(np.abs(result.y[:, 0] - exact[:, 0]))


def test_numerical_and_analytical_shapes_match():
    """analytical_solution returns an array shaped like the numerical result."""
    osc, config, result = _run(dt=0.01)
    exact = osc.analytical_solution(result.t, config.y0)
    assert exact.shape == result.y.shape


def test_error_is_zero_at_initial_time():
    """Numerical and analytical solutions both start at y0."""
    osc, config, result = _run(dt=0.01)
    exact = osc.analytical_solution(result.t, config.y0)
    np.testing.assert_allclose(result.y[0], exact[0], atol=1e-14)


def test_small_dt_gives_small_position_error():
    """At dt=1e-3, T=1, the Euler error is ~2e-3 (amplitude growth); bound is 1e-2."""
    assert _max_position_error(dt=1e-3) < 1e-2


def test_observed_order_is_one():
    """Fit log(error) = log(C) + p*log(dt); Euler should give p ~ 1."""
    dts = np.array([0.02, 0.01, 0.005, 0.0025])
    errors = np.array([_max_position_error(dt) for dt in dts])
    p, _ = np.polyfit(np.log(dts), np.log(errors), 1)
    assert p == pytest.approx(1.0, abs=0.1)


def test_error_decreases_as_dt_decreases():
    """The maximum position error shrinks as dt is halved (0.02, 0.01, 0.005)."""
    errors = [_max_position_error(dt) for dt in (0.02, 0.01, 0.005)]
    assert errors[0] > errors[1] > errors[2]


def test_energy_growth_matches_closed_form():
    """E_n / E_0 = (1 + omega^2 dt^2)^n for Forward Euler on the oscillator."""
    dt, t_end = 0.01, 10.0
    osc, _, result = _run(dt=dt, t_end=t_end)
    n = len(result.t) - 1
    energy = osc.energy(0.0, result.y)  # vectorized over rows
    expected_ratio = (1 + osc.omega**2 * dt**2) ** n
    assert energy[-1] / energy[0] == pytest.approx(expected_ratio, rel=1e-9)


def test_energy_increases_monotonically():
    """Forward Euler never loses energy on the oscillator: it only gains."""
    osc, _, result = _run(dt=0.01, t_end=10.0)
    energy = osc.energy(0.0, result.y)
    assert np.all(np.diff(energy) > 0)