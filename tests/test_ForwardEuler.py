# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for the ForwardEuler integrator and the Integrator base class."""

import numpy as np
import pytest
from physim.integrators.base import Integrator
from physim.integrators.euler import ForwardEuler
from physim.physics.base import PhysicalSystem
from physim.physics.mechanics.oscillator import HarmonicOscillator


class _ConstantRate(PhysicalSystem):
    """dy/dt = c (constant), so y(t) = y0 + c*t exactly."""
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


def test_cannot_instantiate_abstract_integrator():
    """The base integrator is abstract and cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Integrator()  # pylint: disable=abstract-class-instantiated


def test_order_is_one():
    """ForwardEuler declares global order 1 (local truncation error O(dt**2))."""
    assert ForwardEuler.order == 1


def test_step_known_values():
    """y + dt*f(y) by hand for m=2, k=3 (k/m = 1.5)."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    euler = ForwardEuler()
    # f = [0, -1.5]  ->  [1, 0 - 0.1*1.5]
    np.testing.assert_allclose(euler.step(osc, 0.0, np.array([1.0, 0.0]), 0.1), [1.0, -0.15])
    # f = [2, -0.75] ->  [0.5 + 0.2, 2 - 0.075]
    np.testing.assert_allclose(euler.step(osc, 0.0, np.array([0.5, 2.0]), 0.1), [0.7, 1.925])


def test_step_does_not_modify_input():
    """The step method leaves the supplied state array unchanged."""
    osc = HarmonicOscillator(m=1.0, k=1.0)
    y = np.array([1.0, 0.5])
    y_copy = y.copy()
    ForwardEuler().step(osc, 0.0, y, 0.1)
    np.testing.assert_array_equal(y, y_copy)


def test_exact_for_constant_derivative():
    """Euler integrates dy/dt = const exactly, for any dt."""
    system = _ConstantRate([2.0, -1.0])
    y_next = ForwardEuler().step(system, 0.0, np.array([1.0, 1.0]), 0.5)
    np.testing.assert_allclose(y_next, [2.0, 0.5])


def test_energy_grows_by_exact_factor_per_step():
    """For the oscillator, E_{n+1} = E_n * (1 + omega^2 dt^2) exactly."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    y = np.array([0.7, -0.4])
    dt = 0.05
    y_next = ForwardEuler().step(osc, 0.0, y, dt)
    expected = osc.energy(0.0, y) * (1 + osc.omega**2 * dt**2)
    assert osc.energy(0.0, y_next) == pytest.approx(expected, rel=1e-12)


def test_global_error_scales_linearly_with_dt():
    """Halving dt should roughly halve the error at t=1 (observed order ~ 1).

    Uses a manual stepping loop instead of run_simulation.
    """
    osc = HarmonicOscillator(m=1.0, k=4.0)
    y0 = np.array([1.0, 0.0])
    euler = ForwardEuler()

    def final_error(n_steps):
        """Return the norm of the state error at t = 1 after n_steps Euler steps."""
        dt = 1.0 / n_steps
        y = y0.copy()
        for i in range(n_steps):
            y = euler.step(osc, i * dt, y, dt)
        exact = osc.analytical_solution(np.array([1.0]), y0)[0]
        return np.linalg.norm(y - exact)

    ratio = final_error(1000) / final_error(2000)
    assert ratio == pytest.approx(2.0, rel=0.05)
