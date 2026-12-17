"""Tests for HarmonicOscillator: energy, derivative, omega, validation and the
analytical solution.
"""

import numpy as np
import pytest
from physim.physics.mechanics.oscillator import HarmonicOscillator


def test_energy_known_values():
    """Test energy calculations for known oscillator states."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    # x=1, v=0: E = 0.5*3*1 = 1.5
    assert osc.energy(0.0, np.array([1.0, 0.0])) == pytest.approx(1.5)
    # x=0, v=2: E = 0.5*2*4 = 4.0
    assert osc.energy(0.0, np.array([0.0, 2.0])) == pytest.approx(4.0)
    # x=1, v=2: E = 1.5 + 4.0 = 5.5
    assert osc.energy(0.0, np.array([1.0, 2.0])) == pytest.approx(5.5)

def test_energy_conserved_along_analytical_solution():
    """Test that energy remains constant along the analytical solution."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    y0 = np.array([0.7, -0.4])
    t = np.linspace(0.0, 20.0, 1000)
    states = osc.analytical_solution(t, y0)

    energies = np.array([osc.energy(ti, yi) for ti, yi in zip(t, states)])

    np.testing.assert_allclose(energies, osc.energy(0.0, y0), rtol=1e-12)

def test_energy_vectorized_matches_single_state():
    """Test that vectorized energy calculations match single-state calculations."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    states = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 2.0]])
    expected = [osc.energy(0.0, s) for s in states]
    np.testing.assert_allclose(osc.energy(0.0, states), expected)

def test_derivative_known_values():
    """dx/dt = v and dv/dt = -(k/m) x for known states."""
    osc = HarmonicOscillator(m=2.0, k=3.0)  # k/m = 1.5
    np.testing.assert_allclose(osc.derivative(0.0, np.array([1.0, 0.0])), [0.0, -1.5])
    np.testing.assert_allclose(osc.derivative(0.0, np.array([0.5, 2.0])), [2.0, -0.75])

def test_derivative_zero_at_equilibrium():
    """At x=0, v=0 the system is at rest: dy/dt = 0."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    np.testing.assert_allclose(osc.derivative(0.0, np.array([0.0, 0.0])), [0.0, 0.0])

def test_omega():
    """Test that the oscillator angular frequency uses sqrt(k/m)."""
    osc = HarmonicOscillator(m=2.0, k=8.0)  # sqrt(8/2) = 2
    assert osc.omega == pytest.approx(2.0)

def test_state_labels():
    """Test that oscillator state labels describe position and velocity."""
    osc = HarmonicOscillator(m=1.0, k=1.0)
    assert osc.state_labels == ["position", "velocity"]

@pytest.mark.parametrize("m, k", [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0)])
def test_invalid_parameters_raise(m, k):
    """Mass and spring constant must be strictly positive."""
    with pytest.raises(ValueError):
        HarmonicOscillator(m=m, k=k)

def test_analytical_solution_matches_initial_condition():
    """At t = 0 the analytical solution equals the initial condition."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    y0 = np.array([0.7, -0.4])
    states = osc.analytical_solution(np.array([0.0]), y0)
    np.testing.assert_allclose(states[0], y0, atol=1e-14)

def test_analytical_solution_is_periodic():
    """After one period T = 2*pi/omega the state returns to y0."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    y0 = np.array([0.7, -0.4])
    period = 2 * np.pi / osc.omega
    states = osc.analytical_solution(np.array([0.0, period]), y0)
    np.testing.assert_allclose(states[1], y0, atol=1e-12)

def test_analytical_solution_satisfies_ode():
    """The time derivative of the analytical solution equals derivative(t, y)."""
    osc = HarmonicOscillator(m=2.0, k=3.0)
    y0 = np.array([0.7, -0.4])
    t = np.linspace(0.0, 5.0, 20001)
    states = osc.analytical_solution(t, y0)

    numerical_rate = np.gradient(states, t, axis=0)  # central differences, O(h^2)
    exact_rate = np.array([osc.derivative(ti, yi) for ti, yi in zip(t, states)])

    # Skip endpoints: np.gradient is only first-order accurate there.
    np.testing.assert_allclose(numerical_rate[1:-1], exact_rate[1:-1], atol=1e-6)