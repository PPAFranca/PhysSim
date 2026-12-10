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
