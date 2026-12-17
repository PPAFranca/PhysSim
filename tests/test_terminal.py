# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for print_summary, checking the captured standard output."""

import numpy as np
import pytest
from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.integrators.euler import ForwardEuler
from physim.physics.base import PhysicalSystem
from physim.physics.mechanics.oscillator import HarmonicOscillator
from physim.visualization.terminal import print_summary


class _ConstantRate(PhysicalSystem):
    """dy/dt = c. No energy, no analytical solution (both optional methods raise)."""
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


class _EnergyOnly(_ConstantRate):
    """Has an energy (sum of components) but still no analytical solution."""
    def energy(self, t, y):
        """Return the sum of the state components."""
        return np.sum(y, axis=-1)


def _run(system, y0, dt=0.1, t_end=1.0):
    """Run Forward Euler on system from y0; return (config, result)."""
    config = SimulationConfig(t_start=0.0, t_end=t_end, dt=dt, y0=y0)
    return config, run_simulation(system, ForwardEuler(), config)


def _summary(system, y0, **kwargs):
    """Not a fixture: returns (config, result); caller prints and captures."""
    return _run(system, y0, **kwargs)


def test_header_shows_integrator_interval_and_steps(capsys):
    """The header shows the integrator name, the interval, dt and the step count."""
    osc = HarmonicOscillator(m=1.0, k=4.0)
    config, result = _run(osc, [1.0, 0.0], dt=0.1, t_end=1.0)
    print_summary(osc, "Forward Euler", config, result)
    out = capsys.readouterr().out
    assert "Integrator: Forward Euler" in out
    assert "Interval: [0.0, 1.0], dt = 0.1, steps = 10" in out


def test_final_state_maps_labels_to_columns(capsys):
    """y(1) = y0 + c*1 = [3, 0]; checks label -> column order, not just formatting."""
    system = _ConstantRate([2.0, -1.0])
    config, result = _run(system, [1.0, 1.0], dt=0.5, t_end=1.0)
    print_summary(system, "Forward Euler", config, result)
    out = capsys.readouterr().out
    assert "  a: 3.000000" in out
    assert "  b: 0.000000" in out


def test_error_section_matches_independent_computation(capsys):
    """The printed errors equal max |numerical - analytical| for each component."""
    osc = HarmonicOscillator(m=1.0, k=4.0)
    config, result = _run(osc, [1.0, 0.0], dt=0.1, t_end=1.0)
    exact = osc.analytical_solution(result.t, config.y0)
    err_x = np.max(np.abs(result.y[:, 0] - exact[:, 0]))
    err_v = np.max(np.abs(result.y[:, 1] - exact[:, 1]))

    print_summary(osc, "Forward Euler", config, result)
    out = capsys.readouterr().out

    assert "Maximum absolute error vs analytical solution:" in out
    error_section = out.split("Maximum absolute error vs analytical solution:")[1]
    assert f"position: {err_x:.6f}" in error_section
    assert f"velocity: {err_v:.6f}" in error_section


def test_energy_ratio_matches_forward_euler_closed_form(capsys):
    """E_n / E_0 = (1 + omega^2 dt^2)^n for Forward Euler on the oscillator."""
    osc = HarmonicOscillator(m=1.0, k=4.0)
    dt, n = 0.1, 10
    config, result = _run(osc, [1.0, 0.0], dt=dt, t_end=dt * n)
    expected = (1 + osc.omega**2 * dt**2) ** n

    print_summary(osc, "Forward Euler", config, result)
    out = capsys.readouterr().out
    assert f"Energy ratio E_final / E_initial: {expected:.6f}" in out


def test_error_and_energy_skipped_when_not_implemented(capsys):
    """A system with no analytical solution and no energy prints only the
    header and the final state.
    """
    system = _ConstantRate([2.0, -1.0])
    config, result = _run(system, [1.0, 1.0], dt=0.5, t_end=1.0)
    print_summary(system, "Forward Euler", config, result)
    out = capsys.readouterr().out
    assert "Final state:" in out
    assert "Maximum absolute error" not in out
    assert "Energy ratio" not in out


def test_energy_still_printed_without_analytical_solution(capsys):
    """The two optional sections are independent. E: 2 -> 3, ratio 1.5."""
    system = _EnergyOnly([2.0, -1.0])
    config, result = _run(system, [1.0, 1.0], dt=0.5, t_end=1.0)
    print_summary(system, "Forward Euler", config, result)
    out = capsys.readouterr().out
    assert "Maximum absolute error" not in out
    assert "Energy ratio E_final / E_initial: 1.500000" in out


def test_zero_initial_energy_does_not_divide_by_zero(capsys):
    """Oscillator at rest at the origin has E_0 = 0; the ratio line is skipped."""
    osc = HarmonicOscillator(m=1.0, k=4.0)
    config, result = _run(osc, [0.0, 0.0])
    print_summary(osc, "Forward Euler", config, result)  # must not raise
    out = capsys.readouterr().out
    assert "Energy ratio" not in out