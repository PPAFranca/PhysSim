# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for compute_energy_drift."""

import numpy as np
import pytest

from physim.analysis.energy import compute_energy_drift
from physim.core.state import SimulationResult
from physim.physics.base import PhysicalSystem


class _Shifted(PhysicalSystem):
    """Energy is the state value itself, so tests can choose E(t) directly."""

    @property
    def state_labels(self):
        return ["e"]

    def derivative(self, t, y):
        return np.zeros_like(y)

    def energy(self, t, y):
        return y[0]


class _NoEnergy(_Shifted):
    energy = PhysicalSystem.energy


def _result(energies):
    return SimulationResult(t=np.arange(len(energies)),
                            y=[[e] for e in energies], state_labels=["e"])


@pytest.mark.parametrize("energies, expected", [
    ([2.0, 3.0, 2.0], 0.5),       # maximum over time, not the final value
    ([2.0, 1.0, 2.5], 0.5),       # losses count too
    ([-8.0, -7.0], 0.125),        # negative E0: drift stays positive
    ([2.0, 2.0], 0.0),
])
def test_drift_values(energies, expected):
    drift = compute_energy_drift(_Shifted(), _result(energies))
    assert drift == pytest.approx(expected)


def test_zero_initial_energy_raises():
    with pytest.raises(ValueError):
        compute_energy_drift(_Shifted(), _result([0.0, 1.0]))


def test_system_without_energy_raises():
    with pytest.raises(NotImplementedError):
        compute_energy_drift(_NoEnergy(), _result([1.0, 1.0]))
