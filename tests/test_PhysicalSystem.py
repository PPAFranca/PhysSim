"""Tests for the PhysicalSystem abstract base class."""

import numpy as np
import pytest
from physim.physics.base import PhysicalSystem


def test_cannot_instantiate_abstract_base():
    """The abstract base class cannot be instantiated directly."""
    with pytest.raises(TypeError):
        PhysicalSystem()  # pylint: disable=abstract-class-instantiated

class _MinimalSystem(PhysicalSystem):
    """Implements only the abstract members, to expose the base-class defaults."""
    @property
    def state_labels(self):
        """Return a single state label."""
        return ["y"]

    def derivative(self, t, y):
        """Return dy/dt = -y."""
        return -y

def test_optional_methods_raise_not_implemented():
    """Optional base methods should raise when they are not implemented."""
    system = _MinimalSystem()
    with pytest.raises(NotImplementedError):
        system.energy(0.0, np.array([1.0]))
    with pytest.raises(NotImplementedError):
        system.analytical_solution(np.array([0.0]), np.array([1.0]))