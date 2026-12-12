from physim.integrators.base import Integrator
from physim.physics.base import PhysicalSystem
import numpy as np

class ForwardEuler(Integrator):  # pylint: disable=too-few-public-methods
    """First-order forward Euler integrator."""

    order = 1

    def step(self, system: PhysicalSystem, t: float, y: np.ndarray, dt: float) -> np.ndarray:
        f = system.derivative(t, y)
        next_y = y + dt * f
        return next_y