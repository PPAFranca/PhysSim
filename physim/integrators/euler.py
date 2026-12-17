"""Forward (explicit) Euler method."""

from physim.integrators.base import Integrator
from physim.physics.base import PhysicalSystem
import numpy as np

class ForwardEuler(Integrator):  # pylint: disable=too-few-public-methods
    """Forward (explicit) Euler method, global order 1.

    Advances the state with y_(n+1) = y_n + dt * f(t_n, y_n), using one
    derivative evaluation per step. The local truncation error is O(dt**2) and
    the global error at a fixed final time is O(dt).

    Applied to the harmonic oscillator the method does not conserve energy: the
    energy is multiplied by exactly (1 + omega**2 * dt**2) at every step, so it
    grows for every dt > 0.

    Attributes:
        order: 1.
    """

    order = 1

    def step(self, system: PhysicalSystem, t: float, y: np.ndarray, dt: float) -> np.ndarray:
        """Return y + dt * f(t, y).

        Args:
            system: The physical system providing f(t, y).
            t: Time at the start of the step (s).
            y: State at time t, shape (n,). It is not modified.
            dt: Step size (s).

        Returns:
            np.ndarray: New array with the state at t + dt, shape (n,).
        """
        f = system.derivative(t, y)
        next_y = y + dt * f
        return next_y