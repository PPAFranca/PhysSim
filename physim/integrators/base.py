"""Abstract interface for fixed-step numerical integrators."""

import numpy as np
from abc import ABC, abstractmethod
from physim.physics.base import PhysicalSystem

class Integrator(ABC):
    """Base class for fixed-step integrators of dy/dt = f(t, y).

    Subclasses implement step. Each subclass is expected to set the class
    attribute order, but this is not enforced.

    Attributes:
        order: Theoretical global order of convergence p of the method: the
            error at a fixed final time scales like dt**p, while the local
            truncation error of one step is O(dt**(p + 1)).
    """

    order: int

    @abstractmethod
    def step(self, system: PhysicalSystem, t: float, y: np.ndarray, dt: float) -> np.ndarray:
        """Perform a single integration step from t to t + dt.

        Returns the new state as a new array; y must not be modified in place.

        Args:
            system: The physical system providing dy/dt = f(t, y).
            t: Time at the start of the step (s).
            y: State at time t, shape (n,).
            dt: Step size (s).

        Returns:
            np.ndarray: The state at t + dt, shape (n,).
        """

