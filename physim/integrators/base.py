from abc import ABC, abstractmethod
from physim.physics.base import PhysicalSystem
import numpy as np

class Integrator(ABC):
    """Base class for numerical integrators."""

    order: int

    @abstractmethod
    def step(self, system: PhysicalSystem, t: float, y: np.ndarray, dt: float) -> np.ndarray:
        """
        Perform a single integration step from t to t + dt.
        Returns the new state as a new array; y must not be modified in place.
        """

