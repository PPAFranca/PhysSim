import numpy as np
from abc import ABC, abstractmethod

class PhysicalSystem(ABC):
    """Abstract base class for physical systems and their equations of motion."""

    @property
    @abstractmethod
    def state_labels(self) -> list[str]:
        """Return a list of labels for the state variables."""

    @abstractmethod
    def derivative(self, t: float, y: np.ndarray) -> np.ndarray:
        """Return dy/dt = f(t, y)."""

    def energy(self, t: float, y: np.ndarray) -> float:
        """Return the total energy of the system."""
        raise NotImplementedError("Energy calculation is not implemented for this system.")

    def analytical_solution(self, t: np.ndarray, y0: np.ndarray) -> np.ndarray:
        """Return the analytic solution of the system at time t."""
        raise NotImplementedError("Analytic solution is not implemented for this system.")
