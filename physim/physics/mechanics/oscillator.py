import numpy as np
from physim.physics.base import PhysicalSystem

class HarmonicOscillator(PhysicalSystem):
    """Model a mass undergoing one-dimensional harmonic motion."""

    def __init__(self, m: float, k: float):
        if m <= 0 or k <= 0:
            raise ValueError("Mass and spring constant must be positive.")
        self.mass = m
        self.spring_constant = k

    @property
    def state_labels(self) -> list[str]:
        return ["position", "velocity"]

    @property
    def omega(self) -> float:
        """Return the angular frequency of the oscillator."""
        return np.sqrt(self.spring_constant / self.mass)

    def derivative(self, t: float, y: np.ndarray) -> np.ndarray:
        position, velocity = y
        acceleration = -self.spring_constant / self.mass * position
        return np.array([velocity, acceleration])

    def energy(self, t, y: np.ndarray) -> float | np.ndarray:
        position = y[..., 0]
        velocity = y[..., 1]
        kinetic_energy = 0.5 * self.mass * velocity**2
        potential_energy = 0.5 * self.spring_constant * position**2
        return kinetic_energy + potential_energy

    def analytical_solution(self, t: np.ndarray, y0: np.ndarray) -> np.ndarray:
        position0, velocity0 = y0
        omega = self.omega
        A = position0
        B = velocity0 / omega
        position = A * np.cos(omega * t) + B * np.sin(omega * t)
        velocity = -A * omega * np.sin(omega * t) + B * omega * np.cos(omega * t)
        return np.vstack((position, velocity)).T
