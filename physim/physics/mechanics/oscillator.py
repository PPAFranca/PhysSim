"""One-dimensional harmonic oscillator (mass on an ideal spring)."""

import numpy as np
from physim.physics.base import PhysicalSystem

class HarmonicOscillator(PhysicalSystem):
    """Mass m on an ideal spring of constant k, obeying m x'' + k x = 0.

    The state vector is y = [x, v] (position, velocity), which gives the
    first-order system

        dx/dt = v
        dv/dt = -(k/m) x

    The angular frequency is omega = sqrt(k/m). The mechanical energy
    E = m v**2 / 2 + k x**2 / 2 is constant along the exact solution, which is
    known in closed form (analytical_solution). That makes the oscillator a
    convenient reference case for checking numerical integrators.

    Attributes:
        mass: Mass m (kg).
        spring_constant: Spring constant k (N/m).
    """

    def __init__(self, m: float, k: float):
        """Create an oscillator.

        Args:
            m: Mass m (kg). Must be positive.
            k: Spring constant k (N/m). Must be positive.

        Raises:
            ValueError: If m <= 0 or k <= 0.
        """
        if not (m > 0 and k > 0) or not (np.isfinite(m) and np.isfinite(k)):
            raise ValueError("Mass and spring constant must be positive.")
        self.mass = m
        self.spring_constant = k

    @property
    def state_labels(self) -> list[str]:
        """Return ["position", "velocity"], the components of y = [x, v]."""
        return ["position", "velocity"]

    @property
    def omega(self) -> float:
        """Angular frequency omega = sqrt(k/m) in rad/s.

        The oscillation period is 2*pi/omega.
        """
        return np.sqrt(self.spring_constant / self.mass)

    def derivative(self, t: float, y: np.ndarray) -> np.ndarray:
        """Return [dx/dt, dv/dt] = [v, -(k/m) x] for the state y = [x, v].

        Args:
            t: Time (s). Unused: the system is autonomous.
            y: State [x, v], shape (2,).

        Returns:
            np.ndarray: New array [v, -(k/m) x], shape (2,).
        """
        position, velocity = y
        acceleration = -self.spring_constant / self.mass * position
        return np.array([velocity, acceleration])

    def energy(self, t: float, y: np.ndarray) -> float:
        """Return the mechanical energy E = m v**2 / 2 + k x**2 / 2.

        Args:
            t: Time (s). Unused.
            y: A single state [x, v] of shape (2,), or a stack of states of shape
                (N, 2) with one state per row.

        Returns:
            float | np.ndarray: A scalar for a single state, an array of shape (N,)
            for a stack of states. The union is documented at runtime because the
            base class currently declares this method as returning a scalar.
        """
        position = y[..., 0]
        velocity = y[..., 1]
        kinetic_energy = 0.5 * self.mass * velocity**2
        potential_energy = 0.5 * self.spring_constant * position**2
        energy = kinetic_energy + potential_energy
        # Preserve stack support without narrowing the return contract used by
        # PhysicalSystem; NumPy arrays are returned unchanged for trajectory data.
        return energy  # type: ignore[return-value]

    def analytical_solution(self, t: np.ndarray, y0: np.ndarray) -> np.ndarray:
        """Return the exact solution for the initial state y0 given at t = 0.

            x(t) = x0 cos(omega * t) + (v0 / omega) sin(omega * t)
            v(t) = -x0 omega sin(omega * t) + v0 cos(omega * t)

        t is the time elapsed since y0 was specified, not an absolute time. For a
        simulation that starts at t_start != 0, pass t - t_start.

        Args:
            t: 1-D array of N elapsed times (s).
            y0: Initial state [x0, v0], shape (2,).

        Returns:
            np.ndarray: Shape (N, 2). Row i is [x(t[i]), v(t[i])].
        """
        position0, velocity0 = y0
        omega = self.omega
        A = position0
        B = velocity0 / omega
        position = A * np.cos(omega * t) + B * np.sin(omega * t)
        velocity = -A * omega * np.sin(omega * t) + B * omega * np.cos(omega * t)
        return np.vstack((position, velocity)).T
