"""Abstract interface that every physical system implements."""

import numpy as np
from abc import ABC, abstractmethod

class PhysicalSystem(ABC):
    """Abstract base class for a physical system written as dy/dt = f(t, y).

    A concrete system supplies the right-hand side f of the first-order
    formulation and names the components of the state vector y. The simulation
    engine and the integrators only use this interface, so they never need to
    know which physical model they are running.

    Subclasses must implement state_labels and derivative. They may also
    implement energy and analytical_solution. The base-class versions of those two
    raise NotImplementedError, which callers (for example the terminal summary)
    use to detect that the optional quantity is not available.
    """

    @property
    @abstractmethod
    def state_labels(self) -> list[str]:
        """Names of the state-vector components, in the order they appear in y.

        Returns:
            list[str]: One label per component, e.g. ["position", "velocity"].
            Its length is the dimension of the state vector.
        """

    @abstractmethod
    def derivative(self, t: float, y: np.ndarray) -> np.ndarray:
        """Evaluate the right-hand side f(t, y) of dy/dt = f(t, y).

        Args:
            t: Time at which to evaluate the derivative (s). Autonomous systems
                ignore it.
            y: State vector, shape (len(state_labels),).

        Returns:
            np.ndarray: dy/dt, same shape as y. Implementations should return a new
            array and leave y unchanged.
        """

    def energy(self, t: float, y: np.ndarray) -> float:
        """Return the total energy of the system in state y at time t.

        Optional. Implementations accept a single state of shape (n,) and may also
        accept a stack of states of shape (N, n) and return N energies.

        Args:
            t: Time (s).
            y: State vector (or stack of state vectors, one per row).

        Returns:
            float: The total energy.

        Raises:
            NotImplementedError: If the system defines no energy (the default).
        """
        raise NotImplementedError("Energy calculation is not implemented for this system.")

    def analytical_solution(self, t: np.ndarray, y0: np.ndarray) -> np.ndarray:
        """Return the exact solution of the system at the requested times.

        Optional. The returned solution satisfies y(0) = y0, so t is the time
        elapsed since the initial condition was specified, not an absolute clock
        time. For a simulation that starts at t_start != 0, pass t - t_start.

        Args:
            t: 1-D array of N elapsed times (s), measured from the instant at which
                y0 holds.
            y0: Initial state, shape (n,).

        Returns:
            np.ndarray: Shape (N, n). Row i is the exact state at t[i], the same
            layout as SimulationResult.y.

        Raises:
            NotImplementedError: If no closed-form solution is available (the
                default).
        """
        raise NotImplementedError("Analytic solution is not implemented for this system.")
