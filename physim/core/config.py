"""Validated parameters of a single simulation run."""

from dataclasses import dataclass
import numpy as np

@dataclass(eq=False)
class SimulationConfig:
    """Time interval, step size and initial state of one simulation run.

    Attributes:
        t_start: Initial time (s). Must be less than t_end.
        t_end: Final time (s).
        dt: Fixed time step (s). Must be positive.
        y0: State vector at t_start. Any sequence of numbers is accepted and is
            converted to a 1-D float ndarray.

    Validation happens once, at construction (see __post_init__). Whether dt
    divides the interval, and whether y0 has the right length for a given
    system, is checked later by run_simulation.
    """

    t_start: float
    t_end: float
    dt: float
    y0: np.ndarray

    def __post_init__(self):
        """Validate the fields and normalize y0 to a 1-D float ndarray.

        If y0 is already a float ndarray it is not copied, so the configuration then
        shares memory with the caller's array.

        Raises:
            ValueError: If t_start >= t_end, dt <= 0, or y0 is not one-dimensional.
        """
        if self.t_start >= self.t_end or not np.isfinite(self.t_start) or not np.isfinite(self.t_end):
            raise ValueError("t_start must be less than t_end")
        if self.dt <= 0 or not np.isfinite(self.dt):
            raise ValueError("dt must be a positive number")
        self.y0 = np.asarray(self.y0, dtype=float)
        if self.y0.ndim != 1 or not np.isfinite(self.y0).all():
            raise ValueError("y0 must be a 1D array with finite values")
