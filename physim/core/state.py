"""Container for the output of a simulation run."""

import numpy as np
from dataclasses import dataclass

@dataclass(eq=False)
class SimulationResult:
    """Time points and state values produced by a simulation.

    Attributes:
        t: 1-D array of N time points (s).
        y: 2-D array of shape (N, n). Row i is the state at t[i]; column j is
            the component named state_labels[j].
        state_labels: n labels naming the columns of y.

    t and y may be given as nested lists; they are converted to float arrays.
    """

    t: np.ndarray
    y: np.ndarray
    state_labels: list[str]

    def __post_init__(self):
        """Convert t and y to float arrays and check that their shapes agree.

        Raises:
            ValueError: If t is not 1-D, y is not 2-D, the number of time points
                differs from the number of rows of y, or the number of columns of y
                differs from len(state_labels).
        """
        self.t = np.asarray(self.t, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        if self.t.ndim != 1:
            raise ValueError("t must be a 1D array")
        if self.y.ndim != 2:
            raise ValueError("y must be a 2D array")
        if len(self.t) != self.y.shape[0]:
            raise ValueError("t and y must have the same number of rows")
        if self.y.shape[1] != len(self.state_labels):
            raise ValueError("y and state_labels must have the same number of columns")
