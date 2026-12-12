from dataclasses import dataclass
import numpy as np

@dataclass
class SimulationResult:
    """Store a simulation's time points and corresponding state values."""

    t: np.ndarray
    y: np.ndarray
    state_labels: list[str]

    def __post_init__(self):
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
