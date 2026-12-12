from dataclasses import dataclass
import numpy as np

@dataclass
class SimulationConfig:
    t_start: float
    t_end: float
    dt: float
    y0: np.ndarray

    def __post_init__(self):
        if self.t_start >= self.t_end:
            raise ValueError("t_start must be less than t_end")
        if self.dt <= 0:
            raise ValueError("dt must be a positive number")
        self.y0 = np.asarray(self.y0, dtype=float)
        if self.y0.ndim != 1:
            raise ValueError("y0 must be a 1D array")