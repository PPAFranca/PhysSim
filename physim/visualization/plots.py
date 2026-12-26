from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from typing import Any, cast

from physim.core.state import SimulationResult  # adjust import path as needed

UNIT_BY_LABEL = {
    "position": "m",
    "height": "m",
    "x": "m",
    "y": "m",
    "velocity": "m/s",
    "vx": "m/s",
    "vy": "m/s",
    "speed": "m/s",
    "acceleration": "m/s^2",
    "angle": "rad",
    "theta": "rad",
    "angular_velocity": "rad/s",
    "omega": "rad/s",
}


def _ylabel_with_unit(label: str) -> str:
    unit = UNIT_BY_LABEL.get(label.strip().lower())
    return f"{label} ({unit})" if unit else label


def plot_time_series(result: SimulationResult, exact: np.ndarray | None = None,) -> Figure:
    """Plot one panel per state label over time, with optional exact overlay."""
    n_states = len(result.state_labels)
    fig, axes = plt.subplots(n_states, 1, sharex=True, figsize=(7, 2.8 * n_states))

    if n_states == 1:
        axes = [axes]

    if exact is not None:
        exact_arr = np.asarray(exact, dtype=float)
        if exact_arr.shape != result.y.shape:
            raise ValueError(
                f"exact shape {exact_arr.shape} must match result.y shape {result.y.shape}"
            )
    else:
        exact_arr = None

    for j, (ax, label) in enumerate(zip(axes, result.state_labels)):
        ax.plot(result.t, result.y[:, j], label="numerical")
        if exact_arr is not None:
            ax.plot(
                result.t,
                exact_arr[:, j],
                "--",
                color="black",
                linewidth=1.5,
                label="exact",
            )
        ax.set_ylabel(_ylabel_with_unit(label))
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    return fig

def plot_phase_space(result: SimulationResult, exact: np.ndarray | None = None,) -> Figure:
    """Plot phase space (first two state variables) with optional exact overlay."""
    if len(result.state_labels) < 2:
        raise ValueError("Phase space plot requires at least two state variables.")

    fig, ax = plt.subplots(figsize=(7, 5))
    cast(Any, ax).plot(result.y[:, 0], result.y[:, 1], label="numerical")
    
    if exact is not None:
        exact_arr = np.asarray(exact, dtype=float)
        if exact_arr.shape != result.y.shape:
            raise ValueError(
                f"exact shape {exact_arr.shape} must match result.y shape {result.y.shape}"
            )
        cast(Any, ax).plot(
            exact_arr[:, 0],
            exact_arr[:, 1],
            "--",
            color="black",
            linewidth=1.5,
            label="exact",
        )

    cast(Any, ax).set_xlabel(_ylabel_with_unit(result.state_labels[0]))
    cast(Any, ax).set_ylabel(_ylabel_with_unit(result.state_labels[1]))
    cast(Any, ax).grid(True, alpha=0.3)
    cast(Any, ax).legend(loc="best")
    fig.tight_layout()
    return fig