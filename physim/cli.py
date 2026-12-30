"""Interactive terminal menu.

The menus are table driven. OPTIONS (main menu), SYSTEMS (physical systems,
with their parameter and initial-state prompts) and INTEGRATORS (numerical
methods) are plain dictionaries, so adding an entry makes it selectable
without changing the control flow. Each SYSTEMS entry has a "factory"
(called with the parameters as keyword arguments), a "params" list of
(name, prompt, default) and an "initial_state" list of
(name, prompt, default). The entry point is main().
"""

import os
import re
import math
from datetime import datetime
from typing import TypedDict, Callable, Any

import numpy as np
import matplotlib.pyplot as plt
import questionary

from physim.physics.base import PhysicalSystem
from physim.physics.mechanics.oscillator import HarmonicOscillator
from physim.integrators.euler import ForwardEuler
from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.visualization.terminal import print_summary
from physim.storage.csv_writer import write_results_to_csv
from physim.core.state import SimulationResult
from physim.visualization.plots import plot_time_series, plot_phase_space

DEFAULT_DIR = "results"
DEFAULT_NAME = "results.csv"


class SystemInfo(TypedDict):
    """Describe a physical system available in the CLI."""

    factory: Callable[..., Any]
    params: list[tuple[str, str, float]]
    initial_state: list[tuple[str, str, float]]

def main() -> None:
    """Run the main menu until the user chooses Quit (0).

    Each iteration shows the entries of OPTIONS and calls the selected handler.
    """
    try:
        while True:
            choice = choose(OPTIONS, "Select an option:", "Quit")

            if choice is None:
                break

            OPTIONS[choice]()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")


def choose(options: dict[str, Any], title: str, zero_label: str = "Back"):
    """Ask the user to choose one of the options.

    Returns:
        The selected option's key, or None if the user chooses Back.
    """
    choices = list(options.keys()) + [zero_label]
    answer = questionary.select(title, choices).unsafe_ask()

    if answer == zero_label:
        return None

    return answer


def ask_float(prompt: str, default: float) -> float:
    """Ask for a finite float using an interactive text prompt.

    An empty answer returns the default. Invalid or non-finite values
    (nan, inf) trigger a validation error.

    Args:
        prompt: Text describing the requested value, including its unit.
        default: Value returned when the user submits an empty answer.

    Returns:
        float: The entered value, or default.
    """
    def validate(value: str) -> bool | str:
        if value.strip() == "":
            return True

        try:
            number = float(value)
        except ValueError:
            return "Please enter a number."

        if not math.isfinite(number):
            return "Please enter a finite number."

        return True

    raw = questionary.text(
        prompt,
        instruction=f"(default: {default}):",
        validate=validate,
    ).ask()

    if raw is None:
        raise KeyboardInterrupt

    return default if raw.strip() == "" else float(raw)

def system_information() -> SystemInfo | None:
    system_name = choose(SYSTEMS, "Select a system to simulate:")
    if system_name is None:
        return None
    return SYSTEMS[system_name]


def parameters(system_info: SystemInfo) -> dict[str, float]:
    return {
        name: ask_float(label, default)
        for name, label, default in system_info["params"]
    }

def initial_state(system_info: SystemInfo) -> list[float]:
    return [
        ask_float(label, default)
        for _, label, default in system_info["initial_state"]
    ]

def run_simulation_menu() -> None:
    """Run the interactive simulation configuration and execution menu."""

    while True:
        system_info = system_information()
        if system_info is None:
            return
        params = parameters(system_info)

        integrator_name = choose(INTEGRATORS, "Select an integrator:")
        if integrator_name is None:
            continue  # Return to system selection

        y0 = initial_state(system_info)

        t_start = ask_float("Start time t0 (s)", 0.0)
        t_end = ask_float("End time (s)", 10.0)
        dt = ask_float("Time step dt (s)", 0.01)

        try:
            system = system_info["factory"](**params)
            integrator = INTEGRATORS[integrator_name]()
            config = SimulationConfig(
                t_start=t_start,
                t_end=t_end,
                dt=dt,
                y0=np.asarray(y0, dtype=float)
            )
            result = run_simulation(system, integrator, config)

        except ValueError as error:
            print(f"\nInvalid input: {error}")
            continue

        default_filename = build_default_csv_name(
            system_name=type(system).__name__,
            integrator_name=integrator_name,
            params=params,
        )
        print_summary(system, integrator_name, config, result)
        save_results_menu(result, default_filename)
        show_plot(system, config, result)
        return


def ask_confirm(prompt: str, default: bool = False) -> bool:
    """Ask the user a yes/no question.

    Args:
        prompt: Question displayed to the user.
        default: Default answer if the user presses Enter.

    Returns:
        bool: True for yes, False for no.
    """
    return questionary.confirm(prompt, default=default).unsafe_ask()


def ask_text(prompt: str, default: str) -> str:
    """Ask the user for non-blank text.

    Args:
        prompt: Description of the requested text.
        default: Initial text displayed in the input field.

    Returns:
        str: The entered text.
    """
    def validate(value: str) -> bool | str:
        if value.strip() == "":
            return "Please enter a non-blank value."
        return True

    answer = questionary.text(
        prompt,
        default=default,
        validate=validate,
    ).unsafe_ask()

    return answer.strip()


def save_results_menu(result: SimulationResult, default_filename: str = DEFAULT_NAME) -> None:
    """Ask whether to save simulation results to a CSV file.

    The user can specify the output directory and filename.
    Missing directories are created automatically.

    Args:
        result: SimulationResult containing the simulation data.
        default_filename: The default filename for the CSV file.
    """
    if not ask_confirm("Save results to CSV?"):
        return



    directory = ask_text("Directory", DEFAULT_DIR)
    filename = ask_text("Filename", default_filename)

    path = os.path.join(directory, filename)

    # Avoid silently overwriting an existing file. AI contribution.
    if os.path.exists(path):
        if not ask_confirm(f"{path} already exists. Overwrite?"):
            print("Save cancelled.")
            return

    try:
        os.makedirs(directory, exist_ok=True)
        write_results_to_csv(result, path)

    except OSError as error:
        print(f"Could not save: {error}")
        return

    print(f"Saved to {path}")


def show_plot(system: PhysicalSystem, config: SimulationConfig, result: SimulationResult) -> None:
    """Plot the simulation results in a new window.

    Args:
        system: Physical system being simulated.
        config: Configuration used for the simulation.
        result: SimulationResult containing the simulation data.
    """
    if not ask_confirm("Show plots?"):
        return

    exact = None

    try:
        exact = system.analytical_solution(result.t - config.t_start, config.y0)
    except NotImplementedError:
        pass

    plot_time_series(result, exact)
    plot_phase_space(result, exact)
    plt.show(block=True)

# _slugify is AI implemented.
def _slugify(value: str) -> str:
    """Convert text into a filesystem-safe lowercase token."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "item"


def build_default_csv_name(
    system_name: str,
    integrator_name: str,
    params: dict[str, float] | None = None,
    timestamp: datetime | None = None,
) -> str:
    """Build a default CSV filename with timestamp, system, integrator, and params."""
    stamp = (timestamp or datetime.now()).strftime("%Y%m%d_%H%M%S")
    parts = [stamp, _slugify(system_name), _slugify(integrator_name)]

    if params:
        param_tokens = [
            f"{_slugify(key)}-{_slugify(f'{val:g}')}"
            for key, val in params.items()
        ]
        parts.append("_".join(param_tokens))

    return f"{'_'.join(parts)}.csv"

OPTIONS = {
    "Run simulation": run_simulation_menu,
}

SYSTEMS: dict[str, SystemInfo] = {
    "Harmonic oscillator": {
        "factory": HarmonicOscillator,
        "params": [
            ("m", "Mass m (kg)", 1.0),
            ("k", "Spring constant k (N/m)", 4.0),
        ],
        "initial_state": [
            ("position", "Initial position x (m)", 1.0),
            ("velocity", "Initial velocity v (m/s)", 0.0),
        ],
    },
}

INTEGRATORS = {
    "Forward Euler": ForwardEuler,
    #"Midpoint RK2": MidpointRK2,
    #"Classical RK4": ClassicalRK4,
}
