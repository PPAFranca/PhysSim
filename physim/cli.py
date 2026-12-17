"""Interactive terminal menu.

The menus are table driven. OPTIONS (main menu), SYSTEMS (physical systems,
with their parameter and initial-state prompts) and INTEGRATORS (numerical
methods) are plain dictionaries, so adding an entry makes it selectable
without changing the control flow. Each SYSTEMS entry has a "factory"
(called with the parameters as keyword arguments), a "params" list of
(name, prompt, default) and an "initial_state" list of
(name, prompt, default). The entry point is main().
"""

import math
from physim.physics.mechanics.oscillator import HarmonicOscillator
from physim.integrators.euler import ForwardEuler
from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.visualization.terminal import print_summary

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


def choose(options: dict, title: str, zero_label: str = "Back"):
    """Show a numbered menu and return the key the user picked.

    Prints title, then the options numbered 1..len(options) in dictionary order,
    then option 0 labelled zero_label. Asks again until the answer is a valid
    choice.

    Args:
        options: Mapping whose keys are the labels shown to the user. The values
            are not used.
        title: Heading printed above the menu.
        zero_label: Label of option 0 ("Back" by default; the main menu uses
            "Quit").

    Returns:
        The selected key of options, or None if the user chose 0.
    """

    keys = list(options.keys())

    print(f"\n{title}")

    while True:
        for i, key in enumerate(keys, start=1):
            print(f"{i}) {key}")

        print(f"0) {zero_label}")

        raw = input("> ").strip()

        try:
            index = int(raw)
        except ValueError:
            print("Please enter a number.")
            continue

        if index == 0:
            return None

        if 1 <= index <= len(keys):
            return keys[index - 1]

        print("Invalid choice.")


def ask_float(prompt: str, default: float) -> float:
    """Ask for a finite number; an empty answer returns the default.

    The prompt is shown as "<prompt> [<default>]: ". Asks again if the answer
    cannot be parsed as a float or is not finite (nan, inf). The sign of the
    value is not checked.

    Args:
        prompt: Text describing the requested value, including its unit.
        default: Value returned when the user just presses Enter.

    Returns:
        float: The entered value, or default.
    """
    while True:
        raw = input(f"{prompt}, default: [{default}]: ").strip()

        if raw == "":
            return default

        try:
            value = float(raw)
        except ValueError:
            print("Please enter a number.")
            continue

        if not math.isfinite(value):
            print("Please enter a finite number.")
            continue

        return value


def run_simulation_menu() -> None:
    """Configure and run one simulation interactively, then print its summary.

    Asks for a system (from SYSTEMS) and its parameters, an integrator (from
    INTEGRATORS), the initial state, t0, the end time and dt. Choosing 0 at
    either menu returns without running anything. Otherwise it builds the system,
    integrator and SimulationConfig, calls run_simulation and then print_summary.

    A ValueError raised while building or running the simulation (non-positive
    parameters, an invalid time interval, a step size that does not divide the
    interval) is reported as "Invalid input: ..." and no summary is printed.
    """
    system_name = choose(SYSTEMS, "Select a system to simulate:")
    if system_name is None:
        return
    system_info = SYSTEMS[system_name]

    parameters = {
        name: ask_float(label, default)
        for name, label, default in system_info["params"]
    }

    integrator_name = choose(INTEGRATORS, "Select an integrator:")
    if integrator_name is None:
        return

    y0 = [ask_float(label, default) for _, label, default in system_info["initial_state"]]
    t_start = ask_float("Start time t0 (s)", 0.0)
    t_end = ask_float("End time (s)", 10.0)
    dt = ask_float("Time step dt (s)", 0.01)

    try:
        system = system_info["factory"](**parameters)
        integrator = INTEGRATORS[integrator_name]()
        config = SimulationConfig(t_start=t_start, t_end=t_end, dt=dt, y0=y0)
        result = run_simulation(system, integrator, config)
    except ValueError as error:
        print(f"\nInvalid input: {error}")
        return

    print_summary(system, integrator_name, config, result)


OPTIONS = {
    "Run simulation": run_simulation_menu,
}

SYSTEMS = {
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
