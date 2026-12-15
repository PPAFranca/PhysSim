import math
from physim.physics.mechanics.oscillator import HarmonicOscillator
from physim.integrators.euler import ForwardEuler
from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.visualization.terminal import print_summary

def main() -> None:
    while True:
        choice = choose(OPTIONS, "Select an option:", "Quit")

        if choice is None:
            break

        OPTIONS[choice]()


def choose(options: dict, title: str, zero_label: str = "Back"):
    """Show numbered options and return the selected key."""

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
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()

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
