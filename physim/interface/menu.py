"""Interactive command-line interface for PhysSim.

Developed with assistance from ChatGPT (OpenAI).
"""

import math

import numpy as np

from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.integrators.euler import ForwardEuler
from physim.physics.mechanics.oscillator import HarmonicOscillator


def _prompt_float(
    label: str,
    default: float,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    """Prompt for a floating-point value, using default when input is empty."""
    while True:
        raw_value = input(f"{label} [{default}]: ").strip()

        if not raw_value:
            return default

        try:
            value = float(raw_value)
        except ValueError:
            print("Please enter a valid number.")
            continue

        if not math.isfinite(value):
            print("Please enter a finite number.")
            continue

        if strictly_positive and value <= 0:
            print("Please enter a value greater than zero.")
            continue

        if minimum is not None and value < minimum:
            print(f"Please enter a value greater than or equal to {minimum}.")
            continue

        return value


def _configure_oscillator() -> tuple[HarmonicOscillator, SimulationConfig]:
    """Collect oscillator parameters and construct a valid simulation."""
    print("\nHARMONIC OSCILLATOR")
    print("Press Enter to accept each default value.\n")

    mass = _prompt_float("Mass (kg)", 1.0, strictly_positive=True)
    spring_constant = _prompt_float(
        "Spring constant (N/m)", 4.0, strictly_positive=True
    )
    t_start = _prompt_float("Start time (s)", 0.0)
    t_end = _prompt_float("End time (s)", 10.0)
    while t_end <= t_start:
        print("End time must be greater than start time.")
        t_end = _prompt_float("End time (s)", 10.0)

    while True:
        dt = _prompt_float("Time step (s)", 0.01, strictly_positive=True)
        number_of_steps = (t_end - t_start) / dt
        if math.isclose(number_of_steps, round(number_of_steps), rel_tol=1e-9):
            break
        print(
            "The time step must divide the simulation interval exactly "
            "(within numerical tolerance)."
        )

    position0 = _prompt_float("Initial position (m)", 1.0)
    velocity0 = _prompt_float("Initial velocity (m/s)", 0.0)

    system = HarmonicOscillator(m=mass, k=spring_constant)
    config = SimulationConfig(
        t_start=t_start,
        t_end=t_end,
        dt=dt,
        y0=[position0, velocity0],
    )
    return system, config


def _run_oscillator() -> None:
    """Run the configured oscillator with Forward Euler and print a summary."""
    system, config = _configure_oscillator()

    result = run_simulation(system, ForwardEuler(), config)
    exact = system.analytical_solution(result.t, config.y0)

    position_error = np.abs(result.y[:, 0] - exact[:, 0])
    velocity_error = np.abs(result.y[:, 1] - exact[:, 1])

    energy = system.energy(result.t, result.y)
    initial_energy = energy[0]
    final_energy = energy[-1]

    print("\nSIMULATION RESULTS")
    print("-" * 42)
    print("Physical system : Harmonic oscillator")
    print("Integrator      : Forward Euler (order 1)")
    print(f"Time interval   : {config.t_start:g} to {config.t_end:g} s")
    print(f"Time step       : {config.dt:g} s")
    print(f"Number of steps : {len(result.t) - 1}")
    print()
    print(f"Final position (numerical): {result.y[-1, 0]: .6f} m")
    print(f"Final position (exact)    : {exact[-1, 0]: .6f} m")
    print(f"Final velocity (numerical): {result.y[-1, 1]: .6f} m/s")
    print(f"Final velocity (exact)    : {exact[-1, 1]: .6f} m/s")
    print()
    print(f"Maximum position error: {np.max(position_error):.6e} m")
    print(f"Maximum velocity error: {np.max(velocity_error):.6e} m/s")

    if initial_energy > 0:
        energy_change = (final_energy - initial_energy) / initial_energy
        print(f"Relative energy change : {energy_change:+.6%}")
    else:
        print("Relative energy change : undefined (initial energy is zero)")
        print(f"Absolute energy change : {final_energy - initial_energy:+.6e} J")

    print("-" * 42)


def _show_about() -> None:
    """Display a short description of the application."""
    print(
        "\nPhysSim — Physics Simulation and Numerical Methods Laboratory\n"
        "A Python framework for simulating physical systems and investigating "
        "numerical integration methods.\n"
        "\nCurrent capabilities: harmonic oscillator simulation using "
        "Forward Euler, with comparison against its analytical solution."
    )


def run_menu() -> None:
    """Run the interactive PhysSim main menu."""
    while True:
        print("\n" + "=" * 48)
        print("                    PHYSim")
        print("       PHYSICS SIMULATION & NUMERICAL METHODS")
        print("=" * 48)
        print("\n  SIMULATION")
        print("  1. Run harmonic oscillator")
        print("\n  INFORMATION")
        print("  2. About PhysSim")
        print("\n  0. Exit")

        try:
            choice = input("\nSelect an option: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting PhysSim.")
            return

        if choice == "1":
            try:
                _run_oscillator()
            except (ValueError, NotImplementedError) as error:
                print(f"\nSimulation could not be completed: {error}")
        elif choice == "2":
            _show_about()
        elif choice == "0":
            print("\nThank you for using PhysSim.")
            return
        else:
            print("\nInvalid option. Please select 1, 2, or 0.")
