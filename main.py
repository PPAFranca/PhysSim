from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.integrators.euler import ForwardEuler
from physim.physics.mechanics.oscillator import HarmonicOscillator
import numpy as np

osc = HarmonicOscillator(m=1.0, k=4.0)
config = SimulationConfig(t_start=0.0, t_end=10.0, dt=0.01, y0=[1.0, 0.0])
result = run_simulation(osc, ForwardEuler(), config)
exact = osc.analytical_solution(result.t, config.y0)


print(f"final {result.state_labels[0]} (numerical): {result.y[-1, 0]:.6f}")
print(f"final {result.state_labels[0]} (exact): {exact[-1, 0]:.6f}")

err_position = np.max(np.abs(result.y[:, 0] - exact[:, 0]))
err_velocity = np.max(np.abs(result.y[:, 1] - exact[:, 1]))

print(f"Maximum error in {result.state_labels[0]}: {err_position:.6f}")
print(f"Maximum error in {result.state_labels[1]}: {err_velocity:.6f}")
energy =osc.energy(0, result.y)
print(f"Energy ratio: {energy[-1]/energy[0]:.6f}")
