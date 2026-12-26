# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for physim.visualization.plots: plotted data, labels and validation."""
 
import matplotlib
matplotlib.use("Agg")  # no windows during tests
 
import matplotlib.pyplot as plt
import numpy as np
import pytest
 
from physim.core.state import SimulationResult
from physim.visualization.plots import plot_phase_space, plot_time_series
 
 
@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure after each test."""
    yield
    plt.close("all")
 
 
@pytest.fixture
def result():
    return SimulationResult(t=[0.0, 0.1, 0.2],
                            y=[[1.0, 0.0], [1.0, -0.4], [0.96, -0.8]],
                            state_labels=["position", "velocity"])
 
 
@pytest.fixture
def exact(result):
    return result.y + 0.01      # distinct from the numerical data
 
 
def test_time_series_plots_each_state_against_time(result):
    axes = plot_time_series(result).axes
    assert len(axes) == 2
    for j, ax in enumerate(axes):
        assert len(ax.lines) == 1
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), result.t)
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), result.y[:, j])
 
 
def test_time_series_labels(result):
    top, bottom = plot_time_series(result).axes
    assert top.get_ylabel() == "position (m)"
    assert bottom.get_ylabel() == "velocity (m/s)"
    assert bottom.get_xlabel() == "time (s)"
 
 
def test_time_series_overlays_exact(result, exact):
    for j, ax in enumerate(plot_time_series(result, exact).axes):
        assert [line.get_label() for line in ax.lines] == ["numerical", "exact"]
        np.testing.assert_array_equal(ax.lines[1].get_ydata(), exact[:, j])
 
 
def test_time_series_single_state():
    single = SimulationResult(t=[0.0, 1.0], y=[[1.0], [0.5]], state_labels=["y"])
    assert len(plot_time_series(single).axes) == 1
 
 
def test_phase_space_plots_velocity_against_position(result, exact):
    ax = plot_phase_space(result, exact).axes[0]
    for line, data in zip(ax.lines, (result.y, exact), strict=True):
        np.testing.assert_array_equal(line.get_xdata(), data[:, 0])
        np.testing.assert_array_equal(line.get_ydata(), data[:, 1])
 
 
def test_phase_space_needs_two_states():
    single = SimulationResult(t=[0.0, 1.0], y=[[1.0], [0.5]], state_labels=["y"])
    with pytest.raises(ValueError):
        plot_phase_space(single)
 
 
@pytest.mark.parametrize("plot", [plot_time_series, plot_phase_space])
def test_wrong_exact_shape_raises(result, plot):
    with pytest.raises(ValueError):
        plot(result, result.y[:-1])
 