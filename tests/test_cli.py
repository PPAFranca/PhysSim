# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for the interactive menu in physim.cli.

input() and print_summary are replaced by test doubles, so no terminal is
needed.
"""

import numpy as np
import pytest
from physim import cli
from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.integrators.base import Integrator
from physim.integrators.euler import ForwardEuler
from physim.physics.base import PhysicalSystem
from physim.physics.mechanics.oscillator import HarmonicOscillator


# ---------- helpers ----------

def _feed_inputs(monkeypatch, answers):
    """Make input() return the answers in order. If the code asks more
    questions than there are answers, StopIteration fails the test."""
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(it))


_ORDER = ["system", "m", "k", "integrator", "x0", "v0", "t0", "t_end", "dt"]


def _inputs(**overrides):
    """Answers for run_simulation_menu in prompt order; blank = take default."""
    assert set(overrides) <= set(_ORDER), "unknown prompt name"
    base = dict.fromkeys(_ORDER, "")
    base["system"] = "1"
    base["integrator"] = "1"
    base.update(overrides)
    return [base[name] for name in _ORDER]


@pytest.fixture
def summary_calls(monkeypatch):
    """Replace print_summary with a recorder of its positional arguments."""
    calls = []
    monkeypatch.setattr(cli, "print_summary", lambda *args: calls.append(args))
    return calls


class _Frozen(Integrator):
    """Spy integrator: the state never changes."""
    order = 0

    def step(self, system, t, y, dt):
        """Return a copy of y, unchanged."""
        return y.copy()


class _Decay(PhysicalSystem):
    """Spy system: dy/dt = -rate * y (one state variable)."""
    def __init__(self, rate):
        """Store the decay rate."""
        self.rate = rate

    @property
    def state_labels(self):
        """Return the single label "y"."""
        return ["y"]

    def derivative(self, t, y):
        """Return -rate * y."""
        return -self.rate * y


# ---------- choose ----------

OPTIONS_AB = {"A": None, "B": None}


def test_choose_returns_selected_key(monkeypatch):
    """Entering 2 selects the second option."""
    _feed_inputs(monkeypatch, ["2"])
    assert cli.choose(OPTIONS_AB, "title") == "B"


def test_choose_zero_returns_none(monkeypatch):
    """Entering 0 returns None."""
    _feed_inputs(monkeypatch, ["0"])
    assert cli.choose(OPTIONS_AB, "title") is None


def test_choose_reasks_on_non_numeric(monkeypatch):
    """Non-numeric and empty answers are rejected and the question is repeated."""
    _feed_inputs(monkeypatch, ["abc", "", "1"])
    assert cli.choose(OPTIONS_AB, "title") == "A"


@pytest.mark.parametrize("bad", ["3", "99", "-1"])
def test_choose_rejects_out_of_range(monkeypatch, bad):
    """Neither too large nor negative indices may select anything
    (a negative index would silently wrap around in a list)."""
    _feed_inputs(monkeypatch, [bad, "2"])
    assert cli.choose(OPTIONS_AB, "title") == "B"


# ---------- ask_float ----------

def test_ask_float_blank_returns_default(monkeypatch):
    """An empty answer returns the default value."""
    _feed_inputs(monkeypatch, [""])
    assert cli.ask_float("x", 2.5) == 2.5


def test_ask_float_parses_number_and_strips_whitespace(monkeypatch):
    """Whitespace around the number is ignored."""
    _feed_inputs(monkeypatch, ["  3.25 "])
    assert cli.ask_float("x", 2.5) == 3.25


def test_ask_float_accepts_scientific_notation(monkeypatch):
    """Scientific notation such as 1e-3 is accepted."""
    _feed_inputs(monkeypatch, ["1e-3"])
    assert cli.ask_float("x", 2.5) == 1e-3


def test_ask_float_reasks_on_non_numeric(monkeypatch):
    """Text and a decimal comma are rejected and the question is repeated."""
    _feed_inputs(monkeypatch, ["abc", "1,5", "7"])
    assert cli.ask_float("x", 2.5) == 7.0


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_ask_float_rejects_non_finite(monkeypatch, bad):
    """nan, inf and -inf are rejected and the question is repeated."""
    _feed_inputs(monkeypatch, [bad, "3"])
    assert cli.ask_float("x", 2.5) == 3.0


def test_ask_float_accepts_zero_and_negative(monkeypatch):
    """Sign is not ask_float's job: v0 may be 0 or negative."""
    _feed_inputs(monkeypatch, ["-2", "0"])
    assert cli.ask_float("x", 2.5) == -2.0
    assert cli.ask_float("x", 2.5) == 0.0


def test_ask_float_prompt_shows_default(monkeypatch):
    """The prompt shows both the label and the default value."""
    prompts = []
    monkeypatch.setattr("builtins.input", lambda p="": prompts.append(p) or "")
    cli.ask_float("Mass", 2.5)
    assert "Mass" in prompts[0] and "2.5" in prompts[0]


# ---------- run_simulation_menu: successful runs ----------

def test_defaults_build_expected_simulation(monkeypatch, summary_calls):
    """Accepting every default runs the oscillator (m=1, k=4) with Forward Euler
    on [0, 10] with dt = 0.01.
    """
    _feed_inputs(monkeypatch, _inputs())
    cli.run_simulation_menu()

    assert len(summary_calls) == 1
    system, integrator_name, config, result = summary_calls[0]
    assert isinstance(system, HarmonicOscillator)
    assert system.mass == 1.0 and system.spring_constant == 4.0
    assert integrator_name == "Forward Euler"
    np.testing.assert_array_equal(config.y0, [1.0, 0.0])
    assert (config.t_start, config.t_end, config.dt) == (0.0, 10.0, 0.01)
    assert len(result.t) == 1001


def test_custom_values_reach_the_right_objects(monkeypatch, summary_calls):
    """Typed values end up in the oscillator, the config and the result."""
    _feed_inputs(monkeypatch, _inputs(m="2", k="3", x0="0.5", v0="-0.2",
                                      t0="0", t_end="1", dt="0.1"))
    cli.run_simulation_menu()

    system, _, config, result = summary_calls[0]
    assert system.mass == 2.0 and system.spring_constant == 3.0
    np.testing.assert_array_equal(config.y0, [0.5, -0.2])
    np.testing.assert_allclose(result.y[0], [0.5, -0.2])
    assert len(result.t) == 11


def test_nonzero_start_time_is_respected(monkeypatch, summary_calls):
    """A start time of 1 gives a time grid running from 1 to 3."""
    _feed_inputs(monkeypatch, _inputs(t0="1", t_end="3", dt="0.5"))
    cli.run_simulation_menu()

    _, _, _, result = summary_calls[0]
    assert result.t[0] == 1.0
    assert result.t[-1] == pytest.approx(3.0, abs=1e-12)


def test_menu_result_matches_direct_forward_euler_run(monkeypatch, summary_calls):
    """The menu produces the same trajectory as calling run_simulation directly."""
    _feed_inputs(monkeypatch, _inputs(m="1", k="4", x0="1", v0="0",
                                      t0="0", t_end="1", dt="0.1"))
    cli.run_simulation_menu()

    _, _, _, result = summary_calls[0]
    expected = run_simulation(
        HarmonicOscillator(m=1.0, k=4.0),
        ForwardEuler(),
        SimulationConfig(t_start=0.0, t_end=1.0, dt=0.1, y0=[1.0, 0.0]),
    )
    np.testing.assert_allclose(result.y, expected.y, rtol=1e-12)


def test_non_numeric_answer_is_reasked_inside_the_menu(monkeypatch, summary_calls):
    """A bad answer to the mass prompt is asked again and the new value is used."""
    answers = _inputs()
    answers[1:2] = ["abc", "2"]        # mass prompt: first bad, then valid
    _feed_inputs(monkeypatch, answers)
    cli.run_simulation_menu()

    system, _, _, _ = summary_calls[0]
    assert system.mass == 2.0


# ---------- run_simulation_menu: table-driven selection ----------

def test_second_integrator_is_selected_by_menu_index(monkeypatch, summary_calls):
    """Adding an entry to INTEGRATORS must make it selectable, with no other change."""
    monkeypatch.setitem(cli.INTEGRATORS, "Frozen", _Frozen)
    _feed_inputs(monkeypatch, _inputs(integrator="2", t_end="1", dt="0.1"))
    cli.run_simulation_menu()

    _, integrator_name, _, result = summary_calls[0]
    assert integrator_name == "Frozen"
    np.testing.assert_array_equal(result.y, np.tile([1.0, 0.0], (11, 1)))


def test_second_system_uses_its_own_params_and_initial_state(monkeypatch, summary_calls):
    """Parameters go to the factory by name; y0 length follows initial_state."""
    monkeypatch.setitem(cli.SYSTEMS, "Decay", {
        "factory": _Decay,
        "params": [("rate", "Decay rate", 1.0)],
        "initial_state": [("y", "Initial y", 1.0)],
    })
    # system 2, rate=2, integrator 1, y0=1, t0=0, t_end=0.1, dt=0.1 -> one Euler step
    _feed_inputs(monkeypatch, ["2", "2.0", "1", "1.0", "0", "0.1", "0.1"])
    cli.run_simulation_menu()

    system, _, config, result = summary_calls[0]
    assert isinstance(system, _Decay) and system.rate == 2.0
    assert len(config.y0) == 1
    assert result.y[-1, 0] == pytest.approx(1.0 * (1 - 2.0 * 0.1))   # 0.8


# ---------- run_simulation_menu: cancelling ----------

def test_cancel_at_system_choice_returns_quietly(monkeypatch, summary_calls):
    """Choosing 0 at the system menu returns without asking anything else and
    without printing a summary.
    """
    _feed_inputs(monkeypatch, ["0"])       # nothing else may be asked
    cli.run_simulation_menu()
    assert summary_calls == []


def test_cancel_at_integrator_choice_returns_quietly(monkeypatch, summary_calls):
    """Choosing 0 at the integrator menu returns without running or printing a
    summary.
    """
    _feed_inputs(monkeypatch, ["1", "", "", "0"])   # system, m, k, then Back
    cli.run_simulation_menu()
    assert summary_calls == []


# ---------- run_simulation_menu: invalid physics / configuration ----------

@pytest.mark.parametrize("overrides", [
    {"m": "0"},                          # HarmonicOscillator: m > 0
    {"k": "-1"},                         # HarmonicOscillator: k > 0
    {"dt": "0"},                         # SimulationConfig: dt > 0
    {"dt": "-0.1"},
    {"t_end": "0"},                      # SimulationConfig: t_start < t_end
    {"t0": "5", "t_end": "1"},
    {"t_end": "1", "dt": "0.3"},         # run_simulation: dt must divide the interval
])
def test_invalid_values_report_error_and_skip_summary(
        monkeypatch, summary_calls, capsys, overrides):
    """Invalid parameters or time settings print "Invalid input" and no summary,
    and do not raise.
    """
    _feed_inputs(monkeypatch, _inputs(**overrides))
    cli.run_simulation_menu()            # must not raise

    assert summary_calls == []
    assert "invalid input" in capsys.readouterr().out.lower()


# ---------- main ----------

def test_main_quits_on_zero(monkeypatch):
    """Entering 0 at the main menu ends the loop."""
    _feed_inputs(monkeypatch, ["0"])
    cli.main()                           # returns instead of looping forever


def test_main_dispatches_selected_option(monkeypatch):
    """Entering 1 runs the first handler in OPTIONS; entering 0 then quits."""
    calls = []
    monkeypatch.setitem(cli.OPTIONS, "Run simulation", lambda: calls.append(1))
    _feed_inputs(monkeypatch, ["1", "0"])
    cli.main()
    assert calls == [1]


def test_main_survives_bad_input_then_quits(monkeypatch):
    """Non-numeric and out-of-range answers call no handler; 0 then quits."""
    calls = []
    monkeypatch.setitem(cli.OPTIONS, "Run simulation", lambda: calls.append(1))
    _feed_inputs(monkeypatch, ["abc", "9", "0"])
    cli.main()
    assert calls == []