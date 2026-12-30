# AI-assisted: test file written with Claude (Anthropic), Dec 2026.
"""Tests for the interactive menu in physim.cli.
 
Most tests replace the questionary module inside cli with FakeQuestionary,
which plays back scripted answers, so no terminal is needed. The last section
drives the real questionary library with simulated key presses.
"""
 
import os
 
import numpy as np
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
 
from physim import cli
from physim.core.config import SimulationConfig
from physim.core.simulation import run_simulation
from physim.core.state import SimulationResult
from physim.integrators.base import Integrator
from physim.integrators.euler import ForwardEuler
from physim.physics.base import PhysicalSystem
from physim.physics.mechanics.oscillator import HarmonicOscillator
from physim.storage.csv_reader import read_results_from_csv
 
 
# ---------- the fake ----------
 
ENTER = object()   # "the user just pressed Enter"
 
 
class _Question:
    """What questionary.select/text/confirm return: an object with ask methods."""
 
    def __init__(self, answer_function):
        self._answer = answer_function
 
    def unsafe_ask(self):
        """Like questionary: Ctrl+C propagates as KeyboardInterrupt."""
        return self._answer()
 
    def ask(self):
        """Like questionary: Ctrl+C is turned into None."""
        try:
            return self._answer()
        except KeyboardInterrupt:
            return None
 
 
class FakeQuestionary:
    """Play back scripted answers in order and record what was asked."""
 
    def __init__(self):
        self.answers = []
        self.asked = []      # (kind, message, extra) for every question
        self.errors = []     # validation messages shown to the "user"
 
    def _next(self):
        assert self.answers, f"unscripted question after: {self.asked}"
        answer = self.answers.pop(0)
        if isinstance(answer, type) and issubclass(answer, BaseException):
            raise answer
        return answer
 
    def select(self, message, choices):
        self.asked.append(("select", message, list(choices)))
 
        def answer():
            value = self._next()
            assert value in choices, f"{value!r} is not one of {choices}"
            return value
 
        return _Question(answer)
 
    def text(self, message, default="", instruction=None, validate=None):
        self.asked.append(("text", message, instruction or default))
 
        def answer():
            while True:      # the real prompt stays open until the input is valid
                value = self._next()
                value = default if value is ENTER else value
                verdict = True if validate is None else validate(value)
                if verdict is True:
                    return value
                self.errors.append(verdict)
 
        return _Question(answer)
 
    def confirm(self, message, default=False):
        self.asked.append(("confirm", message, default))
 
        def answer():
            value = self._next()
            return default if value is ENTER else value
 
        return _Question(answer)
 
 
@pytest.fixture
def ui(monkeypatch):
    """Install a FakeQuestionary in place of the library used by cli."""
    fake = FakeQuestionary()
    monkeypatch.setattr(cli, "questionary", fake)
    return fake
 
 
@pytest.fixture
def summary_calls(monkeypatch):
    """Replace print_summary with a recorder of its positional arguments."""
    calls = []
    monkeypatch.setattr(cli, "print_summary", lambda *args: calls.append(args))
    return calls
 
 
_ORDER = ["system", "m", "k", "integrator", "x0", "v0", "t0", "t_end", "dt", "save", "plot"]
 
 
def _script(**overrides):
    """Answers for one run_simulation_menu call, in prompt order."""
    assert set(overrides) <= set(_ORDER), "unknown prompt name"
    answers = dict.fromkeys(_ORDER, ENTER)
    answers["system"] = "Harmonic oscillator"
    answers["integrator"] = "Forward Euler"
    answers.update(overrides)
    return [answers[name] for name in _ORDER]
 
 
# ---------- spies ----------
 
class _Frozen(Integrator):
    """Integrator that never changes the state."""
    order = 0
 
    def step(self, system, t, y, dt):
        return y.copy()
 
 
class _Decay(PhysicalSystem):
    """dy/dt = -rate * y (one state variable)."""
 
    def __init__(self, rate):
        self.rate = rate
 
    @property
    def state_labels(self):
        return ["y"]
 
    def derivative(self, t, y):
        return -self.rate * y
 
 
# ---------- choose ----------
 
OPTIONS_AB = {"A": None, "B": None}
 
 
def test_choose_returns_selected_key(ui):
    ui.answers = ["B"]
    assert cli.choose(OPTIONS_AB, "title") == "B"
 
 
def test_choose_offers_options_in_order_then_zero_label(ui):
    ui.answers = ["A"]
    cli.choose(OPTIONS_AB, "title", "Quit")
    assert ui.asked == [("select", "title", ["A", "B", "Quit"])]
 
 
def test_choose_zero_label_returns_none(ui):
    ui.answers = ["Back"]
    assert cli.choose(OPTIONS_AB, "title") is None
 
 
# ---------- ask_float ----------
 
@pytest.mark.parametrize("typed, expected", [
    (ENTER, 2.5),          # empty answer: default
    ("   ", 2.5),          # blank answer: default
    ("  3.25 ", 3.25),
    ("1e-3", 1e-3),
    ("-2", -2.0),
    ("0", 0.0),
])
def test_ask_float_accepts(ui, typed, expected):
    ui.answers = [typed]
    assert cli.ask_float("x", 2.5) == expected
    assert ui.errors == []
 
 
@pytest.mark.parametrize("bad", ["abc", "1,5", "nan", "inf", "-inf"])
def test_ask_float_rejects_then_accepts(ui, bad):
    ui.answers = [bad, "3"]
    assert cli.ask_float("x", 2.5) == 3.0
    assert len(ui.errors) == 1
 
 
def test_ask_float_shows_label_and_default(ui):
    ui.answers = [ENTER]
    cli.ask_float("Mass", 2.5)
    _, message, instruction = ui.asked[0]
    assert message == "Mass" and "2.5" in instruction
 
 
def test_ask_float_ctrl_c_raises(ui):
    ui.answers = [KeyboardInterrupt]
    with pytest.raises(KeyboardInterrupt):
        cli.ask_float("x", 2.5)
 
 
# ---------- ask_text and ask_confirm ----------
 
def test_ask_text_enter_keeps_default(ui):
    ui.answers = [ENTER]
    assert cli.ask_text("Directory", "results") == "results"
 
 
def test_ask_text_strips_and_rejects_blank(ui):
    ui.answers = ["", "   ", "  out  "]
    assert cli.ask_text("Directory", "results") == "out"
    assert len(ui.errors) == 2
 
 
@pytest.mark.parametrize("answer, expected", [(ENTER, False), (True, True), (False, False)])
def test_ask_confirm(ui, answer, expected):
    ui.answers = [answer]
    assert cli.ask_confirm("Sure?") is expected
 
 
# ---------- save_results_menu ----------
 
@pytest.fixture
def result():
    return SimulationResult(t=[0.0, 0.1], y=[[1.0, 0.0], [1.0, -0.4]],
                            state_labels=["position", "velocity"])
 
 
def test_declining_save_writes_nothing(ui, result, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ui.answers = [ENTER]                       # default is "no"
    cli.save_results_menu(result)
    assert list(tmp_path.iterdir()) == []
    assert len(ui.asked) == 1
 
 
def test_save_with_default_names(ui, result, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)                # so results/ is created in tmp_path
    ui.answers = [True, ENTER, ENTER]
    cli.save_results_menu(result)
    saved = read_results_from_csv(tmp_path / "results" / "results.csv")
    np.testing.assert_array_equal(saved.y, result.y)
    assert "Saved to" in capsys.readouterr().out
 
 
def test_save_creates_nested_directories(ui, result, tmp_path):
    directory = tmp_path / "a" / "b"
    ui.answers = [True, str(directory), "run.csv"]
    cli.save_results_menu(result)
    np.testing.assert_array_equal(read_results_from_csv(directory / "run.csv").t, result.t)
 
 
@pytest.mark.parametrize("overwrite", [ENTER, False])
def test_existing_file_is_kept_unless_confirmed(ui, result, tmp_path, capsys, overwrite):
    path = tmp_path / "run.csv"
    path.write_text("precious")
    ui.answers = [True, str(tmp_path), "run.csv", overwrite]
    cli.save_results_menu(result)
    assert path.read_text() == "precious"
    assert "cancelled" in capsys.readouterr().out.lower()
 
 
def test_existing_file_is_replaced_when_confirmed(ui, result, tmp_path):
    path = tmp_path / "run.csv"
    path.write_text("old")
    ui.answers = [True, str(tmp_path), "run.csv", True]
    cli.save_results_menu(result)
    np.testing.assert_array_equal(read_results_from_csv(path).y, result.y)
 
 
def test_unusable_directory_is_reported_not_raised(ui, result, tmp_path, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("")                     # a file where a directory is needed
    ui.answers = [True, os.path.join(str(blocker), "sub"), "run.csv"]
    cli.save_results_menu(result)
    assert "could not save" in capsys.readouterr().out.lower()
 
 
# ---------- run_simulation_menu ----------
 
def test_defaults_build_expected_simulation(ui, summary_calls):
    """Oscillator (m=1, k=4), Forward Euler, [0, 10], dt = 0.01."""
    ui.answers = _script()
    cli.run_simulation_menu()
 
    assert len(summary_calls) == 1
    system, integrator_name, config, result = summary_calls[0]
    assert isinstance(system, HarmonicOscillator)
    assert system.mass == 1.0 and system.spring_constant == 4.0
    assert integrator_name == "Forward Euler"
    np.testing.assert_array_equal(config.y0, [1.0, 0.0])
    assert (config.t_start, config.t_end, config.dt) == (0.0, 10.0, 0.01)
    assert len(result.t) == 1001
    assert ui.answers == []
 
 
def test_custom_values_reach_the_right_objects(ui, summary_calls):
    ui.answers = _script(m="2", k="3", x0="0.5", v0="-0.2",
                         t0="1", t_end="2", dt="0.1")
    cli.run_simulation_menu()
 
    system, _, config, result = summary_calls[0]
    assert system.mass == 2.0 and system.spring_constant == 3.0
    np.testing.assert_array_equal(config.y0, [0.5, -0.2])
    assert result.t[0] == 1.0 and result.t[-1] == pytest.approx(2.0, abs=1e-12)
    expected = run_simulation(
        HarmonicOscillator(m=2.0, k=3.0), ForwardEuler(),
        SimulationConfig(t_start=1.0, t_end=2.0, dt=0.1, y0=[0.5, -0.2]))
    np.testing.assert_allclose(result.y, expected.y, rtol=1e-12)
 
 
def test_menu_saves_the_trajectory_it_computed(ui, summary_calls, tmp_path):
    """End to end: run, say yes to saving, read the file back."""
    ui.answers = (_script(t_end="1", dt="0.1", save=True)[:-1]
                  + [str(tmp_path), "run.csv", ENTER])     # ENTER: no plots
    cli.run_simulation_menu()
 
    _, _, _, result = summary_calls[0]
    saved = read_results_from_csv(tmp_path / "run.csv")
    np.testing.assert_array_equal(saved.t, result.t)
    np.testing.assert_array_equal(saved.y, result.y)
    assert saved.state_labels == result.state_labels
 
 
def test_added_integrator_is_selectable(ui, summary_calls, monkeypatch):
    monkeypatch.setitem(cli.INTEGRATORS, "Frozen", _Frozen)
    ui.answers = _script(integrator="Frozen", t_end="1", dt="0.1")
    cli.run_simulation_menu()
 
    _, integrator_name, _, result = summary_calls[0]
    assert integrator_name == "Frozen"
    np.testing.assert_array_equal(result.y, np.tile([1.0, 0.0], (11, 1)))
 
 
def test_added_system_uses_its_own_prompts(ui, summary_calls, monkeypatch):
    monkeypatch.setitem(cli.SYSTEMS, "Decay", {
        "factory": _Decay,
        "params": [("rate", "Decay rate", 1.0)],
        "initial_state": [("y", "Initial y", 1.0)],
    })
    ui.answers = ["Decay", "2", "Forward Euler", "1", "0", "0.1", "0.1", False, False]
    cli.run_simulation_menu()
 
    system, _, _, result = summary_calls[0]
    assert isinstance(system, _Decay) and system.rate == 2.0
    assert result.y[-1, 0] == pytest.approx(1.0 - 2.0 * 0.1)   # one Euler step
 
 
def test_back_at_system_choice_returns(ui, summary_calls):
    ui.answers = ["Back"]
    cli.run_simulation_menu()
    assert summary_calls == []
 
 
def test_back_at_integrator_choice_returns_to_system_choice(ui, summary_calls):
    ui.answers = ["Harmonic oscillator", ENTER, ENTER, "Back", "Back"]
    cli.run_simulation_menu()
    assert summary_calls == []
    systems_menus = [a for a in ui.asked if a[1] == "Select a system to simulate:"]
    assert len(systems_menus) == 2
 
 
@pytest.mark.parametrize("overrides", [
    {"m": "0"},
    {"k": "-1"},
    {"dt": "0"},
    {"dt": "-0.1"},
    {"t_end": "0"},
    {"t0": "5", "t_end": "1"},
    {"t_end": "1", "dt": "0.3"},       # dt must divide the interval
])
def test_invalid_values_are_reported(ui, summary_calls, capsys, overrides):
    """Invalid input is reported and the menu returns to system selection.

    AI-assisted: updated with Claude (Anthropic), Dec 2026.
    """
    # no answers for "save" and "plot"; "Back" leaves the system menu
    ui.answers = _script(**overrides)[:-2] + ["Back"]
    cli.run_simulation_menu()
 
    assert summary_calls == []
    assert "invalid input" in capsys.readouterr().out.lower()
    assert ui.answers == []
 
 
# ---------- show_plot ----------
 
@pytest.fixture
def plot_calls(monkeypatch):
    """Record the plot calls made by cli, without creating figures or windows."""
    calls = []
    monkeypatch.setattr(cli, "plot_time_series",
                        lambda result, exact: calls.append(("time", result, exact)))
    monkeypatch.setattr(cli, "plot_phase_space",
                        lambda result, exact: calls.append(("phase", result, exact)))
    monkeypatch.setattr(cli.plt, "show",
                        lambda **kwargs: calls.append(("show",)))
    return calls
 
 
def test_declining_plots_draws_nothing(ui, summary_calls, plot_calls):
    ui.answers = _script(t_end="1", dt="0.1")     # Enter at "Show plots?" means no
    cli.run_simulation_menu()
    assert plot_calls == []
 
 
def test_plots_get_the_result_and_the_exact_solution(ui, summary_calls, plot_calls):
    """With t0 != 0 the exact curve is evaluated at the elapsed time t - t0."""
    ui.answers = _script(t0="1", t_end="2", dt="0.1", plot=True)
    cli.run_simulation_menu()
 
    system, _, config, result = summary_calls[0]
    expected = system.analytical_solution(result.t - 1.0, config.y0)
    assert [call[0] for call in plot_calls] == ["time", "phase", "show"]
    for _, plotted, exact in plot_calls[:2]:
        assert plotted is result
        np.testing.assert_allclose(exact, expected)
 
 
def test_plots_without_an_exact_solution(ui, plot_calls, result):
    ui.answers = [True]
    config = SimulationConfig(t_start=0.0, t_end=0.1, dt=0.1, y0=[1.0, 0.0])
    cli.show_plot(_Decay(1.0), config, result)
    assert [call[2] for call in plot_calls[:2]] == [None, None]
 
 
# ---------- main ----------
 
def test_main_runs_selected_option_then_quits(ui, monkeypatch):
    calls = []
    monkeypatch.setitem(cli.OPTIONS, "Run simulation", lambda: calls.append(1))
    ui.answers = ["Run simulation", "Quit"]
    cli.main()
    assert calls == [1]
 
 
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, EOFError])
def test_main_exits_cleanly_on_interrupt(ui, capsys, interrupt):
    ui.answers = [interrupt]
    cli.main()                                 # must not raise
    assert "Exiting" in capsys.readouterr().out
 
 
# ---------- real questionary, simulated key presses ----------
 
DOWN = "\x1b[B"
BACKSPACE = "\x7f"
 
 
@pytest.fixture
def keyboard():
    """Give the real prompts a fake keyboard and a silent screen."""
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            yield pipe
 
 
def test_real_select_arrow_keys(keyboard):
    keyboard.send_text(DOWN + "\r")
    assert cli.choose(OPTIONS_AB, "title") == "B"
 
 
def test_real_float_prompt_stays_open_until_valid(keyboard):
    keyboard.send_text("nan\r" + BACKSPACE * 3 + "3\r")
    assert cli.ask_float("x", 2.5) == 3.0
 
 
def test_real_text_prompt_is_prefilled(keyboard):
    keyboard.send_text("\r")
    assert cli.ask_text("Directory", "results") == "results"
 
 
def test_real_confirm_yes(keyboard):
    keyboard.send_text("y")
    assert cli.ask_confirm("Sure?") is True
 
 
def test_real_ctrl_c_in_float_prompt(keyboard):
    keyboard.send_text("\x03")
    with pytest.raises(KeyboardInterrupt):
        cli.ask_float("x", 2.5)