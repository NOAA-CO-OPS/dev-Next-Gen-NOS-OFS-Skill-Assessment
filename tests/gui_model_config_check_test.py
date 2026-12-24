"""
The "Ignore model configuration change dates" checkbox in the 1D and
model-extraction GUIs reaches ``prop.ignore_model_config_change_dates``.

All tests run headless: ``tkinter`` and ``ttk`` are replaced in each GUI
module with mocks, variables with plain value holders, and the form is
driven from inside the mocked ``root.mainloop()`` by setting the
checkbox and calling the submit command the form registered.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import tkinter
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ofs_skill.visualization import create_gui, create_gui_model

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKBOX_TEXT = 'Ignore model configuration change dates'


def _load_script(name, relative):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Var:
    """Value holder standing in for tk.StringVar / IntVar / BooleanVar."""

    default: object = None

    def __init__(self, master=None, value=None, name=None):
        self._value = self.default if value is None else value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value

    def trace_add(self, *args, **kwargs):
        pass


class _StringVar(_Var):
    default = ''


class _IntVar(_Var):
    default = 0


class _BooleanVar(_Var):
    default = False


class _FakeTk:
    """Mocked tkinter + ttk that remembers widget keyword arguments."""

    def __init__(self, drive):
        self.widgets = []   # (kind, kwargs)
        self.tk = MagicMock()
        self.tk.StringVar = _StringVar
        self.tk.IntVar = _IntVar
        self.tk.BooleanVar = _BooleanVar
        self.tk.TclError = tkinter.TclError
        self.tk.Tk.return_value.mainloop.side_effect = lambda *a, **k: drive(self)
        self.ttk = MagicMock()
        for kind in ('Checkbutton', 'Button', 'Combobox'):
            getattr(self.ttk, kind).side_effect = self._recorder(kind)

    def _recorder(self, kind):
        def record(*args, **kwargs):
            self.widgets.append((kind, kwargs))
            return MagicMock()
        return record

    def find(self, kind, **match):
        return [kw for k, kw in self.widgets
                if k == kind and all(kw.get(key) == value for key, value in match.items())]


def _date_entries(*days):
    entries = []
    for day in days:
        entry = MagicMock()
        entry.get_date.return_value = day
        entries.append(entry)
    return MagicMock(side_effect=entries)


# --- 1D GUI -----------------------------------------------------------------

def _drive_1d(ignore):
    def drive(fake):
        (checkbox,) = fake.find('Checkbutton', text=CHECKBOX_TEXT)
        checkbox['variable'].set(ignore)
        (submit,) = fake.find('Button', text='Run skill assessment!')
        submit['command']()
    return drive


@pytest.fixture
def gui_1d(monkeypatch):
    def build(ignore):
        fake = _FakeTk(_drive_1d(ignore))
        for name, value in {
            'tk': fake.tk, 'ttk': fake.ttk, 'messagebox': MagicMock(),
            'filedialog': MagicMock(), 'Font': MagicMock(), 'utils': MagicMock(),
            'ToolTip': MagicMock(), 'DateEntry': _date_entries(date(2025, 1, 10),
                                                              date(2025, 1, 12)),
            'read_datum_list': lambda *a, **k: ['MLLW'],
            'load_recent_paths': lambda: {}, 'apply_gui_session': MagicMock(),
            'add_to_recent': MagicMock(), 'persist_gui_session_from_run': MagicMock(),
        }.items():
            monkeypatch.setattr(create_gui, name, value)
        return create_gui.create_gui(None)
    return build


@pytest.mark.parametrize('ignore', [True, False])
def test_1d_checkbox_reaches_prop(gui_1d, monkeypatch, ignore):
    args = gui_1d(ignore)
    assert args.Ignore_Model_Config_Change_Dates is ignore

    c1d = _load_script('create_1dplot_gui_check_under_test',
                       'bin/visualization/create_1dplot.py')
    captured = []
    monkeypatch.setattr(c1d, 'create_1dplot',
                        lambda prop, logger: (captured.append(prop),
                                              logging.getLogger('gui_test'))[1])
    c1d._run_pipeline(args)
    (prop,) = captured
    assert prop.ignore_model_config_change_dates is ignore


def test_1d_checkbox_defaults_to_off():
    assert create_gui.GuiParams().Ignore_Model_Config_Change_Dates is False


# --- Model-extraction GUI ---------------------------------------------------

def _drive_model(ignore):
    def drive(fake):
        directory, _config, ofs, datum = fake.find('Combobox')[:4]
        directory['textvariable'].set('/work')
        ofs['textvariable'].set('cbofs')
        datum['textvariable'].set('MLLW')
        # One whichcast: get_node_ofs accepts a single whichcast only.
        (forecast_b,) = fake.find('Checkbutton', text='Forecast_b')
        forecast_b['variable'].set('0')
        (checkbox,) = fake.find('Checkbutton', text=CHECKBOX_TEXT)
        checkbox['variable'].set(ignore)
        fake.submit()
    return drive


@pytest.fixture
def gui_model(monkeypatch):
    def build(ignore, runner):
        fake = _FakeTk(_drive_model(ignore))

        def action_buttons(parent, *, reset_command, submit_command, submit_text):
            fake.submit = submit_command
            return MagicMock()

        def launch(root, frame, theme, *, runner, params, **kwargs):
            runner(params)

        for name, value in {
            'tk': fake.tk, 'ttk': fake.ttk, 'messagebox': MagicMock(),
            'filedialog': MagicMock(),
            'DateEntry': _date_entries(date(2025, 1, 10), date(2025, 1, 12)),
            'GuiValidation': MagicMock(), 'apply_gui_session': MagicMock(),
            'apply_window_icon': MagicMock(), 'configure_gui_styles': MagicMock(),
            'setup_scrollable_form': MagicMock(), 'form_label': MagicMock(),
            'form_section': MagicMock(),
            'collapsible_section': lambda *a, **k: (MagicMock(), MagicMock()),
            'read_datum_list': lambda *a, **k: ['MLLW'],
            'load_recent_paths': lambda: {}, 'set_date_entry_today': MagicMock(),
            'add_to_recent': MagicMock(), 'persist_gui_session_from_run': MagicMock(),
            'show_summary_confirmation': lambda *a, **k: True,
            'create_action_buttons': action_buttons,
            'launch_with_progress': launch,
        }.items():
            monkeypatch.setattr(create_gui_model, name, value)
        return create_gui_model.create_gui_model(runner=runner)
    return build


@pytest.mark.parametrize('ignore', [True, False])
def test_model_checkbox_reaches_prop(gui_model, monkeypatch, ignore):
    cli = _load_script('get_node_cli_gui_check_under_test',
                       'bin/model_processing/get_node_cli.py')
    captured = []
    monkeypatch.setattr(cli, 'get_node_ofs', lambda prop, logger: captured.append(prop))
    params = gui_model(ignore, cli._run_pipeline)
    assert params.Ignore_Model_Config_Change_Dates is ignore
    (prop,) = captured
    assert prop.whichcast == 'nowcast'
    assert prop.ignore_model_config_change_dates is ignore
