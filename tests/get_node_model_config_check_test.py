"""
Tests for the model configuration change preflight in ``get_node_ofs``
and the ``--Ignore_Model_Config_Change_Dates`` flag of ``get_node_cli``.
"""

import importlib
import importlib.util
import logging
import sys
from pathlib import Path

import pytest

from ofs_skill.model_processing import model_properties

# The package re-exports the get_node_ofs function under the module's
# name, so the module itself is fetched by its dotted path.
gno = importlib.import_module('ofs_skill.model_processing.get_node_ofs')

REPO_ROOT = Path(__file__).resolve().parent.parent
GET_NODE_CLI_PATH = REPO_ROOT / 'bin' / 'model_processing' / 'get_node_cli.py'

HEADER = 'ofs,first_cycle_utc,change_type,model_version,description,source,date_source'
SPANNED_ROW = 'cbofs,2025-01-11T00:00:00Z,mesh,v4.0.0,New 3D mesh,,'
DIR_PARAMS = {'home': '', 'ofs_extents_dir': 'ofs_extents'}
LOGGER = logging.getLogger('get_node_model_config_check_test')


class _FakeUtils:
    """Stands in for ``utils.Utils`` in parameter_validation."""

    def __init__(self, *args, **kwargs):
        pass

    def read_config_section(self, section, logger):
        assert section == 'user_xy_inputs'
        return {'user_xy_path': ''}


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setattr(gno.utils, 'Utils', _FakeUtils)
    (tmp_path / 'conf').mkdir()
    (tmp_path / 'conf' / 'model_config_changes.csv').write_text(
        f'{HEADER}\n{SPANNED_ROW}\n', encoding='utf-8')
    (tmp_path / 'ofs_extents').mkdir()
    (tmp_path / 'ofs_extents' / 'cbofs.shp').write_bytes(b'')
    return tmp_path


def _prop(path, **extra):
    prop = model_properties.ModelProperties()
    prop.ofs = 'cbofs'
    prop.path = str(path)
    prop.start_date_full = '2025-01-10T00:00:00Z'
    prop.end_date_full = '2025-01-12T00:00:00Z'
    prop.whichcast = 'forecast_b'
    prop.forecast_hr = '00hr'
    prop.datum = 'MLLW'
    prop.datum_list = ['MLLW']
    prop.ofsfiletype = 'stations'
    prop.user_input_location = False
    prop.horizonskill = False
    prop.var_list = ['salinity']   # no water level: no vdatum probe
    prop.config_file = None
    for name, value in extra.items():
        setattr(prop, name, value)
    return prop


def test_check_runs_when_called_directly(workdir, caplog):
    with pytest.raises(SystemExit) as excinfo:
        gno.parameter_validation(_prop(workdir), DIR_PARAMS, LOGGER)
    assert excinfo.value.code == 1
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any('spans a model configuration change for CBOFS' in e for e in errors)


def test_flag_on_prop_turns_the_stop_into_a_warning(workdir, caplog):
    gno.parameter_validation(
        _prop(workdir, ignore_model_config_change_dates=True), DIR_PARAMS, LOGGER)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any('overridden (--Ignore_Model_Config_Change_Dates)' in w for w in warnings)


def test_check_skipped_when_already_done(workdir, monkeypatch):
    calls = []
    monkeypatch.setattr(gno, 'validate_assessment_window',
                        lambda *a, **k: calls.append(a))
    gno.parameter_validation(
        _prop(workdir, model_config_change_check_done=True), DIR_PARAMS, LOGGER)
    assert calls == []


def test_check_gets_ignore_flag_default_false(workdir, monkeypatch):
    calls = []
    monkeypatch.setattr(gno, 'validate_assessment_window',
                        lambda prop, logger, ignore_dates: calls.append(ignore_dates))
    gno.parameter_validation(_prop(workdir), DIR_PARAMS, LOGGER)
    assert calls == [False]


# --- get_node_cli -----------------------------------------------------------

@pytest.fixture(scope='module')
def cli():
    """Import the get_node_cli script as a module."""
    spec = importlib.util.spec_from_file_location(
        'get_node_cli_model_config_check_under_test', GET_NODE_CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules['get_node_cli_model_config_check_under_test'] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('argv, expected', [
    ([], False),
    (['--Ignore_Model_Config_Change_Dates'], True),
    (['-icc'], True),
])
def test_cli_flag_is_parsed_and_reaches_prop(cli, monkeypatch, argv, expected):
    captured = []
    monkeypatch.setattr(cli, 'get_node_ofs', lambda prop, logger: captured.append(prop))
    cli.main(['-o', 'cbofs', '-s', '2025-01-10T00:00:00Z',
              '-e', '2025-01-12T00:00:00Z', *argv])
    (prop,) = captured
    assert prop.ignore_model_config_change_dates is expected
