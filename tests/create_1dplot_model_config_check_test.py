"""
Tests for the model configuration change preflight in ``create_1dplot``.

A run whose assessment window spans a change listed in
``conf/model_config_changes.csv`` must stop before any model or
observation retrieval starts; ``--Ignore_Model_Config_Change_Dates``
lets it continue with the change logged as a warning.
"""

import importlib.util
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ofs_skill.model_processing import model_properties

REPO_ROOT = Path(__file__).resolve().parent.parent
CREATE_1DPLOT_PATH = REPO_ROOT / 'bin' / 'visualization' / 'create_1dplot.py'

HEADER = 'ofs,first_cycle_utc,change_type,model_version,description,source,date_source'
# Inside the 2025-01-10 .. 2025-01-12 window used below.
SPANNED_ROW = 'cbofs,2025-01-11T00:00:00Z,mesh,v4.0.0,New 3D mesh,,'
# Well after it.
LATER_ROW = 'cbofs,2025-06-01T00:00:00Z,mesh,v4.0.0,New 3D mesh,,'

DIR_PARAMS = {
    'home': '',
    'ofs_extents_dir': 'ofs_extents',
    'netcdf_dir': 'netcdf',
    'control_files_dir': 'control_files',
    'data_dir': 'data',
    'observations_dir': 'observations',
    '1d_station_dir': '1d_station',
    'model_dir': 'model',
    '1d_node_dir': '1d_node',
    'skill_dir': 'skill',
    '1d_pair_dir': '1d_pair',
    'stats_dir': 'stats',
    'visual_dir': 'visual',
    'visual_horizon_dir': 'horizon',
    'horizon_model_dir': 'horizon',
    '1d_horizon_pair_dir': 'horizon',
    'om_dir': 'om',
    'visual_maps': 'maps',
}


@pytest.fixture(scope='module')
def mod():
    """Import the create_1dplot script as a module."""
    spec = importlib.util.spec_from_file_location(
        'create_1dplot_model_config_check_under_test', CREATE_1DPLOT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules['create_1dplot_model_config_check_under_test'] = module
    spec.loader.exec_module(module)
    return module


class _FakeUtils:
    """Stands in for ``utils.Utils``: fixed config sections."""

    def __init__(self, *args, **kwargs):
        pass

    def read_config_section(self, section, logger):
        return {
            'directories': DIR_PARAMS,
            'datums': {'datum_list': 'MLLW MHW NAVD88'},
            'settings': {'static_plots': 'False'},
        }[section]


@pytest.fixture
def retrieval(mod, monkeypatch):
    """Stub out everything that would touch the network or the model,
    and record whether model or observation retrieval started."""
    calls = []
    monkeypatch.setattr(mod.utils, 'Utils', _FakeUtils)
    monkeypatch.setattr(mod, 'read_vdatum_from_bucket',
                        lambda prop, logger: {'mllwtomsl': 0.0})
    monkeypatch.setattr(mod, 'validate_proj_vdatum_grids', lambda prop, logger: None)
    monkeypatch.setattr(mod, 'check_model_files',
                        lambda prop, logger: calls.append('check_model_files'))
    monkeypatch.setattr(mod, '_plot_variable',
                        lambda variable, prop, logger: calls.append(('plot', variable)))
    monkeypatch.setattr(mod, 'combine_files_by_pattern', lambda *a, **k: None)
    return calls


def _workdir(tmp_path, row):
    (tmp_path / 'conf').mkdir()
    (tmp_path / 'conf' / 'model_config_changes.csv').write_text(
        f'{HEADER}\n{row}\n', encoding='utf-8')
    (tmp_path / 'ofs_extents').mkdir()
    (tmp_path / 'ofs_extents' / 'cbofs.shp').write_bytes(b'')
    return tmp_path


def _prop(path, ignore=None):
    prop = model_properties.ModelProperties()
    prop.ofs = 'cbofs'
    prop.path = str(path)
    prop.start_date_full = '2025-01-10T00:00:00Z'
    prop.end_date_full = '2025-01-12T00:00:00Z'
    prop.whichcasts = 'nowcast,forecast_b'
    prop.datum = 'MLLW'
    prop.ofsfiletype = 'stations'
    prop.stationowner = 'co-ops'
    prop.horizonskill = False
    prop.forecast_hr = 'now'
    prop.var_list = 'water_level'
    prop.filecheck = True
    prop.config_file = None
    if ignore is not None:
        prop.ignore_model_config_change_dates = ignore
    return prop


def test_spanned_change_stops_before_retrieval(mod, retrieval, tmp_path, caplog):
    prop = _prop(_workdir(tmp_path, SPANNED_ROW), ignore=False)
    with pytest.raises(SystemExit) as excinfo:
        mod.create_1dplot(prop, logging.getLogger('c1d_test'))
    assert excinfo.value.code == 1
    assert retrieval == []
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any('spans a model configuration change for CBOFS' in e for e in errors)
    assert not (tmp_path / 'data').exists()


def test_flag_lets_the_run_continue(mod, retrieval, tmp_path, caplog):
    prop = _prop(_workdir(tmp_path, SPANNED_ROW), ignore=True)
    mod.create_1dplot(prop, logging.getLogger('c1d_test'))
    assert retrieval == ['check_model_files', ('plot', 'water_level')]
    assert prop.model_config_change_check_done is True
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any('overridden (--Ignore_Model_Config_Change_Dates)' in w for w in warnings)


def test_no_change_in_window_runs_and_marks_check_done(mod, retrieval, tmp_path):
    prop = _prop(_workdir(tmp_path, LATER_ROW))
    mod.create_1dplot(prop, logging.getLogger('c1d_test'))
    assert retrieval == ['check_model_files', ('plot', 'water_level')]
    assert prop.model_config_change_check_done is True


def test_check_sees_final_whichcasts_and_horizonskill(mod, retrieval, tmp_path, monkeypatch):
    """The check runs after the hindcast block and the horizonskill
    resets: hindcast on cbofs becomes nowcast + forecast_b, and -hs over
    a too-long window is switched off, before the check sees them."""
    seen = {}

    def fake_check(prop, logger, ignore_dates=False):
        seen.update(whichcasts=list(prop.whichcasts), horizonskill=prop.horizonskill,
                    ignore_dates=ignore_dates)

    monkeypatch.setattr(mod, 'validate_assessment_window', fake_check)
    prop = _prop(_workdir(tmp_path, LATER_ROW))
    prop.whichcasts = 'hindcast'
    prop.horizonskill = True
    prop.end_date_full = '2025-01-20T00:00:00Z'
    mod.create_1dplot(prop, logging.getLogger('c1d_test'))
    assert seen == {'whichcasts': ['nowcast', 'forecast_b'], 'horizonskill': False,
                    'ignore_dates': False}


@pytest.mark.parametrize('argv, expected', [
    ([], False),
    (['--Ignore_Model_Config_Change_Dates'], True),
    (['-icc'], True),
])
def test_flag_is_parsed_and_reaches_prop(mod, monkeypatch, argv, expected):
    captured = {}
    monkeypatch.setattr(
        mod, 'create_1dplot',
        lambda prop, logger: (captured.__setitem__('prop', prop),
                              logging.getLogger('c1d_test'))[1])
    mod.main(['-o', 'cbofs', '-s', '2025-01-10T00:00:00Z',
              '-e', '2025-01-12T00:00:00Z', *argv])
    assert captured['prop'].ignore_model_config_change_dates is expected


def test_gui_params_without_the_flag_default_to_false(mod, monkeypatch):
    """The GUI builds its own params object without the new attribute."""
    captured = {}
    monkeypatch.setattr(
        mod, 'create_1dplot',
        lambda prop, logger: (captured.__setitem__('prop', prop),
                              logging.getLogger('c1d_test'))[1])
    args = SimpleNamespace(
        OFS='cbofs', Path=None, StartDate_full='2025-01-10T00:00:00Z',
        EndDate_full='2025-01-12T00:00:00Z', Whichcasts='nowcast', Datum='MLLW',
        FileType='stations', Station_Owner='co-ops', Horizon_Skill=False,
        Forecast_Hr='now', Var_Selection='water_level', Currents_Bins_Csv=None,
        Disable_Model_File_Check=True, config=None)
    mod._run_pipeline(args)
    assert captured['prop'].ignore_model_config_change_dates is False
