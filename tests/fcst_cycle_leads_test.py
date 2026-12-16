"""Tests for nowcast_period_hours() and forecast_b_max_lead_hours().

These two helpers replaced literals in list_of_files.py (nowcast hours =
24 / cycles per day; forecast_b leads f001-f006, f001-f024 for WCOFS).
The expected values are written out independently of the code so that a
change to either helper, or to the cycle table in get_fcst_hours, shows
up here.
"""

from __future__ import annotations

import importlib
import logging
from types import SimpleNamespace

import pytest

from ofs_skill.model_processing.get_fcst_cycle import (
    forecast_b_max_lead_hours,
    nowcast_period_hours,
)

lof = importlib.import_module('ofs_skill.model_processing.list_of_files')

FOUR_CYCLES = ['cbofs', 'dbofs', 'gomofs', 'ciofs', 'leofs', 'lmhofs', 'loofs', 'loofs2',
               'lsofs', 'tbofs', 'necofs', 'secofs', 'stofs_2d_glo', 'creofs', 'ngofs2',
               'sfbofs', 'sscofs']
ONE_CYCLE = ['wcofs', 'nyofs', 'sjrofs', 'ngofs', 'stofs_3d_atl', 'stofs_3d_pac']

logger = logging.getLogger(__name__)


@pytest.mark.parametrize('ofs', FOUR_CYCLES)
def test_nowcast_period_four_daily_cycles(ofs):
    assert nowcast_period_hours(ofs) == 6


@pytest.mark.parametrize('ofs', ONE_CYCLE)
def test_nowcast_period_one_daily_cycle(ofs):
    assert nowcast_period_hours(ofs) == 24


@pytest.mark.parametrize('ofs', FOUR_CYCLES + ONE_CYCLE)
def test_forecast_b_max_lead(ofs):
    assert forecast_b_max_lead_hours(ofs) == (24 if ofs == 'wcofs' else 6)


def _expected_leads(ofs, whichcast):
    prop = SimpleNamespace(ofs=ofs, whichcast=whichcast, ofsfiletype='fields',
                           forecast_hr='03z', startdate='2025121500', enddate='2025121600')
    files = lof.construct_expected_files(prop, '/data/netcdf/2025/12/15', logger)
    return sorted({int(f.rsplit('.', 2)[-2][1:]) for f in files})


@pytest.mark.parametrize('ofs, last_nowcast, last_forecast_b', [
    ('cbofs', 6, 6),
    ('wcofs', 24, 24),
    ('nyofs', 24, 6),
])
def test_construct_expected_files_uses_the_helpers(ofs, last_nowcast, last_forecast_b):
    assert _expected_leads(ofs, 'nowcast')[-1] == last_nowcast
    assert _expected_leads(ofs, 'forecast_b')[-1] == last_forecast_b
