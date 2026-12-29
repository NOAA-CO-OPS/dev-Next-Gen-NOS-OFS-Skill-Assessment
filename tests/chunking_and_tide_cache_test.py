"""Unit tests for multi-batch get_node_ofs extraction and tide CSV cache validation."""

from __future__ import annotations

import importlib
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ofs_skill.skill_assessment.metrics_paired_one_d import (
    load_or_fetch_tidal_predictions,
)
from ofs_skill.utils import cache_manifest
from ofs_skill.utils.file_headers import SERIES_HEADER_PREFIX

# ofs_skill.model_processing re-exports the get_node_ofs function under the
# module's name, so import the module object explicitly.
gno = importlib.import_module('ofs_skill.model_processing.get_node_ofs')

DIRS = {
    'home': '',
    'ofs_extents_dir': 'ofs_extents',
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
    'visual_maps': 'maps',
    'netcdf_dir': 'netcdf',
    'model_historical_dir': 'https://example.invalid',
}


def _make_fake_utils_ns(chunk_size: int = 1):
    class _FakeUtils:
        def __init__(self, *_a, **_k):
            pass

        def read_config_section(self, section, _logger=None):
            if section == 'directories':
                return dict(DIRS)
            if section == 'datums':
                return {'datum_list': 'MLLW NAVD88'}
            if section == 'settings':
                return {
                    'use_custom_filenames': 'False',
                    'file_chunk_size': str(chunk_size),
                }
            return {}

    return SimpleNamespace(
        Utils=_FakeUtils,
        resolve_asset_path=lambda base, d: os.path.join(base, d),
        init_root_logger=lambda *a, **k: logging.getLogger('chunk_test'),
    )


def _station_chunk_ds(start: datetime, n_steps: int, base_val: float, fname: str):
    times = [start + timedelta(minutes=6 * k) for k in range(n_steps)]
    vals = np.full((n_steps, 1), base_val, dtype=float)
    return xr.Dataset(
        data_vars={
            'zeta': (('time', 'station'), vals),
            'filename': ('time', [fname] * n_steps),
        },
        coords={'time': np.array(times, dtype='datetime64[ns]')},
    )


def _setup_chunk_workspace(tmp_path: Path, write_model_ctl: bool = True):
    ctl_dir = tmp_path / 'control_files'
    ctl_dir.mkdir(parents=True, exist_ok=True)
    (ctl_dir / 'necofs_wl_station.ctl').write_text(
        '8443970 Boston CO-OPS\n', encoding='utf-8'
    )
    if write_model_ctl:
        (ctl_dir / 'necofs_wl_model_station.ctl').write_text(
            '0 0 42.35 -71.05 8443970 0.0\n', encoding='utf-8'
        )


def _make_model_prop(tmp_path: Path):
    return SimpleNamespace(
        path=str(tmp_path),
        ofs='necofs',
        whichcast='nowcast',
        forecast_hr=None,
        datum='MLLW',
        stationowner=['co-ops'],
        ofsfiletype='stations',
        var_list=['water_level'],
        start_date_full='2026-03-01T00:00:00Z',
        end_date_full='2026-03-01T01:00:00Z',
        user_input_location=False,
        horizonskill=False,
        continue_run=False,
        currents_bins_csv=None,
        config_file=None,
    )


def test_two_batches_stitch_prd_and_record_manifest(tmp_path, monkeypatch):
    """Two model batches produce one header, stitched rows, and a manifest entry."""
    _setup_chunk_workspace(tmp_path)
    prop = _make_model_prop(tmp_path)
    t0 = datetime(2026, 3, 1, 0, 0)
    ds_by_file = {
        'batch1.nc': _station_chunk_ds(t0, 5, 1.25, 'batch1.nc'),
        'batch2.nc': _station_chunk_ds(t0 + timedelta(minutes=30), 5, 1.75, 'batch2.nc'),
    }

    monkeypatch.setattr(gno, 'utils', _make_fake_utils_ns(chunk_size=1))
    monkeypatch.setattr(gno, 'parameter_validation', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'list_of_dir', lambda *a, **k: ['d'])
    monkeypatch.setattr(gno, 'list_of_files_func', lambda *a, **k: ['batch1.nc', 'batch2.nc'])
    monkeypatch.setattr(gno, 'intake_model', lambda files, *a, **k: ds_by_file.get(files[0]))
    monkeypatch.setattr(gno, 'get_datum_offset_func', lambda *a, **k: 0.0)
    monkeypatch.setattr(gno, 'report_datums', lambda *a, **k: None)
    monkeypatch.setattr(
        gno,
        'get_parallel_config',
        lambda *a, **k: {
            'parallel_variables': False,
            'parallel_stations': False,
            'parallel_extract_slots': 1,
        },
    )

    gno.get_node_ofs(prop, logging.getLogger('chunk_test'))

    prd_path = (
        tmp_path
        / 'data'
        / 'model'
        / '1d_node'
        / '8443970_necofs_wl_0_nowcast_stations_model.prd'
    )
    assert prd_path.is_file()
    lines = prd_path.read_text(encoding='utf-8').splitlines()
    headers = [ln for ln in lines if ln.startswith(SERIES_HEADER_PREFIX)]
    data_rows = [ln for ln in lines if not ln.startswith(SERIES_HEADER_PREFIX)]
    assert len(headers) == 1, 'expected exactly one header across two batches'
    assert len(data_rows) == 10, 'expected 5 + 5 rows stitched across batches'

    expected_sig = cache_manifest.run_signature(
        prop, variable='water_level', extra={'whichcast': 'nowcast'}
    )
    assert cache_manifest.artifact_is_fresh(str(prd_path), expected_sig)


def test_skipped_first_and_last_batches_preserve_headers_ctl_and_manifest(
    tmp_path, monkeypatch
):
    """Skipping batch 0 and the final batch still writes ctl, header, and manifest."""
    _setup_chunk_workspace(tmp_path, write_model_ctl=False)
    prop = _make_model_prop(tmp_path)
    t0 = datetime(2026, 3, 1, 0, 0)
    ds_by_file = {
        'bad_first.nc': None,
        'good_mid.nc': _station_chunk_ds(t0, 5, 0.9, 'good_mid.nc'),
        'bad_last.nc': None,
    }

    def _fake_write_ctl(p, _model, _lg):
        (Path(p.control_files_path) / 'necofs_wl_model_station.ctl').write_text(
            '0 0 42.35 -71.05 8443970 0.0\n', encoding='utf-8'
        )

    monkeypatch.setattr(gno, 'utils', _make_fake_utils_ns(chunk_size=1))
    monkeypatch.setattr(gno, 'parameter_validation', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'list_of_dir', lambda *a, **k: ['d'])
    monkeypatch.setattr(
        gno,
        'list_of_files_func',
        lambda *a, **k: ['bad_first.nc', 'good_mid.nc', 'bad_last.nc'],
    )
    monkeypatch.setattr(gno, 'intake_model', lambda files, *a, **k: ds_by_file.get(files[0]))
    monkeypatch.setattr(gno, 'write_ofs_ctlfile', _fake_write_ctl)
    monkeypatch.setattr(gno, 'get_datum_offset_func', lambda *a, **k: 0.0)
    monkeypatch.setattr(gno, 'report_datums', lambda *a, **k: None)
    monkeypatch.setattr(
        gno,
        'get_parallel_config',
        lambda *a, **k: {
            'parallel_variables': False,
            'parallel_stations': False,
            'parallel_extract_slots': 1,
        },
    )

    # Pre-seed stale .prd content to confirm the first loaded batch truncates ('w').
    node_dir = tmp_path / 'data' / 'model' / '1d_node'
    node_dir.mkdir(parents=True, exist_ok=True)
    prd_path = node_dir / '8443970_necofs_wl_0_nowcast_stations_model.prd'
    prd_path.write_text('STALE_ROW_SHOULD_BE_OVERWRITTEN\n', encoding='utf-8')

    gno.get_node_ofs(prop, logging.getLogger('skip_batch_test'))

    lines = prd_path.read_text(encoding='utf-8').splitlines()
    assert 'STALE_ROW_SHOULD_BE_OVERWRITTEN' not in lines
    assert lines[0].startswith(SERIES_HEADER_PREFIX)
    assert len(lines) == 6  # 1 header + 5 data rows

    expected_sig = cache_manifest.run_signature(
        prop, variable='water_level', extra={'whichcast': 'nowcast'}
    )
    assert cache_manifest.artifact_is_fresh(str(prd_path), expected_sig)


def test_continuation_filename_key_has_no_duplicate_rows(tmp_path, monkeypatch):
    """Continuation tail extraction merges into filename_key.csv without duplicates."""
    _setup_chunk_workspace(tmp_path)
    node_dir = tmp_path / 'data' / 'model' / '1d_node'
    node_dir.mkdir(parents=True, exist_ok=True)
    key_csv = node_dir / 'necofs_nowcast_filename_key.csv'

    t0 = datetime(2026, 3, 1, 0, 0)
    prop = _make_model_prop(tmp_path)
    monkeypatch.setattr(gno, 'utils', _make_fake_utils_ns(chunk_size=1))
    monkeypatch.setattr(gno, 'parameter_validation', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'list_of_dir', lambda *a, **k: ['d'])
    monkeypatch.setattr(gno, 'get_datum_offset_func', lambda *a, **k: 0.0)
    monkeypatch.setattr(gno, 'report_datums', lambda *a, **k: None)
    monkeypatch.setattr(
        gno,
        'get_parallel_config',
        lambda *a, **k: {
            'parallel_variables': False,
            'parallel_stations': False,
            'parallel_extract_slots': 1,
        },
    )

    # Initial head run (5 steps: 00:00..00:24)
    head_ds = _station_chunk_ds(t0, 5, 1.0, 'head.nc')
    monkeypatch.setattr(gno, 'list_of_files_func', lambda *a, **k: ['head.nc'])
    monkeypatch.setattr(gno, 'intake_model', lambda *a, **k: head_ds)
    gno.get_node_ofs(prop, logging.getLogger('cont_head'))

    prd_path = node_dir / '8443970_necofs_wl_0_nowcast_stations_model.prd'
    assert prd_path.is_file()

    # Continuation tail run overlapping at 00:24 and extending to 00:48
    tail_prop = _make_model_prop(tmp_path)
    tail_prop.continuation_prd_merge = True
    tail_ds = _station_chunk_ds(t0 + timedelta(minutes=24), 5, 1.0, 'tail.nc')
    monkeypatch.setattr(gno, 'list_of_files_func', lambda *a, **k: ['tail.nc'])
    monkeypatch.setattr(gno, 'intake_model', lambda *a, **k: tail_ds)
    gno.get_node_ofs(tail_prop, logging.getLogger('cont_tail'))

    merged_key = pd.read_csv(key_csv, parse_dates=['DateTime'])
    assert not merged_key['DateTime'].duplicated().any(), (
        'continuation run wrote duplicate DateTime rows to filename_key.csv'
    )
    assert len(merged_key) == 9  # 00:00..00:48 at 6-min step


@pytest.fixture
def tide_logger():
    return logging.getLogger('tide_cache_test')


def _tide_frame(start: datetime, end: datetime, val: float = 0.4) -> pd.DataFrame:
    stamps = pd.date_range(start=start, end=end, freq='6min')
    return pd.DataFrame({'DateTime': stamps, 'TIDE': [val] * len(stamps)})


def test_tide_cache_hit_and_invalidation_on_period_or_datum(tmp_path, tide_logger):
    """Tide CSV cache hits on matching window/datum and re-fetches on period or datum drift."""
    w1_start = datetime(2026, 3, 27, 18, 0)
    w1_end = datetime(2026, 3, 27, 22, 0)
    w2_start = datetime(2026, 3, 27, 20, 0)
    w2_end = datetime(2026, 3, 28, 2, 0)  # overlaps w1 by 2h, extends 4h past w1_end

    prop_mllw = SimpleNamespace(
        ofs='cbofs',
        datum='MLLW',
        data_skill_1d_pair_path=str(tmp_path),
    )

    calls = []

    def _fake_fetch(s_dt, e_dt, p, stn_id, _lg):
        calls.append((s_dt, e_dt, p.datum, stn_id))
        val = 0.4 if p.datum == 'MLLW' else -0.2
        return _tide_frame(s_dt, e_dt, val=val), {
            'tidal_station_id': stn_id,
            'tidal_station_name': 'Test Gauge',
            'tidal_station_distance': 0.5,
            'used_datum': p.datum,
        }

    with patch(
        'ofs_skill.skill_assessment.metrics_paired_one_d.get_station_tidal_data',
        side_effect=_fake_fetch,
    ):
        # 1. Cold fetch populates cache.
        df1, info1 = load_or_fetch_tidal_predictions(
            w1_start, w1_end, prop_mllw, '8637689', tide_logger
        )
        assert len(calls) == 1
        assert df1 is not None and not df1.empty
        assert info1['used_datum'] == 'MLLW'

        # 2. Same window + same datum -> served from CSV without API call.
        df2, info2 = load_or_fetch_tidal_predictions(
            w1_start, w1_end, prop_mllw, '8637689', tide_logger
        )
        assert len(calls) == 1, 'expected cache hit for matching window and datum'
        assert len(df2) == len(df1)
        assert info2['used_datum'] == 'MLLW'

        # 3. Partially overlapping later window -> must reject cache and re-fetch.
        df3, _ = load_or_fetch_tidal_predictions(
            w2_start, w2_end, prop_mllw, '8637689', tide_logger
        )
        assert len(calls) == 2, 'partial time overlap must trigger a fresh API fetch'
        assert df3['DateTime'].max() == pd.Timestamp(w2_end)

        # 4. Different datum over covered window -> must reject MLLW cache and re-fetch NAVD88.
        prop_navd = SimpleNamespace(
            ofs='cbofs',
            datum='NAVD88',
            data_skill_1d_pair_path=str(tmp_path),
        )
        df4, info4 = load_or_fetch_tidal_predictions(
            w2_start, w2_end, prop_navd, '8637689', tide_logger
        )
        assert len(calls) == 3, 'datum change must trigger a fresh API fetch'
        assert info4['used_datum'] == 'NAVD88'
        assert np.allclose(df4['TIDE'].to_numpy(), -0.2)


def test_tide_cache_negative_result_skips_repeat_api_calls(tmp_path, tide_logger):
    """Empty CO-OPS tide responses are cached so later casts and plots skip re-fetching."""
    w1_start = datetime(2026, 3, 27, 18, 0)
    w1_end = datetime(2026, 3, 27, 22, 0)
    w2_start = datetime(2026, 3, 27, 18, 0)
    w2_end = datetime(2026, 3, 28, 2, 0)

    prop_mllw = SimpleNamespace(
        ofs='dbofs',
        datum='MLLW',
        data_skill_1d_pair_path=str(tmp_path),
    )

    calls = []

    def _fake_empty_fetch(s_dt, e_dt, p, stn_id, _lg):
        calls.append((s_dt, e_dt, p.datum, stn_id))
        return None, {
            'tidal_station_id': None,
            'tidal_station_name': None,
            'tidal_station_distance': None,
            'used_datum': None,
            'fetch_status': 'no_predictions',
        }

    with patch(
        'ofs_skill.skill_assessment.metrics_paired_one_d.get_station_tidal_data',
        side_effect=_fake_empty_fetch,
    ):
        # Cast 1 (e.g. nowcast): fetches once and writes cache_status='empty'.
        df1, info1 = load_or_fetch_tidal_predictions(
            w1_start, w1_end, prop_mllw, '8539094', tide_logger
        )
        assert df1 is None
        assert info1['used_datum'] is None
        assert len(calls) == 1

        # Cast 2 (e.g. forecast_b) + plotting over same window/datum -> 0 new API calls.
        df2, _ = load_or_fetch_tidal_predictions(
            w1_start, w1_end, prop_mllw, '8539094', tide_logger
        )
        df3, _ = load_or_fetch_tidal_predictions(
            w1_start, w1_end, prop_mllw, '8539094', tide_logger
        )
        assert df2 is None and df3 is None
        assert len(calls) == 1, 'cached empty result should prevent repeat API calls'

        # Wider window -> invalidates empty cache entry and re-queries once.
        load_or_fetch_tidal_predictions(
            w2_start, w2_end, prop_mllw, '8539094', tide_logger
        )
        assert len(calls) == 2

        # Datum change -> invalidates empty cache entry and re-queries once.
        prop_navd = SimpleNamespace(
            ofs='dbofs',
            datum='NAVD88',
            data_skill_1d_pair_path=str(tmp_path),
        )
        load_or_fetch_tidal_predictions(
            w2_start, w2_end, prop_navd, '8539094', tide_logger
        )
        assert len(calls) == 3


def test_horizonskill_accumulates_and_flushes_cycle_csv(tmp_path, monkeypatch):
    """horizonskill mode in get_node_ofs populates _horizon_accumulator and flushes CSVs."""
    from ofs_skill.model_processing.do_horizon_skill_utils import flush_horizon_series

    _setup_chunk_workspace(tmp_path)
    h_node_dir = tmp_path / 'data' / 'model' / '1d_node' / 'horizon'
    h_node_dir.mkdir(parents=True, exist_ok=True)

    prop = _make_model_prop(tmp_path)
    prop.whichcast = 'forecast_a'
    prop.horizonskill = True
    prop.data_horizon_1d_node_path = str(h_node_dir)
    prop._horizon_accumulator = {}
    prop.datecycles = ['20260301-00hr-forecast', '20260301-06hr-forecast']

    monkeypatch.setattr(gno, 'utils', _make_fake_utils_ns(chunk_size=120))
    monkeypatch.setattr(gno, 'parameter_validation', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'list_of_dir', lambda *a, **k: ['d'])
    monkeypatch.setattr(gno, 'get_datum_offset_func', lambda *a, **k: 0.0)
    monkeypatch.setattr(gno, 'report_datums', lambda *a, **k: None)
    monkeypatch.setattr(
        gno,
        'get_parallel_config',
        lambda *a, **k: {
            'parallel_variables': False,
            'parallel_stations': False,
            'parallel_extract_slots': 1,
        },
    )

    for cycle_hr, base_val in (('00z', 1.1), ('06z', 1.4)):
        prop.forecast_hr = cycle_hr
        t_cycle = datetime(2026, 3, 1, int(cycle_hr[:-1]), 0)
        cycle_ds = _station_chunk_ds(t_cycle, 5, base_val, f'necofs.t{cycle_hr}.nc')
        monkeypatch.setattr(gno, 'list_of_files_func', lambda *a, **k: [f'necofs.t{cycle_hr}.nc'])
        monkeypatch.setattr(gno, 'intake_model', lambda *a, _ds=cycle_ds, **k: _ds)
        gno.get_node_ofs(prop, logging.getLogger('hs_test'))

    written = flush_horizon_series(prop, logging.getLogger('hs_test'))
    assert written == 1
    out_csv = h_node_dir / 'necofs_8443970_wl_fcst_horizons.csv'
    assert out_csv.is_file()
    df_out = pd.read_csv(out_csv)
    assert '20260301-00hr-forecast' in df_out.columns
    assert '20260301-06hr-forecast' in df_out.columns


def test_forecast_b_with_horizonskill_still_writes_standard_prd(tmp_path, monkeypatch):
    """Standard forecast_b extraction must write .prd files even when prop.horizonskill is True."""
    _setup_chunk_workspace(tmp_path)
    prop = _make_model_prop(tmp_path)
    prop.whichcast = 'forecast_b'
    prop.horizonskill = True  # Set from -hs CLI flag during forecast_b pass

    t0 = datetime(2026, 3, 1, 0, 0)
    fb_ds = _station_chunk_ds(t0, 5, 0.85, 'necofs.forecast_b.nc')

    monkeypatch.setattr(gno, 'utils', _make_fake_utils_ns(chunk_size=120))
    monkeypatch.setattr(gno, 'parameter_validation', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'list_of_dir', lambda *a, **k: ['d'])
    monkeypatch.setattr(gno, 'list_of_files_func', lambda *a, **k: ['necofs.forecast_b.nc'])
    monkeypatch.setattr(gno, 'intake_model', lambda *a, **k: fb_ds)
    monkeypatch.setattr(gno, 'get_datum_offset_func', lambda *a, **k: 0.0)
    monkeypatch.setattr(gno, 'report_datums', lambda *a, **k: None)
    monkeypatch.setattr(
        gno,
        'get_parallel_config',
        lambda *a, **k: {
            'parallel_variables': False,
            'parallel_stations': False,
            'parallel_extract_slots': 1,
        },
    )

    gno.get_node_ofs(prop, logging.getLogger('fb_hs_test'))

    prd_path = (
        tmp_path
        / 'data'
        / 'model'
        / '1d_node'
        / '8443970_necofs_wl_0_forecast_b_stations_model.prd'
    )
    assert prd_path.is_file(), 'forecast_b pass with horizonskill=True must still write .prd'


def test_inter_batch_seam_gap_inserts_nan_rows(tmp_path, monkeypatch):
    """A missing model interval right between two batches produces NaN .prd rows."""
    _setup_chunk_workspace(tmp_path)
    prop = _make_model_prop(tmp_path)
    t0 = datetime(2026, 3, 1, 0, 0)
    # Batch 1 ends at 00:24; Batch 2 starts at 00:42 -> 00:30 and 00:36 are missing.
    ds_by_file = {
        'batch1.nc': _station_chunk_ds(t0, 5, 1.0, 'batch1.nc'),
        'batch2.nc': _station_chunk_ds(t0 + timedelta(minutes=42), 5, 2.0, 'batch2.nc'),
    }

    monkeypatch.setattr(gno, 'utils', _make_fake_utils_ns(chunk_size=1))
    monkeypatch.setattr(gno, 'parameter_validation', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'list_of_dir', lambda *a, **k: ['d'])
    monkeypatch.setattr(gno, 'list_of_files_func', lambda *a, **k: ['batch1.nc', 'batch2.nc'])
    monkeypatch.setattr(gno, 'intake_model', lambda files, *a, **k: ds_by_file.get(files[0]))
    monkeypatch.setattr(gno, 'get_datum_offset_func', lambda *a, **k: 0.0)
    monkeypatch.setattr(gno, 'report_datums', lambda *a, **k: None)
    monkeypatch.setattr(
        gno,
        'get_parallel_config',
        lambda *a, **k: {
            'parallel_variables': False,
            'parallel_stations': False,
            'parallel_extract_slots': 1,
        },
    )

    gno.get_node_ofs(prop, logging.getLogger('seam_gap_test'))

    prd_path = (
        tmp_path
        / 'data'
        / 'model'
        / '1d_node'
        / '8443970_necofs_wl_0_nowcast_stations_model.prd'
    )
    lines = prd_path.read_text(encoding='utf-8').splitlines()
    data_rows = [ln for ln in lines if not ln.startswith(SERIES_HEADER_PREFIX)]
    # 5 rows from batch1 + 2 NaN seam-gap rows (00:30, 00:36) + 5 rows from batch2 = 12
    assert len(data_rows) == 12
    assert sum('nan' in ln.lower() for ln in data_rows) == 2


def test_get_skill_cold_start_builds_obs_and_model_before_horizon_skill(
    tmp_path, monkeypatch
):
    """Cold start with no .ctl files on disk runs obs + model extraction before -hs."""
    gs_mod = importlib.import_module('ofs_skill.skill_assessment.get_skill')

    extents_dir = tmp_path / 'ofs_extents'
    extents_dir.mkdir(parents=True, exist_ok=True)
    (extents_dir / 'cbofs.shp').write_text('', encoding='utf-8')

    prop = SimpleNamespace(
        path=str(tmp_path),
        ofs='cbofs',
        whichcast='forecast_b',
        forecast_hr=None,
        start_date_full='2026-08-01T00:00:00Z',
        end_date_full='2026-08-02T23:59:59Z',
        stationowner='co-ops',
        var_list='water_level',
        datum='MLLW',
        ofsfiletype='stations',
        horizonskill=True,
        config_file=None,
        continue_run=False,
        user_input_location=False,
        currents_bins_csv=None,
        station_ledger=None,
    )

    events = []

    def _fake_get_obs(p, _lg, continuation=None):
        events.append('get_station_observations')
        ctl_file = Path(p.control_files_path) / 'cbofs_wl_station.ctl'
        ctl_file.write_text('8574680 Baltimore CO-OPS\n', encoding='utf-8')
        obs_file = (
            Path(p.data_observations_1d_station_path)
            / '8574680_cbofs_wl_station.obs'
        )
        obs_file.write_text(
            '213.000000 2026 8 1 0 0 0.50\n214.995833 2026 8 2 23 54 0.55\n',
            encoding='utf-8',
        )
        cache_manifest.record_artifact(
            str(obs_file),
            cache_manifest.run_signature(p, variable='water_level'),
            p.data_observations_1d_station_path,
            None,
        )

    def _fake_get_node(p, _lg, model_dataset=None):
        # Standard forecast_b pass must run with horizonskill disabled.
        assert not getattr(p, 'horizonskill', False)
        events.append('get_node_ofs')
        mctl_file = Path(p.control_files_path) / 'cbofs_wl_model_station.ctl'
        mctl_file.write_text(
            '8 0 39.27 -76.58 8574680 0.0\n', encoding='utf-8'
        )
        prd_file = (
            Path(p.data_model_1d_node_path)
            / '8574680_cbofs_wl_8_forecast_b_stations_model.prd'
        )
        prd_file.write_text(
            '213.000000 2026 8 1 0 0 0.52\n214.995833 2026 8 2 23 54 0.57\n',
            encoding='utf-8',
        )
        return None

    # Mirror real station_ctl_file_extract: returns None (does NOT raise) when missing.
    def _fake_station_ctl_extract(ctl_path):
        if not os.path.isfile(ctl_path) or os.path.getsize(ctl_path) == 0:
            return None
        return ([['8574680', 'nos_co-ops', 'Baltimore']], [['39.27', '-76.58', '0.0', '5.0', '0.0']])

    monkeypatch.setattr(gs_mod, 'utils', _make_fake_utils_ns(chunk_size=120))
    monkeypatch.setattr(gs_mod, 'get_station_observations', _fake_get_obs)
    monkeypatch.setattr(gs_mod, 'station_ctl_file_extract', _fake_station_ctl_extract)
    monkeypatch.setattr(gs_mod, 'get_node_ofs', _fake_get_node)
    monkeypatch.setattr(gs_mod, 'reconcile_inventory', lambda *a, **k: None)
    monkeypatch.setattr(gs_mod, '_attach_ledger_view', lambda *a, **k: None)
    monkeypatch.setattr(gs_mod, '_emit_ledger', lambda *a, **k: None)
    monkeypatch.setattr(gs_mod, 'skill', lambda *a, **k: (events.append('skill') or []))
    monkeypatch.setattr(
        gs_mod.do_horizon_skill,
        'make_horizon_series',
        lambda *a, **k: events.append('make_horizon_series'),
    )
    monkeypatch.setattr(
        gs_mod.do_horizon_skill,
        'merge_obs_series_scalar',
        lambda *a, **k: events.append('merge_obs_series_scalar'),
    )

    gs_mod.get_skill(prop, logging.getLogger('cold_start_hs'))

    assert events == [
        'get_station_observations',
        'get_node_ofs',
        'skill',
        'make_horizon_series',
        'merge_obs_series_scalar',
    ]


def test_tide_cache_skips_writing_on_failed_or_incomplete_fetch(tmp_path, tide_logger):
    """HTTP failures and partial multi-chunk responses are not cached as empty or ok."""
    w_start = datetime(2026, 1, 1, 0, 0)
    w_end = datetime(2026, 3, 15, 0, 0)
    prop = SimpleNamespace(
        ofs='cbofs',
        datum='MLLW',
        data_skill_1d_pair_path=str(tmp_path),
    )
    tide_csv = tmp_path / '8574680_cbofs_tide.csv'
    attempt = {'n': 0}

    def _flaky_fetch(s_dt, e_dt, p, stn_id, _lg):
        attempt['n'] += 1
        if attempt['n'] == 1:
            # Simulates all 30-day chunks failing with HTTP 403
            return None, {
                'tidal_station_id': None,
                'tidal_station_name': None,
                'tidal_station_distance': None,
                'used_datum': None,
                'fetch_status': 'error',
            }
        if attempt['n'] == 2:
            # Simulates middle 30-day chunk failing (Jan 31 -> Mar 2 missing)
            head = _tide_frame(s_dt, datetime(2026, 1, 31, 0, 0))
            tail = _tide_frame(datetime(2026, 3, 2, 0, 0), e_dt)
            partial = pd.concat([head, tail], ignore_index=True)
            partial.attrs['complete'] = False
            return partial, {
                'tidal_station_id': stn_id,
                'tidal_station_name': 'Baltimore',
                'tidal_station_distance': 0.0,
                'used_datum': p.datum,
                'fetch_status': 'incomplete',
            }
        return _tide_frame(s_dt, e_dt), {
            'tidal_station_id': stn_id,
            'tidal_station_name': 'Baltimore',
            'tidal_station_distance': 0.0,
            'used_datum': p.datum,
            'fetch_status': 'ok',
        }

    with patch(
        'ofs_skill.skill_assessment.metrics_paired_one_d.get_station_tidal_data',
        side_effect=_flaky_fetch,
    ):
        # Attempt 1: total failure -> not cached as empty
        df1, _ = load_or_fetch_tidal_predictions(
            w_start, w_end, prop, '8574680', tide_logger
        )
        assert df1 is None
        assert not tide_csv.exists()

        # Attempt 2: partial 2-of-3 chunks -> returned in memory, not cached as ok
        df2, _ = load_or_fetch_tidal_predictions(
            w_start, w_end, prop, '8574680', tide_logger
        )
        assert df2 is not None
        assert not tide_csv.exists()

        # Attempt 3: full recovery -> cached as ok; Attempt 4 hits cache
        df3, _ = load_or_fetch_tidal_predictions(
            w_start, w_end, prop, '8574680', tide_logger
        )
        assert df3 is not None and tide_csv.is_file()
        df4, _ = load_or_fetch_tidal_predictions(
            w_start, w_end, prop, '8574680', tide_logger
        )
        assert len(df4) == len(df3)
        assert attempt['n'] == 3


@pytest.mark.parametrize('fail_batch_idx', [0, 1])
def test_failed_batch_skips_remaining_batches_and_omits_manifest(
    tmp_path, monkeypatch, fail_batch_idx
):
    """A batch read failure skips remaining batches for that variable and omits manifest stamps."""
    _setup_chunk_workspace(tmp_path)
    prop = _make_model_prop(tmp_path)
    t0 = datetime(2026, 3, 1, 0, 0)
    files = ['b1.nc', 'b2.nc', 'b3.nc']
    ds_by_file = {
        fname: _station_chunk_ds(t0 + timedelta(minutes=30 * idx), 5, 1.0 + idx, fname)
        for idx, fname in enumerate(files)
    }

    node_dir = tmp_path / 'data' / 'model' / '1d_node'
    node_dir.mkdir(parents=True, exist_ok=True)
    prd_path = node_dir / '8443970_necofs_wl_0_nowcast_stations_model.prd'
    prd_path.write_text('PREEXISTING_STALE_LINE\n', encoding='utf-8')
    stale_sig = cache_manifest.run_signature(
        prop, variable='water_level', extra={'whichcast': 'nowcast'}
    )
    cache_manifest.record_artifact(str(prd_path), stale_sig, str(node_dir), None)

    call_count = {'n': 0}
    orig_fmt_wl = gno.format_waterlevel

    def _flaky_format_wl(*args, **kwargs):
        idx = call_count['n']
        call_count['n'] += 1
        if idx == fail_batch_idx:
            raise OSError(f'simulated read failure on batch {idx + 1}')
        return orig_fmt_wl(*args, **kwargs)

    monkeypatch.setattr(gno, 'utils', _make_fake_utils_ns(chunk_size=1))
    monkeypatch.setattr(gno, 'parameter_validation', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'list_of_dir', lambda *a, **k: ['d'])
    monkeypatch.setattr(gno, 'list_of_files_func', lambda *a, **k: files)
    monkeypatch.setattr(gno, 'intake_model', lambda fl, *a, **k: ds_by_file[fl[0]])
    monkeypatch.setattr(gno, 'get_datum_offset_func', lambda *a, **k: 0.0)
    monkeypatch.setattr(gno, 'report_datums', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'format_waterlevel', _flaky_format_wl)
    monkeypatch.setattr(
        gno,
        'get_parallel_config',
        lambda *a, **k: {
            'parallel_variables': False,
            'parallel_stations': False,
            'parallel_extract_slots': 1,
        },
    )

    gno.get_node_ofs(prop, logging.getLogger('batch_fail_test'))

    # Remaining batches after fail_batch_idx must have been skipped
    assert call_count['n'] == fail_batch_idx + 1
    assert not cache_manifest.artifact_is_fresh(str(prd_path), stale_sig)
    if fail_batch_idx == 0:
        # Batch 2 & 3 never appended headerless rows onto the preexisting file
        assert prd_path.read_text(encoding='utf-8') == 'PREEXISTING_STALE_LINE\n'
    else:
        # Batch 1 wrote 1 header + 5 rows; Batch 3 was skipped
        assert len(prd_path.read_text(encoding='utf-8').splitlines()) == 6


def test_parallel_station_failure_marks_variable_failed_and_omits_manifest(
    tmp_path, monkeypatch
):
    """A failure in parallel_stations marks the variable failed and drops all its manifest stamps."""
    ctl_dir = tmp_path / 'control_files'
    ctl_dir.mkdir(parents=True, exist_ok=True)
    (ctl_dir / 'necofs_wl_station.ctl').write_text(
        '8443970 Boston CO-OPS\n8447930 WoodsHole CO-OPS\n', encoding='utf-8'
    )
    (ctl_dir / 'necofs_wl_model_station.ctl').write_text(
        '0 0 42.35 -71.05 8443970 0.0\n1 0 41.52 -70.67 8447930 0.0\n',
        encoding='utf-8',
    )

    prop = _make_model_prop(tmp_path)
    t0 = datetime(2026, 3, 1, 0, 0)

    def _two_station_ds(start: datetime, fname: str):
        times = [start + timedelta(minutes=6 * k) for k in range(5)]
        return xr.Dataset(
            data_vars={
                'zeta': (('time', 'station'), np.ones((5, 2), dtype=float)),
                'filename': ('time', [fname] * 5),
            },
            coords={'time': np.array(times, dtype='datetime64[ns]')},
        )

    ds_by_file = {
        'b1.nc': _two_station_ds(t0, 'b1.nc'),
        'b2.nc': _two_station_ds(t0 + timedelta(minutes=30), 'b2.nc'),
    }
    calls = []
    orig_fmt_wl = gno.format_waterlevel

    def _station1_fails(prop_l, model, ctl, mvar, idx, lg, precomputed=None):
        calls.append(idx)
        if idx == 1:
            raise RuntimeError('simulated parallel station failure')
        return orig_fmt_wl(prop_l, model, ctl, mvar, idx, lg, precomputed=precomputed)

    monkeypatch.setattr(gno, 'utils', _make_fake_utils_ns(chunk_size=1))
    monkeypatch.setattr(gno, 'parameter_validation', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'list_of_dir', lambda *a, **k: ['d'])
    monkeypatch.setattr(gno, 'list_of_files_func', lambda *a, **k: ['b1.nc', 'b2.nc'])
    monkeypatch.setattr(gno, 'intake_model', lambda fl, *a, **k: ds_by_file[fl[0]])
    monkeypatch.setattr(gno, 'get_datum_offset_func', lambda *a, **k: 0.0)
    monkeypatch.setattr(gno, 'report_datums', lambda *a, **k: None)
    monkeypatch.setattr(gno, 'format_waterlevel', _station1_fails)
    monkeypatch.setattr(
        gno,
        'get_parallel_config',
        lambda *a, **k: {
            'parallel_variables': False,
            'parallel_stations': True,
            'parallel_extract_slots': 1,
        },
    )

    gno.get_node_ofs(prop, logging.getLogger('par_stn_fail_test'))

    # Batch 2 was skipped after Batch 1's parallel station failure (only 2 station calls total)
    assert len(calls) == 2
    sig = cache_manifest.run_signature(
        prop, variable='water_level', extra={'whichcast': 'nowcast'}
    )
    prd0 = tmp_path / 'data' / 'model' / '1d_node' / '8443970_necofs_wl_0_nowcast_stations_model.prd'
    prd1 = tmp_path / 'data' / 'model' / '1d_node' / '8447930_necofs_wl_1_nowcast_stations_model.prd'
    assert not cache_manifest.artifact_is_fresh(str(prd0), sig)
    assert not cache_manifest.artifact_is_fresh(str(prd1), sig)
