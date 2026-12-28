"""Regression tests for ``_precompute_scalar_data`` 2-D variable handling.

Reproduces the bug where the FVCOM/ROMS stations-file batch precompute
called ``model[zeta][:, depth, station]`` (3-D indexing) on a variable
that's only ``(time, station)``, raising ``IndexError: too many indices
for array``. The fallback path was per-station Dask compute, which made
the WL stage run several hours on multi-month windows instead of seconds.

After the fix, ``_precompute_scalar_data`` dispatches based on
``model[var].ndim`` so 2-D zeta extracts in one batched compute.

Also covers ADCIRC (STOFS-2D-Global) stations files, which had no branch at
all and raised ``UnboundLocalError`` (issue #305).
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from ofs_skill.model_processing.get_node_ofs import (
    _precompute_scalar_data,
    _precompute_stations_data,
    format_waterlevel,
)


def _logger():
    return logging.getLogger('precompute_scalar_2d_test')


def _hour_times(n_time):
    start = np.datetime64('2026-02-16')
    return start + np.arange(n_time) * np.timedelta64(1, 'h')


def _make_fvcom_dataset(n_time=24, n_siglay=10, n_station=8):
    """FVCOM-like stations dataset with 2-D zeta + 3-D temp."""
    rng = np.random.default_rng(0)
    return xr.Dataset(
        {
            'zeta': (
                ('time', 'station'),
                rng.standard_normal((n_time, n_station)),
            ),
            'temp': (
                ('time', 'siglay', 'station'),
                rng.standard_normal((n_time, n_siglay, n_station)),
            ),
        },
        coords={
            'time': _hour_times(n_time),
        },
    )


def _ctlfile(n_station, depth_idx=0):
    """Mimic ``ofs_ctlfile`` tuple shape used by precompute helpers."""
    lines = []
    nodes = list(range(n_station))
    depths = [depth_idx] * n_station
    shifts = [0.0] * n_station
    ids = [f's{i}' for i in range(n_station)]
    return (lines, nodes, depths, shifts, ids)


def _fvcom_props():
    return SimpleNamespace(
        model_source='fvcom',
        ofs='necofs',
        ofsfiletype='stations',
        whichcast='nowcast',
    )


def test_precompute_zeta_2d_batches_successfully():
    """FVCOM 2-D zeta should batch without "too many indices"."""
    n_station = 6
    ds = _make_fvcom_dataset(n_station=n_station)
    ofs_ctl = _ctlfile(n_station)

    result = _precompute_scalar_data(
        _fvcom_props(), ds, ofs_ctl, 'zeta', _logger())

    arr = result['scalar_data']
    assert arr.shape == (ds.sizes['time'], n_station)
    # Spot-check: stacked output matches direct per-station selection.
    for i in range(n_station):
        np.testing.assert_array_equal(arr[:, i], ds['zeta'][:, i].values)


def test_precompute_temp_3d_still_works():
    """3-D temp path must continue to use depth indexing after the fix."""
    n_station = 6
    depth_idx = 3
    ds = _make_fvcom_dataset(n_station=n_station)
    ofs_ctl = _ctlfile(n_station, depth_idx=depth_idx)

    result = _precompute_scalar_data(
        _fvcom_props(), ds, ofs_ctl, 'temp', _logger())

    arr = result['scalar_data']
    assert arr.shape == (ds.sizes['time'], n_station)
    for i in range(n_station):
        np.testing.assert_array_equal(
            arr[:, i], ds['temp'][:, depth_idx, i].values)


def test_precompute_zeta_2d_roms_path():
    """ROMS stations zeta is also 2-D; same fix applies on idx_first branch."""
    n_time, n_station = 12, 5
    rng = np.random.default_rng(1)
    ds = xr.Dataset(
        {
            'zeta': (
                ('ocean_time', 'station'),
                rng.standard_normal((n_time, n_station)),
            ),
        },
        coords={'ocean_time': _hour_times(n_time)},
    )
    prop = SimpleNamespace(
        model_source='roms',
        ofs='cbofs',
        ofsfiletype='stations',
        whichcast='nowcast',
    )
    ofs_ctl = _ctlfile(n_station)

    result = _precompute_scalar_data(prop, ds, ofs_ctl, 'zeta', _logger())

    arr = result['scalar_data']
    assert arr.shape == (n_time, n_station)
    for i in range(n_station):
        np.testing.assert_array_equal(arr[:, i], ds['zeta'][:, i].values)


def _adcirc_props():
    return SimpleNamespace(
        model_source='adcirc',
        ofs='stofs_2d_glo',
        ofsfiletype='stations',
        whichcast='nowcast',
        datum='MSL',
        start_date_full='2026-02-16T00:00:00Z',
        end_date_full='2026-02-17T00:00:00Z',
    )


def _make_adcirc_dataset(n_time=24, n_station=8):
    """STOFS-2D-Global-like stations dataset: lazy, zeta only."""
    rng = np.random.default_rng(2)
    return xr.Dataset(
        {
            'zeta': (
                ('time', 'station'),
                rng.standard_normal((n_time, n_station)),
            ),
        },
        coords={'time': _hour_times(n_time)},
    ).chunk({'time': 10})


# Out of order and non-contiguous, so a mix-up between station position and
# model index gives wrong values.
_ADCIRC_CTL: tuple = ([], [6, 1, 4], [0, 0, 0], [0.0, 0.0, 0.0], ['a', 'b', 'c'])


def test_precompute_zeta_adcirc_stations():
    """ADCIRC stations zeta batches and picks the requested stations."""
    ds = _make_adcirc_dataset()

    result = _precompute_scalar_data(
        _adcirc_props(), ds, _ADCIRC_CTL, 'zeta', _logger())

    np.testing.assert_array_equal(
        result['scalar_data'], ds['zeta'].values[:, _ADCIRC_CTL[1]])


def test_adcirc_batch_matches_per_station_water_level():
    """The formatted series is the same with and without the batch."""
    ds = _make_adcirc_dataset()
    prop = _adcirc_props()
    precomputed = _precompute_stations_data(
        prop, ds, _ADCIRC_CTL, 'zeta', _logger())

    for i in range(len(_ADCIRC_CTL[1])):
        batched = format_waterlevel(
            prop, ds, _ADCIRC_CTL, 'zeta', i, _logger(), precomputed)
        sequential = format_waterlevel(
            prop, ds, _ADCIRC_CTL, 'zeta', i, _logger())
        assert batched[0]
        assert batched == sequential


@pytest.mark.parametrize('model_source, model_var', [
    ('adcirc', 'temp'),
    ('adcirc', 'salinity'),
    ('unknown', 'zeta'),
])
def test_no_batch_layout_returns_none(model_source, model_var):
    """Unsupported combinations fall back instead of raising."""
    prop = _adcirc_props()
    prop.model_source = model_source

    assert _precompute_scalar_data(
        prop, _make_adcirc_dataset(), _ADCIRC_CTL, model_var, _logger()) is None
