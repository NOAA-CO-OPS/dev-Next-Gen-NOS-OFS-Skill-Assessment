"""
Regression for issue #404: STOFS-3D runs did not write the model filename key.

The loader recorded no file names for STOFS-3D, so get_node_ofs could not write
{ofs}_{whichcast}_filename_key.csv and the plots had no "Model cycle" hover
text. STOFS file names also have no date, so the date directory is recorded.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from ofs_skill.model_processing.intake_scisa import (
    _filename_from_path,
    intake_model,
    make_preprocess_with_filename,
)
from ofs_skill.visualization.plotting_functions import model_cycle_label

_LOGGER = logging.getLogger('stofs_filename_key_test')
_URL = 'https://noaa-nos-stofs3d-pds.s3.amazonaws.com/STOFS-3D-Pac'


@pytest.mark.parametrize('path, expected', [
    (f'{_URL}/stofs_3d_pac.20261216//stofs_3d_pac.t12z.points.cwl.nc',
     'stofs_3d_pac.20261216/stofs_3d_pac.t12z.points.cwl.nc'),
    (r'C:\data\stofs_2d_glo.20261216\stofs_2d_glo.t06z.points.cwl.nc',
     'stofs_2d_glo.20261216/stofs_2d_glo.t06z.points.cwl.nc'),
    ('simplecache::https://host/stofs_3d_atl.20261216/a.nc?versionId=1',
     'stofs_3d_atl.20261216/a.nc'),
    ('/custom/stofs_3d_pac.t12z.points.cwl.nc',
     'stofs_3d_pac.t12z.points.cwl.nc'),
    ('/data/cbofs/2026/12/cbofs.t00z.20261216.stations.nowcast.nc',
     'cbofs.t00z.20261216.stations.nowcast.nc'),
])
def test_filename_from_path(path, expected):
    """The date directory is kept for STOFS only."""
    assert _filename_from_path(path) == expected


@pytest.mark.parametrize('filename, expected', [
    ('stofs_3d_pac.20261216/stofs_3d_pac.t12z.points.cwl.nc',
     '12-16-2026 t12z'),
    ('stofs_3d_pac.t12z.points.cwl.nc', 't12z'),
    ('cbofs.t00z.20261216.stations.nowcast.nc', '12-16-2026 t00z'),
    (np.nan, ''),
])
def test_model_cycle_label(filename, expected):
    """Hover label for STOFS, other OFSs and time steps with no file."""
    assert model_cycle_label(filename) == expected


@pytest.mark.parametrize('ofs', [
    'stofs_2d_glo', 'stofs_3d_atl', 'stofs_3d_pac'])
def test_all_stofs_record_filename_per_time_step(ofs):
    """Paths are taken in open order when the dataset has no source."""
    paths = [f'/data/{ofs}.2026121{day}/{ofs}.t12z.points.nc'
             for day in (5, 6)]
    preprocess = make_preprocess_with_filename(
        paths, prop=SimpleNamespace(ofs=ofs))
    for path in paths:
        result = preprocess(xr.Dataset(coords={'time': np.arange(3)}))
        assert result['filename'].dims == ('time',)
        assert set(result['filename'].values) == {
            path.removeprefix('/data/')}


def _write(path, start, data_vars):
    """Write a small file with three hourly steps and three nodes."""
    path.parent.mkdir(exist_ok=True)
    times = pd.date_range(start, periods=3, freq='h')
    xr.Dataset(
        {name: (('time', 'node'), np.ones((3, 3))) for name in data_vars},
        coords={'time': times},
    ).to_netcdf(path)
    return str(path)


def test_fields_files_keep_each_files_own_date(tmp_path):
    """Fields files split by variable and by day combine to one name per step.

    The combine keeps only the first file's name if it is a scalar.
    """
    files = [
        _write(tmp_path / f'stofs_3d_pac.{day:%Y%m%d}'
               / f'stofs_3d_pac.t12z.fields.{var}_n001_012.nc', day, [var])
        for day in pd.to_datetime(['2026-12-15', '2026-12-16'])
        for var in ('out2d', 'temperature')
    ]
    prop = SimpleNamespace(
        ofs='stofs_3d_pac', model_source='schism', ofsfiletype='fields',
        whichcast='nowcast', config_file=None)
    model = intake_model(files, prop, _LOGGER)

    key = model[['time', 'filename']].to_dataframe()['filename']
    assert len(key) == 6
    dates = [name.split('/')[0].split('.')[1] for name in key]
    assert dates == ['20261215'] * 3 + ['20261216'] * 3
    assert {'out2d', 'temperature'} <= set(model.data_vars)
