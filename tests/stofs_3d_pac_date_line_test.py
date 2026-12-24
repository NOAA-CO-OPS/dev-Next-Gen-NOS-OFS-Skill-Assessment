"""
Regression for issue #369: station selection for an extent that crosses the
date line.

ofs_extents/stofs_3d_pac.shp is in 0..360 longitude and spans 93.1E to 70.3W.
ofs_geometry converted it to -180..180 one vertex at a time, which folded the
polygon: stations across the continental US passed the boundary filter, and
Hawaii and the Pacific Islands did not.
"""
from __future__ import annotations

import importlib
import io
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import Polygon

from ofs_skill.model_processing.indexing import (
    index_nearest_depth,
    index_nearest_node,
)
from ofs_skill.model_processing.station_distance import wrap_longitude
from ofs_skill.model_processing.write_ofs_ctlfile import write_ofs_ctlfile
from ofs_skill.obs_retrieval.ofs_geometry import (
    ofs_geometry,
    split_longitude_bounds,
    stations_within_extent,
    to_extent_longitudes,
)
from ofs_skill.obs_retrieval.ofs_inventory_stations import (
    get_inventory_datasets,
)
from tests.helpers.adcirc_minimal import write_adcirc_config
from tests.helpers.fvcom_minimal import write_obs_station_ctl


def _module(name, package='obs_retrieval'):
    """Import a module hidden by a package re-export of the same name."""
    return importlib.import_module(f'ofs_skill.{package}.{name}')


t_c_module = _module('inventory_t_c_station')
ndbc_module = _module('inventory_ndbc_station')
usgs_module = _module('inventory_usgs_station')
chs_module = _module('inventory_chs_station')
datum_module = _module('get_datum_offset', 'model_processing')

_LOGGER = logging.getLogger('stofs_3d_pac_date_line_test')

# Box from 170E to 160W, 10S to 30N, in 0..360.
_BOX = [(170.0, -10.0), (200.0, -10.0), (200.0, 30.0), (170.0, 30.0),
        (170.0, -10.0)]
_BOX_BOUNDS = (-10.0, 30.0, 170.0, 200.0)

# (id, lat, lon): on each side of the date line, then outside the box.
_WEST = ('west', 10.0, 175.0)
_EAST = ('east', 10.0, -165.0)
_OUTSIDE = ('outside', 10.0, -80.0)
_STATIONS = [_WEST, _EAST, _OUTSIDE]

# Approximate station positions (lon, lat).
_IN_DOMAIN = {
    'Honolulu': (-157.865, 21.303),
    'Midway': (-177.360, 28.212),
    'Apra Harbor, Guam': (144.656, 13.443),
    'Pago Pago': (-170.690, -14.280),
    'Kwajalein': (167.736, 8.732),
    'Wake Island': (166.618, 19.291),
    'Adak': (-176.632, 51.863),
    'San Francisco': (-122.466, 37.806),
}
_OUT_OF_DOMAIN = {
    'The Battery': (-74.014, 40.701),
    'Key West': (-81.808, 24.551),
    'Galveston': (-94.793, 29.285),
    'NDBC 41004': (-79.099, 32.502),
    'NDBC 41010': (-78.478, 28.860),
    'NDBC 42001': (-89.638, 25.922),
    'NDBC 42002': (-93.780, 25.950),
}


@pytest.fixture(name='pac_geometry', scope='module')
def fixture_pac_geometry():
    """Extent polygon and bounds from the shipped shapefile."""
    return ofs_geometry('stofs_3d_pac', None, _LOGGER)


def test_shipped_extent_is_not_folded(pac_geometry):
    """The polygon stays valid, in 0..360, with bounds that cross 180."""
    mask, _, _, lon_1, lon_2 = pac_geometry
    assert Polygon(mask).is_valid
    assert lon_1 == pytest.approx(93.11, abs=0.01)
    assert lon_2 == pytest.approx(289.67, abs=0.01)


@pytest.mark.parametrize('name', [*_IN_DOMAIN, *_OUT_OF_DOMAIN])
def test_shipped_extent_selects_pacific_stations(pac_geometry, name):
    """Pacific stations pass; Atlantic and Gulf stations do not."""
    lon, lat = {**_IN_DOMAIN, **_OUT_OF_DOMAIN}[name]
    inside = stations_within_extent([lon], [lat], pac_geometry[0])
    assert bool(inside[0]) is (name in _IN_DOMAIN)


def test_bounds_split_only_when_crossing_the_date_line():
    """Two ranges across 180, otherwise the input bounds."""
    assert split_longitude_bounds(170.0, 200.0) == [
        (170.0, 180.0), (-180.0, -160.0)]
    assert split_longitude_bounds(-98.0, -53.0) == [(-98.0, -53.0)]
    assert split_longitude_bounds(-180.0, 180.0) == [(-180.0, 180.0)]


def test_longitudes_converted_only_for_a_crossing_extent():
    """Longitudes are unchanged for a -180..180 extent."""
    lons = [-165.0, 175.0]
    assert list(to_extent_longitudes(lons, 200.0)) == [195.0, 175.0]
    assert list(to_extent_longitudes(lons, 180.0)) == lons


def test_boundary_filter_keeps_both_sides_and_original_longitudes():
    """The final filter keeps both sides; X stays in -180..180."""
    frame = pd.DataFrame(_STATIONS, columns=['ID', 'Y', 'X'])
    frame['Source'] = 'CO-OPS'
    frame['Name'] = frame['ID']
    result = get_inventory_datasets(
        (_BOX, *_BOX_BOUNDS), frame, None, None, None, _LOGGER)
    assert dict(zip(result['ID'], result['X'])) == {
        'west': 175.0, 'east': -165.0}


def test_coops_inventory_covers_both_sides(monkeypatch):
    """CO-OPS bounding box test across the date line."""
    monkeypatch.setattr(t_c_module, 'get_inventory', lambda *_a: {
        'stations': [{'id': sid, 'name': sid, 'lat': lat, 'lng': lon}
                     for sid, lat, lon in _STATIONS]})
    result = t_c_module.inventory_t_c_station(*_BOX_BOUNDS, _LOGGER)
    assert dict(zip(result['ID'], result['X'])) == {
        'west': 175.0, 'east': -165.0}


def test_ndbc_inventory_covers_both_sides(monkeypatch):
    """NDBC bounding box test across the date line."""
    xml = '<stations>' + ''.join(
        f'<station id="{sid}" lat="{lat}" lon="{lon}" name="{sid}" met="y"/>'
        for sid, lat, lon in _STATIONS) + '</stations>'
    monkeypatch.setattr(ndbc_module.urllib.request, 'urlopen',
                        lambda _url: io.BytesIO(xml.encode()))
    result = ndbc_module.inventory_ndbc_station(*_BOX_BOUNDS, _LOGGER)
    assert dict(zip(result['ID'], result['X'])) == {
        'west': 175.0, 'east': -165.0}


def test_chs_request_split_at_the_date_line(monkeypatch):
    """CHS gets one request per side, and the results are combined."""
    calls = []

    def fake_get(lon_min, lon_max, lat_min, lat_max):
        calls.append((lon_min, lon_max, lat_min, lat_max))
        rows = [row for row in _STATIONS if lon_min < row[2] < lon_max]
        return pd.DataFrame([{
            'code': sid, 'latitude': lat, 'longitude': lon,
            'officialName': sid, 'operating': True,
            'timeSeries': [{'code': 'wlo'}],
        } for sid, lat, lon in rows])

    monkeypatch.setattr(chs_module, 'get_chs_stations', fake_get)
    result = chs_module.inventory_chs_station(*_BOX_BOUNDS, _LOGGER)
    assert calls == [(170.0, 180.0, -10.0, 30.0),
                     (-180.0, -160.0, -10.0, 30.0)]
    assert list(result['ID']) == ['west', 'east']
    assert result['has_wl'].all()


def _fake_usgs(monkeypatch, stations):
    """Replace the USGS requests; return the recorded boxes and checks."""
    boxes, checked = [], []

    def fake_get(bbox):
        boxes.append(bbox)
        rows = [row for row in stations if bbox[0] < row[2] < bbox[2]]
        return pd.DataFrame([{
            'site_no': sid, 'station_nm': sid, 'site_type_code': 'OC',
            'dec_lat_va': lat, 'dec_long_va': lon,
        } for sid, lat, lon in rows])

    def fake_availability(site_nos):
        checked.extend(site_nos)
        return pd.DataFrame({
            'site_no': site_nos, 'has_water_level': True,
            'has_temperature': False, 'has_salinity': False,
            'has_currents': False})

    monkeypatch.setattr(usgs_module, 'get_usgs_stations', fake_get)
    monkeypatch.setattr(usgs_module, 'get_station_parameter_availability',
                        fake_availability)
    monkeypatch.setenv('API_USGS_PAT', 'test')
    return boxes, checked


def test_usgs_request_split_at_the_date_line(monkeypatch):
    """USGS gets one request per side, and the results are combined."""
    boxes, _ = _fake_usgs(monkeypatch, _STATIONS)
    result = usgs_module.inventory_usgs_station(
        _BOX_BOUNDS, '20260101', '20260102', _LOGGER)
    assert boxes == [[170.0, -10.0, 180.0, 30.0],
                     [-180.0, -10.0, -160.0, 30.0]]
    assert list(result['ID']) == ['west', 'east']


def test_usgs_sites_outside_the_polygon_are_not_checked(monkeypatch):
    """No availability request for sites in the box but not the polygon."""
    triangle = [(170.0, -10.0), (200.0, -10.0), (200.0, 30.0),
                (170.0, -10.0)]
    in_box_only = ('in_box_only', 25.0, 172.0)
    _, checked = _fake_usgs(monkeypatch, [_EAST, in_box_only])
    result = usgs_module.inventory_usgs_station(
        _BOX_BOUNDS, '20260101', '20260102', _LOGGER, ofs_mask=triangle)
    assert checked == ['east']
    assert list(result['ID']) == ['east']


def test_unmatched_station_gets_nan_not_the_last_node():
    """Fields runs: no nearby node gives NaN, aligned with the depths."""
    z = np.array([[-10.0, -5.0, 0.0]] * 2)
    model = xr.Dataset({
        'SCHISM_hgrid_node_x': ('node', [195.0, 175.0]),
        'SCHISM_hgrid_node_y': ('node', [10.0, 10.0]),
        'temperature': (('time', 'node', 'layer'), np.ones((1, 2, 3))),
        'zCoordinates': (('time', 'node', 'layer'), z[None]),
    })
    rows = [[str(lat), str(lon), '0.0', '5.0', '0.0']
            for _, lat, lon in (_EAST, _OUTSIDE, _WEST)]
    nodes = index_nearest_node(
        rows, model, 'schism', 'temp', 'stofs_3d_pac', _LOGGER)
    np.testing.assert_array_equal(nodes, [0, np.nan, 1])

    layers, depths = index_nearest_depth(
        SimpleNamespace(ofsfiletype='fields', ofs='stofs_3d_pac'),
        nodes, model, rows, 'schism', 'temp', 'stofs_3d_pac', _LOGGER)
    assert len(nodes) == 3
    np.testing.assert_array_equal(layers, [1, np.nan, 1])
    np.testing.assert_array_equal(depths, [5.0, np.nan, 5.0])


@pytest.mark.parametrize('lon, expected', [
    (144.656, 144.656),     # Guam: subtracting 360 gave -215.344
    (202.135, -157.865),
    (-157.865, -157.865),
])
def test_wrap_longitude(lon, expected):
    """Model station longitudes wrap to -180..180 on both sides."""
    assert wrap_longitude(lon) == pytest.approx(expected)


def _stations_model():
    """Two-station STOFS-3D-Pac points file: Guam and Honolulu, in 0..360."""
    return xr.Dataset({
        'station_name': ('station', ['1630000 Guam', '1612340 Honolulu']),
        'x': ('station', [144.656, 202.135]),
        'y': ('station', [13.443, 21.303]),
    })


def _write_model_ctl(tmp_path, model, stations, filetype, filename):
    """Run write_ofs_ctlfile for water level and return the ctl rows."""
    control_dir = tmp_path / 'control_files'
    control_dir.mkdir()
    write_obs_station_ctl(control_dir, 'stofs_3d_pac', 'wl', stations)
    write_ofs_ctlfile(SimpleNamespace(
        config_file=str(write_adcirc_config(tmp_path, max_dist_km=4.0)),
        ofs='stofs_3d_pac', var_list=['water_level'], ofsfiletype=filetype,
        user_input_location=False, model_source='schism',
        control_files_path=str(control_dir), datum='MSL',
        whichcast='nowcast', start_date_full='2026-10-20T00:00:00Z',
        end_date_full='2026-10-20T05:00:00Z', ctl_flag=1,
    ), model, _LOGGER)
    lines = (control_dir / filename).read_text().splitlines()
    return [line.split() for line in lines[1:] if line.strip()]


@pytest.mark.integration
def test_stations_ctl_longitudes_on_both_sides(tmp_path):
    """Stations runs: the model ctl file has Guam at 144.656, not -215.344."""
    rows = _write_model_ctl(
        tmp_path, _stations_model(),
        [('1630000', 13.443, 144.656, 0.0), ('1612340', 21.303, -157.865, 0.0)],
        'stations', 'stofs_3d_pac_wl_model_station.ctl')
    assert [(row[4], float(row[3])) for row in rows] == [
        ('1630000', 144.656), ('1612340', -157.865)]


@pytest.mark.integration
def test_fields_ctl_leaves_out_unmatched_station(tmp_path):
    """Fields runs: an unmatched station is not written to the ctl file."""
    model = xr.Dataset({
        'SCHISM_hgrid_node_x': ('nSCHISM_hgrid_node', [195.0, 175.0]),
        'SCHISM_hgrid_node_y': ('nSCHISM_hgrid_node', [10.0, 10.0]),
        'elevation': (('time', 'nSCHISM_hgrid_node'), np.ones((1, 2))),
        'zCoordinates': (('time', 'nSCHISM_hgrid_node', 'layer'),
                         np.full((1, 2, 3), -1.0)),
    })
    rows = _write_model_ctl(
        tmp_path, model,
        [('9000001', 10.0, -165.0, 0.0), ('9000002', 10.0, -80.0, 0.0)],
        'fields', 'stofs_3d_pac_wl_model.ctl')
    assert [(row[0], row[4]) for row in rows] == [('0', '9000001')]


@pytest.mark.parametrize('node, expected', [(0, 144.656), (1, -157.865)])
def test_datum_conversion_longitude_on_both_sides(monkeypatch, node, expected):
    """Stations runs: vdatum is called with a -180..180 longitude."""
    lons = []

    def fake_convert(_from, _to, lat, lon, z, **_kwargs):
        lons.append(lon)
        return lat, lon, z

    monkeypatch.setattr(datum_module.vdatum_resilient, 'convert', fake_convert)
    prop = SimpleNamespace(
        ofs='stofs_3d_pac', ofsfiletype='stations', model_source='schism',
        datum='MLLW')
    datum_module.get_datum_offset(
        prop, node, _stations_model(), 'station', _LOGGER)
    assert lons == [pytest.approx(expected)]
