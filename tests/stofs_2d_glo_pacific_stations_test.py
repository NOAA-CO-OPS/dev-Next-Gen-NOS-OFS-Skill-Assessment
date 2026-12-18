"""
Regression for issue #384: Pacific Island CO-OPS stations must reach the
STOFS-2D-Global station inventory.

The inventory filters CO-OPS stations twice: by the bounding box from
ofs_geometry (inventory_t_c_station) and by the buffered extent polygon
(get_inventory_datasets). When ofs_geometry returned the Americas land hole
of ofs_extents/stofs_2d_glo.shp, both filters used the wrong extent, so no
observations were retrieved for Guam, American Samoa and other Pacific
stations. This runs both filters on the shipped extent file, with only the
CO-OPS metadata request replaced.
"""
from __future__ import annotations

import importlib
import logging

import pytest

from ofs_skill.obs_retrieval.ofs_geometry import ofs_geometry
from ofs_skill.obs_retrieval.ofs_inventory_stations import (
    get_inventory_datasets,
)

# The package re-exports a function of the same name, which hides the module
# from a plain `from ... import`.
t_c_module = importlib.import_module(
    'ofs_skill.obs_retrieval.inventory_t_c_station')

_LOGGER = logging.getLogger('stofs_2d_glo_pacific_stations_test')

# Coordinates from the CO-OPS Metadata API (stations.json?type=waterlevels).
_PACIFIC_STATIONS = [
    ('1612340', 'Honolulu', 21.303333, -157.86453),
    ('1619910', 'Sand Island, Midway Islands', 28.211666, -177.36),
    ('1630000', 'Apra Harbor, Guam', 13.443389, 144.65636),
    ('1631428', 'Pago Bay, Guam', 13.428333, 144.79889),
    ('1770000', 'Pago Pago, American Samoa', -14.28, -170.69),
    ('1820000', 'Kwajalein, Marshall Islands', 8.731667, 167.73611),
    ('1890000', 'Wake Island, Pacific Ocean', 19.290556, 166.6175),
]


@pytest.fixture(name='stofs_2d_glo_geometry', scope='module')
def fixture_stofs_2d_glo_geometry():
    """Extent polygon and bounding box from the shipped shapefile."""
    return ofs_geometry('stofs_2d_glo', None, _LOGGER)


def test_pacific_stations_reach_the_inventory(monkeypatch,
                                              stofs_2d_glo_geometry):
    """All listed Pacific stations pass both inventory filters."""
    def fake_get_inventory(station_type, *_args):
        if station_type != 'waterlevels':
            return {'stations': []}
        return {'stations': [
            {'id': sid, 'name': name, 'lat': lat, 'lng': lng}
            for sid, name, lat, lng in _PACIFIC_STATIONS
        ]}

    monkeypatch.setattr(t_c_module, 'get_inventory', fake_get_inventory)

    geo = stofs_2d_glo_geometry
    t_c = t_c_module.inventory_t_c_station(*geo[-4:], _LOGGER)
    inventory = get_inventory_datasets(
        geo=geo, t_c=t_c, usgs=None, ndbc=None, chs=None, logger=_LOGGER)

    assert set(inventory['ID']) == {row[0] for row in _PACIFIC_STATIONS}
    assert inventory['has_wl'].all()
