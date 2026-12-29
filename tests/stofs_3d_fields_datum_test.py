"""Datum offsets for STOFS-3D fields files (issue #403).

``coastalmodeling_vdatum`` names mean sea level ``lmsl``. The fields branch
of ``get_datum_offset`` passed the requested datum through unchanged, so an
MSL run asked for ``msl``, the conversion was rejected, and the model water
level was left in its native datum.

The native datum differs between the two models: STOFS-3D-Atl fields files
are referenced to xGEOID20B and STOFS-3D-Pac fields files to LMSL (the
``long_name`` of ``elevation`` in the out2d files).
"""

import importlib
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

# The package re-exports a function named ``get_datum_offset`` that shadows
# the submodule, so load the module itself.
gdo = importlib.import_module(
    'ofs_skill.model_processing.get_datum_offset')

_LOGGER = logging.getLogger('stofs_3d_fields_datum_test')
_SHIFT = 0.42


def _prop(ofs, datum):
    return SimpleNamespace(
        ofs=ofs, datum=datum, ofsfiletype='fields', model_source='schism')


def _model():
    return xr.Dataset({
        'SCHISM_hgrid_node_x': ('nSCHISM_hgrid_node', [-74.0, 237.5]),
        'SCHISM_hgrid_node_y': ('nSCHISM_hgrid_node', [40.7, 37.8]),
    })


@pytest.fixture
def convert_calls(monkeypatch):
    """Replace the VDatum call; keep the real check on datum names."""
    calls = []

    def fake_convert(vd_from, vd_to, lat, lon, z, **_kwargs):
        if not {vd_from, vd_to} <= gdo.vdatum_resilient.SUPPORTED_DATUMS:
            raise ValueError(f'Unsupported: {vd_from!r}->{vd_to!r}')
        calls.append((vd_from, vd_to))
        return lat, lon, z + _SHIFT

    monkeypatch.setattr(gdo.vdatum_resilient, 'convert', fake_convert)
    return calls


@pytest.mark.parametrize('datum', ['MSL', 'msl'])
def test_atl_fields_msl_is_converted_to_lmsl(convert_calls, datum):
    """STOFS-3D-Atl: MSL is requested from VDatum as lmsl."""
    offset = gdo.get_datum_offset(
        _prop('stofs_3d_atl', datum), 0, _model(), '8518750', _LOGGER)
    assert convert_calls == [('xgeoid20b', 'lmsl')]
    assert offset == pytest.approx(_SHIFT)


def test_pac_fields_msl_needs_no_conversion(convert_calls):
    """STOFS-3D-Pac: the fields files are already in LMSL."""
    offset = gdo.get_datum_offset(
        _prop('stofs_3d_pac', 'MSL'), 1, _model(), '9414290', _LOGGER)
    assert not convert_calls
    assert offset == 0


@pytest.mark.parametrize('ofs, datum, expected', [
    ('stofs_3d_atl', 'MLLW', ('xgeoid20b', 'mllw')),
    ('stofs_3d_atl', 'NAVD88', ('xgeoid20b', 'navd88')),
    ('stofs_3d_pac', 'MLLW', ('lmsl', 'mllw')),
    ('stofs_3d_pac', 'NAVD88', ('lmsl', 'navd88')),
    ('stofs_3d_pac', 'XGEOID20B', ('lmsl', 'xgeoid20b')),
])
def test_fields_native_datum(convert_calls, ofs, datum, expected):
    """Other datums are converted from each model's own native datum."""
    offset = gdo.get_datum_offset(
        _prop(ofs, datum), 0, _model(), 'station', _LOGGER)
    assert convert_calls == [expected]
    assert offset == pytest.approx(_SHIFT)


def test_atl_fields_xgeoid20b_needs_no_conversion(convert_calls):
    """STOFS-3D-Atl: the fields files are already in xGEOID20B."""
    offset = gdo.get_datum_offset(
        _prop('stofs_3d_atl', 'XGEOID20B'), 0, _model(), '8518750', _LOGGER)
    assert not convert_calls
    assert offset == 0


def test_point_outside_datum_grid_is_flagged(monkeypatch):
    """An infinite result (outside the grid) still returns the error code."""
    monkeypatch.setattr(
        gdo.vdatum_resilient, 'convert',
        lambda _from, _to, lat, lon, z, **_kwargs: (lat, lon, np.inf))
    assert gdo.get_datum_offset(
        _prop('stofs_3d_atl', 'MSL'), 0, _model(), 'station', _LOGGER) == -9999
