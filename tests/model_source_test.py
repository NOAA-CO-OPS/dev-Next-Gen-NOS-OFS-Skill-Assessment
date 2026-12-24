"""Tests for get_model_source() OFS id matching.

The ADCIRC branch once tested ``ofs in ('stofs_2d_glo')``: without a
trailing comma that is a substring test on a string, so any fragment of
the id (including the empty string) was reported as ADCIRC instead of
being rejected.
"""

from __future__ import annotations

import pytest

from ofs_skill.model_processing.model_source import get_model_source, model_source


@pytest.mark.parametrize('fragment', ['stofs', 'glo', '2d', ''])
def test_fragments_of_stofs_2d_glo_are_rejected(fragment):
    with pytest.raises(ValueError, match='Unknown OFS identifier'):
        get_model_source(fragment)


@pytest.mark.parametrize('fragment', ['stofs', 'glo', '2d', ''])
def test_legacy_name_rejects_fragments_too(fragment):
    with pytest.raises(ValueError, match='Unknown OFS identifier'):
        model_source(fragment)


@pytest.mark.parametrize('ofs', ['stofs_2d_glo', 'STOFS_2D_GLO'])
def test_stofs_2d_glo_is_adcirc(ofs):
    assert get_model_source(ofs) == 'adcirc'
