import io
import logging
from urllib.error import HTTPError

import pytest

from bin.obs_retrieval import get_icecover_observations as obs_mod


class _FakeResponse(io.BytesIO):
    """Minimal context-manager mock for urllib.request.urlopen."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


def _http_403(url):
    return HTTPError(url=url, code=403, msg='Forbidden', hdrs=None, fp=None)


THREDDS_URLS = [
    'https://thredds.example.gov/2026/02/2026_032_glsea_ice.nc',
    'https://thredds.example.gov/2026/02/2026_033_glsea_ice.nc',
]
ERDDAP_URLS = [
    'https://apps.glerl.noaa.gov/erddap/files/GL_Ice_Concentration_GCS/2026/02/2026_032_glsea_ice.nc',
    'https://apps.glerl.noaa.gov/erddap/files/GL_Ice_Concentration_GCS/2026/02/2026_033_glsea_ice.nc',
]


def test_download_file_sets_user_agent_and_writes_atomically(tmp_path, monkeypatch):
    seen_requests = []

    def fake_urlopen(req, timeout=60):
        seen_requests.append((req, timeout))
        return _FakeResponse(b'netcdf-bytes')

    monkeypatch.setattr(obs_mod.urllib.request, 'urlopen', fake_urlopen)

    dest = tmp_path / '2026_032_glsea_ice.nc'
    obs_mod._download_file(ERDDAP_URLS[0], str(dest))

    assert dest.read_bytes() == b'netcdf-bytes'
    assert not (tmp_path / '2026_032_glsea_ice.nc.part').exists()

    req, _ = seen_requests[0]
    user_agent = req.get_header('User-agent')
    assert user_agent is not None
    assert not user_agent.startswith('Python-urllib')


def test_download_file_cleans_up_part_file_on_403(tmp_path, monkeypatch):
    def fake_urlopen(req, timeout=60):
        raise _http_403(req.full_url)

    monkeypatch.setattr(obs_mod.urllib.request, 'urlopen', fake_urlopen)

    dest = tmp_path / '2026_032_glsea_ice.nc'
    with pytest.raises(HTTPError) as exc_info:
        obs_mod._download_file(ERDDAP_URLS[0], str(dest))

    assert exc_info.value.code == 403
    assert not dest.exists()
    assert not (tmp_path / '2026_032_glsea_ice.nc.part').exists()


def test_get_sat_uses_thredds_when_available(tmp_path, monkeypatch):
    requested_urls = []

    def fake_urlopen(req, timeout=60):
        requested_urls.append(req.full_url)
        return _FakeResponse(b'thredds-data')

    monkeypatch.setattr(obs_mod.urllib.request, 'urlopen', fake_urlopen)
    logger = logging.getLogger('test_glsea_thredds')

    files = obs_mod.get_sat(THREDDS_URLS, ERDDAP_URLS, str(tmp_path), logger)

    assert len(files) == 2
    assert requested_urls == THREDDS_URLS
    assert all((tmp_path / name).read_bytes() == b'thredds-data' for name in (
        '2026_032_glsea_ice.nc',
        '2026_033_glsea_ice.nc',
    ))


def test_get_sat_falls_back_to_erddap_on_thredds_403(tmp_path, monkeypatch, caplog):
    requested_urls = []

    def fake_urlopen(req, timeout=60):
        requested_urls.append(req.full_url)
        if 'thredds.example.gov' in req.full_url:
            raise _http_403(req.full_url)
        return _FakeResponse(b'erddap-data')

    monkeypatch.setattr(obs_mod.urllib.request, 'urlopen', fake_urlopen)
    logger = logging.getLogger('test_glsea_fallback')

    with caplog.at_level(logging.WARNING, logger='test_glsea_fallback'):
        files = obs_mod.get_sat(THREDDS_URLS, ERDDAP_URLS, str(tmp_path), logger)

    assert len(files) == 2
    assert requested_urls == [THREDDS_URLS[0], *ERDDAP_URLS]
    assert 'Switching to ERDDAP' in caplog.text
    assert '403' in caplog.text


def test_get_sat_skips_already_downloaded_files(tmp_path, monkeypatch):
    existing = tmp_path / '2026_032_glsea_ice.nc'
    existing.write_bytes(b'cached-data')

    requested_urls = []

    def fake_urlopen(req, timeout=60):
        requested_urls.append(req.full_url)
        return _FakeResponse(b'fresh-data')

    monkeypatch.setattr(obs_mod.urllib.request, 'urlopen', fake_urlopen)
    logger = logging.getLogger('test_glsea_cached')

    files = obs_mod.get_sat(THREDDS_URLS, ERDDAP_URLS, str(tmp_path), logger)

    assert len(files) == 2
    assert requested_urls == [THREDDS_URLS[1]]
    assert existing.read_bytes() == b'cached-data'
    assert (tmp_path / '2026_033_glsea_ice.nc').read_bytes() == b'fresh-data'


def test_get_sat_exits_when_both_sources_return_403(tmp_path, monkeypatch, caplog):
    def fake_urlopen(req, timeout=60):
        raise _http_403(req.full_url)

    monkeypatch.setattr(obs_mod.urllib.request, 'urlopen', fake_urlopen)
    logger = logging.getLogger('test_glsea_both_fail')

    with caplog.at_level(logging.ERROR, logger='test_glsea_both_fail'):
        with pytest.raises(SystemExit) as exc_info:
            obs_mod.get_sat(THREDDS_URLS, ERDDAP_URLS, str(tmp_path), logger)

    assert exc_info.value.code == -1
    assert 'HTTP Error 403: Forbidden' in caplog.text
    assert ERDDAP_URLS[0] in caplog.text