"""Tests for the model configuration change catalog and check.

``conf/model_config_changes.csv`` lists the changes after which an OFS's
output is no longer comparable with output from before them. These tests
cover loading a valid catalog, every validation the loader performs (each
failure must name the line it found), path resolution, the shipped
catalog, and the preflight check: its window, matching rule, suggested
windows and outcomes.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from ofs_skill import model_processing
from ofs_skill.model_processing import model_config_changes as mcc
from ofs_skill.model_processing.get_fcst_cycle import nowcast_period_hours
from ofs_skill.model_processing.model_config_changes import (
    CATALOG_FILENAME,
    CHANGE_TYPES,
    ConfigChange,
    ModelConfigCatalogError,
    catalog_path,
    check_window_start,
    find_config_changes_in_window,
    load_model_config_changes,
    suggest_passing_windows,
    validate_assessment_window,
)
from ofs_skill.obs_retrieval.utils import get_project_root

HEADER = 'ofs,first_cycle_utc,change_type,model_version,description,source,date_source'

ROW_CBOFS_MESH = (
    'cbofs,2024-03-05T06:00:00Z,mesh,v3.6.0,New 3D mesh,'
    'https://example.gov/notice-1,Production log'
)
ROW_CBOFS_DATUM = (
    'cbofs,2025-01-14T12:00:00Z,datum,,Water level datum moved to MLLW,'
    'https://example.gov/notice-2,Operator email'
)
ROW_CBOFS_FORCING = (
    'cbofs,2025-01-14T12:00:00Z,forcing,,New atmospheric forcing,'
    'https://example.gov/notice-2,Operator email'
)
ROW_STOFS = (
    'stofs_2d_glo,2023-11-01T00:00:00Z,format,v2.1.0,'
    '"Station file layout changed, adds bias-corrected output",'
    'https://example.gov/notice-3,NODD bucket listing'
)


def _write(tmp_path, *lines, header=HEADER, name='catalog.csv'):
    """Write a catalog with *header* and *lines*; return its path."""
    path = tmp_path / name
    text = '\n'.join(([header] if header is not None else []) + list(lines))
    path.write_text(text + '\n' if text else '', encoding='utf-8')
    return path


def _row(**overrides):
    """A valid dbofs row, with any column replaced by *overrides*."""
    values = {
        'ofs': 'dbofs',
        'first_cycle_utc': '2026-01-01T00:00:00Z',
        'change_type': 'mesh',
        'model_version': 'v1.0.0',
        'description': 'Desc',
        'source': 'https://example.gov/notice',
        'date_source': 'Production log',
    }
    values.update(overrides)
    return ','.join(values[column] for column in HEADER.split(','))


# ---------------------------------------------------------------------------
# Valid catalogs
# ---------------------------------------------------------------------------

def test_valid_multi_row_file(tmp_path):
    path = _write(tmp_path, ROW_CBOFS_MESH, ROW_CBOFS_DATUM, ROW_CBOFS_FORCING, ROW_STOFS)

    changes = load_model_config_changes(path)

    assert changes == [
        ConfigChange(
            ofs='cbofs',
            first_cycle_utc=datetime(2024, 3, 5, 6, tzinfo=UTC),
            change_type='mesh',
            model_version='v3.6.0',
            description='New 3D mesh',
            source='https://example.gov/notice-1',
            date_source='Production log',
        ),
        ConfigChange(
            ofs='cbofs',
            first_cycle_utc=datetime(2025, 1, 14, 12, tzinfo=UTC),
            change_type='datum',
            model_version='',
            description='Water level datum moved to MLLW',
            source='https://example.gov/notice-2',
            date_source='Operator email',
        ),
        ConfigChange(
            ofs='cbofs',
            first_cycle_utc=datetime(2025, 1, 14, 12, tzinfo=UTC),
            change_type='forcing',
            model_version='',
            description='New atmospheric forcing',
            source='https://example.gov/notice-2',
            date_source='Operator email',
        ),
        ConfigChange(
            ofs='stofs_2d_glo',
            first_cycle_utc=datetime(2023, 11, 1, tzinfo=UTC),
            change_type='format',
            model_version='v2.1.0',
            description='Station file layout changed, adds bias-corrected output',
            source='https://example.gov/notice-3',
            date_source='NODD bucket listing',
        ),
    ]
    for change in changes:
        assert change.first_cycle_utc.utcoffset().total_seconds() == 0


def test_header_only_file_returns_empty_list(tmp_path):
    assert load_model_config_changes(_write(tmp_path)) == []


def test_header_without_trailing_newline(tmp_path):
    path = tmp_path / 'catalog.csv'
    path.write_text(HEADER, encoding='utf-8')
    assert load_model_config_changes(path) == []


def test_crlf_line_endings_and_byte_order_mark(tmp_path):
    """A catalog saved from a spreadsheet tool on Windows still loads."""
    path = tmp_path / 'catalog.csv'
    path.write_bytes(
        b'\xef\xbb\xbf' + f'{HEADER}\r\n{ROW_CBOFS_MESH}\r\n'.encode())

    changes = load_model_config_changes(path)

    assert [c.change_type for c in changes] == ['mesh']


def test_blank_lines_are_skipped(tmp_path):
    path = _write(tmp_path, ROW_CBOFS_MESH, '', ROW_STOFS, '')
    assert [c.ofs for c in load_model_config_changes(path)] == ['cbofs', 'stofs_2d_glo']


def test_every_change_type_is_accepted(tmp_path):
    rows = [_row(change_type=change_type) for change_type in sorted(CHANGE_TYPES)]
    changes = load_model_config_changes(_write(tmp_path, *rows))
    assert {c.change_type for c in changes} == CHANGE_TYPES


def test_change_types_are_the_seven_documented_values():
    assert CHANGE_TYPES == frozenset({
        'mesh', 'datum', 'station_set', 'variable', 'format', 'forcing', 'physics'})


def test_config_change_is_frozen(tmp_path):
    change = load_model_config_changes(_write(tmp_path, ROW_CBOFS_MESH))[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        change.ofs = 'dbofs'


def test_accepts_pathlike_and_str(tmp_path):
    path = _write(tmp_path, ROW_CBOFS_MESH)
    assert load_model_config_changes(path) == load_model_config_changes(str(path))


# ---------------------------------------------------------------------------
# Validation failures: each names the file and the line
# ---------------------------------------------------------------------------

def _assert_fails(path, line, fragment):
    with pytest.raises(ModelConfigCatalogError) as excinfo:
        load_model_config_changes(path)
    message = str(excinfo.value)
    assert str(path) in message
    assert f'line {line}:' in message
    assert fragment in message
    return message


@pytest.mark.parametrize('header', [
    # Columns out of order.
    'ofs,change_type,first_cycle_utc,model_version,description,source,date_source',
    # A column missing.
    'ofs,first_cycle_utc,change_type,description,source,date_source',
    # An extra column.
    HEADER + ',notes',
    # Wrong case.
    HEADER.upper(),
    # Padded names.
    HEADER.replace(',', ', '),
])
def test_header_must_match_exactly(tmp_path, header):
    path = _write(tmp_path, ROW_CBOFS_MESH, header=header)
    _assert_fails(path, 1, 'the header row must be')


def test_empty_file_is_rejected(tmp_path):
    path = _write(tmp_path, header=None)
    _assert_fails(path, 1, 'the file is empty')


@pytest.mark.parametrize('row, fragment', [
    (ROW_STOFS + ',extra', 'expected 7 fields, found 8'),
    ('dbofs,2026-01-01T00:00:00Z,mesh', 'expected 7 fields, found 3'),
])
def test_wrong_field_count(tmp_path, row, fragment):
    path = _write(tmp_path, ROW_CBOFS_MESH, row)
    _assert_fails(path, 3, fragment)


@pytest.mark.parametrize('ofs, fragment', [
    ('DBOFS', "ofs 'DBOFS' must be lowercase"),
    ('Dbofs', "ofs 'Dbofs' must be lowercase"),
    ('xxofs', "ofs 'xxofs' is not a recognized OFS"),
    ('dbofs ', "ofs 'dbofs ' is not a recognized OFS"),
    ('', 'ofs is empty'),
])
def test_ofs_must_be_lowercase_and_known(tmp_path, ofs, fragment):
    path = _write(tmp_path, ROW_CBOFS_MESH, _row(ofs=ofs))
    _assert_fails(path, 3, fragment)


@pytest.mark.parametrize('value, fragment', [
    ('2026-01-01 00:00:00Z', 'does not match YYYY-MM-DDTHH:MM:SSZ'),
    ('2026-01-01T00:00:00', 'does not match YYYY-MM-DDTHH:MM:SSZ'),
    ('2026-01-01T00:00:00+00:00', 'does not match YYYY-MM-DDTHH:MM:SSZ'),
    ('2026-01-01T00:00Z', 'does not match YYYY-MM-DDTHH:MM:SSZ'),
    ('2026-1-1T00:00:00Z', 'does not match YYYY-MM-DDTHH:MM:SSZ'),
    ('2026-01-01t00:00:00z', 'does not match YYYY-MM-DDTHH:MM:SSZ'),
    ('2026-01-01', 'does not match YYYY-MM-DDTHH:MM:SSZ'),
    ('', 'does not match YYYY-MM-DDTHH:MM:SSZ'),
    ('2026-02-30T00:00:00Z', 'is not a valid date and time'),
    ('2026-01-01T24:00:00Z', 'is not a valid date and time'),
    ('2026-13-01T00:00:00Z', 'is not a valid date and time'),
])
def test_first_cycle_utc_must_use_the_exact_format(tmp_path, value, fragment):
    path = _write(tmp_path, ROW_CBOFS_MESH, _row(first_cycle_utc=value))
    message = _assert_fails(path, 3, fragment)
    assert repr(value) in message


@pytest.mark.parametrize('change_type', ['grid', 'Mesh', 'mesh ', 'station-set', ''])
def test_change_type_must_be_known(tmp_path, change_type):
    path = _write(tmp_path, ROW_CBOFS_MESH, _row(change_type=change_type))
    _assert_fails(path, 3, f'change_type {change_type!r} must be one of')


@pytest.mark.parametrize('value', ['', '   '])
def test_description_must_be_non_empty(tmp_path, value):
    path = _write(tmp_path, ROW_CBOFS_MESH, _row(description=value))
    _assert_fails(path, 3, 'description is empty')


@pytest.mark.parametrize('line_break', ['\n', '\r', '\r\n'])
def test_description_must_be_a_single_line(tmp_path, line_break):
    """A quoted description may span lines in CSV, but it is shown to users
    as one line of an error message, so a line break is rejected. The
    error names the line the record starts on."""
    bad = _row(description=f'"First line{line_break}second line"')
    path = tmp_path / 'catalog.csv'
    path.write_bytes(f'{HEADER}\n{ROW_CBOFS_MESH}\n{bad}\n'.encode())
    _assert_fails(path, 3, 'description must be a single line')


def test_line_numbers_after_a_multi_line_field(tmp_path):
    """Physical lines are counted, so a record spanning two lines moves
    the next record's line number down by one."""
    spanning = ROW_CBOFS_MESH.replace('Production log', '"Production\nlog"')
    path = tmp_path / 'catalog.csv'
    path.write_bytes(f'{HEADER}\n{spanning}\n{_row(ofs="CBOFS")}\n'.encode())
    _assert_fails(path, 4, 'must be lowercase')


def test_model_version_may_be_blank(tmp_path):
    changes = load_model_config_changes(_write(tmp_path, _row(model_version='')))
    assert changes[0].model_version == ''


def test_source_and_date_source_may_be_blank(tmp_path):
    changes = load_model_config_changes(
        _write(tmp_path, _row(source='', date_source='')))
    assert changes[0].source == ''
    assert changes[0].date_source == ''


def test_rows_must_be_sorted_by_ofs(tmp_path):
    path = _write(tmp_path, ROW_STOFS, ROW_CBOFS_MESH)
    message = _assert_fails(path, 3, 'rows must be sorted by (ofs, first_cycle_utc)')
    assert 'on line 2' in message


def test_rows_must_be_sorted_by_time_within_an_ofs(tmp_path):
    path = _write(tmp_path, ROW_CBOFS_DATUM, ROW_CBOFS_MESH)
    message = _assert_fails(path, 3, 'rows must be sorted by (ofs, first_cycle_utc)')
    assert 'cbofs 2024-03-05T06:00:00Z comes after cbofs 2025-01-14T12:00:00Z' in message


def test_duplicate_ofs_cycle_and_change_type_is_rejected(tmp_path):
    duplicate = ROW_CBOFS_DATUM.replace('Water level datum moved to MLLW', 'Same change')
    path = _write(tmp_path, ROW_CBOFS_MESH, ROW_CBOFS_DATUM, duplicate)
    _assert_fails(path, 4, 'duplicate of line 3')


def test_line_numbers_count_skipped_blank_lines(tmp_path):
    path = _write(tmp_path, ROW_CBOFS_MESH, '', '', _row(ofs='CBOFS'))
    _assert_fails(path, 5, 'must be lowercase')


def test_malformed_csv_names_the_line(tmp_path):
    path = _write(tmp_path, ROW_CBOFS_MESH, 'dbofs,"unterminated')
    _assert_fails(path, 3, 'malformed CSV')


def test_missing_file_names_the_file(tmp_path):
    path = tmp_path / 'absent.csv'
    with pytest.raises(ModelConfigCatalogError) as excinfo:
        load_model_config_changes(path)
    assert str(path) in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, FileNotFoundError)


def test_invalid_utf8_names_the_file(tmp_path):
    path = tmp_path / 'catalog.csv'
    path.write_bytes(HEADER.encode() + b'\n' + b'cbofs,\xff\xfe\n')
    with pytest.raises(ModelConfigCatalogError) as excinfo:
        load_model_config_changes(path)
    assert str(path) in str(excinfo.value)
    assert 'UTF-8' in str(excinfo.value)


def test_catalog_error_is_a_value_error():
    assert issubclass(ModelConfigCatalogError, ValueError)


# ---------------------------------------------------------------------------
# Path resolution and the shipped catalog
# ---------------------------------------------------------------------------

def test_catalog_path_falls_back_to_installation(tmp_path):
    expected = str(get_project_root() / 'conf' / CATALOG_FILENAME)
    assert catalog_path(None) == expected
    assert catalog_path('') == expected
    # A working directory without its own copy uses the installation copy.
    assert catalog_path(tmp_path) == expected


def test_catalog_path_prefers_working_directory_copy(tmp_path):
    override = tmp_path / 'conf' / CATALOG_FILENAME
    override.parent.mkdir()
    override.write_text(HEADER + '\n', encoding='utf-8')
    assert catalog_path(tmp_path) == os.path.join(str(tmp_path), 'conf', CATALOG_FILENAME)


def test_shipped_catalog_loads_cleanly():
    path = catalog_path(None)
    assert os.path.isfile(path)
    changes = load_model_config_changes(path)
    assert all(isinstance(change, ConfigChange) for change in changes)


def test_public_names_are_exported_from_model_processing():
    for name in ('CATALOG_FILENAME', 'CHANGE_TYPES', 'ConfigChange',
                 'ModelConfigCatalogError', 'catalog_path', 'load_model_config_changes'):
        assert name in model_processing.__all__
        assert hasattr(model_processing, name)


# ===========================================================================
# The check: window, matching rule, suggested windows, preflight
# ===========================================================================

ISO = '%Y-%m-%dT%H:%M:%SZ'
START = datetime(2025, 1, 10, tzinfo=UTC)
END = datetime(2025, 1, 12, tzinfo=UTC)
H = timedelta(hours=1)
S = timedelta(seconds=1)


def _prop(ofs='cbofs', start=START, end=END, whichcasts=('forecast_a',),
          horizonskill=False, path=None, fmt=ISO):
    return SimpleNamespace(
        ofs=ofs, start_date_full=start.strftime(fmt), end_date_full=end.strftime(fmt),
        whichcasts=list(whichcasts) if not isinstance(whichcasts, str) else whichcasts,
        horizonskill=horizonskill, path=path)


def _change(when, ofs='cbofs', change_type='mesh', model_version='v4.0.0',
            description='New mesh'):
    return ConfigChange(ofs=ofs, first_cycle_utc=when, change_type=change_type,
                        model_version=model_version, description=description,
                        source='https://example.gov/notice', date_source='Production log')


def _spanned(prop, changes, casts=None):
    """Apply the matching rule the way the preflight does: once per
    whichcast, each from its own check start, nowcast shifted by its
    period, results combined."""
    end = mcc._parse_run_time(prop.end_date_full)
    found = []
    for cast in casts or mcc._run_whichcasts(prop):
        shift = nowcast_period_hours(prop.ofs) if cast == 'nowcast' else 0
        for change in find_config_changes_in_window(
                prop.ofs, check_window_start(prop, cast), end, changes,
                nowcast_shift_hours=shift):
            if change not in found:
                found.append(change)
    return found


# --- check_window_start ----------------------------------------------------

@pytest.mark.parametrize('ofs, whichcasts, horizonskill, hours', [
    ('cbofs', ['forecast_a'], False, 6),           # lookback only
    ('cbofs', ['nowcast'], False, 6),
    ('cbofs', ['nowcast'], True, 6),               # horizon applies to forecast_b only
    ('cbofs', ['forecast_b'], False, 6),           # f001-f006, 6 h cycles
    ('wcofs', ['forecast_b'], False, 24),          # f001-f024
    ('stofs_3d_atl', ['forecast_b'], False, 24),   # one cycle a day
    ('nyofs', ['forecast_b'], False, 24),
    ('stofs_3d_atl', ['forecast_a'], False, 6),
    ('wcofs', ['nowcast', 'forecast_a'], False, 6),
    ('cbofs', ['forecast_b'], True, 48),           # horizon: forecast length
    ('wcofs', ['forecast_b'], True, 72),
    ('stofs_2d_glo', ['nowcast', 'forecast_b'], True, 180),
    ('wcofs', 'nowcast,forecast_b', False, 24),    # unparsed string form
    ('loofs2', ['hindcast', 'nowcast'], False, 6),  # hindcast is not checked
])
def test_check_window_start(ofs, whichcasts, horizonskill, hours):
    prop = _prop(ofs=ofs, whichcasts=whichcasts, horizonskill=horizonskill)
    assert check_window_start(prop) == START - hours * H


@pytest.mark.parametrize('cast, hours', [
    ('nowcast', 6), ('forecast_a', 6), ('forecast_b', 180)])
def test_check_window_start_per_whichcast(cast, hours):
    prop = _prop(ofs='stofs_2d_glo', whichcasts=['nowcast', 'forecast_a', 'forecast_b'],
                 horizonskill=True)
    assert check_window_start(prop, cast) == START - hours * H


@pytest.mark.parametrize('whichcasts, cast', [
    (['hindcast'], None), (['hindcast', 'nowcast'], 'hindcast')])
def test_check_window_start_rejects_hindcast(whichcasts, cast):
    with pytest.raises(ValueError, match='does not support hindcast'):
        check_window_start(_prop(ofs='loofs2', whichcasts=whichcasts), cast)


def test_check_window_start_falls_back_to_single_whichcast():
    prop = _prop(ofs='wcofs', whichcasts=())
    prop.whichcast = 'forecast_b'
    assert check_window_start(prop) == START - 24 * H


@pytest.mark.parametrize('fmt', [ISO, '%Y%m%d-%H:%M:%S'])
def test_both_date_formats(fmt):
    prop = _prop(fmt=fmt)
    assert check_window_start(prop) == START - 6 * H
    assert _spanned(prop, [_change(START), _change(END + S, change_type='datum')]) \
        == [_change(START)]


def test_unparseable_date_is_rejected():
    prop = _prop()
    prop.start_date_full = '01/10/2025'
    with pytest.raises(ValueError, match='Cannot parse run date'):
        check_window_start(prop)


# --- matching rule ---------------------------------------------------------

@pytest.mark.parametrize('when, matches', [
    (START, True),                  # exactly at start
    (START - 3 * H, True),          # inside the lookback only
    (START - 6 * H + S, True),
    (START - 6 * H, False),         # check_start itself is excluded
    (END, True),                    # exactly at end
    (END + S, False),               # just after end
])
def test_matching_boundaries(when, matches):
    assert bool(_spanned(_prop(), [_change(when)])) is matches


def test_find_ignores_other_ofs_and_is_case_insensitive():
    changes = [_change(START, ofs='dbofs'), _change(START + H)]
    assert find_config_changes_in_window('CBOFS', START - 6 * H, END, changes) \
        == [_change(START + H)]


def test_ofs_with_no_rows():
    changes = [_change(START, ofs='dbofs'), _change(END, ofs='tbofs')]
    assert _spanned(_prop(), changes) == []


def test_forecast_b_reach_back_wcofs():
    change = _change(START - 20 * H, ofs='wcofs')
    assert _spanned(_prop(ofs='wcofs', whichcasts=['forecast_b']), [change]) == [change]
    assert _spanned(_prop(ofs='wcofs', whichcasts=['forecast_a']), [change]) == []


@pytest.mark.parametrize('ofs', ['stofs_3d_atl', 'stofs_3d_pac', 'nyofs'])
def test_forecast_b_reach_back_one_cycle_ofs(ofs):
    """Stations files: a forecast_b time can come from a cycle up to one
    cycle period (24 h here) old, so the reach-back is 24 h, not 6 h."""
    inside = _change(START - 20 * H, ofs=ofs)
    outside = _change(START - 24 * H, ofs=ofs, change_type='datum')
    assert _spanned(_prop(ofs=ofs, whichcasts=['forecast_b']), [outside, inside]) == [inside]
    assert _spanned(_prop(ofs=ofs, whichcasts=['forecast_a']), [inside]) == []


def test_forecast_b_reach_back_wcofs_boundary():
    inside = _change(START - 24 * H + S, ofs='wcofs')
    outside = _change(START - 24 * H, ofs='wcofs', change_type='datum')
    assert _spanned(_prop(ofs='wcofs', whichcasts=['forecast_b']), [outside, inside]) == [inside]


def test_forecast_b_reach_back_default_six_hours():
    inside, outside = _change(START - 5 * H), _change(START - 7 * H, change_type='datum')
    assert _spanned(_prop(whichcasts=['forecast_b']), [outside, inside]) == [inside]


def test_horizon_reach_back():
    change = _change(START - 40 * H)
    assert _spanned(_prop(whichcasts=['forecast_b'], horizonskill=True), [change]) == [change]
    assert _spanned(_prop(whichcasts=['forecast_b'], horizonskill=False), [change]) == []
    assert _spanned(_prop(whichcasts=['forecast_b'], horizonskill='False'), [change]) == []


def test_nowcast_shift():
    # cbofs: 4 cycles a day, so a cycle's nowcast covers the 6 h before it.
    after_end = _change(END + 3 * H)
    assert _spanned(_prop(whichcasts=['nowcast']), [after_end]) == [after_end]
    assert _spanned(_prop(whichcasts=['forecast_a']), [after_end]) == []
    # A change at the start: every nowcast in the window comes from cycles
    # at or after it, so nothing old-configuration reaches the statistics.
    assert _spanned(_prop(whichcasts=['nowcast']), [_change(START)]) == []
    # One-cycle OFS: 24 h shift.
    late = _change(END + 20 * H, ofs='wcofs')
    assert _spanned(_prop(ofs='wcofs', whichcasts=['nowcast']), [late]) == [late]


def test_horizon_reach_back_flags_forecast_b_only():
    """nowcast + forecast_b + horizon skill on STOFS-2D-Global: a change
    between start - 180 h and start - 6 h is reached only by the horizon
    forecasts, so only forecast_b flags it."""
    prop = _prop(ofs='stofs_2d_glo', whichcasts=['nowcast', 'forecast_b'], horizonskill=True)
    change = _change(START - 100 * H, ofs='stofs_2d_glo')
    assert _spanned(prop, [change], casts=['forecast_b']) == [change]
    assert _spanned(prop, [change], casts=['nowcast']) == []
    assert mcc._changes_spanned_by_run(prop, [change]) == [change]
    # Without horizon skill neither whichcast reaches it.
    prop.horizonskill = False
    assert mcc._changes_spanned_by_run(prop, [change]) == []


def test_find_with_shift_directly():
    change = _change(END + 6 * H)
    assert find_config_changes_in_window('cbofs', START, END, [change], 6) == [change]
    assert find_config_changes_in_window('cbofs', START, END, [change], 5) == []


def test_multiple_whichcasts_union_without_duplicates():
    at_start = _change(START)                         # forecast_b only
    after_end = _change(END + 3 * H, change_type='datum')  # nowcast only
    middle = _change(START + 12 * H, change_type='forcing')  # both
    prop = _prop(whichcasts=['nowcast', 'forecast_b'])
    assert sorted(mcc._changes_spanned_by_run(prop, [at_start, middle, after_end]),
                  key=lambda c: c.first_cycle_utc) == [at_start, middle, after_end]
    assert len(mcc._changes_spanned_by_run(prop, [middle])) == 1


def test_several_changes_in_one_window():
    changes = [_change(START + 6 * H), _change(START + 30 * H, change_type='datum'),
               _change(END + H, change_type='forcing')]
    assert mcc._changes_spanned_by_run(_prop(), changes) == changes[:2]


# --- suggested windows -----------------------------------------------------

def _assert_windows_pass(prop, changes, windows):
    """Every window passes the check of every whichcast in the run."""
    for start, end in windows:
        assert start < end
        sub = _prop(ofs=prop.ofs, start=start, end=end, whichcasts=prop.whichcasts,
                    horizonskill=prop.horizonskill)
        for cast in mcc._checked_whichcasts(sub):
            assert _spanned(sub, changes, casts=[cast]) == [], (cast, start, end)
        assert mcc._changes_spanned_by_run(sub, changes) == []


def test_suggested_windows_single_change():
    change = _change(START + 24 * H)
    prop = _prop(whichcasts=['forecast_b'])
    windows = suggest_passing_windows(prop, [change])
    assert windows == [(START, change.first_cycle_utc - S),
                       (change.first_cycle_utc + 6 * H, END)]
    _assert_windows_pass(prop, [change], windows)


@pytest.mark.parametrize('ofs, whichcasts, horizonskill', [
    ('cbofs', ['forecast_a'], False),
    ('cbofs', ['nowcast'], False),
    ('cbofs', ['nowcast', 'forecast_b'], False),
    ('cbofs', ['forecast_b'], True),
    ('wcofs', ['nowcast', 'forecast_b'], False),
    ('wcofs', ['forecast_b'], False),
    ('stofs_3d_atl', ['forecast_b'], False),
    ('stofs_3d_atl', ['nowcast', 'forecast_a'], False),
    ('stofs_2d_glo', ['nowcast', 'forecast_b'], True),
    ('cbofs', ['nowcast', 'forecast_a', 'forecast_b'], True),
])
@pytest.mark.parametrize('offsets', [
    [24], [1], [47], [0], [-3], [-100], [10, 30], [10, 11], [5, 25, 40],
])
def test_suggested_windows_pass(ofs, whichcasts, horizonskill, offsets):
    start, end = START, START + 48 * H
    changes = [_change(start + o * H, ofs=ofs, change_type=t)
               for o, t in zip(offsets, ['mesh', 'datum', 'forcing'])]
    prop = _prop(ofs=ofs, start=start, end=end, whichcasts=whichcasts,
                 horizonskill=horizonskill)
    matched = mcc._changes_spanned_by_run(prop, changes)
    windows = suggest_passing_windows(prop, matched)
    _assert_windows_pass(prop, changes, windows)
    assert windows == sorted(windows)
    for (_, prev_end), (next_start, _) in zip(windows, windows[1:]):
        assert prev_end < next_start


def test_suggested_windows_drop_empty_ones():
    # A change 2 h before the end leaves no room after it (6 h reach-back),
    # and one 2 h after the start leaves none before it with nowcast.
    prop = _prop(whichcasts=['nowcast', 'forecast_b'])
    changes = [_change(START + 2 * H), _change(END - 2 * H, change_type='datum')]
    windows = suggest_passing_windows(prop, changes)
    assert windows == [(START + 2 * H + 6 * H, END - 2 * H - 6 * H - S)]
    _assert_windows_pass(prop, changes, windows)


# --- validate_assessment_window --------------------------------------------

LOGGER = logging.getLogger('model_config_changes_test')


def _catalog_dir(tmp_path, *rows, header=HEADER):
    conf = tmp_path / 'conf'
    conf.mkdir(exist_ok=True)
    (conf / CATALOG_FILENAME).write_text(
        '\n'.join([header, *rows]) + '\n', encoding='utf-8')
    return tmp_path


def _records(caplog, level):
    return [r.getMessage() for r in caplog.records if r.levelno == level]


def test_validate_passes_and_logs_info(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    path = _catalog_dir(tmp_path, _row(ofs='cbofs', first_cycle_utc='2025-03-01T00:00:00Z'))
    assert validate_assessment_window(_prop(path=path), LOGGER) is None
    infos = _records(caplog, logging.INFO)
    assert len(infos) == 1
    assert infos[0].startswith('No model configuration change for CBOFS between '
                               '2025-01-09T18:00:00Z and 2025-01-12T00:00:00Z')


def test_validate_with_shipped_catalog_passes(caplog):
    caplog.set_level(logging.INFO)
    validate_assessment_window(_prop(path=None), LOGGER)
    assert _records(caplog, logging.ERROR) == []


def test_validate_aborts_on_match(tmp_path, caplog):
    path = _catalog_dir(
        tmp_path,
        'cbofs,2025-01-11T00:00:00Z,mesh,v4.0.0,New 3D mesh,https://example.gov/n1,Log',
        'cbofs,2025-01-11T00:00:00Z,datum,,Datum moved to MLLW,https://example.gov/n2,Email')
    with pytest.raises(SystemExit) as excinfo:
        validate_assessment_window(_prop(path=path, whichcasts=['forecast_b']), LOGGER)
    assert excinfo.value.code == 1
    (message,) = _records(caplog, logging.ERROR)
    assert message == (
        'Assessment window 2025-01-10T00:00:00Z to 2025-01-12T00:00:00Z spans a model '
        'configuration change for CBOFS:\n'
        '  2025-01-11T00:00:00Z  mesh  v4.0.0  New 3D mesh\n'
        '    Source: https://example.gov/n1\n'
        '  2025-01-11T00:00:00Z  datum  Datum moved to MLLW\n'
        '    Source: https://example.gov/n2\n'
        'Split the assessment window at the configuration-change date, e.g.:\n'
        '  2025-01-10T00:00:00Z to 2025-01-10T23:59:59Z\n'
        '  2025-01-11T06:00:00Z to 2025-01-12T00:00:00Z\n'
        'To run anyway, use --Ignore_Model_Config_Change_Dates (or, in the GUI, '
        'tick "Ignore model configuration change dates" under Advanced). Abort!')


def test_validate_abort_message_omits_blank_source(tmp_path, caplog):
    path = _catalog_dir(
        tmp_path, 'cbofs,2025-01-11T00:00:00Z,mesh,v4.0.0,New 3D mesh,,')
    with pytest.raises(SystemExit):
        validate_assessment_window(_prop(path=path), LOGGER)
    (message,) = _records(caplog, logging.ERROR)
    assert 'Source' not in message
    assert ('configuration change for CBOFS:\n'
            '  2025-01-11T00:00:00Z  mesh  v4.0.0  New 3D mesh\n'
            'Split the assessment window') in message


def test_validate_override_warning_omits_blank_source(tmp_path, caplog):
    path = _catalog_dir(tmp_path, _row(ofs='cbofs', first_cycle_utc='2025-01-11T00:00:00Z',
                                       source='', date_source=''))
    validate_assessment_window(_prop(path=path), LOGGER, ignore_dates=True)
    (warning,) = _records(caplog, logging.WARNING)
    assert 'Source' not in warning
    assert '  2025-01-11T00:00:00Z  mesh  v1.0.0  Desc\nThe model configuration' in warning


def test_validate_abort_without_passing_window(tmp_path, caplog):
    path = _catalog_dir(tmp_path, _row(ofs='cbofs', first_cycle_utc='2025-01-10T01:00:00Z'))
    # nowcast eats the 6 h before the change; the reach-back eats the 6 h after.
    prop = _prop(path=path, end=START + 4 * H, whichcasts=['nowcast', 'forecast_a'])
    with pytest.raises(SystemExit):
        validate_assessment_window(prop, LOGGER)
    (message,) = _records(caplog, logging.ERROR)
    assert 'No part of this assessment window avoids the change' in message


def test_validate_override_with_matches_warns(tmp_path, caplog):
    path = _catalog_dir(tmp_path, _row(ofs='cbofs', first_cycle_utc='2025-01-11T00:00:00Z',
                                       model_version=''))
    assert validate_assessment_window(_prop(path=path), LOGGER, ignore_dates=True) is None
    assert _records(caplog, logging.ERROR) == []
    (warning,) = _records(caplog, logging.WARNING)
    assert 'spans a model configuration change for CBOFS' in warning
    assert '  2025-01-11T00:00:00Z  mesh  Desc\n' in warning
    assert 'overridden (--Ignore_Model_Config_Change_Dates)' in warning


@pytest.fixture
def no_catalog(tmp_path, monkeypatch):
    """Neither the working directory nor the installation has a catalog."""
    install = tmp_path / 'install'
    monkeypatch.setattr(mcc, 'get_project_root', lambda: install)
    monkeypatch.setattr(
        mcc, 'resolve_asset_path',
        lambda base, *parts: str(install.joinpath(*parts)))
    work = tmp_path / 'work'
    work.mkdir()
    return work, install


def test_validate_missing_catalog_aborts(no_catalog, caplog):
    work, install = no_catalog
    with pytest.raises(SystemExit) as excinfo:
        validate_assessment_window(_prop(path=work), LOGGER)
    assert excinfo.value.code == 1
    (message,) = _records(caplog, logging.ERROR)
    assert os.path.join(str(work), 'conf', CATALOG_FILENAME) in message
    assert str(install / 'conf' / CATALOG_FILENAME) in message
    assert 'working directory given with -p' in message
    assert message.endswith('Abort!')


def test_validate_missing_catalog_with_ignore_warns(no_catalog, caplog):
    work, _ = no_catalog
    assert validate_assessment_window(_prop(path=work), LOGGER, ignore_dates=True) is None
    assert _records(caplog, logging.ERROR) == []
    (warning,) = _records(caplog, logging.WARNING)
    assert 'not found' in warning and 'Skipping' in warning


def test_validate_malformed_catalog_aborts(tmp_path, caplog):
    path = _catalog_dir(tmp_path, header='ofs,when')
    with pytest.raises(SystemExit) as excinfo:
        validate_assessment_window(_prop(path=path), LOGGER)
    assert excinfo.value.code == 1
    (message,) = _records(caplog, logging.ERROR)
    assert 'line 1: the header row must be' in message


def test_validate_malformed_catalog_with_ignore_warns(tmp_path, caplog):
    path = _catalog_dir(tmp_path, _row(ofs='CBOFS'))
    assert validate_assessment_window(_prop(path=path), LOGGER, ignore_dates=True) is None
    (warning,) = _records(caplog, logging.WARNING)
    assert 'line 2:' in warning and 'Skipping' in warning


HINDCAST_MESSAGE = (
    'The model configuration change check is not yet adapted to handle '
    'hindcast runs. Try again using --Ignore_Model_Config_Change_Dates (or, in the '
    'GUI, tick "Ignore model configuration change dates" under Advanced).')


@pytest.mark.parametrize('whichcasts', [['hindcast'], ['nowcast', 'hindcast']])
def test_validate_hindcast_aborts_before_reading_the_catalog(no_catalog, caplog, whichcasts):
    work, _ = no_catalog   # a missing catalog would give a different error
    with pytest.raises(SystemExit) as excinfo:
        validate_assessment_window(_prop(ofs='loofs2', path=work, whichcasts=whichcasts),
                                   LOGGER)
    assert excinfo.value.code == 1
    assert _records(caplog, logging.ERROR) == [HINDCAST_MESSAGE + ' Abort!']


def test_validate_hindcast_only_with_ignore_warns_and_skips(no_catalog, caplog):
    work, _ = no_catalog
    prop = _prop(ofs='loofs2', path=work, whichcasts=['hindcast'])
    assert validate_assessment_window(prop, LOGGER, ignore_dates=True) is None
    assert _records(caplog, logging.WARNING) == [HINDCAST_MESSAGE]
    assert _records(caplog, logging.ERROR) == []


def test_validate_hindcast_with_ignore_still_checks_other_whichcasts(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    # Reached by nowcast (its shifted time is inside the window).
    path = _catalog_dir(tmp_path, _row(ofs='loofs2', first_cycle_utc='2025-01-11T00:00:00Z'))
    prop = _prop(ofs='loofs2', path=path, whichcasts=['hindcast', 'nowcast'])
    assert validate_assessment_window(prop, LOGGER, ignore_dates=True) is None
    assert _records(caplog, logging.ERROR) == []
    hindcast_warning, match_warning = _records(caplog, logging.WARNING)
    assert hindcast_warning == HINDCAST_MESSAGE
    assert 'spans a model configuration change for LOOFS2' in match_warning
    assert 'overridden' in match_warning


def test_validate_hindcast_with_ignore_and_no_other_match(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    path = _catalog_dir(tmp_path, _row(ofs='loofs2', first_cycle_utc='2025-06-01T00:00:00Z'))
    prop = _prop(ofs='loofs2', path=path, whichcasts=['hindcast', 'forecast_b'])
    validate_assessment_window(prop, LOGGER, ignore_dates=True)
    assert _records(caplog, logging.WARNING) == [HINDCAST_MESSAGE]
    (info,) = _records(caplog, logging.INFO)
    assert info.startswith('No model configuration change for LOOFS2')


def test_check_names_are_exported():
    for name in ('check_window_start', 'find_config_changes_in_window',
                 'suggest_passing_windows', 'validate_assessment_window',
                 'nowcast_period_hours', 'forecast_b_max_lead_hours'):
        assert name in model_processing.__all__
