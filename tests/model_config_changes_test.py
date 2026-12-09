"""Tests for the model configuration change catalog loader.

``conf/model_config_changes.csv`` lists the changes after which an OFS's
output is no longer comparable with output from before them. These tests
cover loading a valid catalog, every validation the loader performs (each
failure must name the line it found), path resolution, and the shipped
catalog itself.
"""

from __future__ import annotations

import dataclasses
import os
from datetime import UTC, datetime

import pytest

from ofs_skill import model_processing
from ofs_skill.model_processing.model_config_changes import (
    CATALOG_FILENAME,
    CHANGE_TYPES,
    ConfigChange,
    ModelConfigCatalogError,
    catalog_path,
    load_model_config_changes,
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


@pytest.mark.parametrize('column', ['description', 'source', 'date_source'])
@pytest.mark.parametrize('value', ['', '   '])
def test_required_text_columns_must_be_non_empty(tmp_path, column, value):
    path = _write(tmp_path, ROW_CBOFS_MESH, _row(**{column: value}))
    _assert_fails(path, 3, f'{column} is empty')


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
