"""
Model Configuration Change Catalog

Loads and validates ``conf/model_config_changes.csv``, the catalog of
model configuration changes: changes to an OFS after which its output is
no longer comparable with output from before the change (a new mesh, a
datum change, ...). The catalog has one row per change and covers all
OFSs.

An assessment window that spans one of these changes compares two
different model configurations against the same observations. A
preflight check will use this catalog to stop such runs; this module
only reads and validates the catalog and does not act on it.

Catalog format
--------------
A UTF-8 CSV file whose header row is exactly::

    ofs,first_cycle_utc,change_type,model_version,description,source,date_source

ofs
    Lowercase OFS id as used in ``prop.ofs`` (e.g. ``cbofs``,
    ``stofs_2d_glo``); must be accepted by
    :func:`~ofs_skill.model_processing.model_source.get_model_source`.
first_cycle_utc
    Issue time of the first forecast cycle under the new configuration,
    as actually implemented, formatted ``YYYY-MM-DDTHH:MM:SSZ``.
change_type
    One of :data:`CHANGE_TYPES`.
model_version
    Version the change came with (e.g. ``v3.1.0``); may be blank.
description
    One line, shown to users in the error message.
source
    URL of the notice or documentation describing the change.
date_source
    Where the actual implementation date was confirmed.

Rows are sorted by ``(ofs, first_cycle_utc)``, and no
``(ofs, first_cycle_utc, change_type)`` combination appears twice. A
header-only file is a valid, empty catalog.
"""

from __future__ import annotations

import csv
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TextIO

from ofs_skill.model_processing.model_source import get_model_source
from ofs_skill.obs_retrieval.utils import resolve_asset_path

CATALOG_FILENAME = 'model_config_changes.csv'

CHANGE_TYPES = frozenset({
    'mesh',
    'datum',
    'station_set',
    'variable',
    'format',
    'forcing',
    'physics',
})

_COLUMNS = (
    'ofs',
    'first_cycle_utc',
    'change_type',
    'model_version',
    'description',
    'source',
    'date_source',
)

_TIME_FORMAT = '%Y-%m-%dT%H:%M:%SZ'

# strptime alone accepts single-digit fields ('2024-1-5T0:0:0Z'), so the
# exact layout is checked first and strptime then checks the values.
_TIME_LAYOUT = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z')

_REQUIRED_TEXT = ('description', 'source', 'date_source')


class ModelConfigCatalogError(ValueError):
    """
    The model configuration change catalog is missing or invalid.

    The message names the catalog file and, for a problem in its
    contents, the line number and the problem.
    """


@dataclass(frozen=True)
class ConfigChange:
    """
    One model configuration change, as listed in the catalog.

    Attributes
    ----------
    ofs : str
        Lowercase OFS id, as used in ``prop.ofs``.
    first_cycle_utc : datetime
        Issue time of the first forecast cycle under the new
        configuration. Timezone-aware, in UTC.
    change_type : str
        One of :data:`CHANGE_TYPES`.
    model_version : str
        Version the change came with; an empty string when the catalog
        leaves it blank.
    description : str
        One-line description, shown to users.
    source : str
        URL of the notice or documentation describing the change.
    date_source : str
        Where the actual implementation date was confirmed.
    """

    ofs: str
    first_cycle_utc: datetime
    change_type: str
    model_version: str
    description: str
    source: str
    date_source: str


def catalog_path(base_path: str | os.PathLike[str] | None) -> str:
    """
    Resolve the path to the model configuration change catalog.

    Resolution goes through
    :func:`~ofs_skill.obs_retrieval.utils.resolve_asset_path`, the same
    lookup used for ``conf/error_ranges.csv``: a copy under the working
    directory wins, and the installation copy is the fallback.

    Parameters
    ----------
    base_path : str or PathLike or None
        The working directory (usually ``prop.path``). None or an empty
        string means only the installation root is consulted.

    Returns
    -------
    str
        Path to ``conf/model_config_changes.csv``. The path is not
        guaranteed to exist; :func:`load_model_config_changes` reports a
        missing file.
    """
    return resolve_asset_path(base_path, 'conf', CATALOG_FILENAME)


def load_model_config_changes(path: str | os.PathLike[str]) -> list[ConfigChange]:
    """
    Load and validate the model configuration change catalog.

    Parameters
    ----------
    path : str or PathLike
        Path to the catalog CSV, usually from :func:`catalog_path`.

    Returns
    -------
    list of ConfigChange
        The catalog rows in file order, which is sorted by
        ``(ofs, first_cycle_utc)``. A header-only file returns an empty
        list.

    Raises
    ------
    ModelConfigCatalogError
        If the file cannot be read, or on the first problem found in its
        contents. The message names the file, the line number and the
        problem.

    Examples
    --------
    >>> changes = load_model_config_changes(catalog_path(prop.path))  # doctest: +SKIP
    >>> mesh_changes = [c for c in changes if c.change_type == 'mesh']  # doctest: +SKIP
    """
    path = os.fspath(path)
    try:
        # utf-8-sig tolerates the byte-order mark spreadsheet tools write.
        with open(path, newline='', encoding='utf-8-sig') as handle:
            return _parse_catalog(handle, path)
    except OSError as exc:
        raise ModelConfigCatalogError(
            f'{path}: cannot read the model configuration change catalog: '
            f'{exc.strerror or exc}'
        ) from exc
    except UnicodeDecodeError as exc:
        raise ModelConfigCatalogError(
            f'{path}: the model configuration change catalog is not valid '
            f'UTF-8 ({exc.reason} at byte {exc.start})'
        ) from exc


def _problem(path: str, line: int, message: str) -> ModelConfigCatalogError:
    """Build the error for a problem at one line of the catalog."""
    return ModelConfigCatalogError(f'{path}, line {line}: {message}')


def _records(handle: TextIO, path: str) -> Iterator[tuple[int, list[str]]]:
    """
    Yield ``(line, fields)`` for each CSV record in *handle*.

    *line* is the physical line the record starts on, counted from 1, so
    it stays right when a quoted field spans lines.
    """
    reader = csv.reader(handle, strict=True)
    while True:
        line = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise _problem(path, line, f'malformed CSV: {exc}') from exc
        yield line, fields


def _parse_catalog(handle: TextIO, path: str) -> list[ConfigChange]:
    """Validate the catalog read from *handle* and return its rows."""
    records = _records(handle, path)

    header = next(records, None)
    if header is None:
        raise _problem(
            path, 1, f'the file is empty; expected the header row {",".join(_COLUMNS)}')
    line, fields = header
    if tuple(fields) != _COLUMNS:
        raise _problem(
            path, line,
            f'the header row must be {",".join(_COLUMNS)}; found {",".join(fields)}')

    changes: list[ConfigChange] = []
    first_seen: dict[tuple[str, datetime, str], int] = {}
    previous_line = 0
    for line, fields in records:
        if not fields:
            # A blank line carries nothing to validate.
            continue
        change = _parse_row(fields, path, line)

        if changes:
            prior = changes[-1]
            if (change.ofs, change.first_cycle_utc) < (prior.ofs, prior.first_cycle_utc):
                raise _problem(
                    path, line,
                    'rows must be sorted by (ofs, first_cycle_utc): '
                    f'{change.ofs} {_format_time(change.first_cycle_utc)} comes after '
                    f'{prior.ofs} {_format_time(prior.first_cycle_utc)} '
                    f'on line {previous_line}')

        key = (change.ofs, change.first_cycle_utc, change.change_type)
        if key in first_seen:
            raise _problem(
                path, line,
                f'duplicate of line {first_seen[key]}: ofs {change.ofs}, '
                f'first_cycle_utc {_format_time(change.first_cycle_utc)}, '
                f'change_type {change.change_type} is already listed')
        first_seen[key] = line

        changes.append(change)
        previous_line = line
    return changes


def _parse_row(fields: list[str], path: str, line: int) -> ConfigChange:
    """Validate one data row and build its :class:`ConfigChange`."""
    if len(fields) != len(_COLUMNS):
        raise _problem(
            path, line, f'expected {len(_COLUMNS)} fields, found {len(fields)}')
    row = dict(zip(_COLUMNS, fields))

    ofs = row['ofs']
    if not ofs.strip():
        raise _problem(path, line, 'ofs is empty')
    if ofs != ofs.lower():
        raise _problem(path, line, f'ofs {ofs!r} must be lowercase')
    try:
        get_model_source(ofs)
    except ValueError:
        raise _problem(
            path, line,
            f'ofs {ofs!r} is not a recognized OFS (rejected by get_model_source)'
        ) from None

    raw_time = row['first_cycle_utc']
    if not _TIME_LAYOUT.fullmatch(raw_time):
        raise _problem(
            path, line,
            f'first_cycle_utc {raw_time!r} does not match YYYY-MM-DDTHH:MM:SSZ')
    try:
        first_cycle_utc = datetime.strptime(raw_time, _TIME_FORMAT).replace(
            tzinfo=UTC)
    except ValueError as exc:
        raise _problem(
            path, line,
            f'first_cycle_utc {raw_time!r} is not a valid date and time ({exc})'
        ) from None

    change_type = row['change_type']
    if change_type not in CHANGE_TYPES:
        raise _problem(
            path, line,
            f'change_type {change_type!r} must be one of '
            f'{", ".join(sorted(CHANGE_TYPES))}')

    for column in _REQUIRED_TEXT:
        if not row[column].strip():
            raise _problem(path, line, f'{column} is empty')

    # The description is shown to users as one line of an error message.
    if '\n' in row['description'] or '\r' in row['description']:
        raise _problem(path, line, 'description must be a single line (contains a line break)')

    return ConfigChange(
        ofs=ofs,
        first_cycle_utc=first_cycle_utc,
        change_type=change_type,
        model_version=row['model_version'],
        description=row['description'],
        source=row['source'],
        date_source=row['date_source'],
    )


def _format_time(value: datetime) -> str:
    """Format a catalog time the way the catalog writes it."""
    return value.strftime(_TIME_FORMAT)
