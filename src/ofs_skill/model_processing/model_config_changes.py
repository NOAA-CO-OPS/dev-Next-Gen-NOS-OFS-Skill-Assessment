"""
Model Configuration Change Catalog

Loads and validates ``conf/model_config_changes.csv``, the catalog of
model configuration changes: changes to an OFS after which its output is
no longer comparable with output from before the change (a new mesh, a
datum change, ...). The catalog has one row per change and covers all
OFSs.

An assessment window that spans one of these changes compares two
different model configurations against the same observations.
:func:`validate_assessment_window` is the preflight check that stops
such runs; the other functions here load the catalog and compute the
window it is checked against.

Check window
------------
Model data from before the requested start reaches the skill
statistics, so the window checked against the catalog starts earlier
than the run (:func:`check_window_start`):

- every run: the 1D pairing keeps ``PAIRING_LOOKBACK_HOURS`` before the
  start;
- forecast_b: forecasts issued up to ``forecast_b_max_lead_hours(ofs)``
  before the start are valid inside the window;
- forecast-horizon skill (``prop.horizonskill``): cycles issued up to the
  full forecast length (``get_fcst_hours``) before the start are used.

An old-configuration forecast that is valid after the change counts as
crossing it. A nowcast at a given valid time comes from a cycle issued up
to ``nowcast_period_hours(ofs)`` later, so for nowcast runs a change is
compared ``nowcast_period_hours`` earlier
(:func:`find_config_changes_in_window`).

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
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from logging import Logger
from typing import Any, TextIO

from ofs_skill.model_processing.get_fcst_cycle import (
    forecast_b_max_lead_hours,
    get_fcst_hours,
    nowcast_period_hours,
)
from ofs_skill.model_processing.model_source import get_model_source
from ofs_skill.obs_retrieval.utils import get_project_root, resolve_asset_path
from ofs_skill.utils.pairing import PAIRING_LOOKBACK_HOURS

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


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

# Both forms prop.start_date_full / end_date_full take in the pipeline.
_RUN_TIME_FORMATS = ('%Y-%m-%dT%H:%M:%SZ', '%Y%m%d-%H:%M:%S')

_IGNORE_FLAG = '--Ignore_Model_Config_Change_Dates'


def _parse_run_time(value: Any) -> datetime:
    """Parse a run start/end in either pipeline format, as aware UTC."""
    for fmt in _RUN_TIME_FORMATS:
        try:
            return datetime.strptime(str(value), fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    raise ValueError(
        f'Cannot parse run date {value!r}; expected YYYY-MM-DDTHH:MM:SSZ '
        f'or YYYYMMDD-HH:MM:SS')


def _run_whichcasts(prop: Any) -> list[str]:
    """
    The whichcasts of the run, lowercase and without repeats.

    ``prop.whichcasts`` is a list once the entry point has parsed it, or
    the raw comma-separated string before that; a run built for a single
    whichcast may only set ``prop.whichcast``.
    """
    casts = getattr(prop, 'whichcasts', None)
    if isinstance(casts, str):
        casts = casts.replace('[', '').replace(']', '').replace(' ', '').split(',')
    names = [str(cast).strip().lower() for cast in (casts or [])]
    names = [name for name in names if name]
    if not names:
        single = str(getattr(prop, 'whichcast', '') or '').strip().lower()
        names = [single] if single else []
    return list(dict.fromkeys(names))


def _horizon_skill(prop: Any) -> bool:
    """Whether the run uses forecast-horizon skill (``-hs``)."""
    value = getattr(prop, 'horizonskill', False)
    if isinstance(value, str):
        return value.strip().lower() in ('true', 'yes', '1')
    return bool(value)


def _reach_back_hours(prop: Any) -> int:
    """Hours before the run start that model data in the statistics reach."""
    hours = PAIRING_LOOKBACK_HOURS
    if 'forecast_b' in _run_whichcasts(prop):
        hours = max(hours, forecast_b_max_lead_hours(prop.ofs))
    if _horizon_skill(prop):
        fcstlength, _ = get_fcst_hours(prop.ofs)
        hours = max(hours, int(fcstlength))
    return hours


def _nowcast_shifts(prop: Any) -> list[int]:
    """The nowcast shift, in hours, for each whichcast of the run."""
    period = nowcast_period_hours(prop.ofs)
    casts = _run_whichcasts(prop) or ['']
    return [period if cast == 'nowcast' else 0 for cast in casts]


def check_window_start(prop: Any) -> datetime:
    """
    Earliest valid time of model data that reaches the run's statistics.

    The earliest of, over all whichcasts in the run: the run start minus
    ``PAIRING_LOOKBACK_HOURS``; for forecast_b, the start minus
    ``forecast_b_max_lead_hours(ofs)``; with forecast-horizon skill, the
    start minus the OFS forecast length. forecast_a reaches back no
    further than the lookback, and so does any other whichcast.

    Parameters
    ----------
    prop : ModelProperties
        Uses ``ofs``, ``start_date_full`` (``YYYY-MM-DDTHH:MM:SSZ`` or
        ``YYYYMMDD-HH:MM:SS``), ``whichcasts`` (or ``whichcast``) and
        ``horizonskill``.

    Returns
    -------
    datetime
        Timezone-aware, in UTC.

    Raises
    ------
    ValueError
        If ``start_date_full`` is in neither format.
    """
    start = _parse_run_time(prop.start_date_full)
    return start - timedelta(hours=_reach_back_hours(prop))


def find_config_changes_in_window(
        ofs: str,
        check_start: datetime,
        end: datetime,
        changes: Iterable[ConfigChange],
        nowcast_shift_hours: int = 0,
) -> list[ConfigChange]:
    """
    Catalog changes for *ofs* that fall inside a check window.

    A change matches if
    ``check_start < first_cycle_utc - nowcast_shift_hours <= end``.

    Parameters
    ----------
    ofs : str
        OFS id; compared case-insensitively with the catalog.
    check_start : datetime
        Start of the check window (exclusive), usually from
        :func:`check_window_start`. Timezone-aware.
    end : datetime
        End of the run (inclusive). Timezone-aware.
    changes : iterable of ConfigChange
        The catalog, from :func:`load_model_config_changes`.
    nowcast_shift_hours : int, optional
        For nowcast, ``nowcast_period_hours(ofs)``: a cycle's nowcast
        covers the hours before it, so new-configuration nowcast data
        starts that much before the change's first cycle. Default 0.

    Returns
    -------
    list of ConfigChange
        Matching changes, in catalog order.
    """
    ofs = ofs.lower()
    shift = timedelta(hours=nowcast_shift_hours)
    return [change for change in changes
            if change.ofs == ofs and check_start < change.first_cycle_utc - shift <= end]


def _changes_spanned_by_run(prop: Any, changes: Iterable[ConfigChange]) -> list[ConfigChange]:
    """Union over the run's whichcasts of the matching changes, by time."""
    changes = list(changes)
    check_start = check_window_start(prop)
    end = _parse_run_time(prop.end_date_full)
    matched: dict[ConfigChange, None] = {}
    for shift in dict.fromkeys(_nowcast_shifts(prop)):
        for change in find_config_changes_in_window(
                prop.ofs, check_start, end, changes, nowcast_shift_hours=shift):
            matched[change] = None
    return sorted(matched, key=lambda change: change.first_cycle_utc)


def suggest_passing_windows(
        prop: Any, matched: Iterable[ConfigChange]) -> list[tuple[datetime, datetime]]:
    """
    Split the requested range into windows that each pass the check.

    A window before a change ends 1 s before the change (before the
    change minus the nowcast shift, for runs that include nowcast). A
    window after a change starts late enough that its own check window
    begins at or after the change, so the lookback and forecast reach-back
    stay on the new configuration. The gap between the two is left out.
    Empty windows are dropped.

    Parameters
    ----------
    prop : ModelProperties
        The run; see :func:`check_window_start`. Also uses
        ``end_date_full``.
    matched : iterable of ConfigChange
        Every change the run spans, as found for the same *prop*.

    Returns
    -------
    list of (datetime, datetime)
        ``(start, end)`` pairs in time order, timezone-aware UTC. Empty if
        no part of the range can pass.
    """
    start = _parse_run_time(prop.start_date_full)
    end = _parse_run_time(prop.end_date_full)
    reach = timedelta(hours=_reach_back_hours(prop))
    shifts = _nowcast_shifts(prop)
    max_shift = timedelta(hours=max(shifts))
    min_shift = timedelta(hours=min(shifts))
    one_second = timedelta(seconds=1)

    windows = []
    cursor = start
    for change in sorted(matched, key=lambda c: c.first_cycle_utc):
        before_end = min(end, change.first_cycle_utc - max_shift - one_second)
        if cursor < before_end:
            windows.append((cursor, before_end))
        cursor = max(cursor, change.first_cycle_utc - min_shift + reach)
    if cursor < end:
        windows.append((cursor, end))
    return windows


def _catalog_locations(base_path: Any) -> list[str]:
    """Every place :func:`catalog_path` looks, working directory first."""
    locations = []
    if base_path:
        locations.append(os.path.join(str(base_path), 'conf', CATALOG_FILENAME))
    locations.append(str(get_project_root() / 'conf' / CATALOG_FILENAME))
    return locations


def _format_change_details(changes: Iterable[ConfigChange]) -> str:
    """One indented block per change: the catalog row, then its source."""
    blocks = []
    for change in changes:
        fields = [_format_time(change.first_cycle_utc), change.change_type]
        if change.model_version.strip():
            fields.append(change.model_version)
        fields.append(change.description)
        blocks.append('  ' + '  '.join(fields) + f'\n    Source: {change.source}')
    return '\n'.join(blocks)


def validate_assessment_window(prop: Any, logger: Logger, ignore_dates: bool = False) -> None:
    """
    Stop the run if its window spans a model configuration change.

    Looks the run up in the catalog found by ``catalog_path(prop.path)``.
    A missing or malformed catalog, or a match, logs an error and exits;
    with *ignore_dates* each of these logs a warning and the run goes on.
    No match logs one info line.

    Parameters
    ----------
    prop : ModelProperties
        Uses ``path``, ``ofs``, ``start_date_full``, ``end_date_full``,
        ``whichcasts`` (or ``whichcast``) and ``horizonskill``.
    logger : Logger
        Where the outcome is logged.
    ignore_dates : bool, optional
        Override the check (``--Ignore_Model_Config_Change_Dates``).
        Default False.

    Raises
    ------
    SystemExit
        With code 1, when the catalog is missing or malformed or the
        window spans a change, unless *ignore_dates* is set.
    """
    path = catalog_path(prop.path)
    if not os.path.isfile(path):
        message = (
            'Model configuration change catalog not found; looked for '
            + ' and '.join(_catalog_locations(prop.path))
            + '. Copy conf/model_config_changes.csv from the installation into '
            'the working directory given with -p, as '
            '<working directory>/conf/model_config_changes.csv.')
        if ignore_dates:
            logger.warning(
                '%s Skipping the model configuration change check (%s).',
                message, _IGNORE_FLAG)
            return
        logger.error('%s Abort!', message)
        raise SystemExit(1)

    try:
        changes = load_model_config_changes(path)
    except ModelConfigCatalogError as exc:
        if ignore_dates:
            logger.warning(
                'Model configuration change catalog is invalid: %s. Skipping the '
                'model configuration change check (%s).', exc, _IGNORE_FLAG)
            return
        logger.error('Model configuration change catalog is invalid: %s. Abort!', exc)
        raise SystemExit(1) from None

    start = _parse_run_time(prop.start_date_full)
    end = _parse_run_time(prop.end_date_full)
    matched = _changes_spanned_by_run(prop, changes)
    if not matched:
        logger.info(
            'No model configuration change for %s between %s and %s '
            '(assessment window plus model data reach-back).',
            prop.ofs.upper(), _format_time(check_window_start(prop)), _format_time(end))
        return

    heading = (
        f'Assessment window {_format_time(start)} to {_format_time(end)} spans a '
        f'model configuration change for {prop.ofs.upper()}:\n'
        + _format_change_details(matched))
    if ignore_dates:
        logger.warning(
            '%s\nThe model configuration change check is overridden (%s); the run '
            'continues, and its statistics mix model configurations.',
            heading, _IGNORE_FLAG)
        return

    windows = suggest_passing_windows(prop, matched)
    if windows:
        suggestion = (
            'Split the assessment window at the configuration-change date, e.g.:\n'
            + '\n'.join(f'  {_format_time(s)} to {_format_time(e)}' for s, e in windows))
    else:
        suggestion = (
            'No part of this assessment window avoids the change; choose dates '
            'entirely before or after it.')
    logger.error(
        '%s\n%s\nTo run anyway, use %s. Abort!', heading, suggestion, _IGNORE_FLAG)
    raise SystemExit(1)
