"""
Filter station inventory to remove duplicates and apply station list filter.

This module filters the final inventory file to remove duplicate stations
(developed to handle stations duplicated between NDBC and CO-OPS). Precedence
is given to CO-OPS stations. Also filters by user-provided station ID list
and infers required station providers from station ID formats.
"""

import logging
import re
import sys
from logging import Logger
from typing import Any

import pandas as pd

DEFAULT_OWNERS = ('co-ops', 'ndbc', 'usgs', 'chs')

_BIN_SUFFIX_RE = re.compile(r'_b\d+$', re.IGNORECASE)
_USGS_RE = re.compile(r'^(?:usgs[-:])?\d{8,15}$', re.IGNORECASE)
_COOPS_WL_RE = re.compile(r'^\d{7}$')
_COOPS_CU_RE = re.compile(
    r'^(?=.*[a-z])(?=.*\d)[a-z0-9]{6,7}$', re.IGNORECASE
)
_CHS_HEX_RE = re.compile(r'^[0-9a-f]{24}$', re.IGNORECASE)
_NDBC_ALPHA_RE = re.compile(r'^(?=.*[a-z])[a-z0-9]{5}$', re.IGNORECASE)
_FIVE_DIGIT_RE = re.compile(r'^\d{5}$')


def parse_station_id_list(raw_ids: str) -> list[str]:
    """Split ofs_dps.conf station_id_list, stripping inline comments and quotes."""
    cleaned_lines = [
        line.split('#', 1)[0].split(';', 1)[0]
        for line in str(raw_ids).splitlines()
    ]
    cleaned = ' '.join(cleaned_lines).replace(',', ' ')
    tokens: list[str] = []
    for tok in cleaned.split():
        stripped = tok.strip().strip('\'"[]()')
        if stripped:
            tokens.append(stripped)
    return tokens


def normalize_owner_tokens(
    stationowner: str | list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Normalize a stationowner string or sequence into flat lowercase tokens."""
    if stationowner is None:
        return []
    if isinstance(stationowner, str):
        raw = stationowner
    else:
        raw = ','.join(str(s) for s in stationowner)
    return [
        t.strip().lower()
        for t in raw.replace(',', ' ').split()
        if t.strip()
    ]


def infer_owners_from_station_list(
    station_list: list[str],
    logger: Logger | None = None,
) -> list[str]:
    """Infer required station providers from station ID formats."""
    if not station_list:
        return list(DEFAULT_OWNERS)

    owners: set[str] = set()
    unrecognized: list[str] = []

    for sid in station_list:
        base_id = _BIN_SUFFIX_RE.sub('', sid.strip())
        if _USGS_RE.match(base_id):
            owners.add('usgs')
        elif _COOPS_WL_RE.match(base_id) or _COOPS_CU_RE.match(base_id):
            owners.add('co-ops')
        elif _CHS_HEX_RE.match(base_id):
            owners.add('chs')
        elif _NDBC_ALPHA_RE.match(base_id):
            owners.add('ndbc')
        elif _FIVE_DIGIT_RE.match(base_id):
            if base_id.startswith('0'):
                owners.add('chs')
            elif base_id.startswith('1'):
                owners.update(('ndbc', 'chs'))
            else:
                owners.add('ndbc')
        else:
            unrecognized.append(sid)
            owners.update(DEFAULT_OWNERS)

    inferred = [o for o in DEFAULT_OWNERS if o in owners]
    if logger is not None:
        if unrecognized:
            logger.warning(
                'Unrecognized station ID format(s) %s in station_id_list %s; '
                'querying all providers: %s',
                unrecognized,
                station_list,
                inferred,
            )
        else:
            skipped = [o for o in DEFAULT_OWNERS if o not in owners]
            logger.info(
                'Inferred station providers from station_id_list %s: %s '
                '(skipping %s)',
                station_list,
                inferred,
                skipped,
            )
    return inferred


def resolve_station_owners(
    stationowner: str | list[str] | tuple[str, ...] | None,
    station_list: list[str],
    logger: Logger | None = None,
) -> list[str]:
    """Resolve effective provider list when 'list' mode is active.

    Expands standalone ``-so list`` to only the providers inferred from
    ``station_list``, and narrows multi-provider lists (such as
    ``co-ops,ndbc,usgs,chs,list``) down to the inferred providers.
    """
    tokens = normalize_owner_tokens(stationowner)
    if 'list' not in tokens:
        return tokens

    explicit_owners = [o for o in DEFAULT_OWNERS if o in tokens]
    inferred_probe = infer_owners_from_station_list(station_list, logger=None)
    if not explicit_owners:
        effective_owners = infer_owners_from_station_list(station_list, logger)
    else:
        narrowed = [o for o in explicit_owners if o in inferred_probe]
        if narrowed:
            if narrowed != explicit_owners:
                infer_owners_from_station_list(station_list, logger)
            effective_owners = narrowed
        else:
            effective_owners = explicit_owners

    return [*effective_owners, 'list']


def resolve_prop_stationowner(
    prop: Any,
    logger: Logger | None = None,
) -> list[str]:
    """Normalize and resolve ``prop.stationowner`` in place for ``list`` mode.

    When ``'list'`` is present in ``prop.stationowner``, reads
    ``[station_IDs] station_id_list`` from ``prop.config_file`` (or the
    default configuration file), infers the required station providers, and
    updates ``prop.stationowner`` in place so every cache-manifest signature
    check across the run sees the same provider list. Non-list runs leave
    ``prop.stationowner`` unchanged and return the normalized provider list.
    """
    tokens = normalize_owner_tokens(getattr(prop, 'stationowner', None))
    if 'list' not in tokens:
        return tokens

    # pylint: disable=import-outside-toplevel
    from ofs_skill.obs_retrieval.utils import Utils

    log: Logger = (
        logger if logger is not None else logging.getLogger(__name__)
    )
    conf = getattr(prop, 'config_file', None)
    section = Utils(conf).read_config_section('station_IDs', log)
    raw_ids = (
        section.get('station_id_list', '') if section is not None else ''
    )
    station_list = parse_station_id_list(str(raw_ids))
    resolved = resolve_station_owners(tokens, station_list, logger)
    prop.stationowner = resolved
    return resolved


def filter_inventory(
    dataset: pd.DataFrame,
    station_list: list[str],
    logger: Logger
) -> pd.DataFrame:
    """
    Filter station inventory for duplicates and by station list.

    This function removes duplicate stations based on ID matches in the Name
    field (handles cases where NDBC and CO-OPS share station IDs). If a
    station_list is provided, only those stations are retained (matched
    case-insensitively while preserving each provider's canonical station ID).

    Args:
        dataset: DataFrame with columns ID, X, Y, Source, Name
        station_list: List of station IDs to filter by (empty list = no filter)
        logger: Logger instance

    Returns:
        Filtered DataFrame with duplicate stations removed

    Raises:
        SystemExit: If station_list provided but no matches found

    Note:
        The Name column is searched for duplicate IDs. When found, the first
        occurrence is kept (CO-OPS has precedence if ordered correctly).
    """
    dataset_filtered = dataset

    # Filter dataset based on input list first (case-insensitively so e.g.
    # uppercase NDBC IDs like 'CAMM2' match provider-lowercase 'camm2', and
    # before cross-provider duplicate removal so an unrequested CO-OPS gauge
    # does not drop an explicitly requested NDBC station).
    if len(station_list) > 0:
        requested_lower = {
            s.strip().lower() for s in station_list if s.strip()
        }
        keep_mask = [
            str(val).strip().lower() in requested_lower
            for val in dataset_filtered['ID']
        ]
        dataset_filtered = dataset_filtered.loc[keep_mask]
        # Handle case where the filtered df is empty
        if dataset_filtered.empty:
            logger.error(
                'No stations from the ofs_dps.conf list were found! '
                'Please update the station ID list and try again, '
                'or re-run without using the "list" option. '
                'Exiting...'
            )
            sys.exit(-1)

    names_list: list[str] = [
        '' if pd.isna(val) else str(val) for val in dataset_filtered['Name']
    ]
    ids_list: list[str] = [str(val) for val in dataset_filtered['ID']]
    droplist: list[int] = []
    for stn_id in ids_list:
        if not stn_id:
            continue
        for pos, name in enumerate(names_list):
            if name.find(stn_id) == 0:
                droplist.append(pos)
                break

    if droplist:
        unique_drop: list[int] = sorted(set(droplist))
        dataset_dropped = dataset_filtered.drop(
            dataset_filtered.index[unique_drop]
        )
    else:
        dataset_dropped = dataset_filtered.copy()

    if len(station_list) > 0:
        # Report back how many stations in the list matched the DataFrame!
        ids_in_df_lower = {
            str(val).strip().lower() for val in dataset_dropped['ID']
        }
        list_diff = [
            s for s in station_list
            if s.strip() and s.strip().lower() not in ids_in_df_lower
        ]
        if not list_diff:
            logger.info(
                'All station IDs provided in the ofs_dps.conf list '
                'were inventoried! Proceeding to check if '
                'observations are available.'
            )
        else:
            logger.warning(
                'Only some of the station IDs provided in the '
                'ofs_dps.conf list were inventoried. Here are '
                'the stations that were not found/inventoried: %s',
                list_diff
            )
            logger.info(
                'Proceeding with the subset of stations that were '
                'inventoried!'
            )

    return dataset_dropped
