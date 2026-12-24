"""
Filter station inventory to remove duplicates and apply station list filter.

This module filters the final inventory file to remove duplicate stations
(developed to handle stations duplicated between NDBC and CO-OPS). Precedence
is given to CO-OPS stations. Also filters by user-provided station ID list
and infers required station providers from station ID formats.
"""

import re
import sys
from logging import Logger

import numpy as np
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
    stationowner: str | list[str] | tuple[str, ...],
) -> list[str]:
    """Normalize a stationowner string or sequence into flat lowercase tokens."""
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
    stationowner: str | list[str] | tuple[str, ...],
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


def filter_inventory(
    dataset: pd.DataFrame,
    station_list: list[str],
    logger: Logger
) -> pd.DataFrame:
    """
    Filter station inventory for duplicates and by station list.

    This function removes duplicate stations based on ID matches in the Name
    field (handles cases where NDBC and CO-OPS share station IDs). If a
    station_list is provided, only those stations are retained.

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
    droplist: list[int] = []

    for i, id in enumerate(dataset['ID']):
        indx = dataset['Name'].str.find(id)
        if np.max(indx) == 0:
            droplist.append(*np.argwhere(indx == 0)[0])
    dataset_dropped = dataset.drop(dataset.index[droplist])

    # Filter dataset based on input list
    if len(station_list) > 0:
        dataset_dropped = dataset_dropped[
            dataset_dropped['ID'].isin(station_list)
        ]
        # Handle case where either the filtered df is empty
        if dataset_dropped.empty:
            logger.error(
                'No stations from the ofs_dps.conf list were found! '
                'Please update the station ID list and try again, '
                'or re-run without using the "list" option. '
                'Exiting...'
            )
            sys.exit(-1)

        # Report back how many stations in the list matched the DataFrame!
        # Get list of unique IDs from the filtered DataFrame
        ids_in_df = list(dataset_dropped['ID'].unique())
        if len(ids_in_df) == len(station_list):
            logger.info(
                'All station IDs provided in the ofs_dps.conf list '
                'were inventoried! Proceeding to check if '
                'observations are available.'
            )
        else:
            # Find the difference with the original station_list
            list_diff = list(set(station_list) - set(ids_in_df))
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
