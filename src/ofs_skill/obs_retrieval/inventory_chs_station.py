"""
Create inventory of CHS (Canadian Hydrographic Service) stations.

This module retrieves and parses the CHS station metadata XML to create
an inventory of all buoy stations within specified geographic bounds.

@author: PWL
Created on Wed Feb  4 16:58:00 2026
"""

from logging import Logger

import pandas as pd
from searvey._chs_api import get_chs_stations

from ofs_skill.obs_retrieval.ofs_geometry import split_longitude_bounds


def inventory_chs_station(
    lat1: float,
    lat2: float,
    lon1: float,
    lon2: float,
    logger: Logger
) -> pd.DataFrame | None:
    """
    Create inventory of all CHS stations within geographic bounds.

    This function retrieves the CHS station metadata XML and filters
    stations to those within the specified lat/lon bounding box.

    Args:
        lat1: Minimum latitude
        lat2: Maximum latitude
        lon1: Minimum longitude
        lon2: Maximum longitude (above 180 if the extent crosses the
            date line)
        logger: Logger instance for logging messages

    Returns:
        DataFrame with columns:
            - ID: Station ID
            - X: Longitude
            - Y: Latitude
            - Source: Data source ('CHS')
            - Name: Station name
            - operating: Whether CHS still records at this station
        Returns None if metadata download fails.

    Note:
        The inputs for this function can either be entered manually or
        obtained from ofs_geometry output. This output is used by
        ofs_inventory.py to create the final data inventory.
    """
    lat1, lat2, lon1, lon2 = (
        float(lat1),
        float(lat2),
        float(lon1),
        float(lon2),
    )

    try:
        logger.info('Calling CHS service for inventory...')
        # One request per side of the date line; a single request otherwise.
        data = pd.concat([
            get_chs_stations(
                lon_min=lon_min, lon_max=lon_max,
                lat_min=lat1, lat_max=lat2,
            )
            for lon_min, lon_max in split_longitude_bounds(lon1, lon2)
        ], ignore_index=True)
    except Exception as ex:
        logger.error('CHS data download failed! Error: %s', ex)
        return None

    if data.empty:
        logger.info('No CHS stations found within bounding box')
        return None

    codes_per_station = data['timeSeries'].apply(
        lambda ts_list: {ts['code'] for ts in ts_list}
        if isinstance(ts_list, list) else set()
    )

    inventory_chs = pd.DataFrame(
        {
            'ID': data['code'],
            'X': data['longitude'],
            'Y': data['latitude'],
            'Source': 'CHS',
            'Name': data['officialName'],
            # A station advertises a time series for as long as its
            # metadata entry exists, which outlives the station: the
            # has_* flags below say what it measures, not whether it is
            # still recording. Decommissioned stations return nothing for
            # any window, so carrying this through lets the retrieval
            # stage skip them instead of spending ~8 requests each
            # against a 30 req/min budget to discover they are empty.
            'operating': data['operating'].astype(bool),
            'has_wl': codes_per_station.apply(
                lambda c: 'wlo' in c),
            'has_temp': codes_per_station.apply(
                lambda c: bool(c & {'wt1', 'wt2'})),
            'has_salt': codes_per_station.apply(
                lambda c: bool(c & {'ws1', 'ws2'})),
            'has_cu': codes_per_station.apply(
                lambda c: bool(c & {'wcs1', 'wcs2'})
                and bool(c & {'wcd1', 'wcd2'})),
        }
    )

    logger.info('inventory_chs_station.py ran successfully')

    return inventory_chs
