"""Shared helper to format, write, and cache-stamp 1D station .obs files."""

import os

import pandas as pd

from ofs_skill.obs_retrieval import scalar, vector
from ofs_skill.utils import cache_manifest
from ofs_skill.utils.file_headers import series_header


def _is_numeric(val) -> bool:
    if val is None:
        return False
    try:
        float(val)
        return True
    except (TypeError, ValueError):
        return False


def _normalize_obs_date(date_str: str) -> str:
    """Convert ISO-8601 ('YYYY-MM-DDTHH:MM:SSZ') to 'YYYYMMDD-HH:MM:SS'."""
    if 'T' in date_str:
        return date_str.replace('-', '').replace('Z', '').replace('T', '-')
    return date_str


def write_obs_file(
    timeseries: pd.DataFrame | None,
    station_id: str,
    variable: str,
    name_var: str,
    ofs: str,
    start_date_full: str,
    end_date_full: str,
    output_dir: str,
    logger,
    datum_shift=None,
    obs_signature=None,
) -> bool:
    """Filter, optionally datum-shift, format, write, and stamp a .obs file.

    Returns True if a non-empty .obs file was written, False otherwise.
    Never raises, so an opportunistic .obs write cannot drop a station
    from the .ctl file.
    """
    try:
        if timeseries is None or not isinstance(timeseries, pd.DataFrame) or timeseries.empty:
            return False

        df = timeseries[timeseries['OBS'].notna()].copy()
        if df.empty:
            return False

        # scalar()/vector() compare against naive UTC datetimes; strip tzinfo
        # after converting to UTC if a provider/mock returned tz-aware stamps.
        if 'DateTime' in df.columns and isinstance(df['DateTime'].dtype, pd.DatetimeTZDtype):
            df['DateTime'] = df['DateTime'].dt.tz_convert('UTC').dt.tz_localize(None)

        if variable == 'water_level' and _is_numeric(datum_shift):
            shift = float(datum_shift)
            if shift != 0.0:
                df['OBS'] = df['OBS'] + shift
                logger.info(
                    'Applied datum shift of %s m to water_level for station %s.',
                    datum_shift, station_id,
                )

        start_fmt = _normalize_obs_date(start_date_full)
        end_fmt = _normalize_obs_date(end_date_full)

        formatted_series = (
            vector(df, start_fmt, end_fmt)
            if variable == 'currents'
            else scalar(df, start_fmt, end_fmt)
        )

        if not formatted_series or formatted_series == 'NoDataFound':
            logger.info('Formatted %s time series empty for station %s', variable, station_id)
            return False

        obs_path = os.path.join(
            output_dir, f'{station_id}_{ofs}_{name_var}_station.obs'
        )
        with open(obs_path, 'w', encoding='utf-8') as output:
            output.write(series_header(name_var))
            for line in formatted_series:
                output.write(f'{line}\n')
        logger.info('%s_%s_%s_station.obs created successfully', station_id, ofs, name_var)

        if obs_signature is not None:
            cache_manifest.record_artifact(obs_path, obs_signature, output_dir, logger)

        return True
    except Exception as ex:
        logger.warning(
            'Could not write .obs file for station %s (%s) during CTL pass; '
            'continuing with CTL entry: %s',
            station_id, variable, ex,
        )
        return False
