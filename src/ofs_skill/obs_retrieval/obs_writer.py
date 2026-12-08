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
    """
    if timeseries is None or not isinstance(timeseries, pd.DataFrame) or timeseries.empty:
        return False

    df = timeseries[timeseries['OBS'].notna()].copy()
    if df.empty:
        return False

    if variable == 'water_level' and _is_numeric(datum_shift):
        shift = float(datum_shift)
        if shift != 0.0:
            df['OBS'] = df['OBS'] + shift
            logger.info(
                'Applied datum shift of %s m to water_level for station %s.',
                datum_shift, station_id,
            )

    formatted_series = (
        vector(df, start_date_full, end_date_full)
        if variable == 'currents'
        else scalar(df, start_date_full, end_date_full)
    )

    if not formatted_series or formatted_series == 'NoDataFound':
        logger.info('Formatted %s time series empty for station %s', variable, station_id)
        return False

    obs_path = os.path.join(
        output_dir, f'{station_id}_{ofs}_{name_var}_station.obs'
    )
    try:
        with open(obs_path, 'w', encoding='utf-8') as output:
            output.write(series_header(name_var))
            for line in formatted_series:
                output.write(f'{line}\n')
        logger.info('%s_%s_%s_station.obs created successfully', station_id, ofs, name_var)
    except OSError as ex:
        logger.error('Saving station %s failed (%s): %s', station_id, obs_path, ex)
        return False

    if obs_signature is not None:
        cache_manifest.record_artifact(obs_path, obs_signature, output_dir, logger)

    return True
