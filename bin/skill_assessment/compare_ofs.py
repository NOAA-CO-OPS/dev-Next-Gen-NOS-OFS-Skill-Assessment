"""OFS Skill Assessment Comparison Tool.

This script compares the performance of two to four Operational Forecast Systems
(OFS) — or station-vs-field configurations — by evaluating them on a shared set
of overlapping stations. The workflow includes:
1. Identifying overlapping stations via shapefile intersection.
2. Isolating the assessment to only those overlapping stations by copying
   the restricted inventory and clearing binary caches.
3. Running 1D skill assessments (`create_1dplot`) for each model (or skipping
   any model whose required 1D output files are already present when `-skip`
   is specified).
4. Generating comparative Plotly time series for paired variables.
5. Generating Plotly statistical comparisons (RMSE, Bias, Central Frequency)
   across all stations, including station-by-station horizontal Cleveland dot
   plots and pairwise 1:1 scatter grids with an interactive RMSE/Bias/Central
   Frequency toggle (1 panel for 2 models, 1x3
   grid for 3 models, 2x3 grid for 4 models), optional
   grouped bar charts, and interactive Map views with dropdowns.

Created on Mon Jul  6 13:58:20 2026
@author: PWL
"""

import argparse
import contextlib
import glob
import html
import inspect
import itertools
import json
import logging.config
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ofs_skill.model_processing import check_model_files, model_properties
from ofs_skill.utils import cache_manifest

_VAR_MAP = {
    'water_level': 'wl',
    'water_temperature': 'temp',
    'salinity': 'salt',
    'currents': 'cu',
}

_CAST_KEYWORDS = {
    'nowcast': 'Nowcast',
    'forecast_b': 'Forecast (B)',
    'forecast_a': 'Forecast (A)',
    'hindcast': 'Hindcast',
}

_TRUTHY_FLAGS = {'true', '1', '1.0', 'yes', 't'}

_VIRTUAL_BIN_RE = re.compile(r'^(.+)_b\d+$', re.IGNORECASE)
_CHS_UUID_RE = re.compile(r'^[0-9a-f]{24}$', re.IGNORECASE)
_SKILL_CSV_PREFIX_TOKENS = (
    'all_',
    'water_level',
    'water_temperature',
    'temperature',
    'salinity',
    'currents',
)

_WL_ONLY_OFSES = frozenset({'stofs_2d_glo'})
_WL_VAR_TOKENS = frozenset(
    {'water_level', 'wl', 'water_level_hw', 'water_level_lw'}
)


def _ofs_supports_variable(ofs_name, var_name):
    """Return True when ofs_name supports the requested variable."""
    ofs_clean = str(ofs_name or '').strip().lower()
    if ofs_clean in _WL_ONLY_OFSES:
        return str(var_name or '').strip().lower() in _WL_VAR_TOKENS
    return True


def _supported_vars_for_ofs(ofs_name, variables):
    """Filter variable names to those supported by ofs_name."""
    return [v for v in variables if _ofs_supports_variable(ofs_name, v)]


def _base_station_id(station_id):
    """Strip CO-OPS virtual ADCP bin suffix (e.g. 'cb0102_b01' -> 'cb0102')."""
    text = str(station_id or '').strip()
    match = _VIRTUAL_BIN_RE.match(text)
    return match.group(1) if match else text


def _station_in_overlap(station_id, overlap_ids):
    """Return True when station_id (or its parent ADCP ID) belongs to overlap_ids."""
    if overlap_ids is None:
        return True
    sid = str(station_id or '').strip()
    return sid in overlap_ids or _base_station_id(sid) in overlap_ids


def _is_ofs_skill_csv(filename, ofs):
    """Return True if filename is a 1D skill CSV belonging specifically to ofs."""
    lower = os.path.basename(filename).lower()
    if not lower.endswith('.csv') or 'skill_2d' in lower:
        return False
    prefix = f'skill_{ofs.lower()}_'
    if not lower.startswith(prefix):
        return False
    rem = lower[len(prefix) :]
    return any(rem.startswith(tok) for tok in _SKILL_CSV_PREFIX_TOKENS)

_FILETYPE_LABELS = {
    'stations': 'station files',
    'fields': 'field files',
}

_FALLBACK_UNITS = {
    'wl': 'm',
    'temp': '°C',
    'salt': 'PSU',
    'cu': 'm/s',
    'cu_dir': 'deg',
}

# Colorblind-safe palette for up to 4 compared models (red is reserved for Obs)
_MODEL_COLORS = [
    '#d55e00',  # Vermilion / burnt orange
    '#0072b2',  # Blue
    '#009e73',  # Bluish green
    '#6a3d9a',  # Deep purple
]

_MODEL_SYMBOLS = [
    'circle',
    'diamond',
    'square',
    'triangle-up',
]

_PLOT_FONT = 'Open Sans'

# Cohesive slate & crimson UI palette for publication-grade figures
_TEXT_PRIMARY = '#0f172a'
_TEXT_SECONDARY = '#334155'
_TEXT_MUTED = '#64748b'
_AXIS_LINE = '#cbd5e1'
_GRID_LINE = 'rgba(226, 232, 240, 0.85)'
_SPREAD_LINE = '#94a3b8'
_CRIMSON = '#dc2626'
_PASS_TINT = 'rgba(16, 185, 129, 0.08)'
_PANEL_BG = 'rgba(248, 250, 252, 0.96)'
_PANEL_BORDER = '#e2e8f0'
_PNG_EXPORT_SCALE = 2
_TIE_COLOR = '#64748b'
_SPREAD_COLORSCALE = [
    [0.0, '#fef9c3'],
    [0.3, '#fdba74'],
    [0.65, '#ea580c'],
    [1.0, '#991b1b'],
]


class MockProp:  # pylint: disable=too-few-public-methods
    """Mock model property container holding path information."""

    def __init__(self, path):
        self.path = path


def _extract_scalar(val):
    """Force output to be a pure Python float to avoid pandas Series ambiguity."""
    try:
        if hasattr(val, 'iloc'):
            return float(val.iloc[0])
        if isinstance(val, list | tuple):
            return float(val[0])
        return float(val)
    except (ValueError, TypeError, IndexError, AttributeError):
        return 0.0


def _normalize_iso_date(value):
    """Canonicalize date strings to uppercase ISO format for comparison."""
    if value is None:
        return None
    text = str(value).strip().upper()
    if len(text) == 17 and text[8] == '-':
        return f'{text[:4]}-{text[4:6]}-{text[6:8]}T{text[9:]}Z'
    return text


def _format_run_command(argv=None):
    """Format the CLI invocation string for logging at the top of the run log."""
    tokens = list(sys.argv if argv is None else argv)
    exe = os.path.basename(sys.executable or 'python')
    full_tokens = [exe, *tokens] if tokens else [exe]
    if os.name == 'nt':
        return subprocess.list2cmdline(full_tokens)
    return shlex.join(full_tokens)


def fetch_error_range(short_var, base_path, logger):
    """Retrieve error target threshold for a short variable name."""
    try:
        # pylint: disable=import-outside-toplevel
        from ofs_skill.visualization.plotting_functions import get_error_range

        val = get_error_range(short_var, MockProp(base_path), logger)[0]
        return _extract_scalar(val)
    except ImportError:
        pass

    try:
        # pylint: disable=import-outside-toplevel
        from plotting_functions import get_error_range

        val = get_error_range(short_var, MockProp(base_path), logger)[0]
        return _extract_scalar(val)
    except ImportError:
        pass

    logger.warning(
        'Could not import get_error_range. Using direct CSV fallback for target error.'
    )
    config_path = os.path.join(base_path, 'conf', 'error_ranges.csv')
    defaults = {
        'salt': 3.5,
        'temp': 3.0,
        'wl': 0.15,
        'cu': 0.26,
        'ice_conc': 10.0,
        'cu_dir': 22.5,
    }

    if os.path.exists(config_path):
        try:
            df_err = pd.read_csv(config_path)
            match = df_err[df_err['name_var'] == short_var]
            if not match.empty:
                col = 'x1' if 'x1' in match.columns else 'X1'
                return float(match.iloc[0][col])
        except (KeyError, ValueError, OSError, pd.errors.EmptyDataError) as err:
            logger.warning('Error reading %s: %s', config_path, err)

    return defaults.get(short_var, 0.0)


def _collect_cli_models(args, logger=None):
    """Validate and collect 2 to 4 (ofs, filetype) pairs from CLI arguments."""
    slots = [
        (args.ofs1, args.filetype1),
        (args.ofs2, args.filetype2),
        (getattr(args, 'ofs3', None), getattr(args, 'filetype3', 'stations')),
        (getattr(args, 'ofs4', None), getattr(args, 'filetype4', 'stations')),
    ]
    raw_models = []
    for ofs_val, ft_val in slots:
        if ofs_val is not None and str(ofs_val).strip():
            ofs_clean = str(ofs_val).strip().lower()
            ft_clean = str(ft_val or 'stations').strip().lower()
            raw_models.append((ofs_clean, ft_clean))

    if len(raw_models) < 2:
        msg = 'At least two OFS models must be specified for comparison.'
        if logger is not None:
            logger.error(msg)
        else:
            print(f'CRITICAL ERROR: {msg}')
        sys.exit(1)

    if len(set(raw_models)) != len(raw_models):
        msg = (
            'Duplicate (OFS, filetype) entries detected. Each compared model '
            'slot must have a distinct OFS name or filetype.'
        )
        if logger is not None:
            logger.error(msg)
        else:
            print(f'CRITICAL ERROR: {msg}')
        sys.exit(1)

    for ofs_clean, ft_clean in raw_models:
        if ofs_clean == 'stofs_2d_glo' and ft_clean != 'stations':
            msg = (
                "STOFS_2D_GLO is only available as 'stations' output files "
                f"(received filetype '{ft_clean}')."
            )
            if logger is not None:
                logger.error(msg)
            else:
                print(f'CRITICAL ERROR: {msg}')
            sys.exit(1)

    return _resolve_models(raw_models)


def _resolve_models(raw_models):
    """Build metadata dicts (key, label, short, axis_name, color) for 2-4 models."""
    ofs_counts = Counter(ofs for ofs, _ in raw_models)
    models = []
    for idx, (ofs, filetype) in enumerate(raw_models):
        dup = ofs_counts[ofs] > 1
        ft_label = _FILETYPE_LABELS.get(filetype.lower(), filetype)
        key = f'{ofs}_{filetype}' if dup else ofs
        label = f'{ofs.upper()} ({ft_label})'
        short = label if dup else ofs.upper()
        models.append(
            {
                'ofs': ofs,
                'filetype': filetype,
                'ft_label': ft_label,
                'key': key,
                'label': label,
                'short': short,
                'axis_name': ofs.upper(),
                'color': _MODEL_COLORS[idx % len(_MODEL_COLORS)],
                'symbol': _MODEL_SYMBOLS[idx % len(_MODEL_SYMBOLS)],
            }
        )
    return models


def _resolve_model_keys(ofs1, ofs2, filetype1, filetype2):
    """Backwards-compatible 2-model helper returning keys and display labels."""
    m1, m2 = _resolve_models([(ofs1, filetype1), (ofs2, filetype2)])
    return (
        m1['key'],
        m2['key'],
        m1['label'],
        m2['label'],
        m1['short'],
        m2['short'],
    )


def _get_overlap_shps(models):
    """Determine shapefile list to intersect while preserving 2-model naming."""
    if len(models) == 2:
        return [models[0]['ofs'], models[1]['ofs']]
    unique_ofses = list(dict.fromkeys(m['ofs'] for m in models))
    if len(unique_ofses) == 1:
        return [unique_ofses[0], unique_ofses[0]]
    return unique_ofses


def _format_models_header(models, max_per_line=2):
    """Format 'M1 vs M2 vs ...' subtitle, wrapping cleanly when >2 models."""
    labels = [m['label'] for m in models]
    if len(labels) <= max_per_line:
        return ' vs '.join(labels)
    lines = []
    for i in range(0, len(labels), max_per_line):
        chunk = ' vs '.join(labels[i : i + max_per_line])
        if i + max_per_line < len(labels):
            chunk += ' vs'
        lines.append(chunk)
    return '<br>'.join(lines)


def _filter_stations_for_variable(inventory, station_col, short_var, all_stations):
    """Filter overlap inventory stations using the variable's `has_<short_var>` flag."""
    flag_col = f'has_{short_var}'
    if flag_col not in inventory.columns:
        return all_stations

    has_var_mask = (
        inventory[flag_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(_TRUTHY_FLAGS)
    )
    return (
        inventory.loc[has_var_mask, station_col]
        .astype(str)
        .unique()
        .tolist()
    )


def _extract_cu_depth_bins(found_files, prefix, suffix):
    """Dynamically extract unique depth bins from matched current files."""
    depth_bins = []
    for filepath in found_files:
        basename = os.path.basename(filepath)
        if basename.startswith(prefix) and suffix in basename:
            full_node_str = basename[len(prefix) :].split(suffix)[0]
            depth_bin = full_node_str.split('_')[0]
            if depth_bin not in depth_bins:
                depth_bins.append(depth_bin)
    return depth_bins


def _write_figure_html(fig, out_path, scale=_PNG_EXPORT_SCALE):
    """Write interactive Plotly HTML with high-DPI camera-button PNG export options."""
    stem = os.path.basename(out_path).removesuffix('.html')
    opts = {
        'format': 'png',
        'filename': stem,
        'scale': scale,
    }
    if getattr(fig.layout, 'height', None):
        opts['height'] = int(fig.layout.height)
    if getattr(fig.layout, 'width', None):
        opts['width'] = int(fig.layout.width)
    fig.write_html(out_path, config={'toImageButtonOptions': opts})


def _build_gapped_line_xy(dt_series, val_series):
    """Build native-cadence (x, y, mode) lists, inserting None breaks on data outages."""
    frame = pd.DataFrame({'dt': dt_series, 'val': val_series})
    frame['dt'] = pd.to_datetime(frame['dt'], errors='coerce')
    frame['val'] = pd.to_numeric(frame['val'], errors='coerce')
    frame = (
        frame[
            frame['dt'].notna()
            & frame['val'].notna()
            & frame['val'].map(lambda v: math.isfinite(float(v)))
        ]
        .sort_values(by='dt', kind='mergesort')
        .reset_index(drop=True)
    )
    if frame.empty:
        return [], [], 'lines'

    dts = frame['dt'].tolist()
    vals = [float(v) for v in frame['val'].tolist()]
    if len(dts) == 1:
        return dts, vals, 'lines+markers'

    pos_diffs = sorted(
        (dts[idx] - dts[idx - 1]).total_seconds()
        for idx in range(1, len(dts))
        if (dts[idx] - dts[idx - 1]).total_seconds() > 0
    )
    median_sec = pos_diffs[len(pos_diffs) // 2] if pos_diffs else 3600.0
    gap_limit_sec = max(median_sec * 3.5, 3.0 * 3600.0)

    out_x = [dts[0]]
    out_y = [vals[0]]
    has_segment = False
    for idx in range(1, len(dts)):
        dt_sec = (dts[idx] - dts[idx - 1]).total_seconds()
        if dt_sec > gap_limit_sec:
            out_x.append(dts[idx])
            out_y.append(None)
        else:
            has_segment = True
        out_x.append(dts[idx])
        out_y.append(vals[idx])

    return out_x, out_y, ('lines' if has_segment else 'lines+markers')


def _load_wl_datum_fail_stations(control_dir, ofs_name, logger=None):
    """Return the set of Station IDs with failed datum conversion for ofs_name."""
    if not control_dir:
        return set()
    report_path = os.path.join(
        control_dir, f'{str(ofs_name).strip().lower()}_wl_datum_report.csv'
    )
    if not os.path.isfile(report_path) or os.path.getsize(report_path) == 0:
        return set()
    try:
        df_rep = pd.read_csv(report_path, dtype={'Station ID': str})
    except (OSError, ValueError, pd.errors.EmptyDataError) as err:
        if logger is not None:
            logger.warning(
                'Could not read datum report %s: %s', report_path, err
            )
        return set()

    if (
        'Station ID' not in df_rep.columns
        or 'Datum conversion pass/fail' not in df_rep.columns
    ):
        return set()

    fail_mask = (
        df_rep['Datum conversion pass/fail']
        .astype(str)
        .str.strip()
        .str.lower()
        .eq('fail')
    )
    return {
        s.removesuffix('.0')
        for s in df_rep.loc[fail_mask, 'Station ID']
        .dropna()
        .astype(str)
        .str.strip()
        if s
    }


def _normalize_lon_series_180(series):
    """Wrap numeric longitudes (including 0..360 extents) into [-180, 180]."""
    nums = pd.to_numeric(series, errors='coerce')
    return ((nums + 180.0) % 360.0) - 180.0


def _dateline_aware_lon_center_and_span(lon_series):
    """Return (center_lon_180, lon_span_deg, sort_lons) handling 180 deg crossings."""
    norm_all = _normalize_lon_series_180(lon_series)
    lons_180 = norm_all.dropna()
    if lons_180.empty:
        return 0.0, 0.0, norm_all

    span_180 = float(lons_180.max() - lons_180.min())
    lons_360 = lons_180 % 360.0
    span_360 = float(lons_360.max() - lons_360.min())

    if span_360 + 1e-6 < span_180:
        mid_360 = 0.5 * float(lons_360.min() + lons_360.max())
        center_lon = ((mid_360 + 180.0) % 360.0) - 180.0
        return center_lon, span_360, (norm_all % 360.0)

    center_lon = 0.5 * float(lons_180.min() + lons_180.max())
    return center_lon, span_180, norm_all


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def generate_comparisons(
    models,
    overlap_csv,
    var_selection,
    whichcasts,
    home_path,
    datum,
    start_date,
    end_date,
    dir_params,
    logger,
):
    """Ingest paired datasets for overlapping stations and create interactive Plotly time series."""
    start_str = start_date.replace('T', ' ').replace('Z', '')
    end_str = end_date.replace('T', ' ').replace('Z', '')

    logger.info('--- Starting Comparison Plotting ---')

    try:
        inventory = pd.read_csv(overlap_csv, dtype={'ID': str, 'Unnamed: 0': str})
        station_col = 'ID' if 'ID' in inventory.columns else inventory.columns[0]
        overlap_stations = inventory[station_col].astype(str).unique().tolist()
    except (KeyError, ValueError, OSError, pd.errors.EmptyDataError) as err:
        logger.error('Failed to read inventory CSV: %s', err)
        sys.exit(1)

    data_dir = dir_params.get('data_dir', 'data')
    skill_dir = dir_params.get('skill_dir', 'skill')
    pair_dir_name = dir_params.get('1d_pair_dir', '1d_pair')
    visual_dir_name = dir_params.get('visual_dir', 'visual')

    pair_dir = os.path.join(home_path, data_dir, skill_dir, pair_dir_name)
    comparisons_root = os.path.join(
        home_path, data_dir, visual_dir_name, 'comparisons'
    )
    visual_dir = os.path.join(comparisons_root, 'time_series')
    os.makedirs(visual_dir, exist_ok=True)
    control_dir = os.path.join(
        home_path, dir_params.get('control_files_dir', 'control_files')
    )
    datum_fails_by_ofs = {
        m['ofs']: _load_wl_datum_fail_stations(control_dir, m['ofs'], logger)
        for m in models
    }

    comp_prefix = '_vs_'.join(m['key'] for m in models)

    vars_to_process = [v.strip() for v in var_selection.split(',') if v.strip()]
    casts_to_process = [c.strip() for c in whichcasts.split(',') if c.strip()]

    generated_any_plots = False

    for var in vars_to_process:
        display_var = var.replace('_', ' ').title()
        short_var = _VAR_MAP.get(var, var)
        var_models = [
            m for m in models if _ofs_supports_variable(m['ofs'], var)
        ]
        if len(var_models) < 2:
            logger.info(
                'Fewer than 2 compared models support %s; '
                'skipping %s time series comparisons.',
                var,
                var,
            )
            continue

        var_stations = _filter_stations_for_variable(
            inventory, station_col, short_var, overlap_stations
        )
        if not var_stations:
            logger.info(
                'No overlapping inventory stations flagged with has_%s=True; '
                'skipping %s time series comparisons.',
                short_var,
                var,
            )
            continue

        if short_var == 'wl':
            y_title = f'Water Level<br><i>meters ({datum})</i>' if datum else 'Water Level<br><i>meters</i>'
            unit = 'm'
        elif short_var == 'temp':
            y_title = 'Water Temperature<br>(<i>°C</i>)'
            unit = '°C'
        elif short_var == 'cu':
            y_title = 'Current Speed<br>(<i>knots</i>)'
            unit = 'knots'
        elif short_var == 'salt':
            y_title = 'Salinity<br>(<i>PSU</i>)'
            unit = 'PSU'
        else:
            y_title = display_var
            unit = ''

        if short_var == 'cu':
            col_names = [
                'Julian',
                'year',
                'month',
                'day',
                'hour',
                'minute',
                'OBS_SPD',
                'OFS_SPD',
                'BIAS_SPD',
                'OBS_DIR',
                'OFS_DIR',
                'BIAS_DIR',
            ]
        else:
            col_names = [
                'Julian',
                'year',
                'month',
                'day',
                'hour',
                'minute',
                'OBS',
                'OFS',
                'BIAS',
            ]

        x1 = fetch_error_range(short_var, home_path, logger)
        if short_var == 'cu':
            x1 *= 1.943844

        for cast in casts_to_process:
            cast_file = cast.lower()
            cast_title = cast_file.replace('_b', '')

            for station in var_stations:
                if short_var == 'cu':
                    found_by_key = {}
                    missing_labels = []
                    all_bins = []
                    for m in var_models:
                        wildcard = os.path.join(
                            pair_dir,
                            f"{m['ofs']}_{short_var}_{station}_*_{cast}_{m['filetype']}_pair.int",
                        )
                        found = glob.glob(wildcard)
                        if found:
                            found_by_key[m['key']] = found
                            bins_m = _extract_cu_depth_bins(
                                found,
                                prefix=f"{m['ofs']}_{short_var}_{station}_",
                                suffix=f'_{cast}_',
                            )
                            all_bins.extend(bins_m)
                        else:
                            missing_labels.append(m['label'])

                    if len(found_by_key) < 2:
                        logger.warning(
                            'Missing %s (%s) pair files for station %s: '
                            'missing in %s. Skipping.',
                            short_var,
                            cast,
                            station,
                            ' and '.join(missing_labels),
                        )
                        continue

                    depth_bins = list(dict.fromkeys(all_bins))
                else:
                    depth_bins = ['']

                for depth_bin in depth_bins:
                    station_key = (
                        f'{station}_{depth_bin}'
                        if (short_var == 'cu' and depth_bin)
                        else station
                    )

                    logger.info(
                        'Processing comparison for %s, variable %s, cast %s',
                        station_key,
                        short_var,
                        cast,
                    )

                    matched_models = []
                    missing_labels = []
                    for m in var_models:
                        if short_var == 'cu' and depth_bin:
                            pattern = os.path.join(
                                pair_dir,
                                f"{m['ofs']}_{short_var}_{station}_{depth_bin}_*_"
                                f"{cast}_{m['filetype']}_pair.int",
                            )
                        else:
                            pattern = os.path.join(
                                pair_dir,
                                f"{m['ofs']}_{short_var}_{station}_*_"
                                f"{cast}_{m['filetype']}_pair.int",
                            )
                        m_files = glob.glob(pattern)
                        if m_files:
                            matched_models.append((m, m_files[0]))
                        else:
                            missing_labels.append(m['label'])

                    if len(matched_models) < 2:
                        logger.warning(
                            'Missing %s (%s) pair files for station %s: '
                            'missing in %s. Skipping.',
                            short_var,
                            cast,
                            station_key,
                            ' and '.join(missing_labels),
                        )
                        continue

                    if missing_labels:
                        logger.warning(
                            'Partial %s (%s) pair files for station %s: '
                            'missing in %s. Plotting %d available models.',
                            short_var,
                            cast,
                            station_key,
                            ' and '.join(missing_labels),
                            len(matched_models),
                        )

                    try:
                        date_cols = ['year', 'month', 'day', 'hour', 'minute']
                        obs_merged = None
                        obs_cols = []
                        model_series_by_key = {}
                        active_models = []

                        for m, filepath in matched_models:
                            df_m = pd.read_csv(
                                filepath, sep=r'\s+', names=col_names, header=0
                            )
                            df_m['DateTime'] = pd.to_datetime(
                                df_m[date_cols], errors='coerce'
                            )
                            if short_var == 'cu':
                                df_m['OBS'] = (
                                    pd.to_numeric(
                                        df_m['OBS_SPD'], errors='coerce'
                                    )
                                    * 1.943844
                                )
                                df_m['OFS'] = (
                                    pd.to_numeric(
                                        df_m['OFS_SPD'], errors='coerce'
                                    )
                                    * 1.943844
                                )
                            else:
                                df_m['OBS'] = pd.to_numeric(
                                    df_m['OBS'], errors='coerce'
                                )
                                df_m['OFS'] = pd.to_numeric(
                                    df_m['OFS'], errors='coerce'
                                )

                            df_m = (
                                df_m[
                                    df_m['DateTime'].notna()
                                    & df_m['OBS'].notna()
                                    & df_m['OFS'].notna()
                                ]
                                .sort_values(by='DateTime', kind='mergesort')
                                .drop_duplicates(subset=['DateTime'])
                                .reset_index(drop=True)
                            )
                            if df_m.empty:
                                continue

                            df_m['Error'] = df_m['OFS'] - df_m['OBS']
                            model_series_by_key[m['key']] = df_m[
                                ['DateTime', 'OBS', 'OFS', 'Error']
                            ]

                            obs_col = f"_obs_{m['key']}"
                            obs_part = df_m[['DateTime', 'OBS']].rename(
                                columns={'OBS': obs_col}
                            )
                            obs_cols.append(obs_col)
                            if obs_merged is None:
                                obs_merged = obs_part
                            else:
                                obs_merged = pd.merge(
                                    obs_merged,
                                    obs_part,
                                    on='DateTime',
                                    how='outer',
                                )
                            active_models.append(m)

                        if (
                            len(active_models) < 2
                            or obs_merged is None
                            or obs_merged.empty
                        ):
                            logger.warning(
                                'No overlapping timeframe for %s. Skipping.',
                                station_key,
                            )
                            continue

                        model_spans = [
                            (
                                model_series_by_key[m['key']]['DateTime'].iloc[0],
                                model_series_by_key[m['key']]['DateTime'].iloc[-1],
                            )
                            for m in active_models
                        ]
                        has_temporal_overlap = any(
                            max(s1, s2) <= min(e1, e2)
                            for (s1, e1), (s2, e2) in itertools.combinations(
                                model_spans, 2
                            )
                        )
                        if not has_temporal_overlap:
                            logger.warning(
                                'No overlapping timeframe for %s. Skipping.',
                                station_key,
                            )
                            continue

                        obs_merged = obs_merged.sort_values(
                            by='DateTime', kind='mergesort'
                        ).reset_index(drop=True)
                        obs_merged['OBS'] = (
                            obs_merged[obs_cols].bfill(axis=1).iloc[:, 0]
                        )
                        obs_merged = obs_merged[
                            obs_merged['OBS'].notna()
                        ].reset_index(drop=True)
                        if obs_merged.empty:
                            logger.warning(
                                'No overlapping timeframe for %s. Skipping.',
                                station_key,
                            )
                            continue

                        generated_any_plots = True

                        hover_tmpl = (
                            '<b>Time:</b> %{x|%m/%d/%Y %H:%M}'
                            f'<br><b>%{{data.name}}:</b> %{{y:.2f}} {unit}<extra></extra>'
                        )

                        fig_ts = make_subplots(
                            rows=2,
                            cols=1,
                            shared_xaxes=True,
                            vertical_spacing=0.08,
                            row_heights=[0.7, 0.3],
                        )

                        obs_x, obs_y, obs_mode = _build_gapped_line_xy(
                            obs_merged['DateTime'], obs_merged['OBS']
                        )
                        fig_ts.add_trace(
                            go.Scatter(
                                x=obs_x,
                                y=obs_y,
                                name='Observation',
                                mode=obs_mode,
                                hovertemplate=hover_tmpl,
                                line=dict(color='red', width=2),
                                marker=dict(color='red', size=5),
                            ),
                            row=1,
                            col=1,
                        )

                        for m in active_models:
                            df_m_ts = model_series_by_key[m['key']]
                            mod_x, mod_y, mod_mode = _build_gapped_line_xy(
                                df_m_ts['DateTime'], df_m_ts['OFS']
                            )
                            fig_ts.add_trace(
                                go.Scatter(
                                    x=mod_x,
                                    y=mod_y,
                                    name=m['label'],
                                    mode=mod_mode,
                                    hovertemplate=hover_tmpl,
                                    line=dict(color=m['color'], width=1.5),
                                    marker=dict(color=m['color'], size=5),
                                    opacity=0.8,
                                    legendgroup=m['key'],
                                ),
                                row=1,
                                col=1,
                            )

                        min_dt = obs_merged['DateTime'].min()
                        max_dt = obs_merged['DateTime'].max()

                        if x1 > 0:
                            x2 = x1 * 2
                            fig_ts.add_trace(
                                go.Scatter(
                                    x=[min_dt, max_dt, max_dt, min_dt],
                                    y=[x1, x1, -x1, -x1],
                                    fill='toself',
                                    fillcolor='rgba(255, 165, 0, 0.3)',
                                    line=dict(color='rgba(255,255,255,0)'),
                                    name=f'Target Error (±{x1:.2f} {unit})',
                                    hoverinfo='skip',
                                ),
                                row=2,
                                col=1,
                            )
                            fig_ts.add_trace(
                                go.Scatter(
                                    x=[min_dt, max_dt, max_dt, min_dt],
                                    y=[x2, x2, -x2, -x2],
                                    fill='toself',
                                    fillcolor='rgba(255, 0, 0, 0.15)',
                                    line=dict(color='rgba(255,255,255,0)'),
                                    name=f'2x Target Error (±{x2:.2f} {unit})',
                                    hoverinfo='skip',
                                ),
                                row=2,
                                col=1,
                            )

                        fig_ts.add_trace(
                            go.Scatter(
                                x=[min_dt, max_dt],
                                y=[0, 0],
                                mode='lines',
                                name='Zero Error',
                                showlegend=False,
                                hoverinfo='skip',
                                line=dict(color='black', dash='dash', width=1),
                            ),
                            row=2,
                            col=1,
                        )

                        for m in active_models:
                            df_m_ts = model_series_by_key[m['key']]
                            err_x, err_y, err_mode = _build_gapped_line_xy(
                                df_m_ts['DateTime'], df_m_ts['Error']
                            )
                            fig_ts.add_trace(
                                go.Scatter(
                                    x=err_x,
                                    y=err_y,
                                    name=f"{m['label']} Error",
                                    mode=err_mode,
                                    hovertemplate=hover_tmpl,
                                    line=dict(color=m['color'], width=1.5),
                                    marker=dict(color=m['color'], size=5),
                                    opacity=0.8,
                                    showlegend=False,
                                    legendgroup=m['key'],
                                ),
                                row=2,
                                col=1,
                            )

                        if len(active_models) == 2:
                            models_sub = (
                                f"{active_models[0]['label']} vs "
                                f"{active_models[1]['label']} | "
                                f'{start_str} to {end_str}'
                            )
                            ts_top_margin = 155
                            ts_width = 900
                            ts_height = 780
                            ts_legend_size = 15
                        else:
                            models_line = _format_models_header(
                                active_models, max_per_line=3
                            )
                            models_sub = (
                                f'{models_line}<br>{start_str} to {end_str}'
                            )
                            ts_top_margin = (
                                190 if len(active_models) == 3 else 210
                            )
                            ts_width = 980
                            ts_height = 820
                            ts_legend_size = 14

                        ts_title = (
                            f'<span style="color:{_TEXT_PRIMARY}"><b>Time Series Comparison: '
                            f'{station_key} — {display_var} ({cast_title})</b></span><br>'
                            f'<span style="font-size:14px;color:{_TEXT_SECONDARY}">{models_sub}</span>'
                        )
                        fig_ts.update_layout(
                            title=dict(
                                text=ts_title,
                                font=dict(
                                    size=18, color=_TEXT_PRIMARY, family=_PLOT_FONT
                                ),
                                y=0.98,
                                x=0.5,
                                xanchor='center',
                                yanchor='top',
                            ),
                            font=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY),
                            template='plotly_white',
                            hovermode='x unified',
                            hoverlabel=dict(
                                bgcolor='white',
                                bordercolor=_PANEL_BORDER,
                                font=dict(
                                    family=_PLOT_FONT, size=13, color=_TEXT_PRIMARY
                                ),
                            ),
                            legend=dict(
                                orientation='h',
                                yanchor='bottom',
                                y=1.02,
                                xanchor='left',
                                x=0,
                                font=dict(
                                    size=ts_legend_size, color=_TEXT_SECONDARY
                                ),
                                itemclick='toggle',
                                itemdoubleclick=False,
                            ),
                            margin=dict(t=ts_top_margin, b=120),
                            height=ts_height,
                            width=ts_width,
                        )
                        fig_ts.update_xaxes(
                            mirror=True,
                            ticks='outside',
                            ticklen=4,
                            tickcolor=_AXIS_LINE,
                            showline=True,
                            linecolor=_AXIS_LINE,
                            linewidth=1.1,
                            showspikes=True,
                            spikemode='across',
                            spikesnap='cursor',
                            showgrid=True,
                            gridcolor=_GRID_LINE,
                            tickfont=dict(
                                family=_PLOT_FONT,
                                color=_TEXT_SECONDARY,
                                size=13,
                            ),
                            tickformat='%H:%M<br>%m/%d',
                            hoverformat='%b %d, %Y, %H:%M UTC',
                        )
                        fig_ts.update_xaxes(
                            title_text='<br>Time (UTC)',
                            title_font=dict(
                                family=_PLOT_FONT, color=_TEXT_PRIMARY, size=16
                            ),
                            rangeslider=dict(
                                visible=True,
                                thickness=0.06,
                                bordercolor=_AXIS_LINE,
                                borderwidth=1,
                            ),
                            row=2,
                            col=1,
                        )
                        fig_ts.update_yaxes(
                            title_text=y_title,
                            title_font=dict(
                                family=_PLOT_FONT, color=_TEXT_PRIMARY, size=16
                            ),
                            mirror=True,
                            ticks='outside',
                            ticklen=4,
                            tickcolor=_AXIS_LINE,
                            showline=True,
                            linecolor=_AXIS_LINE,
                            linewidth=1.1,
                            gridcolor=_GRID_LINE,
                            tickfont=dict(
                                family=_PLOT_FONT,
                                color=_TEXT_SECONDARY,
                                size=13,
                            ),
                            zeroline=(short_var == 'wl'),
                            zerolinewidth=1,
                            zerolinecolor=_SPREAD_LINE,
                            row=1,
                            col=1,
                        )
                        fig_ts.update_yaxes(
                            title_text=f'Error ({unit})' if unit else 'Error',
                            title_font=dict(
                                family=_PLOT_FONT, color=_TEXT_PRIMARY, size=16
                            ),
                            mirror=True,
                            ticks='outside',
                            ticklen=4,
                            tickcolor=_AXIS_LINE,
                            showline=True,
                            linecolor=_AXIS_LINE,
                            linewidth=1.1,
                            gridcolor=_GRID_LINE,
                            tickfont=dict(
                                family=_PLOT_FONT,
                                color=_TEXT_SECONDARY,
                                size=13,
                            ),
                            zeroline=False,
                            row=2,
                            col=1,
                        )

                        if short_var == 'wl':
                            sid_clean = str(station).strip()
                            mismatch_models = [
                                m['short']
                                for m in active_models
                                if (
                                    sid_clean
                                    in datum_fails_by_ofs.get(m['ofs'], set())
                                    or _base_station_id(sid_clean)
                                    in datum_fails_by_ofs.get(m['ofs'], set())
                                )
                            ]
                            if mismatch_models:
                                mismatch_txt = (
                                    '<b>Warning:<br>datum mismatch</b>'
                                    f'<br><span style="font-size:11.5px">'
                                    f"({', '.join(mismatch_models)})</span>"
                                )
                                fig_ts.add_annotation(
                                    text=mismatch_txt,
                                    xref='x domain',
                                    yref='y domain',
                                    x=0.01,
                                    y=0.02,
                                    xanchor='left',
                                    yanchor='bottom',
                                    align='left',
                                    showarrow=False,
                                    font=dict(
                                        family=_PLOT_FONT,
                                        size=14,
                                        color='red',
                                    ),
                                    bgcolor='rgba(255, 255, 255, 0.82)',
                                    row=1,
                                    col=1,
                                )

                        ts_out = os.path.join(
                            visual_dir,
                            f'{comp_prefix}_{short_var}_{station_key}_'
                            f'{cast_file}_timeseries.html',
                        )
                        _write_figure_html(fig_ts, ts_out)

                    except (KeyError, ValueError, OSError) as err:
                        logger.error('Error plotting TS for %s: %s', station_key, err)

    if not generated_any_plots:
        logger.error(
            'No overlapping paired data files found. Pair generation either '
            'failed or no valid stations overlap.'
        )
        sys.exit(1)


def _add_scatter_corridors(
    fig,
    axis_range,
    safe_x,
    safe_y,
    row=None,
    col=None,
    shown_legend=None,
    visible=True,
):
    """Add non-overlapping red/yellow/green pass-fail background zones to 1:1 scatter."""
    red_fill = 'rgba(220, 80, 80, 0.25)'
    yellow_fill = 'rgba(240, 200, 65, 0.36)'
    green_fill = 'rgba(70, 185, 105, 0.34)'

    if shown_legend is None:
        shown_legend = set()

    def _add_zone(x0, x1, y0, y1, color, legend_name=None):
        if x1 <= x0 or y1 <= y0:
            return
        show_in_legend = False
        if legend_name is not None and legend_name not in shown_legend:
            show_in_legend = True
            shown_legend.add(legend_name)

        trace = go.Scatter(
            x=[x0, x1, x1, x0, x0],
            y=[y0, y0, y1, y1, y0],
            fill='toself',
            fillcolor=color,
            mode='lines',
            line=dict(width=0, color='rgba(0,0,0,0)'),
            name=legend_name or '',
            showlegend=show_in_legend,
            visible=visible,
            hoverinfo='skip',
        )
        if row is not None and col is not None:
            fig.add_trace(trace, row=row, col=col)
        else:
            fig.add_trace(trace)

    ax0, ax1 = axis_range[0], axis_range[1]
    sx0, sx1 = max(ax0, safe_x[0]), min(ax1, safe_x[1])
    sy0, sy1 = max(ax0, safe_y[0]), min(ax1, safe_y[1])

    # 1. Both Fail zones (reddish corners outside the pass cross)
    both_fail_boxes = [
        (ax0, sx0, ax0, sy0),
        (sx1, ax1, ax0, sy0),
        (ax0, sx0, sy1, ax1),
        (sx1, ax1, sy1, ax1),
    ]
    for bx0, bx1, by0, by1 in both_fail_boxes:
        if bx1 > bx0 and by1 > by0:
            _add_zone(bx0, bx1, by0, by1, red_fill, legend_name='Both Fail')

    # 2. One Passes / One Fails arms of the cross (yellowish, excluding center square)
    one_pass_boxes = [
        (sx0, sx1, ax0, sy0),
        (sx0, sx1, sy1, ax1),
        (ax0, sx0, sy0, sy1),
        (sx1, ax1, sy0, sy1),
    ]
    for bx0, bx1, by0, by1 in one_pass_boxes:
        if bx1 > bx0 and by1 > by0:
            _add_zone(
                bx0,
                bx1,
                by0,
                by1,
                yellow_fill,
                legend_name='One Passes, One Fails',
            )

    # 3. Center Safe Zone (green, no border outline)
    _add_zone(sx0, sx1, sy0, sy1, green_fill, legend_name='Both Pass')


def _build_scatter_annotations(
    stat_key,
    ofs1_name,
    ofs2_name,
    stat_display,
    xref='paper',
    yref='paper',
    compact=False,
):
    """Return directional/quadrant annotation dicts for a 1:1 scatter panel."""
    dir_size = 11 if compact else 14
    if stat_key != 'bias':
        return [
            dict(
                text=f'Higher {stat_display} for {ofs2_name}',
                xref=xref,
                yref=yref,
                x=0.02,
                y=0.98,
                xanchor='left',
                yanchor='top',
                showarrow=False,
                font=dict(family=_PLOT_FONT, size=dir_size, color=_TEXT_PRIMARY),
                borderwidth=0,
            ),
            dict(
                text=f'Higher {stat_display} for {ofs1_name}',
                xref=xref,
                yref=yref,
                x=0.98,
                y=0.02,
                xanchor='right',
                yanchor='bottom',
                showarrow=False,
                font=dict(family=_PLOT_FONT, size=dir_size, color=_TEXT_PRIMARY),
                borderwidth=0,
            ),
        ]

    anno_size = 10 if compact else 12
    quadrants = [
        (
            0.02,
            0.98,
            'left',
            'top',
            f'<i>{ofs2_name} overprediction,<br>{ofs1_name} underprediction</i>',
        ),
        (
            0.98,
            0.02,
            'right',
            'bottom',
            f'<i>{ofs2_name} underprediction,<br>{ofs1_name} overprediction</i>',
        ),
        (
            0.02,
            0.02,
            'left',
            'bottom',
            f'<i>{ofs2_name} underprediction,<br>{ofs1_name} underprediction</i>',
        ),
        (
            0.98,
            0.98,
            'right',
            'top',
            f'<i>{ofs2_name} overprediction,<br>{ofs1_name} overprediction</i>',
        ),
    ]
    return [
        dict(
            text=text,
            xref=xref,
            yref=yref,
            x=x_pos,
            y=y_pos,
            xanchor=x_anc,
            yanchor=y_anc,
            showarrow=False,
            font=dict(family=_PLOT_FONT, size=anno_size, color=_TEXT_PRIMARY),
            borderwidth=0,
        )
        for x_pos, y_pos, x_anc, y_anc, text in quadrants
    ]


def _add_scatter_annotations(
    fig,
    stat_key,
    ofs1_name,
    ofs2_name,
    stat_display,
    xref='paper',
    yref='paper',
    compact=False,
):
    """Add directional comparison text annotations to a 1:1 scatter panel."""
    for ann in _build_scatter_annotations(
        stat_key,
        ofs1_name,
        ofs2_name,
        stat_display,
        xref=xref,
        yref=yref,
        compact=compact,
    ):
        fig.add_annotation(**ann)


def _compute_pass_mask(series_num, stat_key, x1):
    """Evaluate pass/fail boolean Series for non-null numeric statistic values."""
    if stat_key == 'central_freq':
        return series_num >= 90
    if stat_key == 'rmse' and x1 > 0:
        return series_num <= x1
    if stat_key == 'bias' and x1 > 0:
        return series_num.abs() <= x1
    return pd.Series(True, index=series_num.index)


def _compute_axis_bounds(values_series, stat_key, x1):
    """Compute padded [min, max] axis range and (safe_x, safe_y) corridor bounds."""
    if values_series.empty or values_series.isna().all():
        return None, None, None

    min_val = float(values_series.min())
    max_val = float(values_series.max())

    if stat_key == 'central_freq':
        min_val = min(min_val, 85.0)
        max_val = max(max_val, 100.0)
    elif stat_key == 'rmse' and x1 > 0:
        max_val = max(max_val, x1 * 2 * 1.1)
        min_val = min(min_val, 0.0)
    elif stat_key == 'bias' and x1 > 0:
        min_val = min(min_val, -x1 * 2 * 1.1)
        max_val = max(max_val, x1 * 2 * 1.1)

    diff = max_val - min_val
    buffer = diff * 0.1 if diff != 0 else 0.1
    axis_range = [min_val - buffer, max_val + buffer]

    safe_x, safe_y = None, None
    if stat_key == 'central_freq':
        safe_x = [90.0, axis_range[1]]
        safe_y = [90.0, axis_range[1]]
    elif stat_key == 'rmse' and x1 > 0:
        safe_x = [axis_range[0], x1]
        safe_y = [axis_range[0], x1]
    elif stat_key == 'bias' and x1 > 0:
        safe_x = [-x1, x1]
        safe_y = [-x1, x1]

    return axis_range, safe_x, safe_y


def _build_pairwise_scatter_figure(
    var_data,
    models,
    stat_key,
    stat_display,
    display_var,
    cast_title,
    start_str,
    end_str,
    x1,
):
    """Build Option A 1:1 scatter figure (single panel for N=2, 1x3 for N=3, 2x3 for N=4)."""
    pairs = list(itertools.combinations(models, 2))
    stat_cols = [
        f"{stat_key}_{m['key']}"
        for m in models
        if f"{stat_key}_{m['key']}" in var_data.columns
    ]
    pooled_vals = pd.concat(
        [pd.to_numeric(var_data[c], errors='coerce') for c in stat_cols],
        ignore_index=True,
    ).dropna()
    if pooled_vals.empty:
        return None

    axis_range, safe_x, safe_y = _compute_axis_bounds(pooled_vals, stat_key, x1)

    if len(models) == 2:
        m1, m2 = models
        col1 = f"{stat_key}_{m1['key']}"
        col2 = f"{stat_key}_{m2['key']}"
        s1_num = pd.to_numeric(var_data[col1], errors='coerce')
        s2_num = pd.to_numeric(var_data[col2], errors='coerce')
        valid_scat = var_data[s1_num.notna() & s2_num.notna()]
        if valid_scat.empty:
            return None

        fig = go.Figure()
        shown_legend = set()
        if axis_range is not None:
            if safe_x is not None and safe_y is not None:
                _add_scatter_corridors(
                    fig,
                    axis_range,
                    safe_x,
                    safe_y,
                    shown_legend=shown_legend,
                )
            fig.add_trace(
                go.Scatter(
                    x=axis_range,
                    y=axis_range,
                    mode='lines',
                    name='1:1 Line',
                    hoverinfo='skip',
                    showlegend=False,
                    line=dict(color='black', dash='dash', width=1),
                )
            )

        stat_scat_hover = (
            '<b>Station ID:</b> %{customdata}<br><b>'
            f"{m1['label']}:</b> %{{x:.3f}}<br><b>"
            f"{m2['label']}:</b> %{{y:.3f}}<extra></extra>"
        )
        fig.add_trace(
            go.Scatter(
                x=valid_scat[col1],
                y=valid_scat[col2],
                mode='markers',
                customdata=valid_scat['ID'],
                hovertemplate=stat_scat_hover,
                name='Stations',
                showlegend=True,
                marker=dict(size=9, color=_TEXT_PRIMARY, opacity=0.85, line=dict(color='white', width=0.8)),
            )
        )

        _add_scatter_annotations(
            fig,
            stat_key,
            m1['short'],
            m2['short'],
            stat_display,
        )

        scat_title = (
            f"<span style=\"color:{_TEXT_PRIMARY}\"><b>{m1['label']} vs {m2['label']}<br>"
            f'{stat_display}: {display_var} ({cast_title})</b></span><br>'
            f'<span style="font-size:13px;color:{_TEXT_MUTED}">'
            f'{start_str} – {end_str} UTC</span>'
        )
        fig.update_layout(
            title=dict(
                text=scat_title,
                font=dict(size=17, color=_TEXT_PRIMARY, family=_PLOT_FONT),
                y=0.98,
                x=0.5,
                xanchor='center',
                yanchor='top',
            ),
            font=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY),
            template='plotly_white',
            hovermode='closest',
            hoverlabel=dict(
                bgcolor='white',
                bordercolor=_PANEL_BORDER,
                font=dict(family=_PLOT_FONT, size=13, color=_TEXT_PRIMARY),
            ),
            legend=dict(
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='center',
                x=0.5,
                font=dict(size=12, color=_TEXT_SECONDARY),
                itemclick=False,
                itemdoubleclick=False,
            ),
            margin=dict(t=135, b=100),
            height=730,
            width=720,
        )
        fig.update_xaxes(
            title_text=f"{m1['axis_name']} {stat_display}",
            range=axis_range,
            title_font=dict(family=_PLOT_FONT, color=_TEXT_PRIMARY, size=16),
            mirror=True,
            ticks='outside',
            ticklen=4,
            tickcolor=_SPREAD_LINE,
            showline=True,
            linecolor=_SPREAD_LINE,
            linewidth=1.1,
            showgrid=True,
            gridcolor=_GRID_LINE,
            tickfont=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY, size=13),
            zeroline=(stat_key == 'bias'),
            zerolinewidth=1,
            zerolinecolor=_TEXT_SECONDARY,
        )
        fig.update_yaxes(
            title_text=f"{m2['axis_name']} {stat_display}",
            range=axis_range,
            title_font=dict(family=_PLOT_FONT, color=_TEXT_PRIMARY, size=16),
            mirror=True,
            ticks='outside',
            ticklen=4,
            tickcolor=_SPREAD_LINE,
            showline=True,
            linecolor=_SPREAD_LINE,
            linewidth=1.1,
            showgrid=True,
            gridcolor=_GRID_LINE,
            tickfont=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY, size=13),
            scaleanchor='x',
            scaleratio=1,
            zeroline=(stat_key == 'bias'),
            zerolinewidth=1,
            zerolinecolor=_TEXT_SECONDARY,
        )
        return fig

    # Option A multi-panel grid: 1x3 for 3 models (3 pairs), 2x3 for 4 models (6 pairs)
    n_cols = 3
    n_rows = 1 if len(pairs) <= 3 else 2
    subplot_titles = [
        f"<b>{mx['label']} vs {my['label']}</b>" for mx, my in pairs
    ]

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.07,
        vertical_spacing=0.14 if n_rows > 1 else 0.08,
    )
    for ann in fig.layout.annotations:
        ann.font = dict(family=_PLOT_FONT, size=12, color=_TEXT_PRIMARY)

    shown_legend = set()
    plotted_any_pair = False

    for pair_idx, (mx, my) in enumerate(pairs, start=1):
        row = (pair_idx - 1) // n_cols + 1
        col = (pair_idx - 1) % n_cols + 1
        axis_suffix = '' if pair_idx == 1 else str(pair_idx)

        col_x = f"{stat_key}_{mx['key']}"
        col_y = f"{stat_key}_{my['key']}"
        sx_num = pd.to_numeric(var_data[col_x], errors='coerce')
        sy_num = pd.to_numeric(var_data[col_y], errors='coerce')
        valid_pair = var_data[sx_num.notna() & sy_num.notna()]

        if axis_range is not None:
            if safe_x is not None and safe_y is not None:
                _add_scatter_corridors(
                    fig,
                    axis_range,
                    safe_x,
                    safe_y,
                    row=row,
                    col=col,
                    shown_legend=shown_legend,
                )
            fig.add_trace(
                go.Scatter(
                    x=axis_range,
                    y=axis_range,
                    mode='lines',
                    name='1:1 Line',
                    hoverinfo='skip',
                    showlegend=False,
                    line=dict(color='black', dash='dash', width=1),
                ),
                row=row,
                col=col,
            )

        if not valid_pair.empty:
            plotted_any_pair = True
            show_stations = 'Stations' not in shown_legend
            if show_stations:
                shown_legend.add('Stations')
            pair_hover = (
                '<b>Station ID:</b> %{customdata}<br><b>'
                f"{mx['label']}:</b> %{{x:.3f}}<br><b>"
                f"{my['label']}:</b> %{{y:.3f}}<extra></extra>"
            )
            fig.add_trace(
                go.Scatter(
                    x=valid_pair[col_x],
                    y=valid_pair[col_y],
                    mode='markers',
                    customdata=valid_pair['ID'],
                    hovertemplate=pair_hover,
                    name='Stations',
                    showlegend=show_stations,
                    marker=dict(size=8, color=_TEXT_PRIMARY, opacity=0.85, line=dict(color='white', width=0.8)),
                ),
                row=row,
                col=col,
            )

        _add_scatter_annotations(
            fig,
            stat_key,
            mx['short'],
            my['short'],
            stat_display,
            xref=f'x{axis_suffix} domain',
            yref=f'y{axis_suffix} domain',
            compact=True,
        )

        fig.update_xaxes(
            title_text=f"{mx['axis_name']} {stat_display}",
            range=axis_range,
            title_font=dict(family=_PLOT_FONT, color=_TEXT_PRIMARY, size=14),
            mirror=True,
            ticks='outside',
            ticklen=4,
            tickcolor=_SPREAD_LINE,
            showline=True,
            linecolor=_SPREAD_LINE,
            linewidth=1.1,
            showgrid=True,
            gridcolor=_GRID_LINE,
            tickfont=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY, size=12),
            zeroline=(stat_key == 'bias'),
            zerolinewidth=1,
            zerolinecolor=_TEXT_SECONDARY,
            row=row,
            col=col,
        )
        fig.update_yaxes(
            title_text=f"{my['axis_name']} {stat_display}",
            range=axis_range,
            title_font=dict(family=_PLOT_FONT, color=_TEXT_PRIMARY, size=14),
            mirror=True,
            ticks='outside',
            ticklen=4,
            tickcolor=_SPREAD_LINE,
            showline=True,
            linecolor=_SPREAD_LINE,
            linewidth=1.1,
            showgrid=True,
            gridcolor=_GRID_LINE,
            tickfont=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY, size=12),
            scaleanchor=f'x{axis_suffix}',
            scaleratio=1,
            zeroline=(stat_key == 'bias'),
            zerolinewidth=1,
            zerolinecolor=_TEXT_SECONDARY,
            row=row,
            col=col,
        )

    if not plotted_any_pair:
        return None

    models_line = _format_models_header(models, max_per_line=4)
    scat_title = (
        f'<span style="color:{_TEXT_PRIMARY}"><b>{stat_display} Pairwise Comparison: '
        f'{display_var} ({cast_title})</b></span><br>'
        f'<span style="font-size:13px;color:{_TEXT_SECONDARY}">{models_line}</span><br>'
        f'<span style="font-size:12px;color:{_TEXT_MUTED}">'
        f'{start_str} – {end_str} UTC</span>'
    )
    grid_height = 650 if n_rows == 1 else 1150
    legend_y = 1.09 if n_rows == 1 else 1.05

    fig.update_layout(
        title=dict(
            text=scat_title,
            font=dict(size=17, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            y=0.98 if n_rows == 2 else 0.96,
            yref='container',
            x=0.5,
            xanchor='center',
            yanchor='top',
        ),
        font=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY),
        template='plotly_white',
        hovermode='closest',
        hoverlabel=dict(
            bgcolor='white',
            bordercolor=_PANEL_BORDER,
            font=dict(family=_PLOT_FONT, size=13, color=_TEXT_PRIMARY),
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=legend_y,
            xanchor='center',
            x=0.5,
            font=dict(size=12, color=_TEXT_SECONDARY),
            itemclick=False,
            itemdoubleclick=False,
        ),
        margin=dict(t=165, b=85, l=80, r=40),
        height=grid_height,
        width=1480,
    )
    return fig


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def _build_combined_pairwise_scatter_figure(
    var_data,
    models,
    stats_to_plot,
    display_var,
    cast_title,
    start_str,
    end_str,
    x1,
):
    """Build single 1:1 pairwise scatter figure with an interactive RMSE/Bias/CF toggle."""
    if var_data is None or var_data.empty or len(models) < 2:
        return None

    pairs = list(itertools.combinations(models, 2))
    is_two_model = len(models) == 2

    # Collect statistics that have at least one valid paired station
    stat_specs = []
    for stat_key, stat_display in stats_to_plot.items():
        stat_cols = [
            f"{stat_key}_{m['key']}"
            for m in models
            if f"{stat_key}_{m['key']}" in var_data.columns
        ]
        if len(stat_cols) < 2:
            continue
        valid_per_row = (
            var_data[stat_cols]
            .apply(pd.to_numeric, errors='coerce')
            .notna()
            .sum(axis=1)
        )
        if (valid_per_row >= 2).sum() == 0:
            continue
        pooled_vals = pd.concat(
            [pd.to_numeric(var_data[c], errors='coerce') for c in stat_cols],
            ignore_index=True,
        ).dropna()
        if pooled_vals.empty:
            continue

        pair_dfs = []
        any_pair_valid = False
        for mx, my in pairs:
            col_x = f"{stat_key}_{mx['key']}"
            col_y = f"{stat_key}_{my['key']}"
            if col_x in var_data.columns and col_y in var_data.columns:
                sx_num = pd.to_numeric(var_data[col_x], errors='coerce')
                sy_num = pd.to_numeric(var_data[col_y], errors='coerce')
                valid_pair = var_data[sx_num.notna() & sy_num.notna()]
            else:
                valid_pair = var_data.iloc[0:0]
            if not valid_pair.empty:
                any_pair_valid = True
            pair_dfs.append(valid_pair)

        if not any_pair_valid:
            continue

        axis_range, safe_x, safe_y = _compute_axis_bounds(
            pooled_vals, stat_key, x1
        )
        stat_specs.append(
            {
                'stat_key': stat_key,
                'stat_display': stat_display,
                'axis_range': axis_range,
                'safe_x': safe_x,
                'safe_y': safe_y,
                'pair_dfs': pair_dfs,
            }
        )

    if not stat_specs:
        return None

    if is_two_model:
        fig = go.Figure()
        base_annotations = []
        n_cols = 1
        n_rows = 1
    else:
        n_cols = 3
        n_rows = 1 if len(pairs) <= 3 else 2
        subplot_titles = [
            f"<b>{mx['label']} vs {my['label']}</b>" for mx, my in pairs
        ]
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.07,
            vertical_spacing=0.14 if n_rows > 1 else 0.08,
        )
        for ann in fig.layout.annotations:
            ann.font = dict(family=_PLOT_FONT, size=12, color=_TEXT_PRIMARY)
        base_annotations = [ann.to_plotly_json() for ann in fig.layout.annotations]

    stat_trace_ranges = []
    stat_layouts = []
    models_line = _format_models_header(models, max_per_line=4)

    for s_idx, spec in enumerate(stat_specs):
        stat_key = spec['stat_key']
        stat_display = spec['stat_display']
        axis_range = spec['axis_range']
        safe_x = spec['safe_x']
        safe_y = spec['safe_y']
        pair_dfs = spec['pair_dfs']
        is_initial = s_idx == 0

        start_trace_idx = len(fig.data)
        shown_legend = set()
        stat_annotations = list(base_annotations)
        axis_updates = {}
        val_fmt = '.2f}%' if stat_key == 'central_freq' else '.3f}'

        for pair_idx, ((mx, my), valid_pair) in enumerate(
            zip(pairs, pair_dfs), start=1
        ):
            row = None if is_two_model else (pair_idx - 1) // n_cols + 1
            col = None if is_two_model else (pair_idx - 1) % n_cols + 1
            axis_suffix = '' if pair_idx == 1 else str(pair_idx)

            if axis_range is not None:
                if safe_x is not None and safe_y is not None:
                    _add_scatter_corridors(
                        fig,
                        axis_range,
                        safe_x,
                        safe_y,
                        row=row,
                        col=col,
                        shown_legend=shown_legend,
                        visible=is_initial,
                    )
                diag_trace = go.Scatter(
                    x=axis_range,
                    y=axis_range,
                    mode='lines',
                    name='1:1 Line',
                    hoverinfo='skip',
                    showlegend=False,
                    visible=is_initial,
                    line=dict(color='black', dash='dash', width=1),
                )
                if is_two_model:
                    fig.add_trace(diag_trace)
                else:
                    fig.add_trace(diag_trace, row=row, col=col)

            if not valid_pair.empty:
                show_stations = 'Stations' not in shown_legend
                if show_stations:
                    shown_legend.add('Stations')
                col_x = f"{stat_key}_{mx['key']}"
                col_y = f"{stat_key}_{my['key']}"
                pair_hover = (
                    '<b>Station ID:</b> %{customdata}<br><b>'
                    f"{mx['label']}:</b> %{{x:{val_fmt}<br><b>"
                    f"{my['label']}:</b> %{{y:{val_fmt}<extra></extra>"
                )
                pts_trace = go.Scatter(
                    x=valid_pair[col_x],
                    y=valid_pair[col_y],
                    mode='markers',
                    customdata=valid_pair['ID'],
                    hovertemplate=pair_hover,
                    name='Stations',
                    showlegend=show_stations,
                    visible=is_initial,
                    marker=dict(
                        size=9 if is_two_model else 8,
                        color=_TEXT_PRIMARY,
                        opacity=0.85,
                        line=dict(color='white', width=0.8),
                    ),
                )
                if is_two_model:
                    fig.add_trace(pts_trace)
                else:
                    fig.add_trace(pts_trace, row=row, col=col)

            stat_annotations.extend(
                _build_scatter_annotations(
                    stat_key,
                    mx['short'],
                    my['short'],
                    stat_display,
                    xref='paper' if is_two_model else f'x{axis_suffix} domain',
                    yref='paper' if is_two_model else f'y{axis_suffix} domain',
                    compact=not is_two_model,
                )
            )

            x_key = f'xaxis{axis_suffix}'
            y_key = f'yaxis{axis_suffix}'
            axis_updates[f'{x_key}.title.text'] = f"{mx['axis_name']} {stat_display}"
            axis_updates[f'{y_key}.title.text'] = f"{my['axis_name']} {stat_display}"
            axis_updates[f'{x_key}.range'] = axis_range
            axis_updates[f'{y_key}.range'] = axis_range
            axis_updates[f'{x_key}.autorange'] = False
            axis_updates[f'{y_key}.autorange'] = False
            axis_updates[f'{x_key}.zeroline'] = stat_key == 'bias'
            axis_updates[f'{y_key}.zeroline'] = stat_key == 'bias'

        end_trace_idx = len(fig.data)
        stat_trace_ranges.append((start_trace_idx, end_trace_idx))

        if is_two_model:
            m1, m2 = models
            scat_title = (
                f'<span style="color:{_TEXT_PRIMARY}"><b>{m1["label"]} vs {m2["label"]}<br>'
                f'{stat_display}: {display_var} ({cast_title})</b></span><br>'
                f'<span style="font-size:13px;color:{_TEXT_MUTED}">'
                f'{start_str} – {end_str} UTC</span>'
            )
        else:
            scat_title = (
                f'<span style="color:{_TEXT_PRIMARY}"><b>{stat_display} Pairwise Comparison: '
                f'{display_var} ({cast_title})</b></span><br>'
                f'<span style="font-size:13px;color:{_TEXT_SECONDARY}">{models_line}</span><br>'
                f'<span style="font-size:12px;color:{_TEXT_MUTED}">'
                f'{start_str} – {end_str} UTC</span>'
            )

        layout_patch = {
            'title.text': scat_title,
            'annotations': stat_annotations,
            **axis_updates,
        }
        stat_layouts.append(layout_patch)

    # Apply initial stat axes styling & annotations
    init_spec = stat_specs[0]
    init_stat_key = init_spec['stat_key']
    init_stat_display = init_spec['stat_display']
    init_range = init_spec['axis_range']
    init_layout = stat_layouts[0]

    for pair_idx, (mx, my) in enumerate(pairs, start=1):
        axis_suffix = '' if pair_idx == 1 else str(pair_idx)
        row = None if is_two_model else (pair_idx - 1) // n_cols + 1
        col = None if is_two_model else (pair_idx - 1) % n_cols + 1
        x_kwargs = dict(
            title_text=f"{mx['axis_name']} {init_stat_display}",
            range=init_range,
            title_font=dict(
                family=_PLOT_FONT,
                color=_TEXT_PRIMARY,
                size=16 if is_two_model else 14,
            ),
            mirror=True,
            ticks='outside',
            ticklen=4,
            tickcolor=_SPREAD_LINE,
            showline=True,
            linecolor=_SPREAD_LINE,
            linewidth=1.1,
            showgrid=True,
            gridcolor=_GRID_LINE,
            tickfont=dict(
                family=_PLOT_FONT,
                color=_TEXT_SECONDARY,
                size=13 if is_two_model else 12,
            ),
            zeroline=(init_stat_key == 'bias'),
            zerolinewidth=1,
            zerolinecolor=_TEXT_SECONDARY,
        )
        y_kwargs = dict(
            title_text=f"{my['axis_name']} {init_stat_display}",
            range=init_range,
            title_font=dict(
                family=_PLOT_FONT,
                color=_TEXT_PRIMARY,
                size=16 if is_two_model else 14,
            ),
            mirror=True,
            ticks='outside',
            ticklen=4,
            tickcolor=_SPREAD_LINE,
            showline=True,
            linecolor=_SPREAD_LINE,
            linewidth=1.1,
            showgrid=True,
            gridcolor=_GRID_LINE,
            tickfont=dict(
                family=_PLOT_FONT,
                color=_TEXT_SECONDARY,
                size=13 if is_two_model else 12,
            ),
            scaleanchor='x' if is_two_model else f'x{axis_suffix}',
            scaleratio=1,
            zeroline=(init_stat_key == 'bias'),
            zerolinewidth=1,
            zerolinecolor=_TEXT_SECONDARY,
        )
        if is_two_model:
            fig.update_xaxes(**x_kwargs)
            fig.update_yaxes(**y_kwargs)
        else:
            fig.update_xaxes(**x_kwargs, row=row, col=col)
            fig.update_yaxes(**y_kwargs, row=row, col=col)

    total_traces = len(fig.data)
    show_toggle = len(stat_specs) > 1
    updatemenus = []
    if show_toggle:
        buttons = []
        for (start_i, end_i), spec, layout_patch in zip(
            stat_trace_ranges, stat_specs, stat_layouts
        ):
            vis = [
                start_i <= idx < end_i for idx in range(total_traces)
            ]
            buttons.append(
                dict(
                    label=spec['stat_display'],
                    method='update',
                    args=[{'visible': vis}, layout_patch],
                )
            )
        if is_two_model:
            menu_y = 1.115
        elif n_rows == 1:
            menu_y = 1.205
        else:
            menu_y = 1.092

        updatemenus = [
            dict(
                type='buttons',
                direction='right',
                active=0,
                showactive=True,
                x=0.5,
                xanchor='center',
                y=menu_y,
                yanchor='bottom',
                pad=dict(t=4, b=4, l=6, r=6),
                buttons=buttons,
                font=dict(size=12, color=_TEXT_PRIMARY, family=_PLOT_FONT),
                bgcolor=_PANEL_BG,
                bordercolor=_PANEL_BORDER,
                borderwidth=1,
            )
        ]

    if is_two_model:
        fig_height = 785 if show_toggle else 730
        fig_width = 720
        top_margin = 185 if show_toggle else 135
        bottom_margin = 95
        legend_y = 1.024 if show_toggle else 1.02
        title_y = 0.985
    else:
        fig_height = (
            (695 if show_toggle else 650)
            if n_rows == 1
            else (1195 if show_toggle else 1150)
        )
        fig_width = 1480
        top_margin = 215 if show_toggle else 165
        bottom_margin = 85
        legend_y = (
            (1.086 if show_toggle else 1.09)
            if n_rows == 1
            else (1.038 if show_toggle else 1.05)
        )
        title_y = 0.985 if n_rows == 2 else 0.98

    fig.update_layout(
        title=dict(
            text=init_layout['title.text'],
            font=dict(size=17, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            y=title_y,
            yref='container',
            x=0.5,
            xanchor='center',
            yanchor='top',
        ),
        annotations=init_layout['annotations'],
        updatemenus=updatemenus,
        font=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY),
        template='plotly_white',
        hovermode='closest',
        hoverlabel=dict(
            bgcolor='white',
            bordercolor=_PANEL_BORDER,
            font=dict(family=_PLOT_FONT, size=13, color=_TEXT_PRIMARY),
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=legend_y,
            xanchor='center',
            x=0.5,
            font=dict(size=12, color=_TEXT_SECONDARY),
            itemclick=False,
            itemdoubleclick=False,
        ),
        margin=dict(t=top_margin, b=bottom_margin, l=80, r=40),
        height=fig_height,
        width=fig_width,
    )
    return fig


def _unit_lookup_var(var_name, base_var):
    """Map derived extremum/direction variable names for plot_units lookup."""
    if var_name in ('water_level_hw', 'water_level_lw'):
        return 'water_level'
    if base_var == 'wl':
        return 'water_level'
    if base_var == 'temp':
        return 'water_temperature'
    if base_var == 'salt':
        return 'salinity'
    if base_var == 'cu':
        return 'currents'
    return var_name


def _rmse_axis_title(var_name, base_var, logger):
    """Format 'RMSE (<unit>)' via ofs_skill.utils.plot_units with fallback."""
    try:
        # pylint: disable=import-outside-toplevel
        from ofs_skill.utils import plot_units

        titled = plot_units.with_unit('RMSE', var_name, logger=logger)
        if titled == 'RMSE':
            alt_var = _unit_lookup_var(var_name, base_var)
            if alt_var != var_name:
                titled = plot_units.with_unit('RMSE', alt_var, logger=logger)
        if titled != 'RMSE':
            return titled
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    unit = _FALLBACK_UNITS.get(base_var, '')
    return f'RMSE ({unit})' if unit else 'RMSE'


def _rmse_value_with_unit(val, var_name, base_var, logger):
    """Format an RMSE value or Plotly format token with its physical unit."""
    val_str = f'{val:.2f}' if isinstance(val, int | float) else str(val)
    try:
        # pylint: disable=import-outside-toplevel
        from ofs_skill.utils import plot_units

        formatted = plot_units.value_with_unit(val, var_name, logger)
        if str(formatted).strip() == str(val).strip():
            alt_var = _unit_lookup_var(var_name, base_var)
            if alt_var != var_name:
                formatted = plot_units.value_with_unit(val, alt_var, logger)
        if str(formatted).strip() != str(val).strip():
            return str(formatted)
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    unit = _FALLBACK_UNITS.get(base_var, '')
    return f'{val_str} {unit}' if unit else val_str


def _ymax_for_rmse(values, x1):
    """Compute RMSE y-axis upper bound as an integer multiple (>=2x) of target x1."""
    finite = [
        float(v)
        for v in values
        if v is not None and pd.notna(v) and math.isfinite(float(v))
    ]
    if not finite:
        return float(x1 * 2) if x1 > 0 else 1.0
    max_v = max(finite)
    if x1 > 0:
        mult = max(2, math.ceil(max_v / x1))
        return float(x1 * mult)
    return float(max_v * 1.15) if max_v > 0 else 1.0


def _compute_bin_keys(df):
    """Build per-row depth-bin key ('4.5', etc.) for currents rows so bins don't collide."""
    if 'obs_water_depth' not in df.columns or 'variable' not in df.columns:
        return pd.Series('', index=df.index)

    is_cu = df['variable'].astype(str).isin(['Current speed', 'Current direction'])
    depths = pd.to_numeric(df['obs_water_depth'], errors='coerce')
    out = []
    for cu_flag, d_val in zip(is_cu, depths):
        if cu_flag and pd.notna(d_val) and math.isfinite(float(d_val)):
            out.append(f'{float(d_val):.1f}')
        else:
            out.append('')
    return pd.Series(out, index=df.index)


def _station_x_labels(df, base_var):
    """Format station labels, tagging currents depth bins as ``ID@<depth>m``."""
    if base_var in ('cu', 'cu_dir') and '_bin_key' in df.columns:
        return [
            f'{sid}@{bkey}m' if bkey else str(sid)
            for sid, bkey in zip(df['ID'], df['_bin_key'])
        ]
    return [str(sid) for sid in df['ID']]


def _cf_xmin(values):
    """Compute a zoomed lower bound for Central Frequency (%) so 85-100% separates clearly."""
    finite = [
        float(v)
        for v in values
        if v is not None and pd.notna(v) and math.isfinite(float(v))
    ]
    if not finite:
        return 75.0
    min_v = min(finite)
    # Always show up to at least 80% so the 90% acceptance line has context,
    # and step down in clean 5% increments when stations score lower.
    bound = min(80.0, math.floor((min_v - 3.0) / 5.0) * 5.0)
    return float(max(0.0, bound))


def _compute_cleveland_dodge_offsets(points, min_sep):
    """Return {model_key: y_offset} dodging only horizontally colliding markers on a row."""
    if len(points) <= 1:
        return {k: 0.0 for k, _ in points}

    ordered = sorted(
        enumerate(points), key=lambda item: (float(item[1][1]), item[0])
    )
    clusters = [[ordered[0]]]
    for item in ordered[1:]:
        prev_x = float(clusters[-1][-1][1][1])
        curr_x = float(item[1][1])
        if (curr_x - prev_x) < min_sep:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    templates = {
        1: [0.0],
        2: [-0.21, 0.21],
        3: [-0.27, 0.0, 0.27],
        4: [-0.34, -0.11, 0.11, 0.34],
    }
    offsets = {}
    for cluster in clusters:
        k = len(cluster)
        if k in templates:
            offs = templates[k]
        else:
            step = 0.68 / max(1, k - 1)
            offs = [-0.34 + idx * step for idx in range(k)]
        for (_, (m_key, _)), dy in zip(cluster, offs):
            offsets[m_key] = dy
    return offsets


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def _write_cleveland_summary_dotplot(
    bar_data,
    models,
    stat_key,
    var_name,
    base_var,
    display_var,
    cast_title,
    cast_file,
    file_var,
    comp_prefix,
    start_str,
    end_str,
    x1,
    vis_dir,
    logger,
):
    """Write horizontal Cleveland dot plot comparing all available models per station."""
    stat_cols = [
        f"{stat_key}_{m['key']}"
        for m in models
        if f"{stat_key}_{m['key']}" in bar_data.columns
    ]
    if not stat_cols:
        return None

    df_plot = bar_data.copy()
    numeric_stat = pd.DataFrame(index=df_plot.index)
    for m in models:
        col_m = f"{stat_key}_{m['key']}"
        if col_m in df_plot.columns:
            numeric_stat[m['key']] = pd.to_numeric(
                df_plot[col_m], errors='coerce'
            )

    # Keep every overlapping station that has a valid value in at least one model
    has_any_valid = numeric_stat.notna().any(axis=1)
    df_plot = df_plot[has_any_valid].reset_index(drop=True)
    numeric_stat = numeric_stat.loc[has_any_valid].reset_index(drop=True)
    if df_plot.empty:
        return None

    df_plot['_label'] = _station_x_labels(df_plot, base_var)
    df_plot['_mean_metric'] = numeric_stat.mean(axis=1)
    df_plot['_spread'] = (
        numeric_stat.max(axis=1) - numeric_stat.min(axis=1)
    ).fillna(0.0)

    # Default sort: best skill at the TOP ('Lowest RMSE First' / 'Highest CF First'),
    # with secondary sort options for worst-first and largest inter-model spread.
    if stat_key == 'rmse':
        df_plot['_worst_metric'] = numeric_stat.max(axis=1)
        best_idx = (
            df_plot['_mean_metric']
            .sort_values(ascending=True, kind='mergesort', na_position='last')
            .index
        )
        best_btn_label = 'Lowest RMSE First'
        worst_btn_label = 'Highest RMSE First'
    else:
        df_plot['_worst_metric'] = numeric_stat.min(axis=1)
        best_idx = (
            df_plot['_mean_metric']
            .sort_values(ascending=False, kind='mergesort', na_position='last')
            .index
        )
        best_btn_label = 'Highest CF First'
        worst_btn_label = 'Lowest CF First'

    df_plot = df_plot.loc[best_idx].reset_index(drop=True)
    numeric_stat = numeric_stat.loc[best_idx].reset_index(drop=True)
    labels_best = df_plot['_label'].tolist()

    n_stations = len(labels_best)
    # Reversed row-index orders so row 0 (best skill) renders at the TOP (y = n_stations - 1)
    order_best_bottom_up = list(reversed(range(n_stations)))
    if stat_key == 'rmse':
        worst_sorted = (
            df_plot['_worst_metric']
            .sort_values(ascending=False, kind='mergesort', na_position='last')
            .index
        )
    else:
        worst_sorted = (
            df_plot['_worst_metric']
            .sort_values(ascending=True, kind='mergesort', na_position='last')
            .index
        )
    spread_sorted = (
        df_plot['_spread']
        .sort_values(ascending=False, kind='mergesort', na_position='last')
        .index
    )
    order_worst_bottom_up = list(reversed(worst_sorted.tolist()))
    order_spread_bottom_up = list(reversed(spread_sorted.tolist()))

    active_models = [
        m
        for m in models
        if m['key'] in numeric_stat.columns
        and not numeric_stat[m['key']].isna().all()
    ]
    if not active_models:
        return None

    all_vals = [
        float(v)
        for m in active_models
        for v in numeric_stat[m['key']]
        if pd.notna(v) and math.isfinite(float(v))
    ]
    if not all_vals:
        return None

    if stat_key == 'rmse':
        x_min = 0.0
        x_max = _ymax_for_rmse(all_vals, x1)
        x_axis_title = _rmse_axis_title(var_name, base_var, logger)
        metric_title = 'RMSE'
        hover_val_str = _rmse_value_with_unit(
            '%{x:.3f}', var_name, base_var, logger
        )
        thresh_val = x1 if x1 > 0 else None
        thresh_label = (
            f'Target ({_rmse_value_with_unit(x1, var_name, base_var, logger)})'
            if x1 > 0
            else ''
        )
        pass_x0, pass_x1 = (0.0, x1) if x1 > 0 else (None, None)
    else:
        x_min = _cf_xmin(all_vals)
        x_max = 101.5
        x_axis_title = 'Central frequency (%)'
        metric_title = 'Central Frequency'
        hover_val_str = '%{x:.2f}%'
        thresh_val = 90.0
        thresh_label = '90% Target'
        pass_x0, pass_x1 = 90.0, 100.0

    top_margin = 116
    bottom_margin = 72
    plot_area_h = max(250, 28 * n_stations)
    fig_height = plot_area_h + top_margin + bottom_margin
    fig_width = 940
    max_lbl_len = max((len(s) for s in labels_best), default=8)
    left_margin = max(115, min(220, 14 + 8 * max_lbl_len))
    plot_area_w = max(260.0, float(fig_width - left_margin - 255))

    # Collision threshold (~11.0 px on X-axis for 12px markers): only dodge colliding clusters
    min_sep_x = max(1e-9, (x_max - x_min) * (11.0 / plot_area_w))
    dodge_by_row = []
    row_points_list = []
    for row_idx in range(n_stations):
        pts = []
        for m in active_models:
            val = numeric_stat.loc[row_idx, m['key']]
            if pd.notna(val) and math.isfinite(float(val)):
                pts.append((m['key'], float(val)))
        row_points_list.append(pts)
        dodge_by_row.append(_compute_cleveland_dodge_offsets(pts, min_sep_x))

    fig = go.Figure()

    # Whisper-soft sage shading over the passing region
    if pass_x0 is not None and pass_x1 is not None and pass_x1 > pass_x0:
        fig.add_vrect(
            x0=pass_x0,
            x1=pass_x1,
            fillcolor=_PASS_TINT,
            line_width=0,
            layer='below',
        )

    # Solid crimson vertical target threshold line
    if thresh_val is not None:
        fig.add_vline(
            x=thresh_val,
            line_dash='solid',
            line_color=_CRIMSON,
            line_width=1.8,
            annotation_text=f'<b>{thresh_label}</b>',
            annotation_position='top',
            annotation_font=dict(color=_CRIMSON, size=12, family=_PLOT_FONT),
        )

    def _build_spread_xy(row_order):
        pos_map = {r_idx: float(y_i) for y_i, r_idx in enumerate(row_order)}
        sx = []
        sy = []
        for row_idx, pts in enumerate(row_points_list):
            base_y = pos_map[row_idx]
            if len(pts) >= 2:
                vals_only = [v for _, v in pts]
                lo_v, hi_v = min(vals_only), max(vals_only)
                if hi_v > lo_v:
                    sx.extend([lo_v, hi_v, None])
                    sy.extend([base_y, base_y, None])
            offs = dodge_by_row[row_idx]
            for m_key, x_v in pts:
                dy = offs.get(m_key, 0.0)
                if abs(dy) > 1e-6:
                    sx.extend([x_v, x_v, None])
                    sy.extend([base_y, round(base_y + dy, 4), None])
        return sx, sy

    # Subtle neutral-slate horizontal tracks per station (plus vertical tie ticks when dodged)
    seg_x, seg_y_best = _build_spread_xy(order_best_bottom_up)
    has_spread_trace = bool(seg_x)
    if has_spread_trace:
        fig.add_trace(
            go.Scatter(
                x=seg_x,
                y=seg_y_best,
                mode='lines',
                line=dict(color=_SPREAD_LINE, width=2.2),
                name='Model Spread',
                legendrank=200,
                showlegend=True,
                hoverinfo='skip',
            )
        )

    pos_best = {
        r_idx: float(y_i) for y_i, r_idx in enumerate(order_best_bottom_up)
    }
    traced_model_rows = []

    # Tactile colored + shaped dot markers with collision-only vertical dodging & translucency
    for m_idx, m in enumerate(active_models):
        s_vals = numeric_stat[m['key']]
        valid_rows = [
            r_idx
            for r_idx in range(n_stations)
            if pd.notna(s_vals.loc[r_idx])
            and math.isfinite(float(s_vals.loc[r_idx]))
        ]
        if not valid_rows:
            continue

        traced_model_rows.append((m['key'], valid_rows))
        sub_df = df_plot.loc[valid_rows]
        x_vals = [float(s_vals.loc[r_idx]) for r_idx in valid_rows]
        y_vals = [
            round(pos_best[r_idx] + dodge_by_row[r_idx].get(m['key'], 0.0), 4)
            for r_idx in valid_rows
        ]
        y_labels = sub_df['_label'].tolist()

        depth_col = f"obs_water_depth_{m['key']}"
        depths = (
            sub_df[depth_col].fillna('N/A').astype(str).tolist()
            if depth_col in sub_df.columns
            else ['N/A'] * len(sub_df)
        )

        if stat_key == 'rmse':
            statuses = [
                'Pass' if (x1 <= 0 or v <= x1) else 'Fail' for v in x_vals
            ]
        else:
            statuses = ['Pass' if v >= 90.0 else 'Fail' for v in x_vals]

        dodge_notes = [
            '<br><i>Vertically dodged (overlapping)</i>'
            if abs(dodge_by_row[r_idx].get(m['key'], 0.0)) > 1e-4
            else ''
            for r_idx in valid_rows
        ]

        if base_var in ('cu', 'cu_dir'):
            custom = list(
                zip(
                    y_labels,
                    [m['label']] * len(y_labels),
                    depths,
                    statuses,
                    dodge_notes,
                )
            )
            hover_tmpl = (
                '<b>Station:</b> %{customdata[0]}<br>'
                '<b>Model:</b> %{customdata[1]}<br>'
                '<b>Obs depth:</b> %{customdata[2]} m<br>'
                f'<b>{metric_title}:</b> {hover_val_str} (%{{customdata[3]}})'
                '%{customdata[4]}'
                '<extra></extra>'
            )
        else:
            custom = list(
                zip(
                    y_labels,
                    [m['label']] * len(y_labels),
                    statuses,
                    dodge_notes,
                )
            )
            hover_tmpl = (
                '<b>Station:</b> %{customdata[0]}<br>'
                '<b>Model:</b> %{customdata[1]}<br>'
                f'<b>{metric_title}:</b> {hover_val_str} (%{{customdata[2]}})'
                '%{customdata[3]}'
                '<extra></extra>'
            )

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode='markers',
                name=m['label'],
                legendrank=10 + m_idx,
                customdata=custom,
                hovertemplate=hover_tmpl,
                marker=dict(
                    symbol=m.get('symbol', 'circle'),
                    size=12,
                    color=m['color'],
                    opacity=0.86,
                    line=dict(color='white', width=1.5),
                ),
            )
        )

    def _build_all_trace_ys(row_order):
        pos_map = {r_idx: float(y_i) for y_i, r_idx in enumerate(row_order)}
        ys = []
        if has_spread_trace:
            _, sy = _build_spread_xy(row_order)
            ys.append(sy)
        for m_key, v_rows in traced_model_rows:
            ys.append(
                [
                    round(pos_map[r_idx] + dodge_by_row[r_idx].get(m_key, 0.0), 4)
                    for r_idx in v_rows
                ]
            )
        return ys

    # Three-tier typographic hierarchy aligned cleanly to the left edge of the plot area
    title_text = (
        f'<span style="font-size:17px;color:{_TEXT_PRIMARY}">'
        f'<b>NOAA/NOS OFS Skill Comparison — Station {metric_title} Summary</b></span><br>'
        f'<span style="font-size:14px;color:{_TEXT_SECONDARY}">'
        f'{display_var} ({cast_title})</span><br>'
        f'<span style="font-size:12px;color:{_TEXT_MUTED}">'
        f'{start_str} – {end_str} UTC</span>'
    )

    tickvals_y = list(range(n_stations))
    ticktext_best = [labels_best[r_idx] for r_idx in order_best_bottom_up]
    ticktext_worst = [labels_best[r_idx] for r_idx in order_worst_bottom_up]
    ticktext_spread = [labels_best[r_idx] for r_idx in order_spread_bottom_up]

    # Unified right-hand control sidebar holding the shaded legend card on top
    # and the matching Sort Stations dropdown beneath it.
    sort_buttons = [
        dict(
            label=best_btn_label,
            method='update',
            args=[
                {'y': _build_all_trace_ys(order_best_bottom_up)},
                {'yaxis.ticktext': ticktext_best},
            ],
        ),
        dict(
            label=worst_btn_label,
            method='update',
            args=[
                {'y': _build_all_trace_ys(order_worst_bottom_up)},
                {'yaxis.ticktext': ticktext_worst},
            ],
        ),
        dict(
            label='Largest Model Spread',
            method='update',
            args=[
                {'y': _build_all_trace_ys(order_spread_bottom_up)},
                {'yaxis.ticktext': ticktext_spread},
            ],
        ),
    ]

    legend_px = 36 + 24 * (len(active_models) + (1 if has_spread_trace else 0))
    dropdown_label_y = max(0.18, 1.0 - (legend_px + 22.0) / plot_area_h)
    dropdown_menu_y = max(0.12, dropdown_label_y - (5.0 / plot_area_h))

    fig.add_annotation(
        text='<b>Sort stations</b>',
        xref='paper',
        yref='paper',
        x=1.03,
        y=dropdown_label_y,
        xanchor='left',
        yanchor='bottom',
        showarrow=False,
        font=dict(family=_PLOT_FONT, size=12, color=_TEXT_SECONDARY),
    )

    fig.update_layout(
        title=dict(
            text=title_text,
            font=dict(size=17, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            y=1.0 - (20.0 / fig_height),
            yref='container',
            x=0.0,
            xref='paper',
            xanchor='left',
            yanchor='top',
        ),
        font=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY),
        paper_bgcolor='white',
        plot_bgcolor='white',
        template='plotly_white',
        hovermode='closest',
        hoverlabel=dict(
            bgcolor='white',
            bordercolor=_PANEL_BORDER,
            font=dict(family=_PLOT_FONT, size=13, color=_TEXT_PRIMARY),
        ),
        legend=dict(
            title=dict(
                text='<b>Models</b>',
                font=dict(size=12, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            ),
            orientation='v',
            yanchor='top',
            y=1.0,
            xanchor='left',
            x=1.03,
            tracegroupgap=2,
            itemsizing='constant',
            bgcolor=_PANEL_BG,
            borderwidth=0,
            font=dict(size=12, color=_TEXT_SECONDARY, family=_PLOT_FONT),
            itemclick='toggle',
            itemdoubleclick=False,
        ),
        updatemenus=[
            dict(
                type='dropdown',
                direction='down',
                active=0,
                x=1.03,
                xanchor='left',
                y=dropdown_menu_y,
                yanchor='top',
                pad=dict(t=4, b=4, l=6, r=6),
                buttons=sort_buttons,
                font=dict(size=12, color=_TEXT_SECONDARY, family=_PLOT_FONT),
                bgcolor=_PANEL_BG,
                bordercolor=_PANEL_BORDER,
                borderwidth=1,
            )
        ],
        margin=dict(l=left_margin, r=255, t=top_margin, b=bottom_margin),
        height=fig_height,
        width=fig_width,
    )
    fig.update_xaxes(
        title_text=x_axis_title,
        range=[x_min, x_max],
        title_font=dict(family=_PLOT_FONT, color=_TEXT_PRIMARY, size=15),
        title_standoff=10,
        mirror=False,
        ticks='outside',
        ticklen=5,
        tickcolor=_AXIS_LINE,
        showline=True,
        linecolor=_AXIS_LINE,
        linewidth=1.2,
        showgrid=True,
        gridcolor=_GRID_LINE,
        zeroline=False,
        tickfont=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY, size=12),
    )
    fig.update_yaxes(
        title_text='Station',
        type='linear',
        tickmode='array',
        tickvals=tickvals_y,
        ticktext=ticktext_best,
        range=[-0.65, n_stations - 0.35],
        title_font=dict(family=_PLOT_FONT, color=_TEXT_PRIMARY, size=15),
        title_standoff=10,
        mirror=False,
        ticks='outside',
        ticklen=6,
        tickcolor='rgba(0, 0, 0, 0)',
        showline=False,
        showgrid=True,
        gridcolor='rgba(203, 213, 225, 0.7)',
        gridwidth=1,
        griddash='dot',
        tickfont=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY, size=12),
    )

    filename = (
        f'{comp_prefix}_{file_var}_{cast_file}_{stat_key}_summary_dotplot.html'
    )
    out_path = os.path.join(vis_dir, filename)
    _write_figure_html(fig, out_path)
    logger.info(
        'Wrote %s Cleveland dot summary HTML: %s', metric_title, out_path
    )
    return out_path


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def _write_rmse_summary_dotplot(
    bar_data,
    models,
    var_name,
    base_var,
    display_var,
    cast_title,
    cast_file,
    file_var,
    comp_prefix,
    start_str,
    end_str,
    x1,
    vis_dir,
    logger,
):
    """Write horizontal Cleveland dot plot for station-by-station RMSE."""
    return _write_cleveland_summary_dotplot(
        bar_data,
        models,
        'rmse',
        var_name,
        base_var,
        display_var,
        cast_title,
        cast_file,
        file_var,
        comp_prefix,
        start_str,
        end_str,
        x1,
        vis_dir,
        logger,
    )


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def _write_central_freq_summary_dotplot(
    bar_data,
    models,
    var_name,
    base_var,
    display_var,
    cast_title,
    cast_file,
    file_var,
    comp_prefix,
    start_str,
    end_str,
    vis_dir,
    logger,
):
    """Write horizontal Cleveland dot plot for station-by-station Central Frequency."""
    return _write_cleveland_summary_dotplot(
        bar_data,
        models,
        'central_freq',
        var_name,
        base_var,
        display_var,
        cast_title,
        cast_file,
        file_var,
        comp_prefix,
        start_str,
        end_str,
        0.0,
        vis_dir,
        logger,
    )


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def _build_combined_cleveland_summary_dotplot_figure(
    bar_data,
    models,
    stats_to_plot,
    var_name,
    base_var,
    display_var,
    cast_title,
    start_str,
    end_str,
    x1,
    logger,
):
    """Build single horizontal Cleveland dot plot with RMSE/Bias/CF toggle + per-stat sort."""
    if bar_data is None or bar_data.empty or not models:
        return None

    unit_str = _extract_stat_unit(var_name, base_var, logger)
    raw_specs = []

    for stat_key, stat_display in stats_to_plot.items():
        stat_cols = [
            f"{stat_key}_{m['key']}"
            for m in models
            if f"{stat_key}_{m['key']}" in bar_data.columns
        ]
        if not stat_cols:
            continue

        df_plot = bar_data.copy()
        numeric_stat = pd.DataFrame(index=df_plot.index)
        for m in models:
            col_m = f"{stat_key}_{m['key']}"
            if col_m in df_plot.columns:
                numeric_stat[m['key']] = pd.to_numeric(
                    df_plot[col_m], errors='coerce'
                )

        has_any_valid = numeric_stat.notna().any(axis=1)
        df_plot = df_plot[has_any_valid].reset_index(drop=True)
        numeric_stat = numeric_stat.loc[has_any_valid].reset_index(drop=True)
        if df_plot.empty:
            continue

        active_models = [
            m
            for m in models
            if m['key'] in numeric_stat.columns
            and not numeric_stat[m['key']].isna().all()
        ]
        if not active_models:
            continue

        all_vals = [
            float(v)
            for m in active_models
            for v in numeric_stat[m['key']]
            if pd.notna(v) and math.isfinite(float(v))
        ]
        if not all_vals:
            continue

        df_plot['_label'] = _station_x_labels(df_plot, base_var)
        df_plot['_spread'] = (
            numeric_stat.max(axis=1) - numeric_stat.min(axis=1)
        ).fillna(0.0)

        if stat_key == 'rmse':
            df_plot['_best_metric'] = numeric_stat.mean(axis=1)
            df_plot['_worst_metric'] = numeric_stat.max(axis=1)
            best_idx = (
                df_plot['_best_metric']
                .sort_values(ascending=True, kind='mergesort', na_position='last')
                .index
            )
            best_btn_label = 'Lowest RMSE First'
            worst_btn_label = 'Highest RMSE First'
        elif stat_key == 'bias':
            abs_stat = numeric_stat.abs()
            df_plot['_best_metric'] = abs_stat.mean(axis=1)
            df_plot['_worst_metric'] = abs_stat.max(axis=1)
            best_idx = (
                df_plot['_best_metric']
                .sort_values(ascending=True, kind='mergesort', na_position='last')
                .index
            )
            best_btn_label = 'Lowest |Bias| First'
            worst_btn_label = 'Highest |Bias| First'
        else:  # central_freq
            df_plot['_best_metric'] = numeric_stat.mean(axis=1)
            df_plot['_worst_metric'] = numeric_stat.min(axis=1)
            best_idx = (
                df_plot['_best_metric']
                .sort_values(ascending=False, kind='mergesort', na_position='last')
                .index
            )
            best_btn_label = 'Highest CF First'
            worst_btn_label = 'Lowest CF First'

        df_plot = df_plot.loc[best_idx].reset_index(drop=True)
        numeric_stat = numeric_stat.loc[best_idx].reset_index(drop=True)
        labels_best = df_plot['_label'].tolist()
        n_stations = len(labels_best)

        order_best_bottom_up = list(reversed(range(n_stations)))
        if stat_key in ('rmse', 'bias'):
            worst_sorted = (
                df_plot['_worst_metric']
                .sort_values(ascending=False, kind='mergesort', na_position='last')
                .index
            )
        else:
            worst_sorted = (
                df_plot['_worst_metric']
                .sort_values(ascending=True, kind='mergesort', na_position='last')
                .index
            )
        spread_sorted = (
            df_plot['_spread']
            .sort_values(ascending=False, kind='mergesort', na_position='last')
            .index
        )
        order_worst_bottom_up = list(reversed(worst_sorted.tolist()))
        order_spread_bottom_up = list(reversed(spread_sorted.tolist()))

        shapes = []
        thresh_annos = []
        if stat_key == 'rmse':
            x_min = 0.0
            x_max = _ymax_for_rmse(all_vals, x1)
            x_axis_title = _rmse_axis_title(var_name, base_var, logger)
            metric_title = 'RMSE'
            hover_val_str = _rmse_value_with_unit(
                '%{x:.3f}', var_name, base_var, logger
            )
            if x1 > 0:
                shapes.append(
                    dict(
                        type='rect',
                        xref='x',
                        yref='y domain',
                        x0=0.0,
                        x1=x1,
                        y0=0.0,
                        y1=1.0,
                        fillcolor=_PASS_TINT,
                        line=dict(width=0),
                        layer='below',
                    )
                )
                shapes.append(
                    dict(
                        type='line',
                        xref='x',
                        yref='y domain',
                        x0=x1,
                        x1=x1,
                        y0=0.0,
                        y1=1.0,
                        line=dict(color=_CRIMSON, width=1.8, dash='solid'),
                    )
                )
                t_txt = _rmse_value_with_unit(x1, var_name, base_var, logger)
                thresh_annos.append(
                    dict(
                        text=f'<b>Target ({t_txt})</b>',
                        xref='x',
                        yref='y domain',
                        x=x1,
                        y=1.0,
                        xanchor='center',
                        yanchor='bottom',
                        showarrow=False,
                        font=dict(color=_CRIMSON, size=12, family=_PLOT_FONT),
                    )
                )
        elif stat_key == 'bias':
            max_abs = max(abs(v) for v in all_vals)
            if x1 > 0:
                max_abs = max(max_abs, x1 * 1.6)
            bound = max_abs * 1.15 if max_abs > 0 else 0.5
            x_min = -bound
            x_max = bound
            x_axis_title = f'Bias ({unit_str})' if unit_str else 'Bias'
            metric_title = 'Bias'
            hover_val_str = f'%{{x:+.3f}} {unit_str}'.strip()
            if x1 > 0:
                shapes.append(
                    dict(
                        type='rect',
                        xref='x',
                        yref='y domain',
                        x0=-x1,
                        x1=x1,
                        y0=0.0,
                        y1=1.0,
                        fillcolor=_PASS_TINT,
                        line=dict(width=0),
                        layer='below',
                    )
                )
            shapes.append(
                dict(
                    type='line',
                    xref='x',
                    yref='y domain',
                    x0=0.0,
                    x1=0.0,
                    y0=0.0,
                    y1=1.0,
                    line=dict(color=_SPREAD_LINE, width=1.2, dash='dash'),
                    layer='below',
                )
            )
            if x1 > 0:
                for edge_x in (-x1, x1):
                    shapes.append(
                        dict(
                            type='line',
                            xref='x',
                            yref='y domain',
                            x0=edge_x,
                            x1=edge_x,
                            y0=0.0,
                            y1=1.0,
                            line=dict(color=_CRIMSON, width=1.8, dash='solid'),
                        )
                    )
                t_txt = _rmse_value_with_unit(x1, var_name, base_var, logger)
                thresh_annos.append(
                    dict(
                        text=f'<b>Target (±{t_txt})</b>',
                        xref='x',
                        yref='y domain',
                        x=0.0,
                        y=1.0,
                        xanchor='center',
                        yanchor='bottom',
                        showarrow=False,
                        font=dict(color=_CRIMSON, size=12, family=_PLOT_FONT),
                    )
                )
        else:  # central_freq
            x_min = _cf_xmin(all_vals)
            x_max = 101.5
            x_axis_title = 'Central frequency (%)'
            metric_title = 'Central Frequency'
            hover_val_str = '%{x:.2f}%'
            shapes.append(
                dict(
                    type='rect',
                    xref='x',
                    yref='y domain',
                    x0=90.0,
                    x1=100.0,
                    y0=0.0,
                    y1=1.0,
                    fillcolor=_PASS_TINT,
                    line=dict(width=0),
                    layer='below',
                )
            )
            shapes.append(
                dict(
                    type='line',
                    xref='x',
                    yref='y domain',
                    x0=90.0,
                    x1=90.0,
                    y0=0.0,
                    y1=1.0,
                    line=dict(color=_CRIMSON, width=1.8, dash='solid'),
                )
            )
            thresh_annos.append(
                dict(
                    text='<b>90% Target</b>',
                    xref='x',
                    yref='y domain',
                    x=90.0,
                    y=1.0,
                    xanchor='center',
                    yanchor='bottom',
                    showarrow=False,
                    font=dict(color=_CRIMSON, size=12, family=_PLOT_FONT),
                )
            )

        raw_specs.append(
            {
                'stat_key': stat_key,
                'stat_display': stat_display,
                'metric_title': metric_title,
                'df_plot': df_plot,
                'numeric_stat': numeric_stat,
                'active_models': active_models,
                'labels_best': labels_best,
                'n_stations': n_stations,
                'order_best_bottom_up': order_best_bottom_up,
                'order_worst_bottom_up': order_worst_bottom_up,
                'order_spread_bottom_up': order_spread_bottom_up,
                'best_btn_label': best_btn_label,
                'worst_btn_label': worst_btn_label,
                'x_min': x_min,
                'x_max': x_max,
                'x_axis_title': x_axis_title,
                'hover_val_str': hover_val_str,
                'shapes': shapes,
                'thresh_annos': thresh_annos,
            }
        )

    if not raw_specs:
        return None

    show_toggle = len(raw_specs) > 1
    max_n_stations = max(spec['n_stations'] for spec in raw_specs)
    max_lbl_len = max(
        (len(s) for spec in raw_specs for s in spec['labels_best']),
        default=8,
    )
    top_margin = 148 if show_toggle else 116
    bottom_margin = 72
    plot_area_h = max(250, 28 * max_n_stations)
    fig_height = plot_area_h + top_margin + bottom_margin
    fig_width = 940
    left_margin = max(115, min(220, 14 + 8 * max_lbl_len))
    plot_area_w = max(260.0, float(fig_width - left_margin - 255))

    fig = go.Figure()
    built_specs = []
    default_y_all = []

    for s_idx, spec in enumerate(raw_specs):
        stat_key = spec['stat_key']
        metric_title = spec['metric_title']
        df_plot = spec['df_plot']
        numeric_stat = spec['numeric_stat']
        active_models = spec['active_models']
        labels_best = spec['labels_best']
        n_stations = spec['n_stations']
        order_best = spec['order_best_bottom_up']
        order_worst = spec['order_worst_bottom_up']
        order_spread = spec['order_spread_bottom_up']
        x_min = spec['x_min']
        x_max = spec['x_max']
        hover_val_str = spec['hover_val_str']
        is_initial = s_idx == 0

        min_sep_x = max(1e-9, (x_max - x_min) * (11.0 / plot_area_w))
        dodge_by_row = []
        row_points_list = []
        for row_idx in range(n_stations):
            pts = []
            for m in active_models:
                val = numeric_stat.loc[row_idx, m['key']]
                if pd.notna(val) and math.isfinite(float(val)):
                    pts.append((m['key'], float(val)))
            row_points_list.append(pts)
            dodge_by_row.append(_compute_cleveland_dodge_offsets(pts, min_sep_x))

        def _build_spread_xy(row_order, r_pts=row_points_list, d_rows=dodge_by_row):
            pos_map = {r_idx: float(y_i) for y_i, r_idx in enumerate(row_order)}
            sx = []
            sy = []
            for row_idx, pts in enumerate(r_pts):
                base_y = pos_map[row_idx]
                if len(pts) >= 2:
                    vals_only = [v for _, v in pts]
                    lo_v, hi_v = min(vals_only), max(vals_only)
                    if hi_v > lo_v:
                        sx.extend([lo_v, hi_v, None])
                        sy.extend([base_y, base_y, None])
                offs = d_rows[row_idx]
                for m_key, x_v in pts:
                    dy = offs.get(m_key, 0.0)
                    if abs(dy) > 1e-6:
                        sx.extend([x_v, x_v, None])
                        sy.extend([base_y, round(base_y + dy, 4), None])
            return sx, sy

        start_trace_idx = len(fig.data)
        seg_x, seg_y_best = _build_spread_xy(order_best)
        has_spread_trace = bool(seg_x)
        if has_spread_trace:
            fig.add_trace(
                go.Scatter(
                    x=seg_x,
                    y=seg_y_best,
                    mode='lines',
                    line=dict(color=_SPREAD_LINE, width=2.2),
                    name='Model Spread',
                    legendrank=200,
                    showlegend=True,
                    visible=is_initial,
                    hoverinfo='skip',
                )
            )
            default_y_all.append(seg_y_best)

        pos_best = {r_idx: float(y_i) for y_i, r_idx in enumerate(order_best)}
        traced_model_rows = []

        for m_idx, m in enumerate(active_models):
            s_vals = numeric_stat[m['key']]
            valid_rows = [
                r_idx
                for r_idx in range(n_stations)
                if pd.notna(s_vals.loc[r_idx])
                and math.isfinite(float(s_vals.loc[r_idx]))
            ]
            if not valid_rows:
                continue

            traced_model_rows.append((m['key'], valid_rows))
            sub_df = df_plot.loc[valid_rows]
            x_vals = [float(s_vals.loc[r_idx]) for r_idx in valid_rows]
            y_vals = [
                round(pos_best[r_idx] + dodge_by_row[r_idx].get(m['key'], 0.0), 4)
                for r_idx in valid_rows
            ]
            y_labels = sub_df['_label'].tolist()

            depth_col = f"obs_water_depth_{m['key']}"
            depths = (
                sub_df[depth_col].fillna('N/A').astype(str).tolist()
                if depth_col in sub_df.columns
                else ['N/A'] * len(sub_df)
            )

            if stat_key == 'rmse':
                statuses = [
                    'Pass' if (x1 <= 0 or v <= x1) else 'Fail' for v in x_vals
                ]
            elif stat_key == 'bias':
                statuses = [
                    'Pass' if (x1 <= 0 or abs(v) <= x1) else 'Fail'
                    for v in x_vals
                ]
            else:
                statuses = ['Pass' if v >= 90.0 else 'Fail' for v in x_vals]

            dodge_notes = [
                '<br><i>Vertically dodged (overlapping)</i>'
                if abs(dodge_by_row[r_idx].get(m['key'], 0.0)) > 1e-4
                else ''
                for r_idx in valid_rows
            ]

            if base_var in ('cu', 'cu_dir'):
                custom = list(
                    zip(
                        y_labels,
                        [m['label']] * len(y_labels),
                        depths,
                        statuses,
                        dodge_notes,
                    )
                )
                hover_tmpl = (
                    '<b>Station:</b> %{customdata[0]}<br>'
                    '<b>Model:</b> %{customdata[1]}<br>'
                    '<b>Obs depth:</b> %{customdata[2]} m<br>'
                    f'<b>{metric_title}:</b> {hover_val_str} (%{{customdata[3]}})'
                    '%{customdata[4]}'
                    '<extra></extra>'
                )
            else:
                custom = list(
                    zip(
                        y_labels,
                        [m['label']] * len(y_labels),
                        statuses,
                        dodge_notes,
                    )
                )
                hover_tmpl = (
                    '<b>Station:</b> %{customdata[0]}<br>'
                    '<b>Model:</b> %{customdata[1]}<br>'
                    f'<b>{metric_title}:</b> {hover_val_str} (%{{customdata[2]}})'
                    '%{customdata[3]}'
                    '<extra></extra>'
                )

            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode='markers',
                    name=m['label'],
                    legendrank=10 + m_idx,
                    customdata=custom,
                    hovertemplate=hover_tmpl,
                    visible=is_initial,
                    marker=dict(
                        symbol=m.get('symbol', 'circle'),
                        size=12,
                        color=m['color'],
                        opacity=0.86,
                        line=dict(color='white', width=1.5),
                    ),
                )
            )
            default_y_all.append(y_vals)

        end_trace_idx = len(fig.data)
        stat_trace_indices = list(range(start_trace_idx, end_trace_idx))

        def _build_stat_trace_ys(
            row_order,
            has_sp=has_spread_trace,
            t_rows=traced_model_rows,
            d_rows=dodge_by_row,
            sp_fn=_build_spread_xy,
        ):
            pos_map = {r_idx: float(y_i) for y_i, r_idx in enumerate(row_order)}
            ys = []
            if has_sp:
                _, sy = sp_fn(row_order)
                ys.append(sy)
            for m_key, v_rows in t_rows:
                ys.append(
                    [
                        round(pos_map[r_idx] + d_rows[r_idx].get(m_key, 0.0), 4)
                        for r_idx in v_rows
                    ]
                )
            return ys

        tickvals_y = list(range(n_stations))
        ticktext_best = [labels_best[r_idx] for r_idx in order_best]
        ticktext_worst = [labels_best[r_idx] for r_idx in order_worst]
        ticktext_spread = [labels_best[r_idx] for r_idx in order_spread]

        sort_buttons = [
            dict(
                label=spec['best_btn_label'],
                method='update',
                args=[
                    {'y': _build_stat_trace_ys(order_best)},
                    {'yaxis.ticktext': ticktext_best},
                    stat_trace_indices,
                ],
            ),
            dict(
                label=spec['worst_btn_label'],
                method='update',
                args=[
                    {'y': _build_stat_trace_ys(order_worst)},
                    {'yaxis.ticktext': ticktext_worst},
                    stat_trace_indices,
                ],
            ),
            dict(
                label='Largest Model Spread',
                method='update',
                args=[
                    {'y': _build_stat_trace_ys(order_spread)},
                    {'yaxis.ticktext': ticktext_spread},
                    stat_trace_indices,
                ],
            ),
        ]

        title_text = (
            f'<span style="font-size:17px;color:{_TEXT_PRIMARY}">'
            f'<b>NOAA/NOS OFS Skill Comparison — Station {metric_title} Summary</b></span><br>'
            f'<span style="font-size:14px;color:{_TEXT_SECONDARY}">'
            f'{display_var} ({cast_title})</span><br>'
            f'<span style="font-size:12px;color:{_TEXT_MUTED}">'
            f'{start_str} – {end_str} UTC</span>'
        )

        built_specs.append(
            {
                **spec,
                'start_trace_idx': start_trace_idx,
                'end_trace_idx': end_trace_idx,
                'has_spread_trace': has_spread_trace,
                'n_legend_items': len(traced_model_rows)
                + (1 if has_spread_trace else 0),
                'tickvals_y': tickvals_y,
                'ticktext_best': ticktext_best,
                'sort_buttons': sort_buttons,
                'title_text': title_text,
            }
        )

    max_legend_items = max(spec['n_legend_items'] for spec in built_specs)
    legend_px = 36 + 24 * max_legend_items
    dropdown_label_y = max(0.18, 1.0 - (legend_px + 22.0) / plot_area_h)
    dropdown_menu_y = max(0.12, dropdown_label_y - (5.0 / plot_area_h))

    sort_label_anno = dict(
        text='<b>Sort stations</b>',
        xref='paper',
        yref='paper',
        x=1.03,
        y=dropdown_label_y,
        xanchor='left',
        yanchor='bottom',
        showarrow=False,
        font=dict(family=_PLOT_FONT, size=12, color=_TEXT_SECONDARY),
    )

    for spec in built_specs:
        spec['annotations'] = list(spec['thresh_annos']) + [sort_label_anno]

    total_traces = len(fig.data)
    sort_menus = [
        dict(
            type='dropdown',
            direction='down',
            active=0,
            visible=(s_idx == 0),
            x=1.03,
            xanchor='left',
            y=dropdown_menu_y,
            yanchor='top',
            pad=dict(t=4, b=4, l=6, r=6),
            buttons=spec['sort_buttons'],
            font=dict(size=12, color=_TEXT_SECONDARY, family=_PLOT_FONT),
            bgcolor=_PANEL_BG,
            bordercolor=_PANEL_BORDER,
            borderwidth=1,
        )
        for s_idx, spec in enumerate(built_specs)
    ]

    if show_toggle:
        stat_buttons = []
        for s_idx, spec in enumerate(built_specs):
            vis = [
                spec['start_trace_idx'] <= idx < spec['end_trace_idx']
                for idx in range(total_traces)
            ]
            layout_patch = {
                'title.text': spec['title_text'],
                'xaxis.title.text': spec['x_axis_title'],
                'xaxis.range': [spec['x_min'], spec['x_max']],
                'xaxis.autorange': False,
                'yaxis.tickvals': spec['tickvals_y'],
                'yaxis.ticktext': spec['ticktext_best'],
                'yaxis.range': [-0.65, spec['n_stations'] - 0.35],
                'shapes': spec['shapes'],
                'annotations': spec['annotations'],
            }
            for other_i in range(len(built_specs)):
                layout_patch[f'updatemenus[{1 + other_i}].visible'] = (
                    other_i == s_idx
                )
                layout_patch[f'updatemenus[{1 + other_i}].active'] = 0

            stat_buttons.append(
                dict(
                    label=spec['stat_display'],
                    method='update',
                    args=[{'visible': vis, 'y': default_y_all}, layout_patch],
                )
            )

        stat_menu_y = 1.0 + (34.0 / plot_area_h)
        stat_menu = dict(
            type='buttons',
            direction='right',
            active=0,
            showactive=True,
            x=0.0,
            xanchor='left',
            y=stat_menu_y,
            yanchor='bottom',
            pad=dict(t=4, b=4, l=6, r=6),
            buttons=stat_buttons,
            font=dict(size=12, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            bgcolor=_PANEL_BG,
            bordercolor=_PANEL_BORDER,
            borderwidth=1,
        )
        updatemenus = [stat_menu, *sort_menus]
    else:
        updatemenus = sort_menus

    init_spec = built_specs[0]
    fig.update_layout(
        title=dict(
            text=init_spec['title_text'],
            font=dict(size=17, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            y=1.0,
            yref='container',
            x=0.0,
            xref='paper',
            xanchor='left',
            yanchor='top',
            pad=dict(t=22),
        ),
        shapes=init_spec['shapes'],
        annotations=init_spec['annotations'],
        font=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY),
        paper_bgcolor='white',
        plot_bgcolor='white',
        template='plotly_white',
        hovermode='closest',
        hoverlabel=dict(
            bgcolor='white',
            bordercolor=_PANEL_BORDER,
            font=dict(family=_PLOT_FONT, size=13, color=_TEXT_PRIMARY),
        ),
        legend=dict(
            title=dict(
                text='<b>Models</b>',
                font=dict(size=12, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            ),
            orientation='v',
            yanchor='top',
            y=1.0,
            xanchor='left',
            x=1.03,
            tracegroupgap=2,
            itemsizing='constant',
            bgcolor=_PANEL_BG,
            borderwidth=0,
            font=dict(size=12, color=_TEXT_SECONDARY, family=_PLOT_FONT),
            itemclick='toggle',
            itemdoubleclick=False,
        ),
        updatemenus=updatemenus,
        margin=dict(l=left_margin, r=255, t=top_margin, b=bottom_margin),
        height=fig_height,
        width=fig_width,
    )
    fig.update_xaxes(
        title_text=init_spec['x_axis_title'],
        range=[init_spec['x_min'], init_spec['x_max']],
        title_font=dict(family=_PLOT_FONT, color=_TEXT_PRIMARY, size=15),
        title_standoff=10,
        mirror=False,
        ticks='outside',
        ticklen=5,
        tickcolor=_AXIS_LINE,
        showline=True,
        linecolor=_AXIS_LINE,
        linewidth=1.2,
        showgrid=True,
        gridcolor=_GRID_LINE,
        zeroline=False,
        tickfont=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY, size=12),
    )
    fig.update_yaxes(
        title_text='Station',
        type='linear',
        tickmode='array',
        tickvals=init_spec['tickvals_y'],
        ticktext=init_spec['ticktext_best'],
        range=[-0.65, init_spec['n_stations'] - 0.35],
        title_font=dict(family=_PLOT_FONT, color=_TEXT_PRIMARY, size=15),
        title_standoff=10,
        mirror=False,
        ticks='outside',
        ticklen=6,
        tickcolor='rgba(0, 0, 0, 0)',
        showline=False,
        showgrid=True,
        gridcolor='rgba(203, 213, 225, 0.7)',
        gridwidth=1,
        griddash='dot',
        tickfont=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY, size=12),
    )
    return fig


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def _write_combined_cleveland_summary_dotplot(
    bar_data,
    models,
    stats_to_plot,
    var_name,
    base_var,
    display_var,
    cast_title,
    cast_file,
    file_var,
    comp_prefix,
    start_str,
    end_str,
    x1,
    vis_dir,
    logger,
):
    """Write combined RMSE/Bias/Central Frequency Cleveland dot summary HTML."""
    fig = _build_combined_cleveland_summary_dotplot_figure(
        bar_data,
        models,
        stats_to_plot,
        var_name,
        base_var,
        display_var,
        cast_title,
        start_str,
        end_str,
        x1,
        logger,
    )
    if fig is None:
        return None

    filename = f'{comp_prefix}_{file_var}_{cast_file}_summary_dotplot.html'
    out_path = os.path.join(vis_dir, filename)
    _write_figure_html(fig, out_path)
    logger.info('Wrote combined Cleveland dot summary HTML: %s', out_path)
    return out_path


def _extract_stat_unit(var_name, base_var, logger):
    """Return physical unit string (e.g., 'm', '°C', 'PSU') for RMSE/Bias displays."""
    titled = _rmse_axis_title(var_name, base_var, logger)
    if '(' in titled and ')' in titled:
        unit = titled.split('(', 1)[1].rsplit(')', 1)[0].strip()
        if unit:
            return unit
    return _FALLBACK_UNITS.get(base_var, '')


def _scale_spread_marker_sizes(
    spread_values,
    min_size=10.5,
    max_size=22.0,
    default_size=12.5,
):
    """Map inter-model spread values into marker diameters [min_size, max_size]."""
    pos_spreads = sorted(
        float(v)
        for v in spread_values
        if v is not None and pd.notna(v) and math.isfinite(float(v)) and float(v) > 0.0
    )
    if not pos_spreads:
        return [default_size for _ in spread_values]

    # Use 95th percentile so one extreme outlier does not compress all other markers
    p95_idx = min(
        len(pos_spreads) - 1,
        max(0, int(math.ceil(0.95 * len(pos_spreads))) - 1),
    )
    scale_max = pos_spreads[p95_idx]
    if scale_max <= 0.0:
        return [default_size for _ in spread_values]

    sizes = []
    for val in spread_values:
        if val is None or pd.isna(val) or not math.isfinite(float(val)):
            sizes.append(default_size)
        else:
            frac = min(1.0, max(0.0, float(val) / scale_max))
            sizes.append(round(min_size + (max_size - min_size) * frac, 2))
    return sizes


def _compute_station_stat_summary(row_s, models, stat_key, x1):
    """Compute per-station values, pass flags, inter-model spread, and best model(s)."""
    values = {}
    passed = {}
    valid_items = []

    for m in models:
        raw = row_s.get(f"{stat_key}_{m['key']}")
        num = pd.to_numeric(pd.Series([raw]), errors='coerce').iloc[0]
        if pd.isna(num) or not math.isfinite(float(num)):
            values[m['key']] = None
            passed[m['key']] = None
        else:
            fval = float(num)
            values[m['key']] = fval
            p_flag = bool(
                _compute_pass_mask(pd.Series([fval]), stat_key, x1).iloc[0]
            )
            passed[m['key']] = p_flag
            valid_items.append((m, fval))

    if len(valid_items) >= 2:
        vals_only = [v for _, v in valid_items]
        min_v = min(vals_only)
        max_v = max(vals_only)
        spread = max_v - min_v
    elif len(valid_items) == 1:
        min_v = max_v = valid_items[0][1]
        spread = 0.0
    else:
        min_v = max_v = spread = None

    best_models = []
    best_keys = []
    if valid_items:
        if stat_key == 'rmse':
            best_score = min(v for _, v in valid_items)
            winners = [m for m, v in valid_items if v <= best_score + 1e-9]
        elif stat_key == 'central_freq':
            best_score = max(v for _, v in valid_items)
            winners = [m for m, v in valid_items if v >= best_score - 1e-9]
        else:  # bias: closest to 0
            best_score = min(abs(v) for _, v in valid_items)
            winners = [m for m, v in valid_items if abs(v) <= best_score + 1e-9]
        best_models = [m['short'] for m in winners]
        best_keys = [m['key'] for m in winners]

    return {
        'values': values,
        'passed': passed,
        'min_val': min_v,
        'max_val': max_v,
        'spread': spread,
        'best_models': best_models,
        'best_keys': best_keys,
    }


def _format_stat_value(val, stat_key, unit_str):
    """Format a statistic value cleanly for hover cards."""
    if val is None or pd.isna(val):
        return 'N/A'
    if stat_key == 'central_freq':
        return f'{float(val):.2f}%'
    return f'{float(val):.3f} {unit_str}'.strip()


def _interpolate_colorscale(val, cmin, cmax, colorscale):
    """Interpolate a hex color along a [(stop, '#rrggbb'), ...] Plotly colorscale."""
    if not colorscale:
        return _TIE_COLOR
    if val is None or pd.isna(val) or not math.isfinite(float(val)):
        return colorscale[0][1]
    span = float(cmax) - float(cmin)
    t = 0.0 if span <= 0.0 else max(0.0, min(1.0, (float(val) - float(cmin)) / span))

    def _hex_to_rgb(hex_c):
        h = hex_c.lstrip('#')
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    for idx in range(len(colorscale) - 1):
        s0, c0 = colorscale[idx]
        s1, c1 = colorscale[idx + 1]
        if s0 <= t <= s1:
            local = 0.0 if s1 <= s0 else (t - s0) / (s1 - s0)
            r0, g0, b0 = _hex_to_rgb(c0)
            r1, g1, b1 = _hex_to_rgb(c1)
            r = round(r0 + (r1 - r0) * local)
            g = round(g0 + (g1 - g0) * local)
            b = round(b0 + (b1 - b0) * local)
            return f'#{r:02x}{g:02x}{b:02x}'
    return colorscale[-1][1]


def _downsample_timeseries_df(
    df,
    primary_col,
    max_points=320,
    extra_cols=None,
):
    """Downsample a chronological DataFrame while preserving per-series extrema."""
    total = len(df)
    if total <= max_points:
        return df

    def _pick_valid_extrema(col_name):
        vals = pd.to_numeric(df[col_name], errors='coerce').tolist()
        valid_pos = [
            idx
            for idx, v in enumerate(vals)
            if v is not None and pd.notna(v) and math.isfinite(float(v))
        ]
        n_valid = len(valid_pos)
        if n_valid == 0:
            return set()
        if n_valid <= max_points:
            return set(valid_pos)

        n_buckets = max(2, max_points // 2)
        chosen = {valid_pos[0], valid_pos[-1]}
        for b_idx in range(n_buckets):
            lo = (b_idx * n_valid) // n_buckets
            hi = ((b_idx + 1) * n_valid) // n_buckets
            if hi <= lo:
                continue
            min_i = max_i = None
            min_v = float('inf')
            max_v = float('-inf')
            for pos in range(lo, hi):
                r_idx = valid_pos[pos]
                fv = float(vals[r_idx])
                if fv < min_v:
                    min_v = fv
                    min_i = r_idx
                if fv > max_v:
                    max_v = fv
                    max_i = r_idx
            if min_i is not None:
                chosen.add(min_i)
            if max_i is not None:
                chosen.add(max_i)
        return chosen

    keep = {0, total - 1} | _pick_valid_extrema(primary_col)
    for col in extra_cols or ():
        if col in df.columns:
            keep |= _pick_valid_extrema(col)

    return df.iloc[sorted(keep)].reset_index(drop=True)


def _parse_cu_candidate_tokens(candidates, prefix, cast_tokens):
    """Extract (filepath, depth_bin_token, mid_str) tuples from candidate current pair files."""
    parsed = []
    for filepath in candidates:
        base = os.path.basename(filepath)
        if not base.startswith(prefix):
            continue
        rem = base[len(prefix) :]
        mid_str = rem
        for c_tok in cast_tokens:
            marker = f'_{c_tok}_'
            if marker in rem:
                mid_str = rem.split(marker, 1)[0]
                break
        depth_tok = mid_str.split('_', 1)[0]
        parsed.append((filepath, depth_tok, mid_str))
    return parsed


def _bin_sort_key(depth_tok):
    """Sort key ordering depth-bin tokens ('4.5m', 'bin2', etc.) numerically."""
    match = re.search(r'[-+]?\d+(?:\.\d+)?', str(depth_tok))
    return (float(match.group(0)) if match else float('inf'), str(depth_tok))


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches
def _match_pair_file_for_station_row(
    row_s,
    model,
    sid,
    pair_short_var,
    cast,
    cast_file,
    pair_dir,
    bin_rank=0,
    total_bins=1,
):
    """Locate the paired .int file (and currents depth-bin token) matching a map station row."""
    if not pair_dir or not os.path.isdir(pair_dir):
        return None, ''

    cast_tokens = list(dict.fromkeys([str(cast), str(cast_file)]))
    candidates = []
    for c_tok in cast_tokens:
        pattern = os.path.join(
            pair_dir,
            f"{model['ofs']}_{pair_short_var}_{sid}_*_{c_tok}_{model['filetype']}_pair.int",
        )
        candidates.extend(glob.glob(pattern))
    candidates = sorted(dict.fromkeys(candidates))
    if not candidates:
        return None, ''

    node_raw = row_s.get(f"NODE_{model['key']}")
    node_str = (
        str(node_raw).strip()
        if pd.notna(node_raw) and str(node_raw).strip() not in ('', 'nan', 'None')
        else ''
    )

    if pair_short_var != 'cu':
        if node_str and len(candidates) > 1:
            for fp in candidates:
                if f'_{node_str}_' in os.path.basename(fp):
                    return fp, ''
        return candidates[0], ''

    prefix = f"{model['ofs']}_cu_{sid}_"
    parsed = _parse_cu_candidate_tokens(candidates, prefix, cast_tokens)
    if not parsed:
        return candidates[0], ''

    # 1. Exact NODE token match if NODE carries bin/node identifier
    if node_str and len(parsed) > 1:
        node_matches = [
            item
            for item in parsed
            if item[2] == node_str or f'_{node_str}' in f'_{item[2]}_'
        ]
        if len(node_matches) == 1:
            return node_matches[0][0], node_matches[0][1]

    # 2. Numeric depth match against _bin_key (obs_water_depth)
    bkey_raw = row_s.get('_bin_key', '')
    if pd.notna(bkey_raw) and str(bkey_raw).strip():
        try:
            target_depth = float(str(bkey_raw).strip())
            best_item = None
            best_diff = float('inf')
            for item in parsed:
                cleaned = str(item[1]).strip().rstrip('mM')
                try:
                    cand_depth = float(cleaned)
                except ValueError:
                    continue
                diff = abs(cand_depth - target_depth)
                if diff < best_diff:
                    best_diff = diff
                    best_item = item
            if best_item is not None and best_diff <= 0.25:
                return best_item[0], best_item[1]
        except ValueError:
            pass

    # 3. Single candidate / single bin
    if len(parsed) == 1 and total_bins == 1:
        return parsed[0][0], parsed[0][1]

    # 4. Rank-ordered fallback across sorted depth bins
    parsed_sorted = sorted(parsed, key=lambda item: _bin_sort_key(item[1]))
    pick = parsed_sorted[min(max(0, bin_rank), len(parsed_sorted) - 1)]
    return pick[0], pick[1]


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def _load_map_station_timeseries(
    map_df,
    station_order,
    models,
    base_var,
    unit_str,
    cast,
    cast_file,
    comp_prefix,
    pair_dir,
    ts_dir,
):
    """Build compact per-station time-series payloads and standalone HTML links for the map panel."""
    pair_short_var = 'cu' if base_var in ('cu', 'cu_dir') else base_var
    is_cu_file = pair_short_var == 'cu'
    is_cu_dir = base_var == 'cu_dir'
    convert_to_knots = (
        base_var == 'cu'
        and unit_str
        and ('knot' in unit_str.lower() or unit_str.strip().lower() == 'kt')
    )

    if is_cu_file:
        col_names = [
            'Julian',
            'year',
            'month',
            'day',
            'hour',
            'minute',
            'OBS_SPD',
            'OFS_SPD',
            'BIAS_SPD',
            'OBS_DIR',
            'OFS_DIR',
            'BIAS_DIR',
        ]
    else:
        col_names = [
            'Julian',
            'year',
            'month',
            'day',
            'hour',
            'minute',
            'OBS',
            'OFS',
            'BIAS',
        ]
    date_cols = ['year', 'month', 'day', 'hour', 'minute']

    # Precompute per-ID bin rank so multi-bin ADCP stations pair deterministically
    rows_by_sid = {}
    for row_idx, row_s in map_df.iterrows():
        sid = str(row_s['ID'])
        bkey = row_s.get('_bin_key', '')
        try:
            bnum = float(bkey) if pd.notna(bkey) and str(bkey).strip() else float(row_idx)
        except ValueError:
            bnum = float(row_idx)
        rows_by_sid.setdefault(sid, []).append((bnum, row_idx))

    bin_rank_map = {}
    for sid, items in rows_by_sid.items():
        sorted_items = sorted(items, key=lambda pair: (pair[0], pair[1]))
        total_b = len(sorted_items)
        for rank_i, (_, r_idx) in enumerate(sorted_items):
            bin_rank_map[r_idx] = (rank_i, total_b)

    ts_by_station = {}
    has_any_ts = False

    for row_idx, st_key in enumerate(station_order):
        row_s = map_df.loc[row_idx]
        sid = str(row_s['ID'])
        b_rank, b_total = bin_rank_map.get(row_idx, (0, 1))

        matched_files = []
        matched_bin_tok = ''
        for m in models:
            fp, bin_tok = _match_pair_file_for_station_row(
                row_s,
                m,
                sid,
                pair_short_var,
                cast,
                cast_file,
                pair_dir,
                bin_rank=b_rank,
                total_bins=b_total,
            )
            if fp:
                matched_files.append((m, fp))
                if bin_tok and not matched_bin_tok:
                    matched_bin_tok = bin_tok

        # Check standalone time_series HTML link if it exists on disk
        ts_href = None
        if ts_dir and os.path.isdir(ts_dir) and not is_cu_dir:
            candidate_st_keys = []
            if is_cu_file and matched_bin_tok:
                candidate_st_keys.append(f'{sid}_{matched_bin_tok}')
            bkey_str = str(row_s.get('_bin_key', '')).strip()
            if is_cu_file and bkey_str:
                candidate_st_keys.append(f'{sid}_{bkey_str}')
            candidate_st_keys.append(sid)
            for st_tok in dict.fromkeys(candidate_st_keys):
                fname = f'{comp_prefix}_{pair_short_var}_{st_tok}_{cast_file}_timeseries.html'
                if os.path.isfile(os.path.join(ts_dir, fname)):
                    ts_href = f'../time_series/{fname}'
                    break

        ts_data = None
        if matched_files:
            merged_ts = None
            obs_cols = []
            model_cols = []
            for m, fp in matched_files:
                try:
                    df_m = pd.read_csv(
                        fp, sep=r'\s+', names=col_names, header=0
                    )
                    df_m['DateTime'] = pd.to_datetime(
                        df_m[date_cols], errors='coerce'
                    )
                    df_m = df_m[df_m['DateTime'].notna()].drop_duplicates(
                        subset=['DateTime']
                    )
                    if df_m.empty:
                        continue

                    if is_cu_file:
                        if is_cu_dir:
                            obs_s = pd.to_numeric(df_m['OBS_DIR'], errors='coerce')
                            ofs_s = pd.to_numeric(df_m['OFS_DIR'], errors='coerce')
                        else:
                            scale = 1.943844 if convert_to_knots else 1.0
                            obs_s = pd.to_numeric(df_m['OBS_SPD'], errors='coerce') * scale
                            ofs_s = pd.to_numeric(df_m['OFS_SPD'], errors='coerce') * scale
                    else:
                        obs_s = pd.to_numeric(df_m['OBS'], errors='coerce')
                        ofs_s = pd.to_numeric(df_m['OFS'], errors='coerce')

                    obs_col = f"_obs_{m['key']}"
                    m_col = m['key']
                    part = pd.DataFrame(
                        {
                            'DateTime': df_m['DateTime'],
                            obs_col: obs_s,
                            m_col: ofs_s,
                        }
                    )
                    obs_cols.append(obs_col)
                    model_cols.append(m_col)
                    if merged_ts is None:
                        merged_ts = part
                    else:
                        merged_ts = pd.merge(
                            merged_ts, part, on='DateTime', how='outer'
                        )
                except (OSError, ValueError, KeyError, pd.errors.ParserError):
                    continue

            if merged_ts is not None and not merged_ts.empty and model_cols:
                merged_ts = merged_ts.sort_values(
                    by='DateTime', kind='mergesort'
                ).reset_index(drop=True)
                merged_ts['OBS'] = (
                    merged_ts[obs_cols].bfill(axis=1).iloc[:, 0]
                )
                valid_mask = (
                    merged_ts['OBS'].notna()
                    & merged_ts[model_cols].notna().any(axis=1)
                )
                merged_ts = merged_ts[valid_mask].reset_index(drop=True)

                if not merged_ts.empty:
                    sub_ts = _downsample_timeseries_df(
                        merged_ts,
                        'OBS',
                        max_points=320,
                        extra_cols=model_cols,
                    )
                    models_dict = {}
                    for m_col in model_cols:
                        if sub_ts[m_col].notna().any():
                            models_dict[m_col] = [
                                round(float(v), 3)
                                if pd.notna(v) and math.isfinite(float(v))
                                else None
                                for v in sub_ts[m_col]
                            ]
                    if models_dict:
                        ts_data = {
                            't': sub_ts['DateTime']
                            .dt.strftime('%Y-%m-%dT%H:%M')
                            .tolist(),
                            'obs': [
                                round(float(v), 3)
                                if pd.notna(v) and math.isfinite(float(v))
                                else None
                                for v in sub_ts['OBS']
                            ],
                            'models': models_dict,
                        }

        if ts_data is not None or ts_href is not None:
            has_any_ts = True
        ts_by_station[st_key] = {
            'ts': ts_data,
            'ts_href': ts_href,
        }

    return ts_by_station, has_any_ts


_MAP_VAR_LABELS = {
    'water_level': 'Water Level',
    'water_temperature': 'Water Temperature',
    'temperature': 'Water Temperature',
    'salinity': 'Salinity',
    'currents': 'Current Speed',
    'currents_dir': 'Current Direction',
    'water_level_hw': 'Water Level (High Tide)',
    'water_level_lw': 'Water Level (Low Tide)',
}


def _write_interactive_comparison_map_html(
    fig_map,
    out_path,
    payload,
    page_title,
):
    """Write self-contained HTML pairing the Master Map with a synchronized station inspector."""
    stem = os.path.basename(out_path).removesuffix('.html')
    map_div_id = 'ofs-comparison-map'
    plot_html = fig_map.to_html(
        full_html=False,
        include_plotlyjs=True,
        div_id=map_div_id,
        config={
            'responsive': True,
            'toImageButtonOptions': {
                'format': 'png',
                'filename': stem,
                'height': int(getattr(fig_map.layout, 'height', 655) or 655),
                'width': 780,
                'scale': _PNG_EXPORT_SCALE,
            },
        },
    )

    payload_json = json.dumps(payload, allow_nan=False).replace('</', '<\\/')
    safe_title = html.escape(page_title)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 14px 18px;
      background: #ffffff;
      color: {_TEXT_PRIMARY};
      font-family: '{_PLOT_FONT}', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}
    .dashboard-wrap {{
      max-width: 1320px;
      width: 100%;
      margin: 0 auto;
      display: grid;
      grid-template-columns: minmax(0, 1.1fr) minmax(460px, 0.9fr);
      gap: 18px;
      align-items: start;
    }}
    .map-pane {{
      min-width: 0;
      width: 100%;
      background: #ffffff;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .map-plot-wrap {{
      width: 100%;
      min-width: 0;
      overflow: hidden;
    }}
    .map-plot-wrap > div {{
      width: 100% !important;
      max-width: 100% !important;
    }}
    .map-plot-wrap .hoverlayer {{
      display: none !important;
    }}
    .map-toolbar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px 12px;
      padding: 8px 12px;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 9px;
    }}
    .ctrl-group {{
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 12px;
      color: {_TEXT_SECONDARY};
    }}
    .ctrl-label {{
      font-weight: 700;
      color: {_TEXT_MUTED};
      text-transform: uppercase;
      letter-spacing: 0.04em;
      font-size: 10.5px;
    }}
    .toolbar-select {{
      font-family: inherit;
      font-size: 12px;
      font-weight: 600;
      color: {_TEXT_PRIMARY};
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 4px 10px;
      cursor: pointer;
    }}
    .seg-bar {{
      display: inline-flex;
      background: #e2e8f0;
      padding: 2px;
      border-radius: 7px;
      gap: 2px;
    }}
    .seg-btn {{
      border: none;
      background: transparent;
      color: {_TEXT_SECONDARY};
      font-family: inherit;
      font-size: 11.5px;
      font-weight: 600;
      padding: 5px 9px;
      border-radius: 5px;
      cursor: pointer;
      transition: background 0.14s ease, color 0.14s ease, box-shadow 0.14s ease;
      white-space: nowrap;
    }}
    .seg-btn:hover {{
      color: {_TEXT_PRIMARY};
    }}
    .seg-btn.active {{
      background: #ffffff;
      color: {_TEXT_PRIMARY};
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
    }}
    .inspector-pane {{
      min-width: 0;
      width: 100%;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 15px 18px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .insp-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 8px;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 9px;
    }}
    .insp-kicker {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: {_TEXT_MUTED};
      margin-bottom: 2px;
    }}
    .insp-station {{
      font-size: 17px;
      font-weight: 700;
      color: {_TEXT_PRIMARY};
      line-height: 1.25;
    }}
    .insp-coords {{
      font-size: 12px;
      color: {_TEXT_MUTED};
      margin-top: 2px;
    }}
    .pin-badge {{
      font-size: 11px;
      font-weight: 600;
      padding: 4px 8px;
      border-radius: 999px;
      background: #e2e8f0;
      color: {_TEXT_SECONDARY};
      border: none;
      white-space: nowrap;
      cursor: default;
    }}
    .pin-badge.pinned {{
      background: #0072b2;
      color: #ffffff;
      cursor: pointer;
    }}
    .insp-select-row {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: {_TEXT_SECONDARY};
    }}
    .insp-select-row select {{
      flex: 1;
      font-family: inherit;
      font-size: 12px;
      color: {_TEXT_PRIMARY};
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 4px 8px;
    }}
    .cleveland-cards {{
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}
    .cv-card {{
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 10px 12px 8px 12px;
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }}
    .cv-card-hdr {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 6px;
      margin-bottom: 4px;
    }}
    .cv-card-title {{
      font-size: 13px;
      font-weight: 700;
      color: {_TEXT_PRIMARY};
    }}
    .cv-card-meta {{
      font-size: 11.5px;
      color: {_TEXT_MUTED};
      text-align: right;
    }}
    .cv-card-meta b {{
      color: {_TEXT_SECONDARY};
    }}
    .cv-svg {{
      width: 100%;
      height: 68px;
      display: block;
    }}
    .cv-dot {{
      cursor: pointer;
      transition: opacity 0.14s ease;
    }}
    .cv-svg.has-focus .cv-dot {{
      opacity: 0.22;
    }}
    .cv-svg.has-focus .cv-dot.is-focus {{
      opacity: 1;
    }}
    .insp-table tbody tr.is-focus td {{
      background: #eff6ff;
    }}
    .insp-key {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px 12px;
      font-size: 11px;
      color: {_TEXT_SECONDARY};
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 7px;
      padding: 6px 10px;
    }}
    .insp-key-item {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }}
    .insp-table {{
      width: 100%;
      border-collapse: collapse;
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      overflow: hidden;
      font-size: 12px;
    }}
    .insp-table th {{
      background: #f1f5f9;
      color: {_TEXT_SECONDARY};
      font-weight: 700;
      text-align: right;
      padding: 7px 10px;
      border-bottom: 1px solid #e2e8f0;
    }}
    .insp-table th:first-child {{
      text-align: left;
    }}
    .insp-table th.col-active {{
      color: #0072b2;
      background: #eff6ff;
    }}
    .insp-table td {{
      padding: 6px 10px;
      text-align: right;
      border-bottom: 1px solid #f1f5f9;
      color: {_TEXT_PRIMARY};
      white-space: nowrap;
    }}
    .insp-table tr:last-child td {{
      border-bottom: none;
    }}
    .insp-table td:first-child {{
      text-align: left;
      white-space: normal;
    }}
    .insp-table td.col-active {{
      background: #f8fbff;
      font-weight: 600;
    }}
    .pf-dot {{
      display: inline-block;
      width: 7px;
      height: 7px;
      border-radius: 50%;
      margin-left: 4px;
      vertical-align: middle;
    }}
    .pf-pass {{ background: #10b981; }}
    .pf-fail {{ background: {_CRIMSON}; }}
    .best-tag {{
      display: inline-block;
      font-size: 9.5px;
      font-weight: 700;
      padding: 1px 4px;
      border-radius: 4px;
      background: #dbeafe;
      color: #1d4ed8;
      margin-left: 4px;
      vertical-align: middle;
      white-space: nowrap;
    }}
    .ts-card {{
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 8px 10px 6px 10px;
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }}
    .ts-card-hdr {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
      margin-bottom: 4px;
    }}
    .ts-card.collapsed .ts-card-hdr {{
      margin-bottom: 0;
    }}
    .ts-hdr-left {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }}
    .ts-card-title {{
      font-size: 12.5px;
      font-weight: 700;
      color: {_TEXT_PRIMARY};
      white-space: nowrap;
    }}
    .ts-obs-chip {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      font-size: 10.5px;
      font-weight: 600;
      color: {_TEXT_SECONDARY};
      white-space: nowrap;
    }}
    .ts-obs-swatch {{
      display: inline-block;
      width: 11px;
      height: 2px;
      background: {_TEXT_PRIMARY};
      border-radius: 1px;
    }}
    .ts-hdr-right {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }}
    .ts-seg-bar {{
      display: inline-flex;
      background: #e2e8f0;
      padding: 1.5px;
      border-radius: 5px;
      gap: 1px;
    }}
    .ts-seg-btn {{
      border: none;
      background: transparent;
      color: {_TEXT_SECONDARY};
      font-family: inherit;
      font-size: 10.5px;
      font-weight: 600;
      padding: 2px 7px;
      border-radius: 4px;
      cursor: pointer;
      line-height: 1.3;
    }}
    .ts-seg-btn.active {{
      background: #ffffff;
      color: {_TEXT_PRIMARY};
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.1);
    }}
    .ts-full-link {{
      font-size: 10.5px;
      font-weight: 600;
      color: #0072b2;
      text-decoration: none;
      padding: 2px 4px;
      border-radius: 4px;
      white-space: nowrap;
    }}
    .ts-full-link:hover {{
      background: #eff6ff;
      text-decoration: underline;
    }}
    .ts-collapse-btn {{
      border: 1px solid #e2e8f0;
      background: #f8fafc;
      color: {_TEXT_SECONDARY};
      font-size: 10px;
      line-height: 1;
      width: 20px;
      height: 20px;
      border-radius: 4px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 0;
    }}
    .ts-collapse-btn:hover {{
      background: #e2e8f0;
      color: {_TEXT_PRIMARY};
    }}
    .ts-plot-box {{
      width: 100%;
      height: 210px;
    }}
    .ts-empty-msg {{
      width: 100%;
      height: 210px;
      display: none;
      align-items: center;
      justify-content: center;
      font-size: 11.5px;
      color: {_TEXT_MUTED};
      font-style: italic;
      text-align: center;
      padding: 0 12px;
    }}
    .insp-foot {{
      margin-top: auto;
      font-size: 11px;
      color: {_TEXT_MUTED};
      line-height: 1.4;
      padding-top: 2px;
    }}
    @media (max-width: 1040px) {{
      .dashboard-wrap {{ grid-template-columns: minmax(0, 1fr); }}
      .inspector-pane {{ width: 100%; }}
    }}
  </style>
</head>
<body>
  <div class="dashboard-wrap">
    <div class="map-pane">
      <div class="map-toolbar">
        <div class="ctrl-group">
          <span class="ctrl-label">Variable</span>
          <select class="toolbar-select" id="var-select"></select>
        </div>
        <div class="ctrl-group">
          <span class="ctrl-label">Statistic</span>
          <div class="seg-bar" id="stat-seg-bar"></div>
        </div>
        <div class="ctrl-group">
          <span class="ctrl-label">Color by</span>
          <div class="seg-bar" id="mode-seg-bar">
            <button type="button" class="seg-btn active" data-mode="best_model">Lowest RMSE</button>
            <button type="button" class="seg-btn" data-mode="spread">Model Spread</button>
          </div>
        </div>
      </div>
      <div class="map-plot-wrap" id="map-plot-wrap">
        {plot_html}
      </div>
    </div>
    <aside class="inspector-pane" id="station-inspector">
      <div class="insp-top">
        <div>
          <div class="insp-kicker" id="insp-kicker">Station Cleveland Inspector</div>
          <div class="insp-station" id="insp-station-name">—</div>
          <div class="insp-coords" id="insp-coords"></div>
        </div>
        <button type="button" class="pin-badge" id="insp-pin-btn" title="Click a station on the map to pin">Hover preview</button>
      </div>
      <div class="insp-select-row">
        <label for="insp-station-select"><b>Jump to:</b></label>
        <select id="insp-station-select"></select>
      </div>
      <div class="insp-key">
        <span class="insp-key-item"><svg width="16" height="10" viewBox="0 0 16 10"><line x1="1" y1="5" x2="15" y2="5" stroke="{_SPREAD_LINE}" stroke-width="2.5" stroke-linecap="round" /></svg>Spread</span>
        <span class="insp-key-item"><svg width="10" height="10" viewBox="0 0 10 10"><line x1="5" y1="1" x2="5" y2="9" stroke="{_CRIMSON}" stroke-width="2" /></svg>Target</span>
        <span class="insp-key-item"><span class="pf-dot pf-pass" style="margin-left:0"></span>Pass</span>
        <span class="insp-key-item"><span class="pf-dot pf-fail" style="margin-left:0"></span>Fail</span>
        <span class="insp-key-item"><svg width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="6" fill="rgba(15, 23, 42, 0.18)" /><circle cx="7" cy="7" r="4.5" fill="none" stroke="{_TEXT_PRIMARY}" stroke-width="1.8" /><circle cx="7" cy="7" r="2.2" fill="{_TEXT_MUTED}" /></svg>Selected</span>
      </div>
      <table class="insp-table" id="insp-table"></table>
      <div class="cleveland-cards" id="insp-cards"></div>
      <div class="ts-card" id="insp-ts-card">
        <div class="ts-card-hdr">
          <div class="ts-hdr-left">
            <span class="ts-card-title" id="ts-card-title">Time Series</span>
            <span class="ts-obs-chip" id="ts-obs-chip"><span class="ts-obs-swatch"></span>Obs</span>
          </div>
          <div class="ts-hdr-right">
            <div class="ts-seg-bar" id="ts-mode-bar">
              <button type="button" class="ts-seg-btn active" data-tsmode="series">Series</button>
              <button type="button" class="ts-seg-btn" data-tsmode="error">Error</button>
            </div>
            <a class="ts-full-link" id="ts-full-link" href="#" target="_blank" rel="noopener" style="display:none" title="Open full interactive time series in a new tab">Full &#8599;</a>
            <button type="button" class="ts-collapse-btn" id="ts-collapse-btn" title="Collapse or expand time series">&#9662;</button>
          </div>
        </div>
        <div id="ts-card-body">
          <div class="ts-plot-box" id="insp-ts-plot"></div>
          <div class="ts-empty-msg" id="insp-ts-empty">Paired time series not available for this station</div>
        </div>
      </div>
      <div class="insp-foot" id="insp-foot"></div>
    </aside>
  </div>

  <script>
  (function() {{
    const DATA = {payload_json};
    const gd = document.getElementById('{map_div_id}');
    const varSelectEl = document.getElementById('var-select');
    const statSegBar = document.getElementById('stat-seg-bar');
    const modeSegBar = document.getElementById('mode-seg-bar');
    const stationNameEl = document.getElementById('insp-station-name');
    const coordsEl = document.getElementById('insp-coords');
    const kickerEl = document.getElementById('insp-kicker');
    const pinBtn = document.getElementById('insp-pin-btn');
    const selectEl = document.getElementById('insp-station-select');
    const cardsEl = document.getElementById('insp-cards');
    const tableEl = document.getElementById('insp-table');
    const tsCardEl = document.getElementById('insp-ts-card');
    const tsCardTitleEl = document.getElementById('ts-card-title');
    const tsObsChipEl = document.getElementById('ts-obs-chip');
    const tsModeBarEl = document.getElementById('ts-mode-bar');
    const tsFullLinkEl = document.getElementById('ts-full-link');
    const tsCollapseBtnEl = document.getElementById('ts-collapse-btn');
    const tsCardBodyEl = document.getElementById('ts-card-body');
    const tsPlotEl = document.getElementById('insp-ts-plot');
    const tsEmptyEl = document.getElementById('insp-ts-empty');
    const footEl = document.getElementById('insp-foot');

    let activeVar = DATA.initial_var;
    let activeStat = DATA.variables[activeVar].initial_stat;
    let activeMode = DATA.initial_mode || 'best_model';
    let activeTsMode = 'series';
    let tsCollapsed = false;
    let hoverRafId = null;
    let currentStation = DATA.variables[activeVar].default_station;
    let pinnedStation = null;

    function curVar() {{
      return DATA.variables[activeVar];
    }}

    function esc(s) {{
      return String(s).replace(/[&<>"']/g, function(ch) {{
        return {{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[ch];
      }});
    }}

    function markerShapeSvg(symbol, color, cx, cy, r, fillOpacity) {{
      const x = Number(cx);
      const y = Number(cy);
      const rad = Number(r);
      const stroke = '#ffffff';
      const sw = 1.5;
      const opAttr = (fillOpacity !== undefined && fillOpacity !== null)
        ? ' fill-opacity="' + Number(fillOpacity).toFixed(2) + '"'
        : '';
      if (symbol === 'diamond') {{
        const d = rad * 1.18;
        const pts = [
          x.toFixed(1) + ',' + (y - d).toFixed(1),
          (x + d).toFixed(1) + ',' + y.toFixed(1),
          x.toFixed(1) + ',' + (y + d).toFixed(1),
          (x - d).toFixed(1) + ',' + y.toFixed(1)
        ].join(' ');
        return '<polygon points="' + pts + '" fill="' + color + '"' + opAttr + ' stroke="' + stroke + '" stroke-width="' + sw + '" />';
      }}
      if (symbol === 'square') {{
        const s = rad * 1.75;
        return '<rect x="' + (x - s / 2).toFixed(1) + '" y="' + (y - s / 2).toFixed(1) + '" width="' + s.toFixed(1) + '" height="' + s.toFixed(1) + '" fill="' + color + '"' + opAttr + ' stroke="' + stroke + '" stroke-width="' + sw + '" />';
      }}
      if (symbol === 'triangle-up') {{
        const h = rad * 1.25;
        const w = rad * 1.22;
        const pts = [
          x.toFixed(1) + ',' + (y - h).toFixed(1),
          (x + w).toFixed(1) + ',' + (y + h * 0.8).toFixed(1),
          (x - w).toFixed(1) + ',' + (y + h * 0.8).toFixed(1)
        ].join(' ');
        return '<polygon points="' + pts + '" fill="' + color + '"' + opAttr + ' stroke="' + stroke + '" stroke-width="' + sw + '" />';
      }}
      return '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="' + rad.toFixed(1) + '" fill="' + color + '"' + opAttr + ' stroke="' + stroke + '" stroke-width="' + sw + '" />';
    }}

    function computeSvgDodgeOffsets(pts, minSepPx) {{
      if (!pts || pts.length <= 1) {{
        const zeroMap = {{}};
        (pts || []).forEach(function(p) {{ zeroMap[p.m.key] = 0; }});
        return zeroMap;
      }}
      const ordered = pts.slice().sort(function(a, b) {{
        return (a.x - b.x) || (a.idx - b.idx);
      }});
      const clusters = [[ordered[0]]];
      for (let i = 1; i < ordered.length; i++) {{
        const prev = clusters[clusters.length - 1];
        if ((ordered[i].x - prev[prev.length - 1].x) < minSepPx) {{
          prev.push(ordered[i]);
        }} else {{
          clusters.push([ordered[i]]);
        }}
      }}
      const templates = {{
        1: [0],
        2: [-5.2, 5.2],
        3: [-6.6, 0, 6.6],
        4: [-8.1, -2.7, 2.7, 8.1]
      }};
      const out = {{}};
      clusters.forEach(function(cl) {{
        const k = cl.length;
        let offs = templates[k];
        if (!offs) {{
          const step = 16.2 / Math.max(1, k - 1);
          offs = cl.map(function(_, idx) {{ return -8.1 + idx * step; }});
        }}
        cl.forEach(function(item, idx) {{
          out[item.m.key] = offs[idx];
        }});
      }});
      return out;
    }}

    function fmtVal(statKey, val, meta) {{
      if (val === null || val === undefined || isNaN(val)) return 'N/A';
      if (statKey === 'central_freq') return Number(val).toFixed(1) + '%';
      const unit = meta && meta.unit ? ' ' + meta.unit : '';
      return Number(val).toFixed(3) + unit;
    }}

    function fmtTick(statKey, val) {{
      if (statKey === 'central_freq') return Math.round(val) + '%';
      const absV = Math.abs(val);
      if (absV >= 10) return Number(val).toFixed(1);
      return Number(val).toFixed(2);
    }}

    function populateVarDropdown() {{
      varSelectEl.innerHTML = '';
      DATA.var_order.forEach(function(vk) {{
        const opt = document.createElement('option');
        opt.value = vk;
        opt.textContent = DATA.variables[vk].display;
        varSelectEl.appendChild(opt);
      }});
      varSelectEl.value = activeVar;
    }}

    function renderToolbar() {{
      const vData = curVar();
      varSelectEl.value = activeVar;
      statSegBar.innerHTML = '';
      vData.stat_order.forEach(function(sk) {{
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'seg-btn' + (sk === activeStat ? ' active' : '');
        btn.dataset.stat = sk;
        btn.textContent = vData.stat_meta[sk].display;
        btn.addEventListener('click', function() {{
          if (activeStat !== sk) {{
            activeStat = sk;
            applyMapView(false);
          }}
        }});
        statSegBar.appendChild(btn);
      }});

      const activeMeta = vData.stat_meta[activeStat];
      const objLabel = (activeMeta && activeMeta.best_label) ? activeMeta.best_label : 'Lowest RMSE';
      const modeBtns = modeSegBar.querySelectorAll('.seg-btn');
      modeBtns.forEach(function(btn) {{
        btn.classList.toggle('active', btn.dataset.mode === activeMode);
        if (btn.dataset.mode === 'best_model') {{
          btn.textContent = objLabel;
        }}
      }});
    }}

    function updateSelectionMarker(panToStation) {{
      const selTraces = DATA.selection_traces;
      const vData = curVar();
      if (!gd || typeof Plotly === 'undefined' || !selTraces || selTraces.length !== 4) {{
        return;
      }}
      if (!pinnedStation || !vData.stations[pinnedStation]) {{
        Plotly.restyle(gd, {{
          lon: [[], [], [], []],
          lat: [[], [], [], []],
          visible: [false, false, false, false]
        }}, selTraces);
        return;
      }}

      const st = vData.stations[pinnedStation];
      if (st.lat === null || st.lon === null) return;
      const stStat = st.stats && st.stats[activeStat];
      const dotSize = (stStat && stStat.marker_size) ? Number(stStat.marker_size) : 14.0;
      const dotColor = stStat
        ? (activeMode === 'spread' ? (stStat.spread_color || '{_TIE_COLOR}') : (stStat.best_color || '{_TIE_COLOR}'))
        : '{_TIE_COLOR}';

      Plotly.restyle(gd, {{
        lon: [[st.lon], [st.lon], [st.lon]],
        lat: [[st.lat], [st.lat], [st.lat]],
        'marker.size': [[dotSize + 28], [dotSize + 13], [dotSize + 5]],
        visible: [true, true, true]
      }}, selTraces.slice(0, 3));

      Plotly.restyle(gd, {{
        lon: [[st.lon]],
        lat: [[st.lat]],
        'marker.size': [[dotSize]],
        'marker.color': [dotColor],
        customdata: [[[pinnedStation]]],
        visible: [true]
      }}, [selTraces[3]]);

      if (panToStation && gd.layout && gd.layout.map) {{
        Plotly.relayout(gd, {{
          'map.center': {{ lat: st.lat, lon: st.lon }}
        }});
      }}
    }}

    function applyMapView(isVarSwitch) {{
      const vData = curVar();
      const viewKey = activeVar + '__' + activeStat + '__' + activeMode;
      const traceIdxs = DATA.view_traces[viewKey] || [];
      const visArr = new Array(DATA.total_traces).fill(false);
      traceIdxs.forEach(function(i) {{ visArr[i] = true; }});
      if (pinnedStation && vData.stations[pinnedStation] && DATA.selection_traces) {{
        DATA.selection_traces.forEach(function(i) {{ visArr[i] = true; }});
      }}
      const newTitle = DATA.view_titles[viewKey] || '';
      const activeMeta = vData.stat_meta[activeStat];
      const objLabel = (activeMeta && activeMeta.best_label) ? activeMeta.best_label : 'Lowest RMSE';
      const layoutUpdate = {{
        'title.text': newTitle,
        'showlegend': (activeMode === 'best_model'),
        'legend.title.text': '<b>' + objLabel + '</b>'
      }};
      if (DATA.view_margins && DATA.view_margins[viewKey]) {{
        layoutUpdate['margin.t'] = DATA.view_margins[viewKey];
      }}
      if (DATA.view_legend_ys && DATA.view_legend_ys[viewKey]) {{
        layoutUpdate['legend.y'] = DATA.view_legend_ys[viewKey];
      }}
      if (isVarSwitch && !pinnedStation && vData.map_center) {{
        layoutUpdate['map.center'] = vData.map_center;
        layoutUpdate['map.zoom'] = vData.map_zoom;
      }}

      if (gd && typeof Plotly !== 'undefined') {{
        Plotly.update(gd, {{ visible: visArr }}, layoutUpdate);
      }}
      renderToolbar();
      renderFooter();
      renderStation(pinnedStation || currentStation);
      updateSelectionMarker(false);
    }}

    function renderFooter() {{
      const vData = curVar();
      const activeMeta = vData.stat_meta[activeStat];
      const objLabel = (activeMeta && activeMeta.best_label) ? activeMeta.best_label : 'Lowest RMSE';
      const objPhrase = objLabel.charAt(0).toLowerCase() + objLabel.slice(1);
      if (activeMode === 'best_model') {{
        footEl.innerHTML = '<b>Map encoding:</b> Marker color shows the model with the ' + esc(objPhrase) + ' at each station; marker size scales with inter-model spread (max &minus; min). Hover any station to preview or click to pin.';
      }} else {{
        footEl.innerHTML = '<b>Map encoding:</b> Marker color and size encode inter-model spread (max &minus; min) to highlight hotspots of model disagreement. Hover any station to preview or click to pin.';
      }}
    }}

    function populateSelector() {{
      const vData = curVar();
      selectEl.innerHTML = '';
      const placeholder = document.createElement('option');
      placeholder.value = '';
      placeholder.textContent = 'Select a station…';
      selectEl.appendChild(placeholder);
      vData.station_order.forEach(function(stKey) {{
        const opt = document.createElement('option');
        opt.value = stKey;
        opt.textContent = vData.stations[stKey].label;
        selectEl.appendChild(opt);
      }});
    }}

    function buildMiniClevelandSvg(statKey, stStat, meta) {{
      const W = 460, H = 68;
      const padL = 20, padR = 20;
      const trackY = 26;
      const baseY = 46;
      const tickY = 60;
      const lo = meta.range[0], hi = meta.range[1];
      const span = (hi - lo) || 1;
      function xPos(v) {{
        const clamped = Math.max(lo, Math.min(hi, v));
        return padL + ((clamped - lo) / span) * (W - padL - padR);
      }}

      let svg = '<svg class="cv-svg" viewBox="0 0 ' + W + ' ' + H + '">';

      if (meta.pass_range && meta.pass_range.length === 2) {{
        const px0 = xPos(meta.pass_range[0]);
        const px1 = xPos(meta.pass_range[1]);
        if (px1 > px0) {{
          svg += '<rect x="' + px0.toFixed(1) + '" y="6" width="' + (px1 - px0).toFixed(1) + '" height="40" fill="{_PASS_TINT}" />';
        }}
      }}

      svg += '<line x1="' + padL + '" y1="' + trackY + '" x2="' + (W - padR) + '" y2="' + trackY + '" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="2,3" />';

      if (statKey === 'bias' && lo < 0 && hi > 0) {{
        const zx = xPos(0);
        svg += '<line x1="' + zx.toFixed(1) + '" y1="7" x2="' + zx.toFixed(1) + '" y2="' + baseY + '" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,2" />';
      }}

      if (meta.thresholds && meta.thresholds.length) {{
        meta.thresholds.forEach(function(tVal) {{
          const tx = xPos(tVal);
          svg += '<line x1="' + tx.toFixed(1) + '" y1="6" x2="' + tx.toFixed(1) + '" y2="' + baseY + '" stroke="{_CRIMSON}" stroke-width="1.8" />';
        }});
      }}

      if (stStat && stStat.min_val !== null && stStat.max_val !== null && stStat.max_val > stStat.min_val) {{
        const sx0 = xPos(stStat.min_val);
        const sx1 = xPos(stStat.max_val);
        svg += '<line x1="' + sx0.toFixed(1) + '" y1="' + trackY + '" x2="' + sx1.toFixed(1) + '" y2="' + trackY + '" stroke="{_SPREAD_LINE}" stroke-width="3" stroke-linecap="round" />';
      }}

      if (stStat && stStat.values) {{
        const pts = [];
        DATA.models.forEach(function(m, idx) {{
          const v = stStat.values[m.key];
          if (v !== null && v !== undefined && !isNaN(v)) {{
            pts.push({{ m: m, v: Number(v), x: xPos(Number(v)), idx: idx }});
          }}
        }});
        const dodgeMap = computeSvgDodgeOffsets(pts, 9.5);

        // Draw subtle vertical tie/dodge ticks back to the station rail behind markers
        pts.forEach(function(pt) {{
          const dy = dodgeMap[pt.m.key] || 0;
          if (Math.abs(dy) > 0.5) {{
            svg += '<line x1="' + pt.x.toFixed(1) + '" y1="' + trackY + '" x2="' + pt.x.toFixed(1) + '" y2="' + (trackY + dy).toFixed(1) + '" stroke="{_SPREAD_LINE}" stroke-width="1.4" />';
          }}
        }});

        pts.forEach(function(pt) {{
          const dy = dodgeMap[pt.m.key] || 0;
          const pf = stStat.passed ? stStat.passed[pt.m.key] : null;
          const pfTxt = (pf === null || pf === undefined) ? '' : (pf ? ' (Pass)' : ' (Fail)');
          const tip = pt.m.short + ': ' + fmtVal(statKey, pt.v, meta) + pfTxt;
          svg += '<g class="cv-dot" data-mkey="' + esc(pt.m.key) + '">' +
            '<title>' + esc(tip) + '</title>' +
            markerShapeSvg(pt.m.symbol, pt.m.color, pt.x, trackY + dy, 5.8, 0.86) +
          '</g>';
        }});
      }}

      svg += '<line x1="' + padL + '" y1="' + baseY + '" x2="' + (W - padR) + '" y2="' + baseY + '" stroke="#cbd5e1" stroke-width="1" />';
      svg += '<text x="' + padL + '" y="' + tickY + '" font-size="10.5" fill="{_TEXT_MUTED}" text-anchor="start">' + esc(fmtTick(statKey, lo)) + '</text>';
      svg += '<text x="' + (W - padR) + '" y="' + tickY + '" font-size="10.5" fill="{_TEXT_MUTED}" text-anchor="end">' + esc(fmtTick(statKey, hi)) + '</text>';
      if (meta.thresholds && meta.thresholds.length === 1) {{
        const tx = xPos(meta.thresholds[0]);
        if (tx > padL + 34 && tx < W - padR - 34) {{
          svg += '<text x="' + tx.toFixed(1) + '" y="' + tickY + '" font-size="10.5" font-weight="600" fill="{_CRIMSON}" text-anchor="middle">' + esc(fmtTick(statKey, meta.thresholds[0])) + '</text>';
        }}
      }} else if (statKey === 'bias' && lo < 0 && hi > 0) {{
        svg += '<text x="' + xPos(0).toFixed(1) + '" y="' + tickY + '" font-size="10.5" fill="{_TEXT_MUTED}" text-anchor="middle">0</text>';
      }}

      svg += '</svg>';
      return svg;
    }}

    function renderStation(stKey) {{
      const vData = curVar();
      const st = vData.stations[stKey];
      if (!st) return;
      currentStation = stKey;
      selectEl.value = pinnedStation ? pinnedStation : '';

      stationNameEl.textContent = 'Station ' + st.label;
      let coordBits = [];
      if (st.lat !== null && st.lon !== null) {{
        const ns = st.lat >= 0 ? 'N' : 'S';
        const ew = st.lon >= 0 ? 'E' : 'W';
        coordBits.push(Math.abs(st.lat).toFixed(3) + '\u00b0' + ns + ', ' + Math.abs(st.lon).toFixed(3) + '\u00b0' + ew);
      }}
      if (st.depth) {{
        coordBits.push('Obs depth ' + st.depth + ' m');
      }}
      const activeMeta = vData.stat_meta[activeStat];
      const objLabel = (activeMeta && activeMeta.best_label) ? activeMeta.best_label : 'Lowest RMSE';
      const stActive = st.stats[activeStat];
      if (stActive && stActive.best_models && stActive.best_models.length) {{
        coordBits.push(objLabel + ': ' + stActive.best_models.join(', '));
      }}
      let coordsHtml = coordBits.map(esc).join(' &bull; ');
      if (st.datum_mismatch && st.datum_mismatch.length) {{
        coordsHtml += (coordsHtml ? ' &bull; ' : '') +
          '<span style="color:#dc2626;font-weight:700">Warning: datum mismatch (' +
          esc(st.datum_mismatch.join(', ')) + ')</span>';
      }}
      coordsEl.innerHTML = coordsHtml;

      if (pinnedStation) {{
        kickerEl.textContent = 'Pinned Station \u2022 ' + vData.display;
        pinBtn.textContent = 'Pinned \u00d7';
        pinBtn.classList.add('pinned');
        pinBtn.title = 'Click to unpin';
      }} else {{
        kickerEl.textContent = (stKey === vData.default_station && !gd._hasHovered)
          ? 'Largest Spread \u2022 Hover Any Station'
          : 'Live Hover Breakdown \u2022 ' + vData.display;
        pinBtn.textContent = 'Hover preview';
        pinBtn.classList.remove('pinned');
        pinBtn.title = 'Click a station on the map to pin';
      }}

      const statOrder = vData.stat_order;
      let cardsHtml = '';
      if (activeMeta) {{
        const stStat = st.stats[activeStat];
        const spreadTxt = (stStat && stStat.spread !== null && stStat.spread !== undefined)
          ? fmtVal(activeStat, stStat.spread, activeMeta)
          : '—';
        const bestTxt = (stStat && stStat.best_models && stStat.best_models.length)
          ? stStat.best_models.join(', ')
          : '—';
        const unitLabel = activeMeta.unit && activeStat !== 'central_freq'
          ? ' (' + esc(activeMeta.unit) + ')'
          : (activeStat === 'central_freq' ? ' (%)' : '');
        cardsHtml = '<div class="cv-card">' +
          '<div class="cv-card-hdr">' +
            '<span class="cv-card-title">' + esc(activeMeta.display) + unitLabel + '</span>' +
            '<span class="cv-card-meta">Spread: <b>' + esc(spreadTxt) + '</b> &middot; ' + esc(objLabel) + ': <b>' + esc(bestTxt) + '</b></span>' +
          '</div>' +
          buildMiniClevelandSvg(activeStat, stStat, activeMeta) +
        '</div>';
      }}
      cardsEl.innerHTML = cardsHtml;

      let tbl = '<thead><tr><th>Model</th>';
      statOrder.forEach(function(sk) {{
        const shortHdr = sk === 'central_freq' ? 'CF (%)' : vData.stat_meta[sk].display;
        tbl += '<th class="' + (sk === activeStat ? 'col-active' : '') + '">' + esc(shortHdr) + '</th>';
      }});
      tbl += '</tr></thead><tbody>';

      DATA.models.forEach(function(m) {{
        const actBest = stActive && stActive.best_keys && stActive.best_keys.indexOf(m.key) !== -1;
        tbl += '<tr data-mkey="' + esc(m.key) + '"><td>' +
          '<svg width="11" height="11" viewBox="0 0 12 12" style="vertical-align:middle;margin-right:5px">' +
            markerShapeSvg(m.symbol, m.color, 6, 6, 4.5) +
          '</svg>' + esc(m.short) +
          (actBest ? '<span class="best-tag">' + esc(objLabel) + '</span>' : '') +
          '</td>';
        statOrder.forEach(function(sk) {{
          const stStat = st.stats[sk];
          const val = stStat && stStat.values ? stStat.values[m.key] : null;
          const pf = stStat && stStat.passed ? stStat.passed[m.key] : null;
          const txt = val === null || val === undefined
            ? '—'
            : (sk === 'central_freq' ? Number(val).toFixed(1) + '%' : Number(val).toFixed(3));
          const dot = pf === null || pf === undefined
            ? ''
            : '<span class="pf-dot ' + (pf ? 'pf-pass' : 'pf-fail') + '" title="' + (pf ? 'Pass' : 'Fail') + '"></span>';
          tbl += '<td class="' + (sk === activeStat ? 'col-active' : '') + '">' + esc(txt) + dot + '</td>';
        }});
        tbl += '</tr>';
      }});
      tbl += '</tbody>';
      tableEl.innerHTML = tbl;
      bindModelFocusHover();
      renderTimeSeries(st);
    }}

    function setFocusedModel(mKey) {{
      const svgEl = cardsEl.querySelector('.cv-svg');
      const dots = cardsEl.querySelectorAll('.cv-dot');
      const rows = tableEl.querySelectorAll('tbody tr[data-mkey]');
      if (!mKey) {{
        if (svgEl) svgEl.classList.remove('has-focus');
        dots.forEach(function(d) {{ d.classList.remove('is-focus'); }});
        rows.forEach(function(r) {{ r.classList.remove('is-focus'); }});
        return;
      }}
      if (svgEl && dots.length) svgEl.classList.add('has-focus');
      dots.forEach(function(d) {{
        const match = d.getAttribute('data-mkey') === mKey;
        d.classList.toggle('is-focus', match);
        if (match && d.parentNode) {{
          d.parentNode.appendChild(d);
        }}
      }});
      rows.forEach(function(r) {{
        r.classList.toggle('is-focus', r.getAttribute('data-mkey') === mKey);
      }});
    }}

    function bindModelFocusHover() {{
      tableEl.querySelectorAll('tbody tr[data-mkey]').forEach(function(row) {{
        const mk = row.getAttribute('data-mkey');
        row.addEventListener('mouseenter', function() {{ setFocusedModel(mk); }});
        row.addEventListener('mouseleave', function() {{ setFocusedModel(null); }});
      }});
      cardsEl.querySelectorAll('.cv-dot[data-mkey]').forEach(function(dot) {{
        const mk = dot.getAttribute('data-mkey');
        dot.addEventListener('mouseenter', function() {{ setFocusedModel(mk); }});
        dot.addEventListener('mouseleave', function() {{ setFocusedModel(null); }});
      }});
    }}

    function computeErrorSeries(modelArr, obsArr, isAngle) {{
      const out = new Array(obsArr.length);
      for (let i = 0; i < obsArr.length; i++) {{
        const mv = modelArr[i];
        const ov = obsArr[i];
        if (mv === null || mv === undefined || ov === null || ov === undefined || isNaN(mv) || isNaN(ov)) {{
          out[i] = null;
        }} else {{
          let diff = Number(mv) - Number(ov);
          if (isAngle) {{
            diff = ((diff + 180) % 360 + 360) % 360 - 180;
          }}
          out[i] = Number(diff.toFixed(3));
        }}
      }}
      return out;
    }}

    function renderTimeSeries(st) {{
      if (!tsCardEl) return;
      const vData = curVar();
      if (!vData.has_any_timeseries) {{
        tsCardEl.style.display = 'none';
        return;
      }}
      tsCardEl.style.display = '';

      const tsMeta = vData.ts_meta || {{}};
      if (activeTsMode === 'error') {{
        tsCardTitleEl.textContent = 'Model Error';
        tsObsChipEl.style.display = 'none';
      }} else {{
        tsCardTitleEl.textContent = tsMeta.series_label || 'Time Series';
        tsObsChipEl.style.display = '';
      }}

      if (st && st.ts_href) {{
        tsFullLinkEl.href = st.ts_href;
        tsFullLinkEl.style.display = '';
      }} else {{
        tsFullLinkEl.style.display = 'none';
      }}

      if (tsCollapsed) {{
        tsCardEl.classList.add('collapsed');
        tsCardBodyEl.style.display = 'none';
        tsCollapseBtnEl.innerHTML = '&#9656;';
        return;
      }}
      tsCardEl.classList.remove('collapsed');
      tsCardBodyEl.style.display = '';
      tsCollapseBtnEl.innerHTML = '&#9662;';

      const ts = st && st.ts;
      if (!ts || !ts.t || !ts.t.length || typeof Plotly === 'undefined') {{
        tsPlotEl.style.display = 'none';
        tsEmptyEl.style.display = 'flex';
        return;
      }}
      tsEmptyEl.style.display = 'none';
      tsPlotEl.style.display = 'block';

      const traces = [];
      const tArr = ts.t;
      const t0 = tArr[0];
      const t1 = tArr[tArr.length - 1];
      const unitTxt = tsMeta.unit ? ' ' + tsMeta.unit : '';

      function buildTraceXY(times, vals) {{
        const validIdx = [];
        for (let i = 0; i < vals.length; i++) {{
          const v = vals[i];
          if (v !== null && v !== undefined && !isNaN(v)) {{
            validIdx.push(i);
          }}
        }}
        if (!validIdx.length) {{
          return {{ x: [], y: [], mode: 'lines' }};
        }}
        if (validIdx.length === 1) {{
          return {{
            x: [times[validIdx[0]]],
            y: [vals[validIdx[0]]],
            mode: 'lines+markers'
          }};
        }}

        const dts = [];
        for (let j = 1; j < validIdx.length; j++) {{
          const dt = Date.parse(times[validIdx[j]]) - Date.parse(times[validIdx[j - 1]]);
          if (dt > 0 && isFinite(dt)) dts.push(dt);
        }}
        dts.sort(function(a, b) {{ return a - b; }});
        const medianDt = dts.length ? dts[Math.floor(dts.length / 2)] : 3600000;
        const totalSpan = Date.parse(times[times.length - 1]) - Date.parse(times[0]);
        const bucketSpan = (totalSpan > 0 && isFinite(totalSpan)) ? (totalSpan / 160) : 0;
        const gapLimit = Math.max(medianDt * 3.5, 3 * 3600000, bucketSpan * 2.25);

        const outX = [times[validIdx[0]]];
        const outY = [vals[validIdx[0]]];
        let hasAdjacentPair = false;
        for (let j = 1; j < validIdx.length; j++) {{
          const prevI = validIdx[j - 1];
          const currI = validIdx[j];
          const dt = Date.parse(times[currI]) - Date.parse(times[prevI]);
          if (dt > gapLimit) {{
            outX.push(times[currI]);
            outY.push(null);
          }} else {{
            hasAdjacentPair = true;
          }}
          outX.push(times[currI]);
          outY.push(vals[currI]);
        }}
        return {{
          x: outX,
          y: outY,
          mode: hasAdjacentPair ? 'lines' : 'lines+markers'
        }};
      }}

      if (activeTsMode === 'series') {{
        const obsPts = buildTraceXY(tArr, ts.obs);
        if (obsPts.x.length) {{
          traces.push({{
            x: obsPts.x,
            y: obsPts.y,
            type: 'scatter',
            mode: obsPts.mode,
            name: 'Obs',
            line: {{ color: '{_TEXT_PRIMARY}', width: 1.7 }},
            marker: {{ color: '{_TEXT_PRIMARY}', size: 4 }},
            hovertemplate: '<b>Obs:</b> %{{y:.2f}}' + unitTxt + '<extra></extra>'
          }});
        }}
        DATA.models.forEach(function(m) {{
          const mArr = ts.models && ts.models[m.key];
          if (mArr && mArr.length) {{
            const mPts = buildTraceXY(tArr, mArr);
            if (mPts.x.length) {{
              traces.push({{
                x: mPts.x,
                y: mPts.y,
                type: 'scatter',
                mode: mPts.mode,
                name: m.short,
                line: {{ color: m.color, width: 1.35 }},
                marker: {{ color: m.color, size: 4 }},
                opacity: 0.9,
                hovertemplate: '<b>' + esc(m.short) + ':</b> %{{y:.2f}}' + unitTxt + '<extra></extra>'
              }});
            }}
          }}
        }});
      }} else {{
        const x1Val = Number(tsMeta.x1 || 0);
        if (x1Val > 0 && t0 && t1) {{
          traces.push({{
            x: [t0, t1, t1, t0],
            y: [x1Val, x1Val, -x1Val, -x1Val],
            type: 'scatter',
            mode: 'lines',
            fill: 'toself',
            fillcolor: 'rgba(16, 185, 129, 0.09)',
            line: {{ width: 0, color: 'rgba(0,0,0,0)' }},
            hoverinfo: 'skip',
            showlegend: false
          }});
          traces.push({{
            x: [t0, t1, null, t0, t1],
            y: [x1Val, x1Val, null, -x1Val, -x1Val],
            type: 'scatter',
            mode: 'lines',
            line: {{ color: 'rgba(220, 38, 38, 0.55)', width: 1, dash: 'dot' }},
            hoverinfo: 'skip',
            showlegend: false
          }});
        }}
        if (t0 && t1) {{
          traces.push({{
            x: [t0, t1],
            y: [0, 0],
            type: 'scatter',
            mode: 'lines',
            line: {{ color: '#94a3b8', width: 1, dash: 'dash' }},
            hoverinfo: 'skip',
            showlegend: false
          }});
        }}
        DATA.models.forEach(function(m) {{
          const mArr = ts.models && ts.models[m.key];
          if (mArr && mArr.length) {{
            const errArr = computeErrorSeries(mArr, ts.obs, !!tsMeta.is_angle);
            const errPts = buildTraceXY(tArr, errArr);
            if (errPts.x.length) {{
              traces.push({{
                x: errPts.x,
                y: errPts.y,
                type: 'scatter',
                mode: errPts.mode,
                name: m.short,
                line: {{ color: m.color, width: 1.35 }},
                marker: {{ color: m.color, size: 4 }},
                opacity: 0.9,
                hovertemplate: '<b>' + esc(m.short) + ':</b> %{{y:+.2f}}' + unitTxt + '<extra></extra>'
              }});
            }}
          }}
        }});
      }}

      const yAxisTitle = activeTsMode === 'error'
        ? (tsMeta.err_y_label || (tsMeta.unit ? 'Error (' + tsMeta.unit + ')' : 'Error'))
        : (tsMeta.y_label || (tsMeta.unit ? 'Value (' + tsMeta.unit + ')' : 'Value'));

      const tsAnnos = [];
      if (st && st.datum_mismatch && st.datum_mismatch.length) {{
        tsAnnos.push({{
          text: '<b>Warning:<br>datum mismatch</b><br><span style="font-size:9.5px">(' + esc(st.datum_mismatch.join(', ')) + ')</span>',
          xref: 'paper',
          yref: 'paper',
          x: 0.01,
          y: 0.02,
          xanchor: 'left',
          yanchor: 'bottom',
          align: 'left',
          showarrow: false,
          bgcolor: 'rgba(255, 255, 255, 0.84)',
          font: {{ family: '{_PLOT_FONT}', size: 11.5, color: 'red' }}
        }});
      }}

      const tsLayout = {{
        autosize: true,
        height: 210,
        margin: {{ l: 56, r: 18, t: 8, b: 46 }},
        paper_bgcolor: '#ffffff',
        plot_bgcolor: '#ffffff',
        showlegend: false,
        annotations: tsAnnos,
        font: {{ family: '{_PLOT_FONT}', size: 10, color: '{_TEXT_SECONDARY}' }},
        hovermode: 'x unified',
        hoverlabel: {{
          bgcolor: 'rgba(255, 255, 255, 0.96)',
          bordercolor: '{_PANEL_BORDER}',
          font: {{ family: '{_PLOT_FONT}', size: 11, color: '{_TEXT_PRIMARY}' }}
        }},
        xaxis: {{
          title: {{
            text: 'Time (UTC)',
            font: {{ family: '{_PLOT_FONT}', size: 10.5, color: '{_TEXT_SECONDARY}' }},
            standoff: 6
          }},
          automargin: true,
          nticks: 5,
          tickformat: '%H:%M<br>%m/%d',
          showgrid: false,
          showline: true,
          linecolor: '#cbd5e1',
          linewidth: 1,
          ticks: 'outside',
          ticklen: 3,
          tickcolor: '#cbd5e1',
          tickfont: {{ family: '{_PLOT_FONT}', size: 9.5, color: '{_TEXT_SECONDARY}' }},
          hoverformat: '%b %d, %Y %H:%M UTC'
        }},
        yaxis: {{
          title: {{
            text: yAxisTitle,
            font: {{ family: '{_PLOT_FONT}', size: 10.5, color: '{_TEXT_SECONDARY}' }},
            standoff: 6
          }},
          automargin: true,
          nticks: 5,
          showgrid: true,
          gridcolor: '#eef2f7',
          showline: true,
          linecolor: '#cbd5e1',
          linewidth: 1,
          ticks: 'outside',
          ticklen: 3,
          tickcolor: '#cbd5e1',
          zeroline: false,
          tickfont: {{ family: '{_PLOT_FONT}', size: 9.5, color: '{_TEXT_SECONDARY}' }}
        }}
      }};

      Plotly.react(tsPlotEl, traces, tsLayout, {{
        displayModeBar: false,
        responsive: true
      }});
    }}

    varSelectEl.addEventListener('change', function() {{
      const nextVar = varSelectEl.value;
      if (!nextVar || nextVar === activeVar || !DATA.variables[nextVar]) return;
      const prevVData = curVar();
      const nextVData = DATA.variables[nextVar];
      const prevPinnedObj = (pinnedStation && prevVData.stations[pinnedStation])
        ? prevVData.stations[pinnedStation]
        : null;

      activeVar = nextVar;
      if (nextVData.stat_order.indexOf(activeStat) === -1) {{
        activeStat = nextVData.initial_stat;
      }}

      if (pinnedStation) {{
        if (nextVData.stations[pinnedStation]) {{
          currentStation = pinnedStation;
        }} else if (prevPinnedObj) {{
          const matchKey = nextVData.station_order.find(function(k) {{
            return nextVData.stations[k].id === prevPinnedObj.id;
          }});
          if (matchKey) {{
            pinnedStation = matchKey;
            currentStation = matchKey;
          }} else {{
            pinnedStation = null;
            currentStation = nextVData.default_station;
            if (gd) gd._hasHovered = false;
          }}
        }} else {{
          pinnedStation = null;
          currentStation = nextVData.default_station;
          if (gd) gd._hasHovered = false;
        }}
      }} else {{
        currentStation = nextVData.default_station;
        if (gd) gd._hasHovered = false;
      }}

      populateSelector();
      applyMapView(true);
    }});

    modeSegBar.querySelectorAll('.seg-btn').forEach(function(btn) {{
      btn.addEventListener('click', function() {{
        const nextMode = btn.dataset.mode;
        if (nextMode && nextMode !== activeMode) {{
          activeMode = nextMode;
          applyMapView(false);
        }}
      }});
    }});

    if (tsModeBarEl) {{
      tsModeBarEl.querySelectorAll('.ts-seg-btn').forEach(function(btn) {{
        btn.addEventListener('click', function() {{
          const nextTsMode = btn.dataset.tsmode;
          if (nextTsMode && nextTsMode !== activeTsMode) {{
            activeTsMode = nextTsMode;
            tsModeBarEl.querySelectorAll('.ts-seg-btn').forEach(function(b) {{
              b.classList.toggle('active', b.dataset.tsmode === activeTsMode);
            }});
            if (tsCollapsed) {{
              tsCollapsed = false;
            }}
            renderTimeSeries(curVar().stations[pinnedStation || currentStation]);
          }}
        }});
      }});
    }}

    if (tsCollapseBtnEl) {{
      tsCollapseBtnEl.addEventListener('click', function() {{
        tsCollapsed = !tsCollapsed;
        renderTimeSeries(curVar().stations[pinnedStation || currentStation]);
      }});
    }}

    populateVarDropdown();
    renderToolbar();
    renderFooter();
    populateSelector();
    renderStation(currentStation);

    selectEl.addEventListener('change', function() {{
      const chosen = selectEl.value;
      if (!chosen) {{
        pinnedStation = null;
        renderStation(currentStation);
        updateSelectionMarker(false);
        return;
      }}
      gd._hasHovered = true;
      pinnedStation = chosen;
      renderStation(pinnedStation);
      updateSelectionMarker(true);
    }});

    pinBtn.addEventListener('click', function() {{
      if (pinnedStation) {{
        pinnedStation = null;
        renderStation(currentStation);
        updateSelectionMarker(false);
      }}
    }});

    if (gd && typeof gd.on === 'function') {{
      gd.on('plotly_hover', function(ev) {{
        if (pinnedStation || !ev || !ev.points || !ev.points.length) return;
        const cd = ev.points[0].customdata;
        const stKey = Array.isArray(cd) ? cd[0] : cd;
        const vData = curVar();
        if (stKey && vData.stations[stKey] && (stKey !== currentStation || !gd._hasHovered)) {{
          gd._hasHovered = true;
          if (hoverRafId) window.cancelAnimationFrame(hoverRafId);
          hoverRafId = window.requestAnimationFrame(function() {{
            hoverRafId = null;
            if (!pinnedStation) renderStation(stKey);
          }});
        }}
      }});

      gd.on('plotly_click', function(ev) {{
        if (!ev || !ev.points || !ev.points.length) return;
        const cd = ev.points[0].customdata;
        const stKey = Array.isArray(cd) ? cd[0] : cd;
        const vData = curVar();
        if (stKey && vData.stations[stKey]) {{
          gd._hasHovered = true;
          pinnedStation = (pinnedStation === stKey) ? null : stKey;
          renderStation(stKey);
          updateSelectionMarker(false);
        }}
      }});
    }}

    function resizeMapToContainer() {{
      if (typeof Plotly !== 'undefined' && Plotly.Plots && Plotly.Plots.resize) {{
        if (gd) Plotly.Plots.resize(gd);
        if (tsPlotEl && tsPlotEl.style.display !== 'none' && tsPlotEl.data) {{
          Plotly.Plots.resize(tsPlotEl);
        }}
      }}
    }}
    window.requestAnimationFrame(resizeMapToContainer);
    window.addEventListener('load', resizeMapToContainer);
    const mapWrapEl = document.getElementById('map-plot-wrap');
    if (mapWrapEl && typeof ResizeObserver !== 'undefined') {{
      let resizeTimer = null;
      const ro = new ResizeObserver(function() {{
        window.clearTimeout(resizeTimer);
        resizeTimer = window.setTimeout(resizeMapToContainer, 40);
      }});
      ro.observe(mapWrapEl);
    }}
  }})();
  </script>
</body>
</html>
"""
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write(html_doc)


def _format_map_models_title(active_models):
    """Build wrapped bold header '<M1> vs <M2> ...', line count, and font size."""
    plain = [m['label'] for m in active_models]
    colored = [
        f'<span style="color:{m["color"]}">{m["label"]}</span>'
        for m in active_models
    ]
    plain_single = ' vs '.join(plain)
    if len(plain) <= 2:
        if len(plain_single) <= 68:
            return ' vs '.join(colored), 1, 15.5
        return f'{colored[0]} vs<br>{colored[1]}', 2, 15.5
    if len(plain) == 3:
        if len(plain_single) <= 68:
            return ' vs '.join(colored), 1, 15
        return f'{colored[0]} vs {colored[1]} vs<br>{colored[2]}', 2, 15
    plain_l1 = f'{plain[0]} vs {plain[1]} vs'
    plain_l2 = f'{plain[2]} vs {plain[3]}'
    line1 = f'{colored[0]} vs {colored[1]} vs'
    line2 = f'{colored[2]} vs {colored[3]}'
    font_sz = 14.5 if max(len(plain_l1), len(plain_l2)) > 68 else 15
    return f'{line1}<br>{line2}', 2, font_sz


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def _build_and_write_master_comparison_map(
    var_bundles,
    models,
    stats_to_plot,
    cast_title,
    cast_file,
    cast_raw,
    comp_prefix,
    start_str,
    end_str,
    datum,
    maps_dir,
    logger,
    pair_dir=None,
    ts_dir=None,
    datum_fails_by_ofs=None,
):
    """Build single Master Comparison Map with Variable switcher + Cleveland & TS inspector."""
    if not var_bundles:
        return None

    fig_map = go.Figure()
    fig_height = 670 if len(models) >= 3 else 645
    view_traces = {}
    view_titles = {}
    view_margins = {}
    view_legend_ys = {}
    variables_payload = {}
    valid_var_order = []
    map_trace_idx = 0
    plain_models_hdr = ' vs '.join(m['label'] for m in models)

    preferred_order = ['rmse', 'central_freq', 'bias']
    ordered_stats = [
        (k, stats_to_plot[k]) for k in preferred_order if k in stats_to_plot
    ] + [
        (k, v) for k, v in stats_to_plot.items() if k not in preferred_order
    ]
    datum_clean = str(datum).strip() if datum else ''

    for bundle in var_bundles:
        var_key = bundle['var_key']
        base_var = bundle['base_var']
        var_display = _MAP_VAR_LABELS.get(var_key, bundle['display_var'])
        x1 = bundle['x1']
        var_data = bundle['var_data']
        bundle_models = [
            m for m in models if _ofs_supports_variable(m['ofs'], var_key)
        ] or list(models)
        var_hdr_html, hdr_lines, hdr_font_sz = _format_map_models_title(
            bundle_models
        )
        # Title line 0 baseline sits at y=20px (pad.t=20, font=15px -> 19.5px/line);
        # 3-line block ends ~62.5px, 4-line block ends ~82.0px.
        legend_top_px = 88.0 if hdr_lines > 1 else 68.0
        legend_y_val = round(1.0 - (legend_top_px / fig_height), 4)
        legend_rows = (
            2
            if (
                len(bundle_models) >= 4
                or sum(len(m['label']) for m in bundle_models) > 74
            )
            else 1
        )
        legend_h_px = 63 if legend_rows == 2 else 44
        best_top_margin = int(legend_top_px + legend_h_px + 6)
        spread_top_margin = 90 if hdr_lines > 1 else 70

        has_coords = (
            '_lon' in var_data.columns
            and '_lat' in var_data.columns
            and not var_data['_lon'].dropna().empty
            and not var_data['_lat'].dropna().empty
        )
        if not has_coords:
            continue

        map_df = var_data[
            var_data['_lon'].notna() & var_data['_lat'].notna()
        ].reset_index(drop=True)
        if map_df.empty:
            continue

        map_df['_lon'] = _normalize_lon_series_180(map_df['_lon'])
        map_df['_label'] = _station_x_labels(map_df, base_var)
        unit_str = _extract_stat_unit(var_key, base_var, logger)

        mean_lon, lon_diff, _ = _dateline_aware_lon_center_and_span(
            map_df['_lon']
        )
        mean_lat = float(map_df['_lat'].mean())
        lat_diff = float(map_df['_lat'].max() - map_df['_lat'].min())
        if lat_diff == 0 and lon_diff == 0:
            zoom_level = 10.0
        else:
            zoom_lon = math.log2(360 / lon_diff) if lon_diff > 0 else 15.0
            zoom_lat = math.log2(180 / lat_diff) if lat_diff > 0 else 15.0
            zoom_level = min(zoom_lon, zoom_lat) - 0.4

        stations_payload = {}
        station_order = []
        depth_cols = [
            f"obs_water_depth_{m['key']}"
            for m in models
            if f"obs_water_depth_{m['key']}" in map_df.columns
        ]

        for row_idx, row_s in map_df.iterrows():
            st_key = str(row_s['_label'])
            if st_key in stations_payload:
                st_key = f'{st_key} ({row_idx + 1})'
            station_order.append(st_key)

            obs_depth = None
            if base_var in ('cu', 'cu_dir') and depth_cols:
                for dc in depth_cols:
                    d_raw = row_s.get(dc)
                    if pd.notna(d_raw) and str(d_raw).strip() not in ('', 'nan', 'None'):
                        obs_depth = str(d_raw).strip()
                        break

            sid_str = str(row_s['ID']).strip()
            mismatch_shorts = (
                [
                    m['short']
                    for m in bundle_models
                    if (
                        sid_str
                        in (datum_fails_by_ofs or {}).get(m['ofs'], set())
                        or _base_station_id(sid_str)
                        in (datum_fails_by_ofs or {}).get(m['ofs'], set())
                    )
                    and pd.notna(row_s.get(f"_present_{m['key']}"))
                    and float(row_s.get(f"_present_{m['key']}") or 0) > 0
                ]
                if base_var == 'wl'
                else []
            )

            stations_payload[st_key] = {
                'id': str(row_s['ID']),
                'label': str(row_s['_label']),
                'lon': round(float(row_s['_lon']), 5),
                'lat': round(float(row_s['_lat']), 5),
                'depth': obs_depth,
                'datum_mismatch': mismatch_shorts,
                'stats': {},
                'ts': None,
                'ts_href': None,
            }

        stat_meta = {}
        valid_stat_order = []
        model_color_by_key = {m['key']: m['color'] for m in models}

        for stat_key, stat_display in ordered_stats:
            stat_cols_present = [
                f"{stat_key}_{m['key']}"
                for m in models
                if f"{stat_key}_{m['key']}" in map_df.columns
            ]
            if len(stat_cols_present) < 2:
                continue
            valid_per_row = (
                map_df[stat_cols_present]
                .apply(pd.to_numeric, errors='coerce')
                .notna()
                .sum(axis=1)
            )
            if (valid_per_row >= 2).sum() == 0:
                continue

            per_row_summary = []
            all_stat_vals = []
            for _, row_s in map_df.iterrows():
                summary = _compute_station_stat_summary(row_s, models, stat_key, x1)
                per_row_summary.append(summary)
                for v in summary['values'].values():
                    if v is not None:
                        all_stat_vals.append(v)

            if not all_stat_vals:
                continue

            pos_sp_all = sorted(
                float(s['spread'])
                for s in per_row_summary
                if s['spread'] is not None and float(s['spread']) > 0
            )
            if pos_sp_all:
                p95_all = min(
                    len(pos_sp_all) - 1,
                    max(0, int(math.ceil(0.95 * len(pos_sp_all))) - 1),
                )
                cmax_stat = pos_sp_all[p95_all]
            else:
                cmax_stat = 1.0

            spread_list = [s['spread'] for s in per_row_summary]
            all_sizes = _scale_spread_marker_sizes(spread_list)

            valid_row_indices = []
            for row_idx, st_key in enumerate(station_order):
                st_sum = dict(per_row_summary[row_idx])
                st_sum['marker_size'] = all_sizes[row_idx]
                bkeys = st_sum.get('best_keys') or []
                st_sum['best_color'] = (
                    model_color_by_key.get(bkeys[0], _TIE_COLOR)
                    if len(bkeys) == 1
                    else _TIE_COLOR
                )
                st_sum['spread_color'] = _interpolate_colorscale(
                    st_sum.get('spread'), 0.0, cmax_stat, _SPREAD_COLORSCALE
                )
                stations_payload[st_key]['stats'][stat_key] = st_sum

                valid_vals = [v for v in st_sum['values'].values() if v is not None]
                if len(valid_vals) >= 2:
                    valid_row_indices.append(row_idx)

            if not valid_row_indices:
                continue

            valid_stat_order.append(stat_key)
            is_initial_view = (
                len(valid_var_order) == 0 and len(valid_stat_order) == 1
            )

            if stat_key == 'rmse':
                stat_meta[stat_key] = {
                    'display': stat_display,
                    'best_label': 'Lowest RMSE',
                    'unit': unit_str,
                    'range': [0.0, _ymax_for_rmse(all_stat_vals, x1)],
                    'thresholds': [x1] if x1 > 0 else [],
                    'pass_range': [0.0, x1] if x1 > 0 else None,
                }
                cb_title = f'RMSE Spread ({unit_str})' if unit_str else 'RMSE Spread'
            elif stat_key == 'central_freq':
                stat_meta[stat_key] = {
                    'display': stat_display,
                    'best_label': 'Highest central freq.',
                    'unit': '%',
                    'range': [_cf_xmin(all_stat_vals), 101.5],
                    'thresholds': [90.0],
                    'pass_range': [90.0, 100.0],
                }
                cb_title = 'CF Spread (%)'
            else:  # bias
                max_abs = max(abs(v) for v in all_stat_vals)
                if x1 > 0:
                    max_abs = max(max_abs, x1 * 1.6)
                bound = max_abs * 1.15 if max_abs > 0 else 0.5
                stat_meta[stat_key] = {
                    'display': stat_display,
                    'best_label': 'Lowest bias',
                    'unit': unit_str,
                    'range': [-bound, bound],
                    'thresholds': [-x1, x1] if x1 > 0 else [],
                    'pass_range': [-x1, x1] if x1 > 0 else None,
                }
                cb_title = f'Bias Spread ({unit_str})' if unit_str else 'Bias Spread'

            # --- Mode A: Best Model coloring (no map hover popup) ---
            best_view_key = f'{var_key}__{stat_key}__best_model'
            view_traces[best_view_key] = []
            view_margins[best_view_key] = best_top_margin
            view_legend_ys[best_view_key] = legend_y_val
            view_titles[best_view_key] = (
                f'<span style="font-size:{hdr_font_sz}px;color:{_TEXT_PRIMARY}">'
                f'<b>{var_hdr_html}</b></span><br>'
                f'<span style="font-size:13.5px;color:{_TEXT_SECONDARY}">'
                f'{var_display} ({cast_title}) — {stat_display}</span><br>'
                f'<span style="font-size:12px;color:{_TEXT_MUTED}">'
                f'{start_str} – {end_str} UTC</span>'
            )

            best_groups = [
                (m['key'], m['label'], m['color']) for m in models
            ] + [('__tie__', 'Tie', _TIE_COLOR)]

            for grp_key, grp_label, grp_color in best_groups:
                grp_rows = []
                for row_idx in valid_row_indices:
                    bkeys = per_row_summary[row_idx]['best_keys']
                    if grp_key == '__tie__':
                        if len(bkeys) > 1:
                            grp_rows.append(row_idx)
                    elif len(bkeys) == 1 and bkeys[0] == grp_key:
                        grp_rows.append(row_idx)

                if not grp_rows:
                    continue

                g_lons = [float(map_df.loc[r, '_lon']) for r in grp_rows]
                g_lats = [float(map_df.loc[r, '_lat']) for r in grp_rows]
                g_sizes = [all_sizes[r] for r in grp_rows]
                g_halos = [round(sz + 3.5, 2) for sz in g_sizes]
                g_custom = [[station_order[r]] for r in grp_rows]

                fig_map.add_trace(
                    go.Scattermap(
                        lon=g_lons,
                        lat=g_lats,
                        mode='markers',
                        showlegend=False,
                        legendgroup=f'{best_view_key}_{grp_key}',
                        hoverinfo='skip',
                        visible=is_initial_view,
                        marker=dict(size=g_halos, color='white', opacity=0.92),
                    )
                )
                view_traces[best_view_key].append(map_trace_idx)
                map_trace_idx += 1

                fig_map.add_trace(
                    go.Scattermap(
                        lon=g_lons,
                        lat=g_lats,
                        mode='markers',
                        customdata=g_custom,
                        hoverinfo='none',
                        name=grp_label,
                        legendgroup=f'{best_view_key}_{grp_key}',
                        visible=is_initial_view,
                        marker=dict(size=g_sizes, color=grp_color, opacity=0.92),
                    )
                )
                view_traces[best_view_key].append(map_trace_idx)
                map_trace_idx += 1

            # --- Mode B: Model Spread continuous coloring (no map hover popup) ---
            spread_view_key = f'{var_key}__{stat_key}__spread'
            view_traces[spread_view_key] = []
            view_margins[spread_view_key] = spread_top_margin
            view_titles[spread_view_key] = (
                f'<span style="font-size:{hdr_font_sz}px;color:{_TEXT_PRIMARY}">'
                f'<b>{var_hdr_html}</b></span><br>'
                f'<span style="font-size:13.5px;color:{_TEXT_SECONDARY}">'
                f'{var_display} ({cast_title}) — {stat_display} (Model Spread)</span><br>'
                f'<span style="font-size:12px;color:{_TEXT_MUTED}">'
                f'{start_str} – {end_str} UTC</span>'
            )

            sp_lons = [float(map_df.loc[r, '_lon']) for r in valid_row_indices]
            sp_lats = [float(map_df.loc[r, '_lat']) for r in valid_row_indices]
            sp_vals = [
                float(per_row_summary[r]['spread'])
                if per_row_summary[r]['spread'] is not None
                else 0.0
                for r in valid_row_indices
            ]
            sp_sizes = [all_sizes[r] for r in valid_row_indices]
            sp_halos = [round(sz + 3.5, 2) for sz in sp_sizes]
            sp_custom = [[station_order[r]] for r in valid_row_indices]

            fig_map.add_trace(
                go.Scattermap(
                    lon=sp_lons,
                    lat=sp_lats,
                    mode='markers',
                    showlegend=False,
                    hoverinfo='skip',
                    visible=False,
                    marker=dict(size=sp_halos, color='white', opacity=0.92),
                )
            )
            view_traces[spread_view_key].append(map_trace_idx)
            map_trace_idx += 1

            fig_map.add_trace(
                go.Scattermap(
                    lon=sp_lons,
                    lat=sp_lats,
                    mode='markers',
                    customdata=sp_custom,
                    hoverinfo='none',
                    name=cb_title,
                    showlegend=False,
                    visible=False,
                    marker=dict(
                        size=sp_sizes,
                        color=sp_vals,
                        colorscale=_SPREAD_COLORSCALE,
                        cmin=0.0,
                        cmax=cmax_stat,
                        opacity=0.92,
                        showscale=True,
                        colorbar=dict(
                            title=dict(
                                text=f'<b>{cb_title}</b>',
                                font=dict(
                                    size=11.5,
                                    color=_TEXT_PRIMARY,
                                    family=_PLOT_FONT,
                                ),
                            ),
                            thickness=14,
                            len=0.68,
                            y=0.5,
                            x=1.01,
                            outlinewidth=0,
                            bgcolor='rgba(255, 255, 255, 0.88)',
                            tickfont=dict(
                                size=11,
                                color=_TEXT_SECONDARY,
                                family=_PLOT_FONT,
                            ),
                        ),
                    ),
                )
            )
            view_traces[spread_view_key].append(map_trace_idx)
            map_trace_idx += 1

        if not valid_stat_order:
            continue

        ts_by_station, has_any_timeseries = _load_map_station_timeseries(
            map_df,
            station_order,
            models,
            base_var,
            unit_str,
            cast_raw or cast_file,
            cast_file,
            comp_prefix,
            pair_dir,
            ts_dir,
        )
        for st_key, ts_bundle in ts_by_station.items():
            if st_key in stations_payload:
                stations_payload[st_key]['ts'] = ts_bundle['ts']
                stations_payload[st_key]['ts_href'] = ts_bundle['ts_href']

        first_stat = valid_stat_order[0]
        default_station = station_order[0]
        best_spread = -1.0
        for st_key in station_order:
            st_s = stations_payload[st_key]['stats'].get(first_stat)
            sp_val = st_s.get('spread') if st_s else None
            if sp_val is not None and sp_val > best_spread:
                best_spread = sp_val
                default_station = st_key

        if base_var == 'wl':
            y_label_ts = (
                f'meters ({datum_clean})' if datum_clean else 'meters'
            )
        else:
            y_label_ts = (
                {
                    'temp': 'Water Temp',
                    'salt': 'Salinity',
                    'cu': 'Current Speed',
                    'cu_dir': 'Direction',
                }.get(base_var, var_display)
                + (f' ({unit_str})' if unit_str else '')
            )

        valid_var_order.append(var_key)
        variables_payload[var_key] = {
            'display': var_display,
            'stat_meta': stat_meta,
            'stat_order': valid_stat_order,
            'initial_stat': first_stat,
            'stations': stations_payload,
            'station_order': station_order,
            'default_station': default_station,
            'map_center': {'lat': mean_lat, 'lon': mean_lon},
            'map_zoom': zoom_level,
            'has_any_timeseries': has_any_timeseries,
            'ts_meta': {
                'unit': unit_str,
                'x1': float(x1) if x1 and x1 > 0 else 0.0,
                'is_angle': base_var == 'cu_dir',
                'series_label': (
                    'Water Level Series'
                    if var_key in ('water_level_hw', 'water_level_lw')
                    else 'Time Series'
                ),
                'y_label': y_label_ts,
                'err_y_label': f'Error ({unit_str})' if unit_str else 'Error',
            },
        }

    if map_trace_idx == 0 or not valid_var_order:
        return None

    # Dedicated top-layer selection bullseye traces (no map hover tooltip)
    selection_traces = []
    for sel_color, sel_opacity in (
        ('rgba(15, 23, 42, 0.20)', 1.0),
        (_TEXT_PRIMARY, 0.96),
        ('white', 1.0),
    ):
        fig_map.add_trace(
            go.Scattermap(
                lon=[],
                lat=[],
                mode='markers',
                showlegend=False,
                hoverinfo='skip',
                visible=False,
                marker=dict(size=[], color=sel_color, opacity=sel_opacity),
            )
        )
        selection_traces.append(map_trace_idx)
        map_trace_idx += 1

    fig_map.add_trace(
        go.Scattermap(
            lon=[],
            lat=[],
            mode='markers',
            customdata=[],
            hoverinfo='none',
            showlegend=False,
            visible=False,
            marker=dict(size=[], color=_TIE_COLOR, opacity=1.0),
        )
    )
    selection_traces.append(map_trace_idx)
    map_trace_idx += 1

    initial_var = valid_var_order[0]
    init_vdata = variables_payload[initial_var]
    initial_stat = init_vdata['initial_stat']
    initial_mode = 'best_model'
    initial_view_key = f'{initial_var}__{initial_stat}__{initial_mode}'
    initial_title = view_titles[initial_view_key]
    initial_top_margin = view_margins.get(
        initial_view_key, 139 if len(models) >= 3 else 118
    )
    initial_legend_y = view_legend_ys.get(initial_view_key, 0.867)
    initial_best_label = init_vdata['stat_meta'][initial_stat]['best_label']

    fig_map.update_layout(
        title=dict(
            text=initial_title,
            font=dict(size=15, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            y=1.0,
            yref='container',
            x=0.0,
            xref='paper',
            xanchor='left',
            yanchor='top',
            pad=dict(t=20),
        ),
        font=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY),
        paper_bgcolor='white',
        map_style='carto-positron',
        map=dict(
            center=init_vdata['map_center'],
            zoom=init_vdata['map_zoom'],
        ),
        showlegend=True,
        legend=dict(
            title=dict(
                text=f'<b>{initial_best_label}</b>',
                side='top',
                font=dict(size=11.5, color=_TEXT_PRIMARY, family=_PLOT_FONT),
            ),
            orientation='h',
            yref='container',
            yanchor='top',
            y=initial_legend_y,
            xanchor='left',
            x=0.0,
            bgcolor=_PANEL_BG,
            borderwidth=0,
            font=dict(size=11.5, color=_TEXT_SECONDARY),
            itemclick='toggle',
            itemdoubleclick=False,
        ),
        autosize=True,
        margin=dict(t=initial_top_margin, b=10, l=6, r=8),
        height=fig_height,
    )

    payload = {
        'models': [
            {
                'key': m['key'],
                'label': m['label'],
                'short': m['short'],
                'color': m['color'],
                'symbol': m.get('symbol', 'circle'),
            }
            for m in models
        ],
        'var_order': valid_var_order,
        'variables': variables_payload,
        'view_traces': view_traces,
        'view_titles': view_titles,
        'view_margins': view_margins,
        'view_legend_ys': view_legend_ys,
        'selection_traces': selection_traces,
        'total_traces': len(fig_map.data),
        'initial_var': initial_var,
        'initial_mode': initial_mode,
    }

    out_file_map = os.path.join(
        maps_dir,
        f'{comp_prefix}_{cast_file}_master_map.html',
    )
    page_title = f'{plain_models_hdr} ({cast_title})'
    _write_interactive_comparison_map_html(
        fig_map, out_file_map, payload, page_title
    )
    logger.info('Wrote interactive master comparison map HTML: %s', out_file_map)
    return out_file_map


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def generate_stat_comparisons(
    models,
    var_selection,
    whichcasts,
    home_path,
    start_date,
    end_date,
    dir_params,
    logger,
    make_bar_plots=False,
    overlap_csv=None,
    datum='MLLW',
):
    """Read skill stat CSVs and plot interactive 1-to-1 scatters, bars, and maps."""
    start_str = start_date.replace('T', ' ').replace('Z', '')
    end_str = end_date.replace('T', ' ').replace('Z', '')

    variable_keywords = {
        'water_level_hw': 'Water Level high tide',
        'water_level_lw': 'Water Level low tide',
        'water_level': 'Water Level',
        'temperature': 'Temperature',
        'water_temperature': 'Temperature',
        'currents_dir': 'Current direction',
        'currents': 'Current speed',
        'salinity': 'Salinity',
    }

    logger.info('--- Starting Stats Comparison Plotting (Plotly) ---')

    data_dir = dir_params.get('data_dir', 'data')
    skill_dir = dir_params.get('skill_dir', 'skill')
    stats_dir_name = dir_params.get('stats_dir', 'stats')
    visual_dir_name = dir_params.get('visual_dir', 'visual')

    pair_dir_name = dir_params.get('1d_pair_dir', '1d_pair')
    pair_dir = os.path.join(home_path, data_dir, skill_dir, pair_dir_name)
    stats_dir = os.path.join(home_path, data_dir, skill_dir, stats_dir_name)
    vis_dir = os.path.join(home_path, data_dir, visual_dir_name, 'comparisons')
    ts_dir = os.path.join(vis_dir, 'time_series')
    summary_dir = os.path.join(vis_dir, 'summary_plots')
    scatter_dir = os.path.join(vis_dir, 'scatter_plots')
    maps_dir = os.path.join(vis_dir, 'maps')
    for sub_d in (summary_dir, scatter_dir, maps_dir):
        os.makedirs(sub_d, exist_ok=True)

    comp_prefix = '_vs_'.join(m['key'] for m in models)
    join_keys = ['ID', '_bin_key', 'variable', 'type']

    control_dir = os.path.join(
        home_path, dir_params.get('control_files_dir', 'control_files')
    )
    overlap_ids = _read_inventory_ids(overlap_csv)
    if overlap_ids and any(_CHS_UUID_RE.match(s) for s in overlap_ids):
        overlap_ids = set(overlap_ids)
        for m in models:
            inv_m = os.path.join(control_dir, f"inventory_all_{m['ofs']}.csv")
            if _read_inventory_ids(inv_m) == overlap_ids:
                for short_v in ('wl', 'temp', 'salt', 'cu'):
                    ctl_m = os.path.join(
                        control_dir, f"{m['ofs']}_{short_v}_station.ctl"
                    )
                    if os.path.isfile(ctl_m) and os.path.getsize(ctl_m) > 0:
                        try:
                            _, ctl_entries = _parse_station_ctl_blocks(ctl_m)
                            for sid_c, first_l, _ in ctl_entries:
                                if '_CHS ' in first_l:
                                    overlap_ids.add(sid_c)
                        except OSError:
                            pass

    req_vars_norm = _normalize_token_list(var_selection)

    try:
        all_merged = None
        for m in models:
            csv_name = f"skill_{m['ofs']}_all_{m['filetype']}.csv"
            m_file = os.path.join(stats_dir, csv_name)
            if not os.path.exists(m_file):
                m_file = os.path.join(home_path, csv_name)
            if not os.path.exists(m_file):
                if not _supported_vars_for_ofs(m['ofs'], req_vars_norm):
                    logger.info(
                        'Skipping stats file %s: %s does not support any '
                        'requested variable (%s).',
                        csv_name,
                        m['label'],
                        var_selection,
                    )
                    continue
                logger.error(
                    'Stats file %s not found. Searched %s and %s.',
                    csv_name,
                    stats_dir,
                    home_path,
                )
                sys.exit(1)

            df_m = pd.read_csv(m_file, dtype={'ID': str})
            if 'source_file' in df_m.columns:
                df_m = df_m[
                    df_m['source_file'].str.contains(m['filetype'], na=False)
                ]
            df_m['ID'] = df_m['ID'].astype(str)
            df_m['_bin_key'] = _compute_bin_keys(df_m)
            df_m = df_m.drop_duplicates(subset=join_keys).reset_index(drop=True)

            df_m[f"_present_{m['key']}"] = 1
            rename_map = {
                col: f"{col}_{m['key']}"
                for col in df_m.columns
                if col not in join_keys and not col.startswith('_present_')
            }
            df_m = df_m.rename(columns=rename_map)

            if all_merged is None:
                all_merged = df_m
            else:
                all_merged = pd.merge(
                    all_merged, df_m, on=join_keys, how='outer'
                )

        # Coalesce station coordinates across models so partial-overlap rows keep X/Y
        x_cols = [
            f"X_{m['key']}"
            for m in models
            if f"X_{m['key']}" in all_merged.columns
        ]
        y_cols = [
            f"Y_{m['key']}"
            for m in models
            if f"Y_{m['key']}" in all_merged.columns
        ]
        if x_cols:
            raw_lon = (
                all_merged[x_cols]
                .apply(pd.to_numeric, errors='coerce')
                .bfill(axis=1)
                .iloc[:, 0]
            )
            all_merged['_lon'] = _normalize_lon_series_180(raw_lon)
        if y_cols:
            all_merged['_lat'] = (
                all_merged[y_cols]
                .apply(pd.to_numeric, errors='coerce')
                .bfill(axis=1)
                .iloc[:, 0]
            )

        if overlap_ids is not None:
            in_overlap_mask = all_merged['ID'].map(
                lambda sid: _station_in_overlap(sid, overlap_ids)
            )
            dropped_rows = int((~in_overlap_mask).sum())
            if dropped_rows > 0:
                logger.info(
                    'Filtered %d non-overlap station row(s) from stats comparison tables.',
                    dropped_rows,
                )
            all_merged = all_merged[in_overlap_mask].reset_index(drop=True)

        if all_merged is None:
            logger.error('No statistical tables available to compare.')
            sys.exit(1)

        present_cols = [
            f"_present_{m['key']}"
            for m in models
            if f"_present_{m['key']}" in all_merged.columns
        ]
        all_merged[present_cols] = all_merged[present_cols].fillna(0)
        merged = all_merged[
            all_merged[present_cols].sum(axis=1) >= 2
        ].reset_index(drop=True)

        # For station summary dot/bar plots, include every overlapping station
        # that has data in >=1 model so all available models are shown.
        bar_merged = all_merged[
            all_merged[present_cols].sum(axis=1) >= 1
        ].reset_index(drop=True)

        if merged.empty and bar_merged.empty:
            logger.error(
                'No overlapping stations found across models in the stats '
                'files. Nothing to plot.'
            )
            sys.exit(1)

        stats_to_plot = {
            'rmse': 'RMSE',
            'bias': 'Bias',
            'central_freq': 'Central Frequency',
        }

        vars_to_process_raw = [
            v.strip() for v in var_selection.split(',') if v.strip()
        ]
        vars_to_process = []
        for v in vars_to_process_raw:
            if v == 'water_level':
                vars_to_process.extend(
                    ['water_level', 'water_level_hw', 'water_level_lw']
                )
            elif v == 'currents':
                vars_to_process.extend(['currents', 'currents_dir'])
            else:
                vars_to_process.append(v)

        vars_to_process = list(dict.fromkeys(vars_to_process))
        casts_to_process = [
            c.strip() for c in whichcasts.split(',') if c.strip()
        ]

        map_vars_list = []
        for v in vars_to_process_raw:
            if v == 'currents':
                map_vars_list.extend(['currents', 'currents_dir'])
            else:
                map_vars_list.append(v)
        map_vars_set = set(map_vars_list)
        map_bundles_by_cast = {c: [] for c in casts_to_process}

        for var in vars_to_process:
            csv_var = variable_keywords.get(var, var)
            var_models = [
                m for m in models if _ofs_supports_variable(m['ofs'], var)
            ]
            if not var_models:
                continue

            for cast in casts_to_process:
                csv_cast = _CAST_KEYWORDS.get(cast, cast)
                cast_str = str(cast)
                cast_file = cast_str.lower()
                cast_title = cast_file.replace('_b', '')

                var_data = merged[
                    (merged['variable'] == csv_var) & (merged['type'] == csv_cast)
                ].reset_index(drop=True)
                bar_var_data = bar_merged[
                    (bar_merged['variable'] == csv_var)
                    & (bar_merged['type'] == csv_cast)
                ].reset_index(drop=True)

                if var_data.empty and bar_var_data.empty:
                    logger.warning(
                        'No statistical data found for variable: %s (CSV: %s), cast: %s (CSV: %s).',
                        var,
                        csv_var,
                        cast,
                        csv_cast,
                    )
                    continue

                display_var = var.replace('_', ' ').title()

                var_lower = var.strip().lower()
                if 'water_level' in var_lower or var_lower == 'wl':
                    base_var = 'wl'
                elif 'temperature' in var_lower or var_lower == 'temp':
                    base_var = 'temp'
                elif 'salinity' in var_lower or var_lower == 'salt':
                    base_var = 'salt'
                elif var_lower in ['currents_dir', 'cu_dir']:
                    base_var = 'cu_dir'
                elif 'current' in var_lower or var_lower == 'cu':
                    base_var = 'cu'
                else:
                    base_var = var.replace(' ', '_').lower()

                file_var = var.replace(' ', '_').lower()
                x1 = fetch_error_range(base_var, home_path, logger)

                _write_combined_cleveland_summary_dotplot(
                    bar_var_data,
                    var_models,
                    stats_to_plot,
                    var,
                    base_var,
                    display_var,
                    cast_title,
                    cast_file,
                    file_var,
                    comp_prefix,
                    start_str,
                    end_str,
                    x1,
                    summary_dir,
                    logger,
                )

                if var_data.empty or len(var_models) < 2:
                    continue

                for stat_key, stat_display in stats_to_plot.items():
                    stat_cols_present = [
                        f"{stat_key}_{m['key']}"
                        for m in var_models
                        if f"{stat_key}_{m['key']}" in var_data.columns
                    ]
                    if len(stat_cols_present) < 2:
                        continue
                    valid_per_row = (
                        var_data[stat_cols_present]
                        .apply(pd.to_numeric, errors='coerce')
                        .notna()
                        .sum(axis=1)
                    )
                    if (valid_per_row >= 2).sum() == 0:
                        continue

                    bar_hover = (
                        '<b>Station ID:</b> %{x}<br><b>Model:</b> %{data.name}'
                        f'<br><b>{stat_display}:</b> %{{y:.3f}}<extra></extra>'
                    )

                    if make_bar_plots:
                        opt_df = bar_var_data.copy()
                        if '_lon' in opt_df.columns and opt_df['_lon'].notna().any():
                            _, _, opt_df['_sort_lon'] = (
                                _dateline_aware_lon_center_and_span(
                                    opt_df['_lon']
                                )
                            )
                            opt_df = (
                                opt_df.sort_values(
                                    by='_sort_lon',
                                    kind='mergesort',
                                    na_position='last',
                                )
                                .drop(columns=['_sort_lon'])
                                .reset_index(drop=True)
                            )
                        opt_labels = _station_x_labels(opt_df, base_var)
                        fig_bar = go.Figure()
                        for m in var_models:
                            col_m = f"{stat_key}_{m['key']}"
                            if col_m not in opt_df.columns:
                                continue
                            s_opt = pd.to_numeric(opt_df[col_m], errors='coerce')
                            if s_opt.isna().all():
                                continue
                            y_opt = [
                                float(v)
                                if pd.notna(v) and math.isfinite(float(v))
                                else None
                                for v in s_opt
                            ]
                            fig_bar.add_trace(
                                go.Bar(
                                    x=opt_labels,
                                    y=y_opt,
                                    name=m['label'],
                                    hovertemplate=bar_hover,
                                    marker=dict(
                                        color=m['color'],
                                        line=dict(color='black', width=1),
                                    ),
                                )
                            )

                        if stat_key == 'central_freq':
                            fig_bar.add_hline(
                                y=90,
                                line_dash='solid',
                                line_color='red',
                                annotation_text='90% Target',
                                annotation_position='top left',
                                annotation_font=dict(color='red', size=13),
                            )
                        elif stat_key == 'rmse' and x1 > 0:
                            fig_bar.add_hline(
                                y=x1,
                                line_dash='solid',
                                line_color='red',
                                annotation_text=f'Target Error ({x1:.2f})',
                                annotation_position='top left',
                                annotation_font=dict(color='red', size=13),
                            )
                        elif stat_key == 'bias' and x1 > 0:
                            fig_bar.add_hline(
                                y=x1,
                                line_dash='solid',
                                line_color='red',
                                annotation_text=f'+Target Error (+{x1:.2f})',
                                annotation_position='top left',
                                annotation_font=dict(color='red', size=13),
                            )
                            fig_bar.add_hline(
                                y=-x1,
                                line_dash='solid',
                                line_color='red',
                                annotation_text=f'-Target Error (-{x1:.2f})',
                                annotation_position='bottom left',
                                annotation_font=dict(color='red', size=13),
                            )

                        models_bar_hdr = ' vs '.join(
                            m['label'] for m in var_models
                        )
                        bar_title = (
                            f'<b>Station-by-Station {stat_display} Comparison '
                            f'({models_bar_hdr}): '
                            f'{display_var} ({cast_title})</b><br>'
                            f'<span style="font-size:13px">{start_str} to {end_str}</span>'
                        )
                        fig_bar.update_layout(
                            barmode='group',
                            title=dict(
                                text=bar_title,
                                font=dict(
                                    size=14, color='black', family=_PLOT_FONT
                                ),
                                y=0.97,
                                x=0.5,
                                xanchor='center',
                                yanchor='top',
                            ),
                            font=dict(family=_PLOT_FONT, color='black'),
                            template='plotly_white',
                            hovermode='x unified',
                            hoverlabel=dict(
                                bgcolor='white',
                                bordercolor='#cccccc',
                                font=dict(
                                    family=_PLOT_FONT, size=13, color='#333333'
                                ),
                            ),
                            legend=dict(
                                orientation='h',
                                yanchor='bottom',
                                y=1.02,
                                xanchor='left',
                                x=0,
                                font=dict(
                                    size=15 if len(models) > 2 else 16,
                                    color='black',
                                ),
                                itemclick=False,
                                itemdoubleclick=False,
                            ),
                            margin=dict(
                                t=140 if len(models) > 2 else 120, b=100
                            ),
                            height=560 if len(models) > 2 else 550,
                            width=1050 if len(models) > 2 else 1000,
                        )
                        fig_bar.update_xaxes(
                            title_text='Station ID',
                            type='category',
                            categoryorder='array',
                            categoryarray=opt_labels,
                            title_font=dict(
                                family=_PLOT_FONT, color='black', size=18
                            ),
                            mirror=True,
                            ticks='inside',
                            showline=True,
                            linecolor='black',
                            linewidth=1,
                            tickangle=45,
                            tickfont=dict(
                                family=_PLOT_FONT, color='black', size=14
                            ),
                            minor=dict(
                                ticklen=4,
                                tickcolor='black',
                                ticks='inside',
                                showgrid=False,
                            ),
                        )
                        fig_bar.update_yaxes(
                            title_text=stat_display,
                            title_font=dict(
                                family=_PLOT_FONT, color='black', size=17
                            ),
                            mirror=True,
                            ticks='inside',
                            showline=True,
                            linecolor='black',
                            linewidth=1,
                            showgrid=True,
                            tickfont=dict(
                                family=_PLOT_FONT, color='black', size=14
                            ),
                            minor=dict(
                                ticklen=4,
                                tickcolor='black',
                                ticks='inside',
                                showgrid=False,
                            ),
                            zeroline=(stat_key == 'bias'),
                            zerolinewidth=1,
                            zerolinecolor='black',
                        )

                        out_file_cat = os.path.join(
                            summary_dir,
                            f'{comp_prefix}_{file_var}_{cast_file}_'
                            f'{stat_key}_stations.html',
                        )
                        _write_figure_html(fig_bar, out_file_cat)

                # Combined 1-to-1 Scatter Plot with RMSE/Bias/Central Frequency toggle
                fig_stat_scat = _build_combined_pairwise_scatter_figure(
                    var_data,
                    var_models,
                    stats_to_plot,
                    display_var,
                    cast_title,
                    start_str,
                    end_str,
                    x1,
                )
                if fig_stat_scat is not None:
                    out_file_scat = os.path.join(
                        scatter_dir,
                        f'{comp_prefix}_{file_var}_{cast_file}_scatter.html',
                    )
                    _write_figure_html(fig_stat_scat, out_file_scat)

                if var in map_vars_set:
                    map_bundles_by_cast[cast].append(
                        {
                            'var_key': var,
                            'base_var': base_var,
                            'display_var': display_var,
                            'x1': x1,
                            'var_data': var_data,
                            'cast_title': cast_title,
                            'cast_file': cast_file,
                            'cast_raw': cast_str,
                        }
                    )

        datum_fails_by_ofs = {
            m['ofs']: _load_wl_datum_fail_stations(
                control_dir, m['ofs'], logger
            )
            for m in models
        }
        for cast in casts_to_process:
            bundles = map_bundles_by_cast.get(cast) or []
            if not bundles:
                continue
            _build_and_write_master_comparison_map(
                bundles,
                models,
                stats_to_plot,
                bundles[0]['cast_title'],
                bundles[0]['cast_file'],
                bundles[0]['cast_raw'],
                comp_prefix,
                start_str,
                end_str,
                datum,
                maps_dir,
                logger,
                pair_dir=pair_dir,
                ts_dir=ts_dir,
                datum_fails_by_ofs=datum_fails_by_ofs,
            )

        logger.info('Saved stats comparisons to %s', vis_dir)
    except (KeyError, ValueError, OSError) as err:
        logger.error('Error generating stat comparisons: %s', err)


def setup_logger(home_path, config_file_arg):
    """Set up the logger by reading conf/logging.conf and log the CLI run command."""
    try:
        # pylint: disable=import-outside-toplevel
        from ofs_skill.obs_retrieval import utils

        config_file = utils.Utils(config_file_arg).get_config_file()
    except (FileNotFoundError, ImportError) as err:
        print(f'CRITICAL ERROR: {err}')
        sys.exit(1)

    log_config_file = os.path.join(home_path, 'conf', 'logging.conf')

    if not os.path.isfile(log_config_file):
        print(f'CRITICAL ERROR: Log config file not found at {log_config_file}')
        sys.exit(1)

    if not os.path.isfile(config_file):
        print(f'CRITICAL ERROR: Config file not found at {config_file}')
        sys.exit(1)

    logging.config.fileConfig(log_config_file)
    logger = logging.getLogger('root')
    logger.info('Run command: %s', _format_run_command())
    logger.info('Using config %s', config_file)
    logger.info('Using log config %s', log_config_file)

    return logger


_GLOFS_LAKE_OFFSETS = {
    'leofs': 173.5,
    'lmhofs': 176.0,
    'lsofs': 183.2,
    'loofs': 74.2,
    'loofs2': 74.2,
}


def _normalize_station_owners(station_owner_arg):
    """Normalize CLI station_owner string into the list form create_1dplot uses."""
    owners = [
        tok.strip().lower()
        for tok in str(station_owner_arg or '').replace(',', ' ').split()
        if tok.strip()
    ]
    if 'list' in owners:
        return ['co-ops', 'ndbc', 'usgs', 'chs', 'list']
    return owners


def _normalize_token_list(raw_arg):
    """Split comma- or whitespace-delimited CLI strings into lowercase tokens."""
    return [
        tok.strip().lower()
        for tok in str(raw_arg or '').replace(',', ' ').split()
        if tok.strip()
    ]


def _build_inventory_signature(ofs, args):
    """Build cache_manifest inventory signature matching write_obs_ctlfile."""
    owners = _normalize_station_owners(args.station_owner)
    cb_csv = getattr(args, 'currents_bins_csv', None)
    sig_params = inspect.signature(
        cache_manifest.inventory_signature
    ).parameters
    if 'currents_bins_csv' in sig_params:
        return cache_manifest.inventory_signature(
            ofs, args.start_date, args.end_date, owners, cb_csv
        )
    return cache_manifest.inventory_signature(
        ofs, args.start_date, args.end_date, owners
    )


def _read_inventory_ids(csv_path):
    """Return set of station IDs from an inventory CSV, or None if unavailable."""
    if not csv_path or not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0:
        return None
    try:
        df_inv = pd.read_csv(csv_path, dtype={'ID': str, 'Unnamed: 0': str})
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return None
    if df_inv.empty:
        return set()
    st_col = 'ID' if 'ID' in df_inv.columns else df_inv.columns[0]
    return set(df_inv[st_col].dropna().astype(str).str.strip())


def _build_signature_prop(ofs_name, filetype, args):
    """Build a ModelProperties pre-normalized to match create_1dplot's run_signature."""
    prop = model_properties.ModelProperties()
    prop.ofs = str(ofs_name).strip().lower()
    prop.path = args.home_path
    prop.start_date_full = args.start_date
    prop.end_date_full = args.end_date
    prop.whichcasts = _normalize_token_list(args.whichcasts)
    prop.datum = str(args.datum or 'MLLW').strip().upper()
    prop.ofsfiletype = str(filetype or 'stations').strip().lower()
    prop.stationowner = _normalize_station_owners(args.station_owner)
    prop.horizonskill = False
    prop.forecast_hr = 'now'
    prop.var_list = _supported_vars_for_ofs(
        prop.ofs, _normalize_token_list(args.var_selection)
    )
    prop.currents_bins_csv = getattr(args, 'currents_bins_csv', None)
    prop.aux_vars = ''
    prop.filecheck = False
    prop.config_file = args.config
    prop.user_input_location = False
    return prop


def _can_share_variable_obs(src_ofs, dst_ofs, variable, datum, whichcasts):
    """Return True when observation .ctl and .obs files are compatible across OFS."""
    src_l = str(src_ofs).strip().lower()
    dst_l = str(dst_ofs).strip().lower()
    if src_l == dst_l:
        return True
    # forecast_a reshuffles start/end dates per OFS cycle via get_fcst_dates
    if 'forecast_a' in whichcasts:
        return False
    if variable != 'water_level':
        return True
    datum_up = str(datum or 'MLLW').strip().upper()
    if datum_up == 'MSL' and (('stofs' in src_l) != ('stofs' in dst_l)):
        return False
    return _GLOFS_LAKE_OFFSETS.get(src_l) == _GLOFS_LAKE_OFFSETS.get(dst_l)


def _parse_station_ctl_blocks(ctl_path):
    """Parse a station.ctl file into (header_lines, [(sid, first_line, coord_lines)])."""
    with open(ctl_path, encoding='utf-8') as fh:
        raw_lines = fh.readlines()

    header_lines = []
    entries = []
    idx = 0
    while idx < len(raw_lines):
        line = raw_lines[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            if not entries:
                header_lines.append(line)
            idx += 1
            continue

        coord_lines = []
        idx += 1
        while idx < len(raw_lines):
            nxt = raw_lines[idx]
            if not nxt.strip():
                idx += 1
                continue
            if nxt[0].isspace():
                coord_lines.append(nxt)
                idx += 1
            else:
                break

        sid = stripped.split()[0]
        entries.append((sid, line, coord_lines))

    return header_lines, entries


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches
def _clone_variable_obs_from_donor(
    src_ofs,
    src_filetype,
    dst_ofs,
    dst_filetype,
    variable,
    args,
    control_dir,
    obs_dir,
    logger,
    overlap_ids=None,
):
    """Clone or re-stamp station.ctl and .obs files for one variable from src_ofs to dst_ofs."""
    name_var = _VAR_MAP.get(variable, variable)
    src_ctl = os.path.join(control_dir, f'{src_ofs}_{name_var}_station.ctl')
    if not os.path.isfile(src_ctl) or os.path.getsize(src_ctl) == 0:
        return False

    run_sig_fn = getattr(cache_manifest, 'run_signature', None)
    is_fresh_fn = getattr(cache_manifest, 'artifact_is_fresh', None)

    src_prop = _build_signature_prop(src_ofs, src_filetype, args)
    dst_prop = _build_signature_prop(dst_ofs, dst_filetype, args)
    src_sig = (
        run_sig_fn(src_prop, variable=variable) if callable(run_sig_fn) else {}
    )
    dst_sig = (
        run_sig_fn(dst_prop, variable=variable) if callable(run_sig_fn) else {}
    )

    if callable(is_fresh_fn) and callable(run_sig_fn):
        if not is_fresh_fn(src_ctl, src_sig):
            return False

    try:
        header_lines, entries = _parse_station_ctl_blocks(src_ctl)
    except OSError:
        return False
    if not entries:
        return False

    os.makedirs(obs_dir, exist_ok=True)
    kept_blocks = []
    shared_count = 0

    for sid, first_line, coord_lines in entries:
        if not _station_in_overlap(sid, overlap_ids):
            continue
        src_obs = os.path.join(
            obs_dir, f'{sid}_{src_ofs}_{name_var}_station.obs'
        )
        if not os.path.isfile(src_obs) or os.path.getsize(src_obs) == 0:
            continue
        if callable(is_fresh_fn) and callable(run_sig_fn):
            if not is_fresh_fn(src_obs, src_sig):
                continue

        dst_obs = os.path.join(
            obs_dir, f'{sid}_{dst_ofs}_{name_var}_station.obs'
        )
        if src_ofs != dst_ofs:
            shutil.copyfile(src_obs, dst_obs)
        cache_manifest.record_artifact(dst_obs, dst_sig, obs_dir, logger)
        shared_count += 1

        if src_ofs != dst_ofs:
            m_hdr = re.match(
                r'^(\S+)(\s+)(\S+)(.*)$', first_line.rstrip('\r\n')
            )
            if m_hdr:
                s_tok, ws_tok, tag_tok, rest_tok = m_hdr.groups()
                old_pref = f'{s_tok}_{name_var}_{src_ofs}_'
                if tag_tok.startswith(old_pref):
                    tag_tok = (
                        f'{s_tok}_{name_var}_{dst_ofs}_'
                        + tag_tok[len(old_pref) :]
                    )
                else:
                    tag_tok = tag_tok.replace(
                        f'_{src_ofs}_', f'_{dst_ofs}_', 1
                    )
                new_first_line = f'{s_tok}{ws_tok}{tag_tok}{rest_tok}\n'
            else:
                new_first_line = first_line
        else:
            new_first_line = first_line

        kept_blocks.append(new_first_line + ''.join(coord_lines))

    if not kept_blocks:
        return False

    dst_ctl = os.path.join(control_dir, f'{dst_ofs}_{name_var}_station.ctl')
    with open(dst_ctl, 'w', encoding='utf-8') as fh:
        fh.writelines(header_lines)
        fh.writelines(kept_blocks)
    cache_manifest.record_artifact(dst_ctl, dst_sig, control_dir, logger)

    if src_ofs == dst_ofs:
        logger.info(
            'Re-stamped %d existing %s (%s) observation file(s) and station.ctl '
            'for %s (%s); skipping duplicate retrieval.',
            shared_count,
            variable,
            name_var,
            dst_ofs.upper(),
            dst_filetype,
        )
    else:
        logger.info(
            'Cloned %d %s (%s) observation file(s) and station.ctl from %s to '
            '%s (%s); skipping duplicate retrieval.',
            shared_count,
            variable,
            name_var,
            src_ofs.upper(),
            dst_ofs.upper(),
            dst_filetype,
        )
    return True


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
def _prepare_shared_observations(
    dst_ofs,
    dst_filetype,
    donor_records,
    args,
    dir_params,
    logger,
    overlap_ids=None,
):
    """Seed dst_ofs observations from already-available OFS donors and return active var list."""
    raw_vars = _normalize_token_list(args.var_selection)
    requested_vars = _supported_vars_for_ofs(dst_ofs, raw_vars)
    dropped_unsupported = [v for v in raw_vars if v not in requested_vars]
    if dropped_unsupported:
        logger.info(
            'Gating %s (%s) to supported variable(s) %s (skipping unsupported: %s).',
            dst_ofs.upper(),
            dst_filetype,
            requested_vars or 'none',
            ', '.join(dropped_unsupported),
        )
    if not donor_records or not requested_vars:
        return requested_vars

    whichcasts = _normalize_token_list(args.whichcasts)
    control_dir = os.path.join(
        args.home_path, dir_params.get('control_files_dir', 'control_files')
    )
    obs_dir = os.path.join(
        args.home_path,
        dir_params.get('data_dir', 'data'),
        dir_params.get('observations_dir', 'observations'),
        dir_params.get('1d_station_dir', '1d_station'),
    )

    # Prefer same-OFS donor first (stations <-> fields), using most recent stamp per OFS
    ordered_donors = sorted(
        reversed(donor_records),
        key=lambda rec: 0 if rec['ofs'] == dst_ofs else 1,
    )

    confirmed_empty = set()
    for variable in requested_vars:
        cloned = False
        for donor in ordered_donors:
            if not _can_share_variable_obs(
                donor['ofs'], dst_ofs, variable, args.datum, whichcasts
            ):
                continue
            if _clone_variable_obs_from_donor(
                donor['ofs'],
                donor['filetype'],
                dst_ofs,
                dst_filetype,
                variable,
                args,
                control_dir,
                obs_dir,
                logger,
                overlap_ids=overlap_ids,
            ):
                cloned = True
                break

        if not cloned:
            # If an executed donor already queried this variable on the shared
            # overlap inventory and found zero stations with data, skip re-querying.
            for donor in ordered_donors:
                if (
                    donor.get('executed')
                    and variable in donor.get('vars_assessed', ())
                    and _can_share_variable_obs(
                        donor['ofs'], dst_ofs, variable, args.datum, whichcasts
                    )
                ):
                    logger.info(
                        'Skipping %s for %s (%s): %s already found no '
                        'overlapping observation data in this window.',
                        variable,
                        dst_ofs.upper(),
                        dst_filetype,
                        donor['ofs'].upper(),
                    )
                    confirmed_empty.add(variable)
                    break

    return [v for v in requested_vars if v not in confirmed_empty]


@contextlib.contextmanager
def _guard_overlap_inventory(overlap_csv, control_dir, guarded_ofses, logger):
    """Prevent ofs_inventory_stations from replacing overlap CSVs with full-domain rebuilds."""
    if not overlap_csv or not os.path.isfile(overlap_csv):
        yield
        return

    guarded_set = {str(o).strip().lower() for o in guarded_ofses if o}
    overlap_ids = _read_inventory_ids(overlap_csv)
    patched = []

    target_mod_names = (
        'ofs_skill.obs_retrieval.ofs_inventory_stations',
        'ofs_skill.obs_retrieval.write_obs_ctlfile',
        'ofs_inventory_stations',
        'write_obs_ctlfile',
    )
    for mod_name in target_mod_names:
        mod = sys.modules.get(mod_name)
        if mod is None and mod_name.startswith('ofs_skill.'):
            with contextlib.suppress(ImportError):
                __import__(mod_name)
                mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, 'ofs_inventory_stations'):
            patched.append((mod, getattr(mod, 'ofs_inventory_stations')))

    def _make_guarded_fn(orig_fn):
        def _guarded_ofs_inventory_stations(
            ofs,
            start_date,
            end_date,
            path,
            stationowner,
            log_arg=None,
            config_file=None,
        ):
            ofs_clean = str(ofs or '').strip().lower()
            if ofs_clean not in guarded_set:
                return orig_fn(
                    ofs,
                    start_date,
                    end_date,
                    path,
                    stationowner,
                    log_arg,
                    config_file=config_file,
                )
            active_log = log_arg or logger
            target_csv = os.path.join(
                control_dir, f'inventory_all_{ofs_clean}.csv'
            )
            os.makedirs(control_dir, exist_ok=True)
            shutil.copy2(overlap_csv, target_csv)
            if active_log is not None:
                active_log.info(
                    'Preserved shared overlap inventory for %s at %s '
                    '(blocked full-domain inventory rebuild).',
                    ofs_clean.upper(),
                    target_csv,
                )
            return pd.read_csv(target_csv)

        return _guarded_ofs_inventory_stations

    try:
        for mod, orig_fn in patched:
            setattr(mod, 'ofs_inventory_stations', _make_guarded_fn(orig_fn))
        yield
    finally:
        for mod, orig_fn in patched:
            setattr(mod, 'ofs_inventory_stations', orig_fn)
        if overlap_ids is not None and control_dir and os.path.isdir(control_dir):
            for ofs_clean in guarded_set:
                target_csv = os.path.join(
                    control_dir, f'inventory_all_{ofs_clean}.csv'
                )
                if _read_inventory_ids(target_csv) != overlap_ids:
                    shutil.copy2(overlap_csv, target_csv)


# pylint: disable=too-many-arguments,too-many-positional-arguments
def run_skill_assessment(
    ofs_name,
    filetype,
    args,
    logger,
    create_1dplot,
    var_selection=None,
    overlap_csv=None,
    control_dir=None,
):
    """Configure and run create_1dplot for a given OFS."""
    logger.info(
        '--- Running 1D Plot Assessment for %s (%s) ---',
        ofs_name.upper(),
        filetype,
    )

    prop = model_properties.ModelProperties()
    prop.ofs = ofs_name.lower()
    prop.path = args.home_path
    prop.start_date_full = args.start_date
    prop.end_date_full = args.end_date
    prop.whichcasts = args.whichcasts
    prop.datum = args.datum
    prop.ofsfiletype = filetype
    prop.stationowner = args.station_owner
    prop.horizonskill = False
    prop.forecast_hr = 'now'
    raw_sel = (
        list(var_selection)
        if isinstance(var_selection, list | tuple)
        else _normalize_token_list(var_selection or args.var_selection)
    )
    gated_sel = _supported_vars_for_ofs(prop.ofs, raw_sel)
    if not gated_sel:
        logger.info(
            'Skipping 1D Plot Assessment for %s (%s): no supported variables in selection.',
            ofs_name.upper(),
            filetype,
        )
        return
    prop.var_list = ','.join(gated_sel)
    prop.currents_bins_csv = getattr(args, 'currents_bins_csv', None)
    prop.aux_vars = ''
    prop.filecheck = False
    prop.config_file = args.config
    prop.user_input_location = False

    resolved_ctl_dir = control_dir or os.path.join(
        args.home_path, 'control_files'
    )
    with _guard_overlap_inventory(
        overlap_csv, resolved_ctl_dir, [prop.ofs], logger
    ):
        create_1dplot(prop, logger)


def _missing_1d_outputs_reason(ofs_name, filetype, overlap_csv, args, dir_params):
    """Return None if required 1D outputs exist for (ofs_name, filetype), else why not."""
    variables = _supported_vars_for_ofs(
        ofs_name,
        [v.strip().lower() for v in args.var_selection.split(',') if v.strip()],
    )
    if not variables:
        return None

    data_dir = dir_params.get('data_dir', 'data')
    skill_dir = dir_params.get('skill_dir', 'skill')
    stats_dir = os.path.join(
        args.home_path, data_dir, skill_dir, dir_params.get('stats_dir', 'stats')
    )
    pair_dir = os.path.join(
        args.home_path, data_dir, skill_dir, dir_params.get('1d_pair_dir', '1d_pair')
    )
    control_dir = os.path.join(
        args.home_path, dir_params.get('control_files_dir', 'control_files')
    )

    stats_csv = os.path.join(stats_dir, f'skill_{ofs_name}_all_{filetype}.csv')
    if not os.path.isfile(stats_csv):
        stats_csv = os.path.join(
            args.home_path, f'skill_{ofs_name}_all_{filetype}.csv'
        )
    if not os.path.isfile(stats_csv) or os.path.getsize(stats_csv) == 0:
        return f'missing summary stats file skill_{ofs_name}_all_{filetype}.csv'

    try:
        df_stats = pd.read_csv(stats_csv, dtype={'ID': str})
    except (OSError, ValueError, pd.errors.EmptyDataError) as err:
        return f'unreadable summary stats file ({err})'

    if 'source_file' in df_stats.columns:
        df_stats = df_stats[df_stats['source_file'].str.contains(filetype, na=False)]
    if df_stats.empty:
        return f'no {filetype} rows in skill_{ofs_name}_all_{filetype}.csv'

    if 'start_date' in df_stats.columns and 'end_date' in df_stats.columns:
        req_start = _normalize_iso_date(args.start_date)
        req_end = _normalize_iso_date(args.end_date)
        recorded_starts = {
            _normalize_iso_date(v) for v in df_stats['start_date'].dropna()
        }
        recorded_ends = {
            _normalize_iso_date(v) for v in df_stats['end_date'].dropna()
        }
        if req_start not in recorded_starts or req_end not in recorded_ends:
            return (
                f'stats CSV dates do not match requested window '
                f'({args.start_date} to {args.end_date})'
            )

    casts = [c.strip().lower() for c in args.whichcasts.split(',') if c.strip()]

    if 'type' in df_stats.columns:
        present_casts = set(df_stats['type'].astype(str))
        for cast in casts:
            csv_cast = _CAST_KEYWORDS.get(cast, cast)
            if csv_cast not in present_casts:
                return f"cast '{cast}' missing from skill_{ofs_name}_all_{filetype}.csv"

    overlap_df = None
    overlap_ids_set = None
    if overlap_csv and os.path.isfile(overlap_csv) and os.path.getsize(overlap_csv) > 0:
        try:
            overlap_df = pd.read_csv(overlap_csv, dtype={'ID': str, 'Unnamed: 0': str})
            st_col_ov = (
                'ID' if 'ID' in overlap_df.columns else overlap_df.columns[0]
            )
            overlap_ids_set = set(
                overlap_df[st_col_ov].dropna().astype(str).str.strip()
            )
        except (OSError, ValueError, pd.errors.EmptyDataError):
            overlap_df = None
            overlap_ids_set = None

    if overlap_ids_set is not None and 'ID' in df_stats.columns:
        has_overlap_stat = any(
            _station_in_overlap(sid, overlap_ids_set)
            for sid in df_stats['ID'].dropna().astype(str)
        )
        if not has_overlap_stat:
            return (
                f'no overlapping stations found in skill_{ofs_name}_all_{filetype}.csv'
            )

    found_any_pair = False
    for var in variables:
        short_var = _VAR_MAP.get(var, var)

        expected_set = None
        if overlap_df is not None:
            st_col = (
                'ID' if 'ID' in overlap_df.columns else overlap_df.columns[0]
            )
            all_ids = overlap_df[st_col].astype(str).unique().tolist()
            expected_ids = _filter_stations_for_variable(
                overlap_df, st_col, short_var, all_ids
            )
            if not expected_ids:
                continue
            expected_set = set(expected_ids)

        var_pairs = []
        for cast in casts:
            if expected_set is not None:
                for st_id in expected_set:
                    pattern = os.path.join(
                        pair_dir,
                        f'{ofs_name}_{short_var}_{st_id}_*_{cast}_{filetype}_pair.int',
                    )
                    var_pairs.extend(glob.glob(pattern))
            else:
                pattern = os.path.join(
                    pair_dir,
                    f'{ofs_name}_{short_var}_*_{cast}_{filetype}_pair.int',
                )
                var_pairs.extend(glob.glob(pattern))

        if var_pairs:
            found_any_pair = True
        else:
            obs_ctl = os.path.join(
                control_dir, f'{ofs_name}_{short_var}_station.ctl'
            )
            if not os.path.isfile(obs_ctl):
                return f"no paired .int or control files found for variable '{var}'"

    if not found_any_pair:
        return f'no paired .int files found in {pair_dir}'

    return None


def _run_shapefile_intersection(
    get_shapefile_intersection, overlap_shps, args, dir_params, logger
):
    """Run N-way shapefile intersection, falling back cleanly if helper takes 2 shps."""
    if len(overlap_shps) == 2:
        get_shapefile_intersection(
            shp1=overlap_shps[0],
            shp2=overlap_shps[1],
            home_path=args.home_path,
            stationowner=args.station_owner,
            config_file=args.config,
            logger=logger,
        )
        return

    sig = inspect.signature(get_shapefile_intersection)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )

    if 'shps' in params:
        get_shapefile_intersection(
            shps=overlap_shps,
            home_path=args.home_path,
            stationowner=args.station_owner,
            config_file=args.config,
            logger=logger,
        )
        return

    if 'shp3' in params or accepts_var_kw:
        kwargs = {
            'shp1': overlap_shps[0],
            'shp2': overlap_shps[1],
            'shp3': overlap_shps[2],
            'home_path': args.home_path,
            'stationowner': args.station_owner,
            'config_file': args.config,
            'logger': logger,
        }
        if len(overlap_shps) >= 4 and ('shp4' in params or accepts_var_kw):
            kwargs['shp4'] = overlap_shps[3]
        get_shapefile_intersection(**kwargs)
        return

    # Fallback when get_shapefile_intersection only supports (shp1, shp2):
    # intersect (shp1, shp_i) inventories on station ID to build N-way overlap CSV.
    logger.info(
        'get_shapefile_intersection supports 2 shapefiles; chaining pairwise '
        'intersections across %s.',
        ', '.join(overlap_shps),
    )
    control_dir = os.path.join(
        args.home_path, dir_params.get('control_files_dir', 'control_files')
    )
    base_shp = overlap_shps[0]
    combined_df = None
    st_col = 'ID'

    for other_shp in overlap_shps[1:]:
        get_shapefile_intersection(
            shp1=base_shp,
            shp2=other_shp,
            home_path=args.home_path,
            stationowner=args.station_owner,
            config_file=args.config,
            logger=logger,
        )
        pair_csv = os.path.join(
            control_dir, f'inventory_all_{base_shp}_{other_shp}_overlap.csv'
        )
        if not os.path.isfile(pair_csv):
            logger.error('Expected pairwise overlap CSV missing: %s', pair_csv)
            sys.exit(1)

        df_pair = pd.read_csv(pair_csv, dtype={'ID': str, 'Unnamed: 0': str})
        st_col = 'ID' if 'ID' in df_pair.columns else df_pair.columns[0]
        df_pair[st_col] = df_pair[st_col].astype(str)

        if combined_df is None:
            combined_df = df_pair
        else:
            keep_ids = set(df_pair[st_col])
            combined_df = combined_df[
                combined_df[st_col].isin(keep_ids)
            ].copy()
            # Combine boolean has_* columns conservatively across pairs
            other_indexed = df_pair.drop_duplicates(subset=[st_col]).set_index(
                st_col
            )
            for col in combined_df.columns:
                if col.startswith('has_') and col in other_indexed.columns:
                    lhs = (
                        combined_df[col]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .isin(_TRUTHY_FLAGS)
                    )
                    rhs = (
                        combined_df[st_col]
                        .map(other_indexed[col])
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .isin(_TRUTHY_FLAGS)
                    )
                    combined_df[col] = lhs & rhs

    overlap_name = f"{'_'.join(overlap_shps)}_overlap"
    target_overlap_csv = os.path.join(
        control_dir, f'inventory_all_{overlap_name}.csv'
    )
    combined_df.to_csv(target_overlap_csv, index=False)
    logger.info(
        'Wrote %d N-way overlapping stations to %s',
        len(combined_df),
        target_overlap_csv,
    )


def setup_overlap_inventories(
    overlap_shps, args, dir_params, logger, target_ofses=None
):
    """Copy overlap inventory to OFS-specific files and invalidate stale caches."""
    control_dir = os.path.join(
        args.home_path, dir_params.get('control_files_dir', 'control_files')
    )
    overlap_name = f"{'_'.join(overlap_shps)}_overlap"
    overlap_csv = os.path.join(control_dir, f'inventory_all_{overlap_name}.csv')

    if not os.path.exists(overlap_csv):
        logger.error(
            'Overlap inventory not found at %s. Cannot proceed.', overlap_csv
        )
        sys.exit(1)

    if target_ofses is None:
        target_ofses = list(dict.fromkeys(overlap_shps))

    logger.info(
        'Setting %s inventory file(s) to overlapping stations only...',
        ', '.join(target_ofses),
    )
    data_dir = dir_params.get('data_dir', 'data')
    skill_dir = dir_params.get('skill_dir', 'skill')
    stats_dir = os.path.join(
        args.home_path, data_dir, skill_dir, dir_params.get('stats_dir', 'stats')
    )
    overlap_ids = _read_inventory_ids(overlap_csv)
    forget_fn = getattr(cache_manifest, 'forget_artifact', None)

    for ofs in target_ofses:
        target_csv = os.path.join(control_dir, f'inventory_all_{ofs}.csv')
        prev_ids = _read_inventory_ids(target_csv)
        shutil.copy2(overlap_csv, target_csv)
        overlap_sig = _build_inventory_signature(ofs, args)
        cache_manifest.record_artifact(
            target_csv, overlap_sig, control_dir, logger
        )

        inv_changed = overlap_ids is not None and prev_ids != overlap_ids

        # Purge cached .ctl files if the inventory station set changed OR if an
        # existing station.ctl holds any station outside overlap_ids.
        if overlap_ids is not None:
            for short_v in ('wl', 'temp', 'salt', 'cu'):
                st_ctl = os.path.join(control_dir, f'{ofs}_{short_v}_station.ctl')
                ctl_has_foreign = False
                if not inv_changed and os.path.isfile(st_ctl) and os.path.getsize(st_ctl) > 0:
                    try:
                        _, ctl_entries = _parse_station_ctl_blocks(st_ctl)
                        ctl_has_foreign = any(
                            not _station_in_overlap(sid_c, overlap_ids)
                            for sid_c, _, _ in ctl_entries
                        )
                    except OSError:
                        ctl_has_foreign = True

                var_long = {
                    'wl': 'water_level',
                    'temp': 'water_temperature',
                    'salt': 'salinity',
                    'cu': 'currents',
                }[short_v]
                unsupported_ctl = not _ofs_supports_variable(ofs, var_long)

                if inv_changed or ctl_has_foreign or unsupported_ctl:
                    ctl_to_purge = [
                        f'{ofs}_{short_v}_station.ctl',
                        f'{ofs}_{short_v}_model.ctl',
                        f'{ofs}_{short_v}_model_station.ctl',
                    ]
                    if short_v == 'wl':
                        ctl_to_purge.append(f'{ofs}_wl_datum_report.csv')
                    for ctl_suffix in ctl_to_purge:
                        ctl_p = os.path.join(control_dir, ctl_suffix)
                        if os.path.isfile(ctl_p):
                            try:
                                os.remove(ctl_p)
                                if callable(forget_fn):
                                    forget_fn(ctl_p, control_dir, logger)
                                logger.info(
                                    'Removed non-overlap cached control file: %s',
                                    ctl_p,
                                )
                            except OSError as err:
                                logger.debug(
                                    'Could not remove stale ctl %s: %s', ctl_p, err
                                )

            # Purge stale skill_{ofs}_*.csv tables containing stations outside
            # overlap_ids so create_1dplot.combine_files_by_pattern cannot sweep
            # old full-domain rows back into skill_{ofs}_all_{filetype}.csv.
            for s_dir in (stats_dir, args.home_path):
                if not os.path.isdir(s_dir):
                    continue
                for fname in os.listdir(s_dir):
                    if not _is_ofs_skill_csv(fname, ofs):
                        continue
                    fpath = os.path.join(s_dir, fname)
                    remove_csv = inv_changed
                    if not remove_csv:
                        try:
                            df_sk = pd.read_csv(fpath, usecols=['ID'], dtype={'ID': str})
                            remove_csv = any(
                                not _station_in_overlap(sid_s, overlap_ids)
                                for sid_s in df_sk['ID'].dropna()
                            )
                        except (OSError, ValueError, pd.errors.EmptyDataError):
                            remove_csv = False
                    if remove_csv:
                        try:
                            os.remove(fpath)
                            logger.info(
                                'Removed stale non-overlap skill table: %s',
                                fpath,
                            )
                        except OSError as err:
                            logger.debug(
                                'Could not remove stale skill CSV %s: %s',
                                fpath,
                                err,
                            )
    inventory_dir = dir_params.get('inventory_dir', 'inventory')

    cache_dirs = [
        control_dir,
        os.path.join(args.home_path, data_dir, inventory_dir),
    ]
    for c_dir in cache_dirs:
        if not os.path.exists(c_dir):
            continue
        for f in os.listdir(c_dir):
            if f.endswith(('.pkl', '.parquet', '.json')) and any(
                f.startswith(ofs) for ofs in target_ofses
            ):
                cached_file = os.path.join(c_dir, f)
                try:
                    os.remove(cached_file)
                    logger.info(
                        'Deleted cached binary to force rebuild: %s',
                        cached_file,
                    )
                except OSError as err:
                    logger.debug(
                        'Could not remove cache file %s: %s', cached_file, err
                    )

    for ofs in target_ofses:
        sig = _build_inventory_signature(ofs, args)
        for c_dir in cache_dirs:
            for ext in ['.pkl', '.parquet', '.json']:
                cached_file = os.path.join(c_dir, f'{sig}{ext}')
                if os.path.exists(cached_file):
                    try:
                        os.remove(cached_file)
                        logger.info(
                            'Deleted cache signature binary: %s', cached_file
                        )
                    except OSError as err:
                        logger.debug('Could not remove %s: %s', cached_file, err)

    return overlap_csv


def main(args):
    """Run shapefile intersection, restricted assessment, and comparisons."""
    # Set up logger before fetching configs or validating models
    logger = setup_logger(args.home_path, args.config)
    models = _collect_cli_models(args, logger=logger)
    overlap_shps = _get_overlap_shps(models)

    vis_dir = os.path.join(args.home_path, 'bin', 'visualization')
    utils_dir = os.path.join(args.home_path, 'bin', 'utils')

    for dynamic_dir in [vis_dir, utils_dir]:
        if not os.path.exists(dynamic_dir):
            logger.error("CRITICAL ERROR: Could not find 'bin' directory at %s", dynamic_dir)
            sys.exit(1)
        if dynamic_dir not in sys.path:
            sys.path.insert(0, dynamic_dir)

    try:
        # pylint: disable=import-outside-toplevel
        from ofs_skill.obs_retrieval import utils
    except ImportError:
        # pylint: disable=import-outside-toplevel
        import utils

    # pylint: disable=import-outside-toplevel
    from create_1dplot import create_1dplot
    from get_shapefile_intersection import get_shapefile_intersection

    dir_params = utils.Utils(args.config).read_config_section('directories', logger)
    control_dir = os.path.join(
        args.home_path, dir_params.get('control_files_dir', 'control_files')
    )
    overlap_name = f"{'_'.join(overlap_shps)}_overlap"
    overlap_csv = os.path.join(
        control_dir, f'inventory_all_{overlap_name}.csv'
    )

    all_model_pairs = [(m['ofs'], m['filetype']) for m in models]
    intersection_computed = False

    if args.skip_1d_runs:
        if not os.path.isfile(overlap_csv) or os.path.getsize(overlap_csv) == 0:
            logger.info('=== Computing Shapefile Intersection ===')
            _run_shapefile_intersection(
                get_shapefile_intersection,
                overlap_shps,
                args,
                dir_params,
                logger,
            )
            intersection_computed = True

        runs_to_execute = []
        for ofs_name, f_type in all_model_pairs:
            missing_reason = _missing_1d_outputs_reason(
                ofs_name, f_type, overlap_csv, args, dir_params
            )
            if missing_reason is None:
                logger.info(
                    '--skip_1d_runs: Required 1D outputs already present for '
                    '%s (%s); skipping 1D pipeline.',
                    ofs_name.upper(),
                    f_type,
                )
            else:
                logger.warning(
                    '--skip_1d_runs requested, but required 1D files are missing '
                    'for %s (%s) (%s). Running 1D pipeline.',
                    ofs_name.upper(),
                    f_type,
                    missing_reason,
                )
                runs_to_execute.append((ofs_name, f_type))
    else:
        runs_to_execute = list(all_model_pairs)

    req_vars_main = _normalize_token_list(args.var_selection)
    runs_to_execute = [
        (ofs_name, f_type)
        for ofs_name, f_type in runs_to_execute
        if _supported_vars_for_ofs(ofs_name, req_vars_main)
    ]

    if not runs_to_execute and (
        not os.path.isfile(overlap_csv) or os.path.getsize(overlap_csv) == 0
    ):
        logger.info('=== Computing Shapefile Intersection ===')
        _run_shapefile_intersection(
            get_shapefile_intersection,
            overlap_shps,
            args,
            dir_params,
            logger,
        )

    if runs_to_execute:
        logger.info('=== Pre-checking Model Files ===')
        for ofs_name, f_type in runs_to_execute:
            pre_prop = model_properties.ModelProperties()
            pre_prop.ofs = ofs_name
            pre_prop.path = args.home_path
            pre_prop.start_date_full = args.start_date
            pre_prop.end_date_full = args.end_date
            pre_prop.whichcasts = args.whichcasts.split(',')
            pre_prop.ofsfiletype = f_type
            pre_prop.config_file = args.config

            logger.info('Verifying files for %s (%s)...', ofs_name.upper(), f_type)
            check_model_files(pre_prop, logger)
            logger.info(
                'Model file check was successful for %s (%s).',
                ofs_name.upper(),
                f_type,
            )

        if not intersection_computed:
            logger.info('=== Computing Shapefile Intersection ===')
            _run_shapefile_intersection(
                get_shapefile_intersection,
                overlap_shps,
                args,
                dir_params,
                logger,
            )

        logger.info('=== Applying Overlap Restrictions ===')
        target_ofses = list(dict.fromkeys([name for name, _ in runs_to_execute]))
        overlap_csv = setup_overlap_inventories(
            overlap_shps, args, dir_params, logger, target_ofses=target_ofses
        )

        # Seed donor pool from any -skip models (per-station overlap & freshness
        # are verified before cloning).
        overlap_ids_now = _read_inventory_ids(overlap_csv)
        donor_records = []
        if args.skip_1d_runs:
            executed_set = set(runs_to_execute)
            for ofs_name, f_type in all_model_pairs:
                if (ofs_name, f_type) in executed_set:
                    continue
                if not _supported_vars_for_ofs(ofs_name, req_vars_main):
                    continue
                donor_records.append(
                    {
                        'ofs': ofs_name,
                        'filetype': f_type,
                        'executed': False,
                        'vars_assessed': (),
                    }
                )

        logger.info('=== Running Assessment on Overlapping Stations ===')
        for ofs_name, f_type in runs_to_execute:
            supported_for_ofs = _supported_vars_for_ofs(ofs_name, req_vars_main)
            effective_vars = _prepare_shared_observations(
                ofs_name,
                f_type,
                donor_records,
                args,
                dir_params,
                logger,
                overlap_ids=overlap_ids_now,
            )
            if effective_vars:
                run_skill_assessment(
                    ofs_name,
                    f_type,
                    args,
                    logger,
                    create_1dplot,
                    var_selection=effective_vars,
                    overlap_csv=overlap_csv,
                    control_dir=control_dir,
                )
            else:
                logger.info(
                    'Skipping 1D Plot Assessment for %s (%s): no variables '
                    'with available overlapping observations remain.',
                    ofs_name.upper(),
                    f_type,
                )
            donor_records.append(
                {
                    'ofs': ofs_name,
                    'filetype': f_type,
                    'executed': True,
                    'vars_assessed': tuple(supported_for_ofs),
                }
            )

    logger.info('=== Generating Data Comparisons ===')
    generate_comparisons(
        models,
        overlap_csv,
        args.var_selection,
        args.whichcasts,
        args.home_path,
        args.datum,
        args.start_date,
        args.end_date,
        dir_params,
        logger,
    )

    logger.info('=== Generating Stats Comparisons ===')
    generate_stat_comparisons(
        models,
        args.var_selection,
        args.whichcasts,
        args.home_path,
        args.start_date,
        args.end_date,
        dir_params,
        logger,
        make_bar_plots=args.make_bar_plots,
        overlap_csv=overlap_csv,
        datum=args.datum,
    )

    logger.info('Program Complete!')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            'Run shapefile intersection, restricted skill assessment, and '
            'comparisons for 2 to 4 OFS models.'
        )
    )
    parser.add_argument('-o1', '--ofs1', required=True, help='First OFS to overlap')
    parser.add_argument('-o2', '--ofs2', required=True, help='Second OFS to overlap')
    parser.add_argument('-o3', '--ofs3', help='Optional third OFS to overlap')
    parser.add_argument('-o4', '--ofs4', help='Optional fourth OFS to overlap')
    parser.add_argument(
        '-p', '--home_path', required=True, help='Path to package installation'
    )
    parser.add_argument(
        '-s', '--start_date', required=True, help='Assessment start date'
    )
    parser.add_argument(
        '-e', '--end_date', required=True, help='Assessment end date'
    )
    parser.add_argument(
        '-vs',
        '--var_selection',
        default='water_level,water_temperature,salinity,currents',
        help='Variables to assess',
    )
    parser.add_argument(
        '-ws', '--whichcasts', default='nowcast', help='Whichcasts to assess'
    )
    parser.add_argument(
        '-so',
        '--station_owner',
        default='co-ops,ndbc,usgs,chs',
        help='Station providers',
    )
    parser.add_argument('-d', '--datum', default='MLLW', help='Datum')
    parser.add_argument(
        '-t1',
        '--filetype1',
        default='stations',
        help='OFS filetype for ofs1: fields or stations',
    )
    parser.add_argument(
        '-t2',
        '--filetype2',
        default='stations',
        help='OFS filetype for ofs2: fields or stations',
    )
    parser.add_argument(
        '-t3',
        '--filetype3',
        default='stations',
        help='OFS filetype for ofs3: fields or stations',
    )
    parser.add_argument(
        '-t4',
        '--filetype4',
        default='stations',
        help='OFS filetype for ofs4: fields or stations',
    )
    parser.add_argument(
        '-cb',
        '--currents_bins_csv',
        default=None,
        help='Optional path to a CSV that pins which CO-OPS ADCP bins are '
        'processed and/or overrides their depth/orientation/name '
        '(forwarded to create_1dplot as currents_bins_csv).',
    )
    parser.add_argument('-c', '--config', help='Path to config file')
    parser.add_argument(
        '-b',
        '--make_bar_plots',
        action='store_true',
        help='Also generate station-by-station grouped vertical bar plots for '
        'each statistic (off by default; combined RMSE/Bias/Central Frequency '
        'horizontal Cleveland dot plots and 1:1 scatter plots are always generated).',
    )
    parser.add_argument(
        '-skip',
        '--skip_1d_runs',
        action='store_true',
        help='Skip the 1D pipeline for each OFS whose required paired (.int) '
        'and summary stats (.csv) files are already present; runs the 1D '
        'pipeline if required files are missing.',
    )

    main(parser.parse_args())
