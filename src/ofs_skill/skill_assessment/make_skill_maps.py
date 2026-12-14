"""
Create a single master interactive skill assessment map with Variable, Cast,
and Statistic controls paired with a pinned station scorecard and embedded 1D
time-series viewer.

Each observation station is mapped on a ``carto-positron`` basemap with
markers color-coded and sized by RMSE, Central Frequency (%), or Mean Bias.
Top-toolbar controls switch ``Variable`` (Water Level, High/Low Tide Extrema,
Water Temperature, Salinity, Current Speed, Current Direction), ``Cast``
(Nowcast, Forecast, etc.), and ``Statistic`` in place with zero page reload.
Clicking a station (or choosing one from ``Jump to``) pins it in the
right-hand panel, highlights it on the map with a concentric bullseye ring,
and loads its interactive 1D HTML plot (from ``plotting_scalar`` or
``plotting_vector``) directly beside the map.

Created on Wed Sep 4 14:33:17 2024

@author: PL
"""

from __future__ import annotations

import glob
import html
import json
import math
import os
from logging import Logger
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ofs_skill.obs_retrieval.utils import resolve_asset_path
from ofs_skill.skill_assessment.nos_metrics import get_error_threshold
from ofs_skill.utils import plot_units

_PLOT_FONT = 'Open Sans'
_TEXT_PRIMARY = '#0f172a'
_TEXT_SECONDARY = '#334155'
_TEXT_MUTED = '#64748b'
_SPREAD_LINE = '#94a3b8'
_CRIMSON = '#dc2626'
_PASS_GREEN = '#10b981'
_PANEL_BORDER = '#e2e8f0'
_OUTLINE_RING = '#334155'
_PNG_EXPORT_SCALE = 2

# Maps short variable keys (name_var) to the filename token written by
# plotting_scalar.oned_scalar_plot and plotting_vector.oned_vector_plot1.
_PLOT_SAVE_NAMES = {
    'wl': 'water_level',
    'temp': 'water_temperature',
    'salt': 'salinity',
    'cu': 'currents',
}

_VAR_TO_SHORT_NAME = {
    'water_level': 'wl',
    'water_level_hw': 'wl',
    'water_level_lw': 'wl',
    'water_temperature': 'temp',
    'temperature': 'temp',
    'salinity': 'salt',
    'currents': 'cu',
    'currents_dir': 'cu',
}

# Canonical ordering and clean display labels for the Variable dropdown.
_VARIABLE_CATALOG: list[tuple[str, str]] = [
    ('water_level', 'Water Level'),
    ('water_level_hw', 'Water Level — High Tide'),
    ('water_level_lw', 'Water Level — Low Tide'),
    ('water_temperature', 'Water Temperature'),
    ('temperature', 'Water Temperature'),
    ('salinity', 'Salinity'),
    ('currents', 'Current Speed'),
    ('currents_dir', 'Current Direction'),
    ('ice_concentration', 'Ice Concentration'),
]
_VARIABLE_LABELS = dict(_VARIABLE_CATALOG)
_VARIABLE_ORDER = {key: idx for idx, (key, _) in enumerate(_VARIABLE_CATALOG)}

_CAST_DISPLAY_NAMES = {
    'nowcast': 'Nowcast',
    'forecast_b': 'Forecast',
    'forecast_a': 'Forecast (A)',
    'forecast': 'Forecast',
    'hindcast': 'Hindcast',
}


def _variable_display_label(var_key: str, logger: Logger | None = None) -> str:
    """Return a concise, human-friendly label for a skill variable token."""
    clean = str(var_key).strip().lower()
    if clean in _VARIABLE_LABELS:
        return _VARIABLE_LABELS[clean]
    label = plot_units.quantity_label(clean, logger, fallback=clean.replace('_', ' '))
    return str(label).strip().title()


def _cast_display_label(cast_key: str, prop: Any = None) -> str:
    """Return a clean user-facing label for a cast token (forecast_b -> Forecast)."""
    clean = str(cast_key).strip().lower()
    if clean == 'forecast_a':
        fhr = str(getattr(prop, 'forecast_hr', '') or '').strip().lower()
        if fhr and fhr != 'now':
            return f'Forecast ({fhr})'
    return _CAST_DISPLAY_NAMES.get(clean, clean.replace('_', ' ').title())


def _normalize_timestamp_str(val: Any) -> str | None:
    """Normalize an ISO timestamp string for run-window comparisons."""
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    if not text:
        return None
    try:
        return pd.to_datetime(text, utc=True).strftime('%Y-%m-%dT%H:%M:%SZ')
    except (ValueError, TypeError):
        return text.upper()


def _expand_requested_variables(var_list: Any) -> list[str]:
    """Expand base requested variables into ordered skill-table variable names."""
    if isinstance(var_list, str):
        raw = [v.strip().lower() for v in var_list.replace(',', ' ').split() if v.strip()]
    elif isinstance(var_list, list | tuple | set):
        raw = [str(v).strip().lower() for v in var_list if str(v).strip()]
    else:
        raw = ['water_level', 'water_temperature', 'salinity', 'currents']

    expanded: list[str] = []

    def _add(v: str) -> None:
        if v and v not in expanded:
            expanded.append(v)

    for v in raw:
        if v == 'water_level':
            _add('water_level')
            _add('water_level_hw')
            _add('water_level_lw')
        elif v == 'currents':
            _add('currents')
            _add('currents_dir')
        elif v in ('water_temperature', 'temperature'):
            _add('water_temperature')
            _add('temperature')
        else:
            _add(v)

    return sorted(expanded, key=lambda k: (_VARIABLE_ORDER.get(k, 999), k))


def _extract_requested_casts(prop: Any) -> list[str]:
    """Extract ordered lowercase cast names from ``prop.whichcasts`` or ``prop.whichcast``."""
    casts: list[str] = []
    raw_wcs = getattr(prop, 'whichcasts', None)
    if isinstance(raw_wcs, str):
        items = [w.strip().lower() for w in raw_wcs.replace(',', ' ').split() if w.strip()]
    elif isinstance(raw_wcs, list | tuple):
        items = [str(w).strip().lower() for w in raw_wcs if str(w).strip()]
    else:
        items = []

    for w in items:
        if w not in casts:
            casts.append(w)

    single_wc = str(getattr(prop, 'whichcast', '') or '').strip().lower()
    if single_wc and single_wc not in casts:
        casts.append(single_wc)

    return casts or ['nowcast']


def _scale_metric_marker_sizes(
    values: pd.Series | list[float],
    min_size: float = 10.5,
    max_size: float = 22.0,
    default_size: float = 13.0,
) -> list[float]:
    """Map non-negative metric magnitudes into marker diameters [min_size, max_size]."""
    pos_vals = sorted(
        abs(float(v))
        for v in values
        if v is not None and pd.notna(v) and math.isfinite(float(v)) and abs(float(v)) > 0.0
    )
    if not pos_vals:
        return [default_size for _ in values]

    p95_idx = min(
        len(pos_vals) - 1,
        max(0, int(math.ceil(0.95 * len(pos_vals))) - 1),
    )
    scale_max = pos_vals[p95_idx]
    if scale_max <= 0.0:
        return [default_size for _ in values]

    sizes = []
    for val in values:
        if val is None or pd.isna(val) or not math.isfinite(float(val)):
            sizes.append(default_size)
        else:
            frac = min(1.0, max(0.0, abs(float(val)) / scale_max))
            sizes.append(round(min_size + (max_size - min_size) * frac, 2))
    return sizes


def _interpolate_colorscale(
    val: float | None,
    cmin: float,
    cmax: float,
    colorscale: list[list[Any]],
    prefer_upper_on_step: bool = False,
) -> str:
    """Interpolate a hex color along a (possibly stepped) Plotly colorscale."""
    if not colorscale:
        return _SPREAD_LINE
    if val is None or pd.isna(val) or not math.isfinite(float(val)):
        return str(colorscale[0][1])

    span = float(cmax) - float(cmin)
    t = 0.0 if span <= 0.0 else max(0.0, min(1.0, (float(val) - float(cmin)) / span))

    def _hex_to_rgb(hex_c: str) -> tuple[int, int, int]:
        h = str(hex_c).lstrip('#')
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    segments = []
    for idx in range(len(colorscale) - 1):
        s0, c0 = float(colorscale[idx][0]), str(colorscale[idx][1])
        s1, c1 = float(colorscale[idx + 1][0]), str(colorscale[idx + 1][1])
        if s1 > s0:
            segments.append((s0, c0, s1, c1))

    if not segments:
        return str(colorscale[-1][1])

    matched = None
    for seg in segments:
        s0, c0, s1, c1 = seg
        if s0 <= t <= s1:
            matched = seg
            if not prefer_upper_on_step:
                break

    if matched is None:
        return segments[-1][3]

    s0, c0, s1, c1 = matched
    local = 0.0 if s1 <= s0 else (t - s0) / (s1 - s0)
    r0, g0, b0 = _hex_to_rgb(c0)
    r1, g1, b1 = _hex_to_rgb(c1)
    r = round(r0 + (r1 - r0) * local)
    g = round(g0 + (g1 - g0) * local)
    b = round(b0 + (b1 - b0) * local)
    return f'#{r:02x}{g:02x}{b:02x}'


def _candidate_cast_tokens(prop: Any, active_cast: str = '') -> list[str]:
    """Return ordered ``naming_ws`` tokens matching plotting_scalar / plotting_vector."""
    tokens: list[str] = []

    def _add(tok: str) -> None:
        if tok and tok not in tokens:
            tokens.append(tok)

    raw_wcs = getattr(prop, 'whichcasts', None)
    wc_list: list[str] = []
    if isinstance(raw_wcs, str):
        wc_list = [w.strip() for w in raw_wcs.replace(',', ' ').split() if w.strip()]
    elif isinstance(raw_wcs, list | tuple):
        wc_list = [str(w).strip() for w in raw_wcs if str(w).strip()]

    if wc_list:
        _add('_'.join(wc_list))
        _add('_'.join(w.lower() for w in wc_list))

    single_wc = str(active_cast or getattr(prop, 'whichcast', '') or '').strip()
    if single_wc:
        _add(single_wc)
        _add(single_wc.lower())

    for w in wc_list:
        _add(w)
        _add(w.lower())

    if len(wc_list) == 2:
        _add(f'{wc_list[1]}_{wc_list[0]}')
        _add(f'{wc_list[1].lower()}_{wc_list[0].lower()}')
    elif single_wc.lower() in ('nowcast', 'forecast_b'):
        _add('nowcast_forecast_b')
        _add('forecast_b_nowcast')

    return tokens


def _station_plot_urls(
    raw_station_id: str,
    prop: Any,
    variable: str,
    name_var: str,
    active_cast: str,
    visuals_dir: str,
    rel_visuals_dir: str,
) -> dict[str, list[dict[str, Any]]]:
    """Build ordered relative URL candidates for a station's 1D HTML plots."""
    ofs = str(getattr(prop, 'ofs', '')).strip().lower()
    filetype = str(getattr(prop, 'ofsfiletype', 'stations') or 'stations').strip().lower()
    save_name = _PLOT_SAVE_NAMES.get(
        name_var,
        plot_units.canonical_key(variable) or str(variable).strip().lower(),
    )
    cast_tokens = _candidate_cast_tokens(prop, active_cast=active_cast)

    def _build_entries(plot_kind: str) -> list[dict[str, Any]]:
        prefix = '' if rel_visuals_dir in ('', '.') else f'{rel_visuals_dir}/'
        file_head = f'{ofs}_{raw_station_id}_{save_name}_{plot_kind}_'
        file_tail = f'_{filetype}.html'

        existing: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        seen_fnames: set[str] = set()

        def _make_entry(fname: str, exists: bool) -> dict[str, Any]:
            return {
                'url': f'{prefix}{fname}',
                'filename': fname,
                'exists': exists,
            }

        for tok in cast_tokens:
            fname = f'{file_head}{tok}{file_tail}'
            if fname in seen_fnames:
                continue
            seen_fnames.add(fname)
            if visuals_dir and os.path.isfile(os.path.join(visuals_dir, fname)):
                existing.append(_make_entry(fname, True))
            else:
                pending.append(_make_entry(fname, False))

        if visuals_dir and os.path.isdir(visuals_dir):
            pattern = os.path.join(
                visuals_dir, f'{glob.escape(file_head)}*{glob.escape(file_tail)}'
            )
            for matched_path in sorted(glob.glob(pattern)):
                fname = os.path.basename(matched_path)
                if fname in seen_fnames:
                    continue
                seen_fnames.add(fname)
                tok = fname[len(file_head) : -len(file_tail)]
                if tok:
                    existing.append(_make_entry(fname, True))

        return existing + pending

    out: dict[str, list[dict[str, Any]]] = {
        'timeseries': _build_entries('timeseries'),
    }
    if name_var == 'cu':
        out['rose'] = _build_entries('rose')
    return out


def _fmt_num(val: Any, decimals: int = 3, suffix: str = '') -> str:
    """Format numeric values cleanly for hover cards and inspector tiles."""
    if val is None or pd.isna(val):
        return 'N/A'
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fval):
        return 'N/A'
    return f'{fval:.{decimals}f}{suffix}'


def _parse_pass_flag(raw_flag: Any, fallback: bool | None = None) -> bool | None:
    """Normalize 'pass'/'fail' or boolean indicators into True/False/None."""
    if raw_flag is None or pd.isna(raw_flag):
        return fallback
    text = str(raw_flag).strip().lower()
    if text in ('pass', 'passed', 'true', '1', 'yes'):
        return True
    if text in ('fail', 'failed', 'false', '0', 'no'):
        return False
    return fallback


def _dataframe_from_skill_output(output: dict[str, list], variable: str) -> pd.DataFrame | None:
    """Convert an in-memory ``get_skill`` output dict into the canonical map DataFrame."""
    skill_rows = output.get('skill', [])
    if not skill_rows:
        return None

    skill_cols = list(zip(*skill_rows))
    n_rows = len(output['station_id'])
    obs_depths = output.get('obs_depth', [''] * n_rows)
    is_extrema = str(variable).endswith(('_hw', '_lw'))

    df = pd.DataFrame(
        {
            'ID ': output['station_id'],
            'OFS NODE ': output['node'],
            'obs_depth': obs_depths,
            'X ': output['X'],
            'Y ': output['Y'],
            'RMSE ': skill_cols[0],
            'R ': skill_cols[1],
            'Mean bias ': skill_cols[2],
            'Mean bias percent ': skill_cols[3],
            'Mean bias, current direction ': skill_cols[4],
            'Central freq ': skill_cols[5],
            'CF pass/fail ': skill_cols[6],
            'Positive outlier freq ': skill_cols[7],
            'PO freq pass/fail ': skill_cols[8],
            'Negative outlier freq ': skill_cols[9],
            'NO freq pass/fail ': skill_cols[10],
            'Max duration PO': skill_cols[11],
            'Max duration PO pass/fail': skill_cols[12],
            'Max duration NO': skill_cols[13],
            'Max duration NO pass/fail': skill_cols[14],
            'Worst case outlier freq': skill_cols[15],
            'Worst case outlier freq pass/fail': skill_cols[16],
            'Mean bias standard dev ': skill_cols[17],
            'Target RMSE ': skill_cols[18],
        }
    )
    if is_extrema and 'n_matched_pairs' in output:
        df['n_mod_extrema'] = output.get('n_mod_extrema', [None] * n_rows)
        df['n_obs_extrema'] = output.get('n_obs_extrema', [None] * n_rows)
        df['n_matched_pairs'] = output.get('n_matched_pairs', [None] * n_rows)
    return df


def _dataframe_from_skill_csv(csv_path: str, variable: str) -> pd.DataFrame | None:
    """Read a per-variable ``skill_{ofs}_{var}_{cast}_{filetype}.csv`` into map schema."""
    raw = pd.read_csv(csv_path, dtype={'ID': str})
    if raw.empty or 'ID' not in raw.columns or 'rmse' not in raw.columns:
        return None

    is_extrema = str(variable).endswith(('_hw', '_lw'))
    slot15_col = 'timing_rmse_hours' if (is_extrema and 'timing_rmse_hours' in raw.columns) else 'worst_case_outlier_freq'
    slot16_col = (
        'timing_central_freq_pass_fail'
        if (is_extrema and 'timing_central_freq_pass_fail' in raw.columns)
        else 'worst_case_outlier_freq_pass_fail'
    )
    slot17_col = (
        'timing_central_freq'
        if (is_extrema and 'timing_central_freq' in raw.columns)
        else 'bias_standard_dev'
    )

    def _col(name: str, default: Any = '') -> Any:
        return raw[name] if name in raw.columns else [default] * len(raw)

    df = pd.DataFrame(
        {
            'ID ': raw['ID'],
            'OFS NODE ': _col('NODE', ''),
            'obs_depth': _col('obs_water_depth', ''),
            'X ': _col('X', np.nan),
            'Y ': _col('Y', np.nan),
            'RMSE ': raw['rmse'],
            'R ': _col('r', np.nan),
            'Mean bias ': _col('bias', np.nan),
            'Mean bias percent ': _col('bias_perc', np.nan),
            'Mean bias, current direction ': _col('bias_dir', np.nan),
            'Central freq ': _col('central_freq', np.nan),
            'CF pass/fail ': _col('central_freq_pass_fail', ''),
            'Positive outlier freq ': _col('pos_outlier_freq', np.nan),
            'PO freq pass/fail ': _col('pos_outlier_freq_pass_fail', ''),
            'Negative outlier freq ': _col('neg_outlier_freq', np.nan),
            'NO freq pass/fail ': _col('neg_outlier_freq_pass_fail', ''),
            'Max duration PO': _col('max_duration_pos_outlier', np.nan),
            'Max duration PO pass/fail': _col('max_duration_pos_outlier_pass_fail', ''),
            'Max duration NO': _col('max_duration_neg_outlier', np.nan),
            'Max duration NO pass/fail': _col('max_duration_neg_outlier_pass_fail', ''),
            'Worst case outlier freq': _col(slot15_col, np.nan),
            'Worst case outlier freq pass/fail': _col(slot16_col, ''),
            'Mean bias standard dev ': _col(slot17_col, np.nan),
            'Target RMSE ': _col('target_error_range', np.nan),
        }
    )
    if is_extrema and 'n_matched_pairs' in raw.columns:
        df['n_mod_extrema'] = _col('n_mod_extrema', None)
        df['n_obs_extrema'] = _col('n_obs_extrema', None)
        df['n_matched_pairs'] = _col('n_matched_pairs', None)
    if 'start_date' in raw.columns:
        df['_start_date'] = raw['start_date']
    if 'end_date' in raw.columns:
        df['_end_date'] = raw['end_date']
    return df


def _build_slice_from_dataframe(
    df_in: pd.DataFrame,
    prop: Any,
    variable: str,
    name_var: str,
    cast_key: str,
    visuals_dir: str,
    rel_visuals_dir: str,
    logger: Logger,
) -> dict[str, Any] | None:
    """Compute station payload, colorbars, sizes, and hover cards for one (variable, cast) slice."""
    if df_in is None or df_in.empty:
        return None

    is_extrema = str(variable).endswith(('_hw', '_lw'))
    rmse_as_str = df_in['RMSE '].astype(str)
    df = df_in[~rmse_as_str.str.contains('data points', na=False)].copy()
    if df.empty:
        return None

    numeric_cols = [
        'RMSE ',
        'R ',
        'Mean bias ',
        'Mean bias percent ',
        'Mean bias, current direction ',
        'Central freq ',
        'Positive outlier freq ',
        'Negative outlier freq ',
        'Max duration PO',
        'Max duration NO',
        'Worst case outlier freq',
        'Mean bias standard dev ',
        'Target RMSE ',
        'X ',
        'Y ',
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    for str_col in (
        'CF pass/fail ',
        'PO freq pass/fail ',
        'NO freq pass/fail ',
        'Max duration PO pass/fail',
        'Max duration NO pass/fail',
        'Worst case outlier freq pass/fail',
    ):
        df[str_col] = df[str_col].fillna('').astype(str)

    df = df[df['RMSE '].notna()].copy()
    if df.empty:
        return None

    df = df[
        df['X '].notna()
        & df['Y '].notna()
        & ~((df['X '] == 0) & (df['Y '] == 0))
    ].reset_index(drop=True)
    if df.empty:
        return None

    duplicates = df.duplicated(subset=['X ', 'Y '], keep=False)
    if duplicates.any():
        n_dupes = int(duplicates.sum())
        logger.info('Adding jitter to %d overlapping points (%s/%s).', n_dupes, variable, cast_key)
        jitter_amount = 0.0005
        rng = np.random.default_rng(0)
        df.loc[duplicates, 'X '] += rng.uniform(-jitter_amount, jitter_amount, size=n_dupes)
        df.loc[duplicates, 'Y '] += rng.uniform(-jitter_amount, jitter_amount, size=n_dupes)

    df['Abs mean bias '] = df['Mean bias '].abs()

    start_raw = getattr(prop, 'start_date_full', '') or ''
    end_raw = getattr(prop, 'end_date_full', '') or ''
    if '_start_date' in df.columns and df['_start_date'].dropna().any():
        start_raw = str(df['_start_date'].dropna().iloc[0])
    if '_end_date' in df.columns and df['_end_date'].dropna().any():
        end_raw = str(df['_end_date'].dropna().iloc[0])

    start_str = str(start_raw).replace('T', ' ').replace('Z', '')
    end_str = str(end_raw).replace('T', ' ').replace('Z', '')

    var_display = _variable_display_label(variable, logger)
    cast_display = _cast_display_label(cast_key, prop)
    unit_sfx = plot_units.unit_suffix(variable, logger=logger)
    unit_clean = unit_sfx.strip()

    center_lat = float(df['Y '].mean())
    center_lon = float(df['X '].mean())
    lat_diff = float(df['Y '].max() - df['Y '].min())
    lon_diff = float(df['X '].max() - df['X '].min())
    if lat_diff == 0 and lon_diff == 0:
        zoom_level = 10.0
    else:
        zoom_lon = math.log2(360 / lon_diff) if lon_diff > 0 else 15.0
        zoom_lat = math.log2(180 / lat_diff) if lat_diff > 0 else 15.0
        zoom_level = min(zoom_lon, zoom_lat) - 0.25

    filetype_raw = str(getattr(prop, 'ofsfiletype', '') or '').strip().lower()
    ft_badge = f' ({filetype_raw})' if filetype_raw else ''
    title_main = f'{prop.ofs.upper()}{ft_badge} Skill Assessment Map'

    def _make_map_title(metric_subtitle: str) -> str:
        return (
            f'<span style="font-size:17px;color:{_TEXT_PRIMARY}">'
            f'<b>{title_main}</b></span><br>'
            f'<span style="font-size:14px;color:{_TEXT_SECONDARY}">'
            f'{var_display} ({cast_display}) — {metric_subtitle}</span><br>'
            f'<span style="font-size:12px;color:{_TEXT_MUTED}">'
            f'{start_str} – {end_str} UTC</span>'
        )

    plottitle_rmse = _make_map_title(f'RMSE{unit_sfx}')
    plottitle_cf = _make_map_title('Central Frequency (%)')
    plottitle_mb = _make_map_title(f'Mean Bias{unit_sfx}')

    # RMSE scale
    threshold_key = plot_units.canonical_key(variable) or name_var
    target_error, _ = get_error_threshold(
        threshold_key, resolve_asset_path(prop.path, 'conf', 'error_ranges.csv'),
    )
    target_error = float(target_error) if target_error is not None else 0.0
    actual_max_rmse = float(df['RMSE '].max())

    if target_error > 0:
        min_rmse_extent = target_error * 2.0
        rmse_cap = target_error * 6.0
        display_max_rmse = min(max(actual_max_rmse, min_rmse_extent), rmse_cap)
        norm_target_rmse = max(0.0, min(1.0, target_error / display_max_rmse))
    else:
        display_max_rmse = max(actual_max_rmse, 1.0)
        norm_target_rmse = 0.5

    color_scale_rmse = [
        [0.0, '#5aa17f'],
        [norm_target_rmse, '#92ddc8'],
        [norm_target_rmse, '#ffcccb'],
        [1.0, '#e35336'],
    ]

    tick_values_rmse = [0, target_error, display_max_rmse]
    if actual_max_rmse > display_max_rmse:
        tick_labels_rmse = [
            '0',
            f'Target ({target_error})',
            f'Max ({display_max_rmse:.2f}+)',
        ]
    elif actual_max_rmse <= target_error:
        tick_labels_rmse = [
            '0',
            f'Target ({target_error})',
            f'Scale Limit ({display_max_rmse:.2f})',
        ]
    else:
        tick_labels_rmse = [
            '0',
            f'Target ({target_error})',
            f'Max ({display_max_rmse:.2f})',
        ]

    # Central Frequency scale
    target_cf = 90.0
    cf_upper_bound = 100.0
    actual_max_cf = float(df['Central freq '].max())
    display_max_cf = max(actual_max_cf, cf_upper_bound)
    norm_target_cf = 1.0 if display_max_cf == 0 else target_cf / display_max_cf

    color_scale_cf = [
        [0.0, '#e35336'],
        [norm_target_cf, '#ffcccb'],
        [norm_target_cf, '#92ddc8'],
        [1.0, '#5aa17f'],
    ]

    tick_values_cf = [0, target_cf, display_max_cf]
    if actual_max_cf < target_cf:
        tick_labels_cf = [
            '0',
            f'Target ({int(target_cf)} %)',
            f'Scale Limit ({int(display_max_cf)} %)',
        ]
    else:
        tick_labels_cf = [
            '0',
            f'Target ({int(target_cf)} %)',
            f'Max ({int(display_max_cf)} %)',
        ]

    # Mean Bias scale
    mb_cap = (
        target_error * 3.0
        if target_error > 0
        else max(float(df['Abs mean bias '].max()), 1.0)
    )
    actual_max_mb = float(df['Mean bias '].max())
    actual_min_mb = float(df['Mean bias '].min())

    color_scale_mb = [
        [0.0, '#08519c'],
        [1 / 3, '#3182bd'],
        [1 / 3, '#6baed6'],
        [0.5, '#ffffff'],
        [2 / 3, '#ffe066'],
        [2 / 3, '#ffb300'],
        [1.0, '#cc7a00'],
    ]

    label_min_mb = (
        f'Min ({-mb_cap:.2f}-)'
        if actual_min_mb < -mb_cap
        else f'Min ({-mb_cap:.2f})'
    )
    label_max_mb = (
        f'Max ({mb_cap:.2f}+)'
        if actual_max_mb > mb_cap
        else f'Max ({mb_cap:.2f})'
    )
    tick_values_mb = [-mb_cap, -target_error, 0, target_error, mb_cap]
    tick_labels_mb = [
        label_min_mb,
        f'-Target ({-target_error})',
        '0',
        f'+Target ({target_error})',
        label_max_mb,
    ]

    sizes_rmse = _scale_metric_marker_sizes(df['RMSE '])
    sizes_cf = _scale_metric_marker_sizes(df['Central freq '])
    sizes_mb = _scale_metric_marker_sizes(df['Abs mean bias '])

    cols_rmse = [
        'RMSE ', 'Target RMSE ', 'Mean bias ', 'Central freq ',
        'CF pass/fail ', 'R ', 'Positive outlier freq ',
        'PO freq pass/fail ', 'Negative outlier freq ', 'NO freq pass/fail ',
    ]
    cols_cf = [
        'Central freq ', 'CF pass/fail ', 'RMSE ', 'Target RMSE ',
        'Mean bias ', 'R ', 'Positive outlier freq ',
        'PO freq pass/fail ', 'Negative outlier freq ', 'NO freq pass/fail ',
    ]
    cols_mb = [
        'Mean bias ', 'RMSE ', 'Target RMSE ', 'Central freq ',
        'CF pass/fail ', 'R ', 'Positive outlier freq ',
        'PO freq pass/fail ', 'Negative outlier freq ', 'NO freq pass/fail ',
    ]

    hover_units = {
        'RMSE ': unit_sfx,
        'Target RMSE ': unit_sfx,
        'Mean bias ': unit_sfx,
        'Central freq ': ' (%)',
        'Positive outlier freq ': ' (%)',
        'Negative outlier freq ': ' (%)',
    }
    pct_cols = {'Central freq ', 'Positive outlier freq ', 'Negative outlier freq '}
    str_cols = {'CF pass/fail ', 'PO freq pass/fail ', 'NO freq pass/fail '}

    def _build_station_hover(row_s: pd.Series, label_str: str, cols: list[str]) -> str:
        lines = [f'<b>Station {label_str}</b>', '']
        for col in cols:
            lbl = col.strip() + hover_units.get(col, '')
            raw_v = row_s[col]
            if col in str_cols:
                val_txt = str(raw_v).strip() or 'N/A'
            elif col in pct_cols:
                val_txt = _fmt_num(raw_v, 2)
            else:
                val_txt = _fmt_num(raw_v, 3)
            lines.append(f'<b>{lbl}:</b> {val_txt}')
        return '<br>'.join(lines)

    stations_payload: dict[str, Any] = {}
    station_order: list[str] = []
    custom_rmse = []
    custom_cf = []
    custom_mb = []

    id_counts = df['ID '].astype(str).value_counts()
    n_rmse_pass = 0
    n_cf_pass = 0
    n_mb_pass = 0

    for idx, row_s in df.iterrows():
        raw_id = str(row_s['ID ']).strip()
        obs_d_raw = row_s.get('obs_depth', '')
        obs_d_str = ''
        if pd.notna(obs_d_raw) and str(obs_d_raw).strip() not in ('', 'nan', 'None'):
            try:
                obs_d_str = f'{float(obs_d_raw):.1f}'
            except (TypeError, ValueError):
                obs_d_str = str(obs_d_raw).strip()

        if (name_var == 'cu' or id_counts.get(raw_id, 1) > 1) and obs_d_str:
            disp_label = f'{raw_id}@{obs_d_str}m'
        else:
            disp_label = raw_id

        st_key = disp_label
        if st_key in stations_payload:
            st_key = f'{disp_label} ({idx + 1})'
        station_order.append(st_key)

        rmse_val = float(row_s['RMSE '])
        cf_val = float(row_s['Central freq ']) if pd.notna(row_s['Central freq ']) else None
        mb_val = float(row_s['Mean bias ']) if pd.notna(row_s['Mean bias ']) else None
        tgt_val = (
            float(row_s['Target RMSE '])
            if pd.notna(row_s['Target RMSE ']) and float(row_s['Target RMSE ']) > 0
            else target_error
        )

        rmse_ok = (tgt_val <= 0) or (rmse_val <= tgt_val)
        cf_ok = _parse_pass_flag(
            row_s['CF pass/fail '],
            fallback=(cf_val >= 90.0 if cf_val is not None else None),
        )
        mb_ok = (
            ((tgt_val <= 0) or (abs(mb_val) <= tgt_val))
            if mb_val is not None
            else None
        )

        if rmse_ok:
            n_rmse_pass += 1
        if cf_ok:
            n_cf_pass += 1
        if mb_ok:
            n_mb_pass += 1

        h_rmse = _build_station_hover(row_s, disp_label, cols_rmse)
        h_cf = _build_station_hover(row_s, disp_label, cols_cf)
        h_mb = _build_station_hover(row_s, disp_label, cols_mb)

        custom_rmse.append([st_key, h_rmse])
        custom_cf.append([st_key, h_cf])
        custom_mb.append([st_key, h_mb])

        c_rmse = _interpolate_colorscale(
            rmse_val, 0.0, display_max_rmse, color_scale_rmse, prefer_upper_on_step=False
        )
        c_cf = _interpolate_colorscale(
            cf_val, 0.0, display_max_cf, color_scale_cf, prefer_upper_on_step=True
        )
        c_mb = _interpolate_colorscale(
            mb_val, -mb_cap, mb_cap, color_scale_mb, prefer_upper_on_step=False
        )

        unit_sp = f' {unit_clean}' if unit_clean else ''
        po_pf = str(row_s['PO freq pass/fail ']).strip()
        no_pf = str(row_s['NO freq pass/fail ']).strip()
        po_txt = _fmt_num(row_s['Positive outlier freq '], 1, '%') + (
            f' ({po_pf})' if po_pf else ''
        )
        no_txt = _fmt_num(row_s['Negative outlier freq '], 1, '%') + (
            f' ({no_pf})' if no_pf else ''
        )

        matched_txt = ''
        if is_extrema and 'n_matched_pairs' in df.columns:
            n_mp = row_s.get('n_matched_pairs')
            n_ob = row_s.get('n_obs_extrema')
            if pd.notna(n_mp) and pd.notna(n_ob):
                matched_txt = f'{int(n_mp)} / {int(n_ob)} obs'

        stations_payload[st_key] = {
            'id': raw_id,
            'label': disp_label,
            'lon': round(float(row_s['X ']), 5),
            'lat': round(float(row_s['Y ']), 5),
            'obs_depth': obs_d_str,
            'rmse_txt': _fmt_num(rmse_val, 3, unit_sp),
            'rmse_pass': rmse_ok,
            'cf_txt': _fmt_num(cf_val, 1, '%'),
            'cf_pass': cf_ok,
            'cf_pf_str': str(row_s['CF pass/fail ']).strip() or ('pass' if cf_ok else 'fail'),
            'mb_txt': _fmt_num(mb_val, 3, unit_sp),
            'mb_pass': mb_ok,
            'target_txt': _fmt_num(tgt_val, 2, unit_sp),
            'r_txt': _fmt_num(row_s['R '], 3),
            'po_txt': po_txt,
            'no_txt': no_txt,
            'slot15_txt': (
                _fmt_num(row_s['Worst case outlier freq'], 2, ' h')
                if is_extrema
                else _fmt_num(row_s['Worst case outlier freq'], 1, '%')
            ),
            'slot17_txt': _fmt_num(row_s['Mean bias standard dev '], 1, '%')
            if is_extrema
            else '',
            'matched_txt': matched_txt,
            'plots': _station_plot_urls(
                raw_id, prop, variable, name_var, cast_key, visuals_dir, rel_visuals_dir
            ),
            'views': {
                'rmse': {'size': sizes_rmse[idx], 'color': c_rmse, 'hover_html': h_rmse},
                'cf': {'size': sizes_cf[idx], 'color': c_cf, 'hover_html': h_cf},
                'mb': {'size': sizes_mb[idx], 'color': c_mb, 'hover_html': h_mb},
            },
        }

    worst_rmse_idx = int(df['RMSE '].idxmax())
    default_station = station_order[worst_rmse_idx]

    raw_wcs = _candidate_cast_tokens(prop, active_cast=cast_key)
    n_casts_est = max(1, len(raw_wcs[0].split('_')) if raw_wcs else 1)
    rose_rows = 1 if n_casts_est <= 1 else (2 if n_casts_est <= 5 else 3)
    rose_cols = math.ceil((n_casts_est + 1) / rose_rows)

    lons = [round(float(v), 5) for v in df['X '].tolist()]
    lats = [round(float(v), 5) for v in df['Y '].tolist()]

    return {
        'lons': lons,
        'lats': lats,
        'center_lat': round(center_lat, 5),
        'center_lon': round(center_lon, 5),
        'zoom': round(float(zoom_level), 3),
        'stations': stations_payload,
        'station_order': station_order,
        'default_station': default_station,
        'is_extrema': is_extrema,
        'ts_native_width': 920 if name_var == 'cu' else 965,
        'ts_native_height': 715,
        'rose_native_width': rose_cols * 500 + 20,
        'rose_native_height': int(round(rose_rows * 0.9 * 600)) + 20,
        'domain_summary': {
            'n_stations': len(station_order),
            'rmse_pass': n_rmse_pass,
            'cf_pass': n_cf_pass,
            'mb_pass': n_mb_pass,
        },
        'metrics': {
            'rmse': {
                'vals': [round(float(v), 5) for v in df['RMSE '].tolist()],
                'sizes': sizes_rmse,
                'halo_sizes': [round(s + 3.0, 2) for s in sizes_rmse],
                'customdata': custom_rmse,
                'cmin': 0.0,
                'cmax': float(display_max_rmse),
                'colorscale': color_scale_rmse,
                'tickvals': [float(v) for v in tick_values_rmse],
                'ticktext': tick_labels_rmse,
                'cb_title': f'<b>RMSE{unit_sfx}</b>',
                'map_title': plottitle_rmse,
            },
            'cf': {
                'vals': [
                    round(float(v), 4) if pd.notna(v) else 0.0
                    for v in df['Central freq '].tolist()
                ],
                'sizes': sizes_cf,
                'halo_sizes': [round(s + 3.0, 2) for s in sizes_cf],
                'customdata': custom_cf,
                'cmin': 0.0,
                'cmax': float(display_max_cf),
                'colorscale': color_scale_cf,
                'tickvals': [float(v) for v in tick_values_cf],
                'ticktext': tick_labels_cf,
                'cb_title': '<b>Central frequency (%)</b>',
                'map_title': plottitle_cf,
            },
            'mb': {
                'vals': [
                    round(float(v), 5) if pd.notna(v) else 0.0
                    for v in df['Mean bias '].tolist()
                ],
                'sizes': sizes_mb,
                'halo_sizes': [round(s + 3.0, 2) for s in sizes_mb],
                'customdata': custom_mb,
                'cmin': float(-mb_cap),
                'cmax': float(mb_cap),
                'colorscale': color_scale_mb,
                'tickvals': [float(v) for v in tick_values_mb],
                'ticktext': tick_labels_mb,
                'cb_title': f'<b>Mean bias{unit_sfx}</b>',
                'map_title': plottitle_mb,
            },
        },
    }


def _assemble_initial_figure(
    init_slice: dict[str, Any],
    map_height: int,
) -> tuple[go.Figure, list[int]]:
    """Build the 6-trace Plotly figure initialized to ``init_slice['metrics']['rmse']``."""
    m_rmse = init_slice['metrics']['rmse']
    fig = go.Figure()

    # Trace 0: Dark slate halo ring behind every station marker
    fig.add_trace(
        go.Scattermap(
            lon=init_slice['lons'],
            lat=init_slice['lats'],
            mode='markers',
            hoverinfo='skip',
            showlegend=False,
            visible=True,
            marker=dict(
                size=m_rmse['halo_sizes'],
                color=_OUTLINE_RING,
                opacity=0.88,
            ),
        )
    )

    # Trace 1: Metric-colored station markers bound to layout.coloraxis
    fig.add_trace(
        go.Scattermap(
            lon=init_slice['lons'],
            lat=init_slice['lats'],
            mode='markers',
            customdata=m_rmse['customdata'],
            hovertemplate='%{customdata[1]}<extra></extra>',
            showlegend=False,
            visible=True,
            marker=dict(
                size=m_rmse['sizes'],
                color=m_rmse['vals'],
                coloraxis='coloraxis',
                opacity=0.95,
            ),
        )
    )

    # Traces 2..5: Top-layer concentric selection bullseye ring for the pinned station
    def_key = init_slice['default_station']
    def_st = init_slice['stations'][def_key]
    def_view = def_st['views']['rmse']
    def_sz = float(def_view['size'])

    selection_traces: list[int] = []
    next_idx = len(fig.data)
    for ring_offset, sel_color, sel_opacity in (
        (28.0, 'rgba(15, 23, 42, 0.20)', 1.0),
        (13.0, _TEXT_PRIMARY, 0.96),
        (5.0, '#ffffff', 1.0),
    ):
        fig.add_trace(
            go.Scattermap(
                lon=[def_st['lon']],
                lat=[def_st['lat']],
                mode='markers',
                showlegend=False,
                hoverinfo='skip',
                visible=True,
                marker=dict(
                    size=[round(def_sz + ring_offset, 2)],
                    color=sel_color,
                    opacity=sel_opacity,
                ),
            )
        )
        selection_traces.append(next_idx)
        next_idx += 1

    fig.add_trace(
        go.Scattermap(
            lon=[def_st['lon']],
            lat=[def_st['lat']],
            mode='markers',
            customdata=[[def_key, def_view['hover_html']]],
            hovertemplate='%{customdata[1]}<extra></extra>',
            showlegend=False,
            visible=True,
            marker=dict(
                size=[def_sz],
                color=def_view['color'],
                opacity=1.0,
            ),
        )
    )
    selection_traces.append(next_idx)

    fig.update_traces(cluster=dict(enabled=False))

    fig.update_layout(
        map_style='carto-positron',
        map=dict(
            zoom=init_slice['zoom'],
            center=dict(lat=init_slice['center_lat'], lon=init_slice['center_lon']),
        ),
        autosize=True,
        height=map_height,
        margin=dict(t=88, b=10, l=8, r=12),
        paper_bgcolor='white',
        font=dict(family=_PLOT_FONT, color=_TEXT_SECONDARY),
        hoverlabel=dict(
            bgcolor='white',
            bordercolor=_PANEL_BORDER,
            font=dict(family=_PLOT_FONT, size=12.5, color=_TEXT_PRIMARY),
        ),
        title=dict(
            text=m_rmse['map_title'],
            font=dict(color=_TEXT_PRIMARY, size=17, family=_PLOT_FONT),
            y=0.97,
            yref='container',
            x=0.01,
            xref='paper',
            xanchor='left',
            yanchor='top',
        ),
        coloraxis=dict(
            colorscale=m_rmse['colorscale'],
            cmin=m_rmse['cmin'],
            cmax=m_rmse['cmax'],
            colorbar=dict(
                title=dict(
                    text=m_rmse['cb_title'],
                    font=dict(color=_TEXT_PRIMARY, size=12, family=_PLOT_FONT),
                ),
                tickvals=m_rmse['tickvals'],
                ticktext=m_rmse['ticktext'],
                thickness=16,
                len=0.66,
                y=0.5,
                x=1.01,
                outlinewidth=0,
                bgcolor='rgba(255, 255, 255, 0.88)',
                tickfont=dict(color=_TEXT_SECONDARY, size=11, family=_PLOT_FONT),
            ),
        ),
    )
    return fig, selection_traces


def _write_master_skill_map_html(
    fig: go.Figure,
    filepath: str,
    savename: str,
    map_height: int,
    map_width: int,
    payload: dict[str, Any],
    page_title: str,
) -> None:
    """Write self-contained HTML for the unified multi-variable, multi-cast skill map."""
    map_div_id = 'ofs-skill-map'
    fig_config = {
        'responsive': True,
        'scrollZoom': True,
        'toImageButtonOptions': {
            'format': 'png',
            'filename': os.path.splitext(savename)[0],
            'height': map_height,
            'width': map_width,
            'scale': _PNG_EXPORT_SCALE,
        },
    }
    plot_html = fig.to_html(
        full_html=False,
        include_plotlyjs=True,
        div_id=map_div_id,
        config=fig_config,
    )

    payload_json = json.dumps(payload, allow_nan=False).replace('</', r'<\/')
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
      max-width: 1580px;
      width: 100%;
      margin: 0 auto;
      display: grid;
      grid-template-columns: minmax(0, 1.06fr) minmax(440px, 0.94fr);
      gap: 16px;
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
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      background: #ffffff;
    }}
    .map-plot-wrap > div {{
      width: 100% !important;
      max-width: 100% !important;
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
    .toolbar-left {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 12px;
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
      font-size: 11px;
    }}
    .var-select {{
      font-family: inherit;
      font-size: 12px;
      font-weight: 600;
      color: {_TEXT_PRIMARY};
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 7px;
      padding: 5px 10px;
      cursor: pointer;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }}
    .var-select:hover {{
      border-color: #94a3b8;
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
      font-size: 12px;
      font-weight: 600;
      padding: 5px 10px;
      border-radius: 5px;
      cursor: pointer;
      transition: background 0.14s ease, color 0.14s ease, box-shadow 0.14s ease;
      white-space: nowrap;
    }}
    .seg-btn:hover:not(:disabled) {{
      color: {_TEXT_PRIMARY};
    }}
    .seg-btn.active {{
      background: #ffffff;
      color: {_TEXT_PRIMARY};
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
    }}
    .seg-btn:disabled {{
      opacity: 0.45;
      cursor: not-allowed;
    }}
    .summary-pill {{
      font-size: 11.5px;
      color: {_TEXT_SECONDARY};
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 999px;
      padding: 4px 10px;
      white-space: nowrap;
    }}
    .summary-pill b {{
      color: {_TEXT_PRIMARY};
    }}
    .inspector-pane {{
      min-width: 0;
      width: 100%;
      background: #f8fafc;
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      padding: 14px 15px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .insp-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px 12px;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 9px;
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
    .metrics-hdr {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 11px;
      color: {_TEXT_MUTED};
      margin-bottom: -4px;
    }}
    .metrics-hdr-title {{
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: {_TEXT_MUTED};
    }}
    .pf-legend {{
      display: inline-flex;
      align-items: center;
      gap: 10px;
    }}
    .pf-legend-item {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
    }}
    .metric-tile {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      padding: 7px 9px;
      transition: border-color 0.14s ease, box-shadow 0.14s ease;
    }}
    .metric-tile.active {{
      border-color: #0072b2;
      background: #f8fbff;
      box-shadow: 0 1px 4px rgba(0, 114, 178, 0.12);
    }}
    .metric-lbl {{
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: {_TEXT_MUTED};
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 4px;
    }}
    .metric-val {{
      font-size: 15px;
      font-weight: 700;
      color: {_TEXT_PRIMARY};
      margin-top: 2px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .metric-sub {{
      font-size: 10.5px;
      color: {_TEXT_MUTED};
      margin-top: 1px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .secondary-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 5px 14px;
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 7px;
      padding: 6px 10px;
      font-size: 11.5px;
      color: {_TEXT_SECONDARY};
    }}
    .secondary-strip b {{
      color: {_TEXT_PRIMARY};
    }}
    .pf-dot {{
      display: inline-block;
      width: 7px;
      height: 7px;
      border-radius: 50%;
      vertical-align: middle;
      flex-shrink: 0;
    }}
    .pf-pass {{ background: {_PASS_GREEN}; }}
    .pf-fail {{ background: {_CRIMSON}; }}
    .ts-backdrop {{
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(15, 23, 42, 0.45);
      z-index: 9990;
    }}
    .ts-backdrop.open {{
      display: block;
    }}
    .ts-viewer-card {{
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 9px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
    }}
    .ts-viewer-card.expanded {{
      position: fixed;
      top: 20px;
      left: 50%;
      transform: translateX(-50%);
      width: min(1040px, calc(100vw - 32px));
      max-height: calc(100vh - 40px);
      z-index: 9999;
      box-shadow: 0 20px 45px rgba(15, 23, 42, 0.28);
    }}
    .ts-hdr {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 6px 10px;
      padding: 7px 10px;
      background: #f1f5f9;
      border-bottom: 1px solid #e2e8f0;
    }}
    .ts-hdr-left {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .ts-hdr-title {{
      font-size: 12px;
      font-weight: 700;
      color: {_TEXT_PRIMARY};
    }}
    .ts-hdr-actions {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .mini-btn {{
      font-family: inherit;
      font-size: 11px;
      font-weight: 600;
      color: {_TEXT_SECONDARY};
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 5px;
      padding: 3px 8px;
      cursor: pointer;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      white-space: nowrap;
    }}
    .mini-btn:hover {{
      color: {_TEXT_PRIMARY};
      border-color: #94a3b8;
      background: #f8fafc;
    }}
    .ts-body {{
      position: relative;
      width: 100%;
      background: #ffffff;
    }}
    .ts-placeholder {{
      padding: 26px 18px;
      text-align: center;
      color: {_TEXT_MUTED};
      font-size: 12.5px;
      line-height: 1.5;
      display: none;
      flex-direction: column;
      align-items: center;
      gap: 8px;
      min-height: 175px;
      justify-content: center;
    }}
    .ts-placeholder.visible {{
      display: flex;
    }}
    .ts-frame-wrap {{
      display: none;
      width: 100%;
      overflow: hidden;
      position: relative;
      background: #ffffff;
    }}
    .ts-frame-wrap.visible {{
      display: block;
    }}
    .ts-iframe {{
      border: none;
      display: block;
      transform-origin: top left;
      background: #ffffff;
    }}
    @media (max-width: 1040px) {{
      .dashboard-wrap {{ grid-template-columns: minmax(0, 1fr); }}
      .inspector-pane {{ width: 100%; }}
    }}
  </style>
</head>
<body>
  <div class="ts-backdrop" id="ts-backdrop"></div>
  <div class="dashboard-wrap">
    <div class="map-pane">
      <div class="map-toolbar">
        <div class="toolbar-left">
          <div class="ctrl-group" id="var-ctrl-group">
            <label class="ctrl-label" for="var-select">Variable</label>
            <select class="var-select" id="var-select"></select>
          </div>
          <div class="ctrl-group" id="cast-ctrl-group">
            <span class="ctrl-label">Cast</span>
            <div class="seg-bar" id="cast-seg-bar"></div>
          </div>
          <div class="ctrl-group">
            <span class="ctrl-label">Statistic</span>
            <div class="seg-bar" id="stat-seg-bar">
              <button type="button" class="seg-btn active" data-stat="rmse">RMSE</button>
              <button type="button" class="seg-btn" data-stat="cf">Central Frequency</button>
              <button type="button" class="seg-btn" data-stat="mb">Mean Bias</button>
            </div>
          </div>
        </div>
        <div class="summary-pill" id="domain-summary-pill"></div>
      </div>
      <div class="map-plot-wrap" id="map-plot-wrap">
        {plot_html}
      </div>
    </div>

    <aside class="inspector-pane" id="station-inspector">
      <div class="insp-top">
        <div>
          <div class="insp-station" id="insp-station-name">—</div>
          <div class="insp-coords" id="insp-coords"></div>
        </div>
      </div>

      <div class="insp-select-row">
        <label for="insp-station-select"><b>Jump to:</b></label>
        <select id="insp-station-select"></select>
      </div>

      <div class="metrics-hdr">
        <span class="metrics-hdr-title">Skill Summary</span>
        <span class="pf-legend">
          <span class="pf-legend-item"><span class="pf-dot pf-pass"></span>Meets target</span>
          <span class="pf-legend-item"><span class="pf-dot pf-fail"></span>Exceeds target</span>
        </span>
      </div>
      <div class="metric-grid" id="insp-metric-grid"></div>
      <div class="secondary-strip" id="insp-secondary-strip"></div>

      <div class="ts-viewer-card" id="ts-viewer-card">
        <div class="ts-hdr">
          <div class="ts-hdr-left">
            <span class="ts-hdr-title" id="ts-hdr-title">Time Series</span>
            <div class="seg-bar" id="plot-kind-bar" style="display:none">
              <button type="button" class="seg-btn active" data-kind="timeseries" style="padding:3px 8px;font-size:11px">Time Series</button>
              <button type="button" class="seg-btn" data-kind="rose" style="padding:3px 8px;font-size:11px">Current Rose</button>
            </div>
          </div>
          <div class="ts-hdr-actions">
            <button type="button" class="mini-btn" id="ts-expand-btn" style="display:none" title="Expand plot to native resolution">&#x2922; Expand</button>
            <a class="mini-btn" id="ts-open-link" href="#" target="_blank" rel="noopener" style="display:none" title="Open standalone plot in a new tab">Open &#x2197;</a>
          </div>
        </div>
        <div class="ts-body">
          <div class="ts-placeholder" id="ts-placeholder">
            <div id="ts-placeholder-msg"></div>
          </div>
          <div class="ts-frame-wrap" id="ts-frame-wrap">
            <iframe class="ts-iframe" id="ts-iframe" title="Station 1D time series plot"></iframe>
          </div>
        </div>
      </div>
    </aside>
  </div>

  <script>
  (function() {{
    const DATA = {payload_json};
    const gd = document.getElementById('{map_div_id}');
    const varSelectEl = document.getElementById('var-select');
    const castSegBar = document.getElementById('cast-seg-bar');
    const statSegBar = document.getElementById('stat-seg-bar');
    const summaryPill = document.getElementById('domain-summary-pill');
    const stationNameEl = document.getElementById('insp-station-name');
    const coordsEl = document.getElementById('insp-coords');
    const selectEl = document.getElementById('insp-station-select');
    const metricGridEl = document.getElementById('insp-metric-grid');
    const secondaryStripEl = document.getElementById('insp-secondary-strip');

    const viewerCard = document.getElementById('ts-viewer-card');
    const backdropEl = document.getElementById('ts-backdrop');
    const hdrTitleEl = document.getElementById('ts-hdr-title');
    const plotKindBar = document.getElementById('plot-kind-bar');
    const expandBtn = document.getElementById('ts-expand-btn');
    const openLink = document.getElementById('ts-open-link');
    const placeholderEl = document.getElementById('ts-placeholder');
    const placeholderMsgEl = document.getElementById('ts-placeholder-msg');
    const frameWrapEl = document.getElementById('ts-frame-wrap');
    const iframeEl = document.getElementById('ts-iframe');

    let activeVar = DATA.initial_var;
    let activeCast = DATA.initial_cast;
    let activeStat = 'rmse';
    let selectedStation = DATA.slices[activeVar][activeCast].default_station;
    let activePlotKind = 'timeseries';
    let loadedUrl = '';
    let isExpanded = false;
    let probeToken = 0;

    function esc(s) {{
      return String(s).replace(/[&<>"']/g, function(ch) {{
        return {{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[ch];
      }});
    }}

    function pfDot(flag) {{
      if (flag === null || flag === undefined) return '';
      return '<span class="pf-dot ' + (flag ? 'pf-pass' : 'pf-fail') + '" title="' + (flag ? 'Meets target' : 'Exceeds target') + '"></span>';
    }}

    function currentSlice() {{
      const byVar = DATA.slices[activeVar] || {{}};
      return byVar[activeCast] || null;
    }}

    function buildVariableDropdown() {{
      varSelectEl.innerHTML = '';
      DATA.variables.forEach(function(v) {{
        const opt = document.createElement('option');
        opt.value = v.key;
        opt.textContent = v.label;
        if (v.key === activeVar) opt.selected = true;
        varSelectEl.appendChild(opt);
      }});
      varSelectEl.disabled = DATA.variables.length <= 1;
      varSelectEl.style.cursor = DATA.variables.length <= 1 ? 'default' : 'pointer';
    }}

    function buildCastButtons() {{
      castSegBar.innerHTML = '';
      DATA.casts.forEach(function(c) {{
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'seg-btn' + (c.key === activeCast ? ' active' : '');
        btn.dataset.cast = c.key;
        btn.textContent = c.label;
        btn.addEventListener('click', function() {{
          if (btn.disabled || c.key === activeCast) return;
          switchSlice(activeVar, c.key);
        }});
        castSegBar.appendChild(btn);
      }});
      syncToolbarStates();
    }}

    function syncToolbarStates() {{
      varSelectEl.value = activeVar;
      const availForVar = DATA.slices[activeVar] || {{}};
      castSegBar.querySelectorAll('.seg-btn').forEach(function(btn) {{
        const ck = btn.dataset.cast;
        const hasCast = !!availForVar[ck];
        btn.disabled = !hasCast;
        btn.title = hasCast ? '' : 'No data available for this cast';
        btn.classList.toggle('active', ck === activeCast && hasCast);
      }});
      statSegBar.querySelectorAll('.seg-btn').forEach(function(btn) {{
        btn.classList.toggle('active', btn.dataset.stat === activeStat);
      }});
    }}

    function renderDomainSummary() {{
      const sl = currentSlice();
      if (!sl || !sl.domain_summary) return;
      const s = sl.domain_summary;
      if (activeStat === 'rmse') {{
        summaryPill.innerHTML = '<b>' + s.n_stations + '</b> stations &middot; RMSE &le; target: <b>' + s.rmse_pass + '/' + s.n_stations + '</b>';
      }} else if (activeStat === 'cf') {{
        summaryPill.innerHTML = '<b>' + s.n_stations + '</b> stations &middot; CF &ge; 90%: <b>' + s.cf_pass + '/' + s.n_stations + '</b>';
      }} else {{
        summaryPill.innerHTML = '<b>' + s.n_stations + '</b> stations &middot; |Bias| &le; target: <b>' + s.mb_pass + '/' + s.n_stations + '</b>';
      }}
    }}

    function populateStationSelector() {{
      const sl = currentSlice();
      selectEl.innerHTML = '';
      if (!sl) return;
      sl.station_order.forEach(function(stKey) {{
        const opt = document.createElement('option');
        opt.value = stKey;
        opt.textContent = sl.stations[stKey].label;
        selectEl.appendChild(opt);
      }});
      if (selectedStation && sl.stations[selectedStation]) {{
        selectEl.value = selectedStation;
      }}
    }}

    function updateSelectionMarker() {{
      const sl = currentSlice();
      const selTraces = DATA.selection_traces;
      if (!gd || typeof Plotly === 'undefined' || !selTraces || selTraces.length !== 4) {{
        return;
      }}
      if (!sl || !selectedStation || !sl.stations[selectedStation]) {{
        Plotly.restyle(gd, {{
          lon: [[], [], [], []],
          lat: [[], [], [], []],
          visible: [false, false, false, false]
        }}, selTraces);
        return;
      }}

      const st = sl.stations[selectedStation];
      const vInfo = st.views[activeStat];
      const dotSize = (vInfo && vInfo.size) ? Number(vInfo.size) : 14.0;
      const dotColor = (vInfo && vInfo.color) ? vInfo.color : '#0072b2';
      const hoverHtml = (vInfo && vInfo.hover_html) ? vInfo.hover_html : ('<b>' + esc(st.label) + '</b>');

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
        customdata: [[[selectedStation, hoverHtml]]],
        visible: [true]
      }}, [selTraces[3]]);
    }}

    function updateMapPlot() {{
      const sl = currentSlice();
      if (!sl || !gd || typeof Plotly === 'undefined') return;
      const m = sl.metrics[activeStat];

      Plotly.restyle(gd, {{
        lon: [sl.lons],
        lat: [sl.lats],
        'marker.size': [m.halo_sizes]
      }}, [0]);

      Plotly.restyle(gd, {{
        lon: [sl.lons],
        lat: [sl.lats],
        'marker.size': [m.sizes],
        'marker.color': [m.vals],
        customdata: [m.customdata]
      }}, [1]);

      Plotly.relayout(gd, {{
        'title.text': m.map_title,
        'coloraxis.colorscale': m.colorscale,
        'coloraxis.cmin': m.cmin,
        'coloraxis.cmax': m.cmax,
        'coloraxis.colorbar.title.text': m.cb_title,
        'coloraxis.colorbar.tickvals': m.tickvals,
        'coloraxis.colorbar.ticktext': m.ticktext
      }});
    }}

    function switchSlice(nextVar, nextCast) {{
      const prevSl = currentSlice();
      const prevRawId = (prevSl && selectedStation && prevSl.stations[selectedStation])
        ? prevSl.stations[selectedStation].id
        : null;
      const prevKey = selectedStation;

      activeVar = nextVar;
      const availForVar = DATA.slices[activeVar] || {{}};
      if (availForVar[nextCast]) {{
        activeCast = nextCast;
      }} else {{
        for (let i = 0; i < DATA.casts.length; i++) {{
          const ck = DATA.casts[i].key;
          if (availForVar[ck]) {{
            activeCast = ck;
            break;
          }}
        }}
      }}

      const sl = currentSlice();
      if (!sl) return;

      // Preserve the pinned station across Variable / Cast switches whenever it exists
      if (prevKey && sl.stations[prevKey]) {{
        selectedStation = prevKey;
      }} else if (prevRawId) {{
        let matchedKey = null;
        for (let i = 0; i < sl.station_order.length; i++) {{
          const k = sl.station_order[i];
          if (sl.stations[k].id === prevRawId) {{
            matchedKey = k;
            break;
          }}
        }}
        selectedStation = matchedKey || sl.default_station;
      }} else {{
        selectedStation = sl.default_station;
      }}

      syncToolbarStates();
      populateStationSelector();
      updateMapPlot();
      renderDomainSummary();
      renderStationCard(selectedStation, true);
      updateSelectionMarker();
    }}

    function fitIframeScale() {{
      const sl = currentSlice();
      if (!sl || !frameWrapEl.classList.contains('visible')) return;
      const wrapW = frameWrapEl.clientWidth || 520;
      const nativeW = activePlotKind === 'rose' ? sl.rose_native_width : sl.ts_native_width;
      const nativeH = activePlotKind === 'rose' ? sl.rose_native_height : sl.ts_native_height;
      const scale = wrapW < nativeW ? (wrapW / nativeW) : 1.0;
      iframeEl.style.width = (scale < 1.0 ? nativeW + 'px' : '100%');
      iframeEl.style.height = nativeH + 'px';
      iframeEl.style.transform = scale < 1.0 ? ('scale(' + scale.toFixed(4) + ')') : 'none';
      frameWrapEl.style.height = Math.ceil(nativeH * scale) + 'px';
    }}

    function setIframeCandidate(cand) {{
      placeholderEl.classList.remove('visible');
      frameWrapEl.classList.add('visible');
      expandBtn.style.display = 'inline-flex';
      openLink.style.display = 'inline-flex';
      openLink.href = cand.url;
      openLink.title = 'Open ' + cand.filename + ' in a new tab';
      if (loadedUrl !== cand.url) {{
        loadedUrl = cand.url;
        iframeEl.src = cand.url;
      }}
      fitIframeScale();
    }}

    function showPlotMessage(msgHtml) {{
      frameWrapEl.classList.remove('visible');
      placeholderEl.classList.add('visible');
      placeholderMsgEl.innerHTML = msgHtml;
      expandBtn.style.display = 'none';
      openLink.style.display = 'none';
      loadedUrl = '';
      if (isExpanded) toggleExpanded(false);
    }}

    function loadStationPlot(stKey) {{
      const sl = currentSlice();
      if (!sl) return;
      const st = sl.stations[stKey];
      if (!st) return;

      const hasRose = !!(st.plots && st.plots.rose && st.plots.rose.length);
      plotKindBar.style.display = hasRose ? 'inline-flex' : 'none';
      if (!hasRose && activePlotKind === 'rose') {{
        activePlotKind = 'timeseries';
      }}
      plotKindBar.querySelectorAll('.seg-btn').forEach(function(b) {{
        b.classList.toggle('active', b.dataset.kind === activePlotKind);
      }});

      const allCands = (st.plots && st.plots[activePlotKind]) ? st.plots[activePlotKind] : [];
      hdrTitleEl.textContent = activePlotKind === 'rose' ? 'Current Rose' : 'Time Series';

      if (!allCands.length) {{
        showPlotMessage('No 1D plot configured for <b>Station ' + esc(st.label) + '</b>.');
        return;
      }}

      const isHttp = window.location.protocol === 'http:' || window.location.protocol === 'https:';
      if (!isHttp) {{
        const bestCand = allCands.find(function(c) {{ return c.exists; }}) || allCands[0];
        setIframeCandidate(bestCand);
        return;
      }}

      const myToken = ++probeToken;
      (async function() {{
        for (let i = 0; i < allCands.length; i++) {{
          try {{
            const resp = await fetch(allCands[i].url, {{ method: 'HEAD' }});
            if (myToken !== probeToken) return;
            if (resp.ok) {{
              setIframeCandidate(allCands[i]);
              return;
            }}
          }} catch (e) {{
            // Ignore probe error and try next candidate
          }}
        }}
        if (myToken !== probeToken) return;
        showPlotMessage(
          '1D plot file <code>' + esc(allCands[0].filename) + '</code> was not found at <code>' + esc(allCands[0].url) + '</code>.<br>' +
          'Keep this map in <code>maps/</code> alongside the 1D HTML plots produced by <code>create_1dplot</code>.'
        );
      }})();
    }}

    function renderStationCard(stKey, reloadPlot) {{
      const sl = currentSlice();
      if (!sl) return;
      const st = sl.stations[stKey];
      if (!st) return;
      selectedStation = stKey;
      selectEl.value = stKey;

      stationNameEl.textContent = 'Station ' + st.label;
      const metaBits = [
        Math.abs(st.lat).toFixed(3) + '°' + (st.lat >= 0 ? 'N' : 'S') + ', ' +
        Math.abs(st.lon).toFixed(3) + '°' + (st.lon >= 0 ? 'E' : 'W')
      ];
      if (st.obs_depth) {{
        metaBits.push('Obs depth ' + st.obs_depth + ' m');
      }}
      coordsEl.textContent = metaBits.join(' • ');

      metricGridEl.innerHTML =
        '<div class="metric-tile' + (activeStat === 'rmse' ? ' active' : '') + '">' +
          '<div class="metric-lbl"><span>RMSE</span>' + pfDot(st.rmse_pass) + '</div>' +
          '<div class="metric-val">' + esc(st.rmse_txt) + '</div>' +
          '<div class="metric-sub">Target: &le; ' + esc(st.target_txt) + '</div>' +
        '</div>' +
        '<div class="metric-tile' + (activeStat === 'cf' ? ' active' : '') + '">' +
          '<div class="metric-lbl"><span>Central Freq</span>' + pfDot(st.cf_pass) + '</div>' +
          '<div class="metric-val">' + esc(st.cf_txt) + '</div>' +
          '<div class="metric-sub">Target: &ge; 90% (' + esc(st.cf_pf_str) + ')</div>' +
        '</div>' +
        '<div class="metric-tile' + (activeStat === 'mb' ? ' active' : '') + '">' +
          '<div class="metric-lbl"><span>Mean Bias</span>' + pfDot(st.mb_pass) + '</div>' +
          '<div class="metric-val">' + esc(st.mb_txt) + '</div>' +
          '<div class="metric-sub">|Bias| &le; ' + esc(st.target_txt) + '</div>' +
        '</div>';

      let secHtml = '<span>R: <b>' + esc(st.r_txt) + '</b></span>';
      if (sl.is_extrema) {{
        secHtml += '<span>Timing RMSE: <b>' + esc(st.slot15_txt) + '</b></span>';
        secHtml += '<span>Timing CF: <b>' + esc(st.slot17_txt) + '</b></span>';
        if (st.matched_txt) {{
          secHtml += '<span>Matched Extrema: <b>' + esc(st.matched_txt) + '</b></span>';
        }}
      }} else {{
        secHtml += '<span>Pos Outlier: <b>' + esc(st.po_txt) + '</b></span>';
        secHtml += '<span>Neg Outlier: <b>' + esc(st.no_txt) + '</b></span>';
      }}
      secondaryStripEl.innerHTML = secHtml;

      if (reloadPlot !== false) {{
        loadStationPlot(stKey);
      }}
    }}

    function toggleExpanded(forceState) {{
      isExpanded = typeof forceState === 'boolean' ? forceState : !isExpanded;
      viewerCard.classList.toggle('expanded', isExpanded);
      backdropEl.classList.toggle('open', isExpanded);
      expandBtn.innerHTML = isExpanded ? '&#x2715; Close' : '&#x2922; Expand';
      window.requestAnimationFrame(fitIframeScale);
    }}

    varSelectEl.addEventListener('change', function() {{
      const nextVar = varSelectEl.value;
      if (nextVar && nextVar !== activeVar) {{
        switchSlice(nextVar, activeCast);
      }}
    }});

    statSegBar.querySelectorAll('.seg-btn').forEach(function(btn) {{
      btn.addEventListener('click', function() {{
        const nextStat = btn.dataset.stat;
        if (nextStat && nextStat !== activeStat) {{
          activeStat = nextStat;
          syncToolbarStates();
          updateMapPlot();
          renderDomainSummary();
          renderStationCard(selectedStation, false);
          updateSelectionMarker();
        }}
      }});
    }});

    plotKindBar.querySelectorAll('.seg-btn').forEach(function(btn) {{
      btn.addEventListener('click', function() {{
        const nextKind = btn.dataset.kind;
        if (nextKind && nextKind !== activePlotKind) {{
          activePlotKind = nextKind;
          loadStationPlot(selectedStation);
        }}
      }});
    }});

    expandBtn.addEventListener('click', function() {{ toggleExpanded(); }});
    backdropEl.addEventListener('click', function() {{ toggleExpanded(false); }});
    document.addEventListener('keydown', function(ev) {{
      if (ev.key === 'Escape' && isExpanded) toggleExpanded(false);
    }});

    selectEl.addEventListener('change', function() {{
      const sl = currentSlice();
      const chosen = selectEl.value;
      if (sl && chosen && sl.stations[chosen]) {{
        renderStationCard(chosen, true);
        updateSelectionMarker();
      }}
    }});

    if (gd && typeof gd.on === 'function') {{
      gd.on('plotly_click', function(ev) {{
        const sl = currentSlice();
        if (!sl || !ev || !ev.points || !ev.points.length) return;
        const cd = ev.points[0].customdata;
        const stKey = Array.isArray(cd) ? cd[0] : cd;
        if (stKey && sl.stations[stKey]) {{
          renderStationCard(stKey, true);
          updateSelectionMarker();
        }}
      }});
    }}

    function resizeMapToContainer() {{
      if (gd && typeof Plotly !== 'undefined' && Plotly.Plots && Plotly.Plots.resize) {{
        Plotly.Plots.resize(gd);
      }}
      fitIframeScale();
    }}

    buildVariableDropdown();
    buildCastButtons();
    populateStationSelector();
    renderDomainSummary();
    renderStationCard(selectedStation, true);

    window.requestAnimationFrame(resizeMapToContainer);
    window.addEventListener('load', resizeMapToContainer);
    const mapWrapEl = document.getElementById('map-plot-wrap');
    if (typeof ResizeObserver !== 'undefined') {{
      let resizeTimer = null;
      const ro = new ResizeObserver(function() {{
        window.clearTimeout(resizeTimer);
        resizeTimer = window.setTimeout(resizeMapToContainer, 40);
      }});
      if (mapWrapEl) ro.observe(mapWrapEl);
      if (frameWrapEl) ro.observe(frameWrapEl);
    }}
  }})();
  </script>
</body>
</html>
"""
    with open(filepath, 'w', encoding='utf-8') as fh:
        fh.write(html_doc)


def make_master_skill_map(prop: Any, logger: Logger) -> str | None:
    """Build a single master interactive skill map across all run variables and casts.

    Called once at the end of ``create_1dplot`` after all skill CSVs and 1D
    time-series / current-rose HTML plots have been written to disk.
    """
    logger.info('Making unified master skill map...')

    stats_dir = getattr(prop, 'data_skill_stats_path', None) or getattr(
        prop, 'data_skill_1d_table_path', None
    )
    if not stats_dir or not os.path.isdir(stats_dir):
        logger.warning('Skill stats directory %s not found; skipping master skill map.', stats_dir)
        return None

    ofs = str(getattr(prop, 'ofs', '')).strip().lower()
    filetype = str(getattr(prop, 'ofsfiletype', 'stations') or 'stations').strip().lower()
    candidate_vars = _expand_requested_variables(getattr(prop, 'var_list', None))
    requested_casts = _extract_requested_casts(prop)

    visuals_dir = getattr(prop, 'visuals_1d_station_path', None)
    if not visuals_dir:
        visuals_dir = os.path.dirname(os.path.abspath(prop.plotly_maps))
    os.makedirs(prop.plotly_maps, exist_ok=True)
    rel_visuals_dir = os.path.relpath(visuals_dir, prop.plotly_maps).replace('\\', '/')

    req_start = _normalize_timestamp_str(getattr(prop, 'start_date_full', None))
    req_end = _normalize_timestamp_str(getattr(prop, 'end_date_full', None))

    slices: dict[str, dict[str, Any]] = {}
    present_casts: set[str] = set()

    for var_key in candidate_vars:
        short_var = _VAR_TO_SHORT_NAME.get(var_key, var_key)
        for cast_key in requested_casts:
            csv_path = os.path.join(
                stats_dir, f'skill_{ofs}_{var_key}_{cast_key}_{filetype}.csv'
            )
            if not os.path.isfile(csv_path):
                continue

            try:
                df_raw = _dataframe_from_skill_csv(csv_path, var_key)
            except (OSError, ValueError, pd.errors.ParserError) as err:
                logger.warning('Skipping unreadable skill CSV %s: %s', csv_path, err)
                continue

            if df_raw is None or df_raw.empty:
                continue

            # Ignore stale CSVs left over from an earlier run window (unless forecast_a
            # where cycle timestamps differ from a multi-cast run window).
            if (
                cast_key != 'forecast_a'
                and req_start
                and req_end
                and '_start_date' in df_raw.columns
                and '_end_date' in df_raw.columns
            ):
                csv_starts = {
                    _normalize_timestamp_str(v)
                    for v in df_raw['_start_date'].dropna().unique()
                }
                csv_ends = {
                    _normalize_timestamp_str(v)
                    for v in df_raw['_end_date'].dropna().unique()
                }
                if (csv_starts and req_start not in csv_starts) or (
                    csv_ends and req_end not in csv_ends
                ):
                    logger.info(
                        'Skipping stale skill CSV %s (window does not match current run).',
                        os.path.basename(csv_path),
                    )
                    continue

            sl = _build_slice_from_dataframe(
                df_raw,
                prop,
                var_key,
                short_var,
                cast_key,
                visuals_dir,
                rel_visuals_dir,
                logger,
            )
            if sl is not None:
                slices.setdefault(var_key, {})[cast_key] = sl
                present_casts.add(cast_key)

    if not slices:
        logger.warning('No valid station skill data found for master skill map.')
        return None

    ordered_vars = [
        {'key': v, 'label': _variable_display_label(v, logger)}
        for v in candidate_vars
        if v in slices
    ]
    ordered_casts = [
        {'key': c, 'label': _cast_display_label(c, prop)}
        for c in requested_casts
        if c in present_casts
    ]

    initial_var = ordered_vars[0]['key']
    initial_cast = next(
        c['key'] for c in ordered_casts if c['key'] in slices[initial_var]
    )
    init_slice = slices[initial_var][initial_cast]

    map_width = 980
    map_height = 610
    fig, selection_traces = _assemble_initial_figure(init_slice, map_height)

    savename = (
        f'{ofs}_{filetype}_dashboard.html'
        if filetype
        else f'{ofs}_dashboard.html'
    )
    filepath = os.path.join(prop.plotly_maps, savename)

    ft_badge = f' ({filetype})' if filetype else ''
    page_title = f'{ofs.upper()}{ft_badge} Skill Assessment Map'

    payload = {
        'variables': ordered_vars,
        'casts': ordered_casts,
        'initial_var': initial_var,
        'initial_cast': initial_cast,
        'selection_traces': selection_traces,
        'slices': slices,
    }

    _write_master_skill_map_html(
        fig, filepath, savename, map_height, map_width, payload, page_title
    )
    logger.info('Master interactive skill map complete: %s', filepath)
    return filepath


def make_skill_maps(
    output: dict[str, list],
    prop: Any,
    variable: str,
    name_var: str,
    logger: Logger,
) -> None:
    """Backwards-compatible single-slice wrapper around the unified skill map renderer."""
    logger.info('Making skill maps for %s...', variable)
    df_raw = _dataframe_from_skill_output(output, variable)
    if df_raw is None or df_raw.empty:
        logger.error('DataFrame is empty, cannot make skill maps!')
        return

    visuals_dir = getattr(prop, 'visuals_1d_station_path', None)
    if not visuals_dir:
        visuals_dir = os.path.dirname(os.path.abspath(prop.plotly_maps))
    os.makedirs(prop.plotly_maps, exist_ok=True)
    rel_visuals_dir = os.path.relpath(visuals_dir, prop.plotly_maps).replace('\\', '/')

    var_key = str(variable).strip().lower()
    cast_key = str(getattr(prop, 'whichcast', 'nowcast') or 'nowcast').strip().lower()
    sl = _build_slice_from_dataframe(
        df_raw, prop, var_key, name_var, cast_key, visuals_dir, rel_visuals_dir, logger
    )
    if sl is None:
        logger.error('No stations with valid coordinates; cannot make skill maps!')
        return

    map_width = 980
    map_height = 610
    fig, selection_traces = _assemble_initial_figure(sl, map_height)

    savename = f'{prop.ofs}_{variable}_{cast_key}_dashboard.html'
    filepath = os.path.join(prop.plotly_maps, savename)

    filetype_raw = str(getattr(prop, 'ofsfiletype', '') or '').strip().lower()
    ft_badge = f' ({filetype_raw})' if filetype_raw else ''
    page_title = (
        f'{prop.ofs.upper()}{ft_badge} Skill Assessment Map — '
        f'{_variable_display_label(var_key, logger)} ({_cast_display_label(cast_key, prop)})'
    )

    payload = {
        'variables': [{'key': var_key, 'label': _variable_display_label(var_key, logger)}],
        'casts': [{'key': cast_key, 'label': _cast_display_label(cast_key, prop)}],
        'initial_var': var_key,
        'initial_cast': cast_key,
        'selection_traces': selection_traces,
        'slices': {var_key: {cast_key: sl}},
    }

    _write_master_skill_map_html(
        fig, filepath, savename, map_height, map_width, payload, page_title
    )
    logger.info('Combined interactive map for %s complete: %s', variable, filepath)
