"""
Forecast-Horizon RMSE Scorecard module for OFS skill assessment.

Generates Matplotlib scorecard figures matching the exact layout, typography,
GridSpec geometry, colorbar split, and scalar-vs-currents organization of
``plot_forecast_hours._make_scorecard`` / ``make_flag_images``:

- All assessed variables (``wl``, ``temp``, ``salt``, ``cu``) share a single
  multi-subplot figure (``1 x n_vars``) with crisp white-bordered ``pcolormesh``
  cells, per-cell sample-size annotations, and a horizontal pass/fail colorbar
  under each subplot marked at the variable's NOS target-error threshold.
- Currents (``cu``) collapse multi-bin ADCP stations to a single representative
  bin per parent station (preferring CO-OPS ``real_time_bin``, then the
  shallowest/near-surface bin from ``*_cu_station.ctl``, else ``b01``) so the
  subplot stays compact alongside the scalar variables.
- Forecast lead times are dynamically grouped into clean multi-hour bins
  (1h, 2h, 3h, 4h, 6h, 8h, 12h, 24h) across all contributing model cycles so
  long forecast windows (48h..120h) stay readable.
"""
from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ofs_skill.utils import plot_units
from ofs_skill.visualization.plotting_functions import get_error_range

if TYPE_CHECKING:
    from logging import Logger

# Post-09/2024 OFS naming: {ofs}.t{CC}z.{YYYYMMDD}.{filetype}.{cast}.nc
_RE_NEW = re.compile(
    r'(?:^|[\\/])([a-z0-9_]+)\.t(\d{2})z\.(\d{8})\.', re.IGNORECASE
)
# Pre-09/2024 OFS naming: nos.{ofs}.{filetype}.{cast}.{YYYYMMDD}.t{CC}z.nc
_RE_OLD = re.compile(r'\.(\d{8})\.t(\d{2})z\.', re.IGNORECASE)
# STOFS / generic cycle token + directory date fallback
_RE_CYCLE = re.compile(r'\.t(\d{2})z\.', re.IGNORECASE)
_RE_DIR_DOT_DATE = re.compile(r'\.(\d{8})(?:[\\/]|$)')
_RE_DIR_SLASH_DATE = re.compile(
    r'(?:^|[\\/])(\d{4})[\\/](\d{2})[\\/](\d{2})(?:[\\/]|$)'
)

_VAR_META = {
    'wl': ('Water level', 'water_level', 'm'),
    'temp': ('Water temperature', 'water_temperature', '°C'),
    'salt': ('Salinity', 'salinity', 'PSU'),
    'cu': ('Current speed', 'currents', 'm/s'),
}

# Target maximum number of horizon columns on a scorecard subplot
_MAX_SCORECARD_COLS = 16
_CANDIDATE_BIN_WIDTHS_HR = (1, 2, 3, 4, 6, 8, 12, 24)


def select_horizon_bin_width(
    horizons_1h: list[int] | np.ndarray,
    max_cols: int = _MAX_SCORECARD_COLS,
) -> int:
    """Choose a clean forecast-horizon bin width (in hours) based on the active
    forecast window and native output cadence.

    With ``max_cols=16``:
    - 0..6h, 0..12h   -> 1h bins (6, 12 cols)
    - 0..24h          -> 2h bins (12 cols)
    - 0..48h          -> 3h bins (16 cols)
    - 0..72h, 0..96h  -> 6h bins (12, 16 cols)
    - 0..120h         -> 6h bins (20 cols; standard 5-day synoptic bin)
    """
    arr = np.sort(np.unique(np.asarray(horizons_1h, dtype=int)))
    if arr.size == 0:
        return 1

    diffs = np.diff(arr)
    native_step = int(np.median(diffs)) if diffs.size > 0 else 1
    native_step = max(1, native_step)

    span_hrs = max(1, int(arr[-1]) + native_step)

    # Prefer 6h specifically for 96h-120h windows (matches plot_forecast_hours 6h bins)
    if native_step <= 6 and 72 < span_hrs <= 120:
        return 6

    for width in _CANDIDATE_BIN_WIDTHS_HR:
        if width < native_step:
            continue
        if native_step > 1 and (width % native_step != 0):
            continue
        if int(np.ceil(span_hrs / width)) <= max_cols:
            return width

    return max(native_step, _CANDIDATE_BIN_WIDTHS_HR[-1])


def _regroup_horizon_bins(
    station_bins_1h: pd.DataFrame,
    bin_width_hr: int,
) -> pd.DataFrame:
    """Pool 1-hour station horizon accumulators into ``bin_width_hr``-hour groups."""
    df = station_bins_1h.copy()
    df['bin_start_hr'] = (df['horizon_hr'].astype(int) // bin_width_hr) * bin_width_hr
    df['bin_end_hr'] = df['bin_start_hr'] + bin_width_hr

    has_cycle_sets = 'cycle_set' in df.columns
    agg_spec: dict = {
        'sq_err_sum': ('sq_err_sum', 'sum'),
        'bias_sum': ('bias_sum', 'sum'),
        'n_points': ('n_points', 'sum'),
    }
    if has_cycle_sets:
        agg_spec['cycle_set'] = (
            'cycle_set',
            lambda sets: frozenset().union(*sets),
        )
    else:
        agg_spec['n_cycles'] = ('n_cycles', 'max')

    grouped = (
        df.groupby(
            ['station_id', 'station_name', 'provider', 'bin_start_hr', 'bin_end_hr'],
            as_index=False,
        )
        .agg(**agg_spec)
        .sort_values(['station_id', 'bin_start_hr'])
        .reset_index(drop=True)
    )
    if has_cycle_sets:
        grouped['n_cycles'] = grouped['cycle_set'].map(len)
    grouped['bin_width_hr'] = int(bin_width_hr)
    grouped['rmse'] = np.sqrt(grouped['sq_err_sum'] / grouped['n_points'])
    grouped['bias'] = grouped['bias_sum'] / grouped['n_points']
    return grouped


def parse_cycle_init(filepath: str) -> tuple[pd.Timestamp, str | None]:
    """Extract ``(cycle_init_timestamp, cycle_hour_str)`` from a model filename."""
    if not isinstance(filepath, str) or not filepath.strip():
        return pd.NaT, None

    match = _RE_NEW.search(filepath)
    if match:
        cyc_hr = int(match.group(2))
        dt = pd.to_datetime(match.group(3), format='%Y%m%d') + pd.Timedelta(
            hours=cyc_hr
        )
        return dt, f'{cyc_hr:02d}z'

    match = _RE_OLD.search(filepath)
    if match:
        cyc_hr = int(match.group(2))
        dt = pd.to_datetime(match.group(1), format='%Y%m%d') + pd.Timedelta(
            hours=cyc_hr
        )
        return dt, f'{cyc_hr:02d}z'

    match_cyc = _RE_CYCLE.search(filepath)
    if match_cyc:
        cyc_hr = int(match_cyc.group(1))
        match_dd = _RE_DIR_DOT_DATE.search(filepath)
        if match_dd:
            dt = pd.to_datetime(
                match_dd.group(1), format='%Y%m%d'
            ) + pd.Timedelta(hours=cyc_hr)
            return dt, f'{cyc_hr:02d}z'
        match_sd = _RE_DIR_SLASH_DATE.search(filepath)
        if match_sd:
            ymd = f'{match_sd.group(1)}{match_sd.group(2)}{match_sd.group(3)}'
            dt = pd.to_datetime(ymd, format='%Y%m%d') + pd.Timedelta(
                hours=cyc_hr
            )
            return dt, f'{cyc_hr:02d}z'

    return pd.NaT, None


def compute_station_horizon_bins(
    paired_df: pd.DataFrame,
    name_var: str,
    station_meta: list,
    run_window: tuple | None,
    logger: Logger,
) -> pd.DataFrame | None:
    """Bin a single station's ``forecast_b`` errors into base 1-hour forecast
    horizon accumulators across all contributing model cycles.
    """
    if paired_df is None or paired_df.empty or 'filename' not in paired_df.columns:
        return None

    station_id_val = str(station_meta[0])
    station_name = str(station_meta[1]).strip('"') if len(station_meta) > 1 else ''
    provider = str(station_meta[2]) if len(station_meta) > 2 else ''

    df = paired_df
    if run_window is not None:
        df = df[
            (df['DateTime'] >= run_window[0]) & (df['DateTime'] <= run_window[1])
        ]
    if df.empty:
        return None

    obs_col, ofs_col = ('OBS_SPD', 'OFS_SPD') if name_var == 'cu' else ('OBS', 'OFS')
    if obs_col not in df.columns or ofs_col not in df.columns:
        return None

    err = pd.to_numeric(df[ofs_col], errors='coerce') - pd.to_numeric(
        df[obs_col], errors='coerce'
    )
    valid_mask = err.notna() & df['filename'].notna()
    if not valid_mask.any():
        return None

    work = pd.DataFrame({
        'DateTime': df.loc[valid_mask, 'DateTime'].values,
        'filename': df.loc[valid_mask, 'filename'].values,
        'err': err.loc[valid_mask].values,
    })

    unique_files = work['filename'].unique()
    parsed_init = {fn: parse_cycle_init(fn)[0] for fn in unique_files}
    work['cycle_init'] = work['filename'].map(parsed_init)
    work = work[work['cycle_init'].notna()]
    if work.empty:
        return None

    lead_hours = (work['DateTime'] - work['cycle_init']) / pd.Timedelta(hours=1)
    in_bounds = (lead_hours >= -0.05) & (lead_hours <= 240.0)
    work = work.loc[in_bounds].copy()
    if work.empty:
        return None

    clean_lead = lead_hours.loc[in_bounds].clip(lower=0.0)
    work['horizon_hr'] = np.floor(clean_lead + 1e-9).astype(int)
    work['sq_err'] = work['err'] ** 2

    grouped = (
        work.groupby('horizon_hr', as_index=False)
        .agg(
            sq_err_sum=('sq_err', 'sum'),
            bias_sum=('err', 'sum'),
            n_points=('err', 'count'),
            cycle_set=('cycle_init', frozenset),
        )
        .sort_values('horizon_hr')
        .reset_index(drop=True)
    )
    grouped['n_cycles'] = grouped['cycle_set'].map(len)
    grouped['station_id'] = station_id_val
    grouped['station_name'] = station_name
    grouped['provider'] = provider
    grouped['rmse'] = np.sqrt(grouped['sq_err_sum'] / grouped['n_points'])
    grouped['bias'] = grouped['bias_sum'] / grouped['n_points']
    return grouped


def _rmse_scorecard_cmap(vmax: float, target_err: float | None):
    """Continuous green/red pass/fail colormap + Normalize matching the exact
    palette of ``plot_forecast_hours._cf_scorecard_cmap``, inverted for RMSE:
      * RMSE <= target_err -> green ramp (darker green = lower RMSE / better)
      * RMSE >  target_err -> red ramp   (darker red   = higher RMSE / worse)
    Missing / NaN cells render white.
    """
    import matplotlib as mpl
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    vmax = float(max(vmax, 1e-3))
    if target_err is not None and 0 < target_err < vmax:
        brk = float(np.clip(target_err / vmax, 0.08, 0.92))
    else:
        brk = 0.50

    eps = min(1e-4, brk * 0.01)
    cmap = LinearSegmentedColormap.from_list(
        'rmse_passfail',
        [
            (0.00, '#1b7837'),                     # dark green  (0 RMSE)
            (brk * 0.55, '#7fbf7b'),               # medium green
            (max(0.0, brk - eps), '#d9f0d3'),      # very light green, at threshold
            (brk, '#fddbc7'),                      # very light red, just above threshold
            (brk + (1.0 - brk) * 0.45, '#f4a582'), # light red
            (1.00, '#b2182b'),                     # dark red    (vmax RMSE)
        ],
    )
    cmap.set_bad('white')
    norm = Normalize(vmin=0.0, vmax=vmax)
    return cmap, norm, mpl


def _get_var_label_and_unit(name_var: str, logger: Logger) -> tuple[str, str]:
    """Return ``(title_label, plain_unit)`` using ``plot_units`` with fallback."""
    default_title, _, default_unit = _VAR_META.get(
        name_var, (name_var, name_var, '')
    )
    try:
        label_text = plot_units.quantity_label(name_var, logger)
        unit_str = plot_units.unit_suffix(name_var, html=False, logger=logger).strip()
        if not unit_str:
            unit_str = f'({default_unit})' if default_unit else ''
        return label_text or default_title, unit_str
    except Exception:
        unit_str = f'({default_unit})' if default_unit else ''
        return default_title, unit_str


def _bin_key(row_id: str) -> int:
    """Sort virtual ADCP current bin IDs ``cb0102_b07`` as b01 (top) -> largest."""
    match = re.search(r'[bB](\d+)$', str(row_id))
    return int(match.group(1)) if match else 0


def _station_of(row_id: str) -> str:
    """Extract parent station ID ``cb0102`` from ``cb0102_b07``."""
    return re.sub(r'_[bB]\d+$', '', str(row_id))


def _currents_row_sort_key(row_id: str) -> tuple[str, int, str]:
    """Sort currents rows naturally by (parent_station, bin_num)."""
    sid = str(row_id)
    return (_station_of(sid), _bin_key(sid), sid)


def _load_currents_ctl_depths(prop) -> dict[str, float]:
    """Read per-bin observation depths (m, positive-down) from ``{ofs}_cu_station.ctl``."""
    depths: dict[str, float] = {}
    ctl_dir = getattr(prop, 'control_files_path', None)
    ofs = getattr(prop, 'ofs', None)
    if not ctl_dir or not ofs:
        return depths
    ctl_path = os.path.join(str(ctl_dir), f'{ofs}_cu_station.ctl')
    if not os.path.isfile(ctl_path):
        return depths
    try:
        from ofs_skill.obs_retrieval.station_ctl_file_extract import (
            station_ctl_file_extract,
        )

        parsed = station_ctl_file_extract(ctl_path)
        if parsed and len(parsed) >= 2:
            for stn_row, coord_row in zip(parsed[0], parsed[1]):
                if not stn_row or len(coord_row) <= 3:
                    continue
                try:
                    d_val = float(coord_row[3])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(d_val) and d_val > 0.0:
                    depths[str(stn_row[0])] = d_val
    except Exception:
        pass
    return depths


def _cached_coops_real_time_bin(parent_stn: str) -> int | None:
    """Return cached CO-OPS ``real_time_bin`` if already in memory (no HTTP calls)."""
    try:
        from ofs_skill.obs_retrieval import retrieve_t_and_c_station as _rtc

        payload = getattr(_rtc, '_depth_cache', {}).get(parent_stn)
        if isinstance(payload, dict) and payload.get('real_time_bin') is not None:
            return int(payload['real_time_bin'])
    except Exception:
        pass
    return None


def _select_one_bin_per_currents_station(
    cu_bins: pd.DataFrame,
    prop,
    logger: Logger,
) -> pd.DataFrame:
    """Select one representative bin per parent ADCP/current station for scorecard plotting.

    Selection priority for multi-bin stations:
    1. Cached CO-OPS ``real_time_bin`` (official PORTS dissemination bin), if present.
    2. Shallowest positive observation depth from ``{ofs}_cu_station.ctl`` (picks the
       near-surface bin accurately for both downward- and upward-looking ADCPs).
    3. Smallest bin number (``b01``), breaking ties by highest total ``n_points``.
    """
    if cu_bins.empty or 'station_id' not in cu_bins.columns:
        return cu_bins

    ctl_depths = _load_currents_ctl_depths(prop)
    totals = cu_bins.groupby('station_id')['n_points'].sum().to_dict()

    chosen_ids: set[str] = set()
    by_parent: dict[str, list[str]] = {}
    for sid in cu_bins['station_id'].astype(str).unique():
        by_parent.setdefault(_station_of(sid), []).append(sid)

    for parent_stn, candidates in sorted(by_parent.items()):
        if len(candidates) == 1:
            chosen_ids.add(candidates[0])
            continue

        rtb = _cached_coops_real_time_bin(parent_stn)
        if rtb is not None:
            rtb_matches = [c for c in candidates if _bin_key(c) == rtb]
            if rtb_matches:
                chosen_ids.add(rtb_matches[0])
                continue

        with_depth = [c for c in candidates if c in ctl_depths]
        if with_depth:
            best = min(
                with_depth,
                key=lambda c: (
                    ctl_depths[c],
                    -int(totals.get(c, 0)),
                    _bin_key(c),
                    c,
                ),
            )
            chosen_ids.add(best)
            continue

        best = min(
            candidates,
            key=lambda c: (_bin_key(c) or 9999, -int(totals.get(c, 0)), c),
        )
        chosen_ids.add(best)

    if len(chosen_ids) < cu_bins['station_id'].nunique():
        logger.info(
            'Scorecard currents subplot: selected %d representative station bin(s) '
            'from %d total bin series: %s',
            len(chosen_ids),
            int(cu_bins['station_id'].nunique()),
            sorted(chosen_ids, key=_currents_row_sort_key),
        )

    return cu_bins[cu_bins['station_id'].astype(str).isin(chosen_ids)].copy()


def _format_dates_for_title(prop) -> tuple[str, str]:
    if 'T' in str(prop.start_date_full):
        start_date_title = str(prop.start_date_full).split('T')[0]
        end_date_title = str(prop.end_date_full).split('T')[0]
    else:
        s = str(prop.start_date_full).split('-')[0]
        start_date_title = f'{s[0:4]}-{s[4:6]}-{s[6:]}'
        e = str(prop.end_date_full).split('-')[0]
        end_date_title = f'{e[0:4]}-{e[4:6]}-{e[6:]}'
    return start_date_title, end_date_title


def _format_sample_size(count: int, compact: bool = False) -> str:
    """Format a cell's paired sample count ``N`` so it fits cleanly inside a
    scorecard square without overflowing cell borders on full-year runs.
    """
    if count <= 0:
        return ''
    if count >= 10_000 or (compact and count >= 1_000):
        val = count / 1_000.0
        if val >= 10.0 or np.isclose(val, round(val)):
            return f'{int(round(val))}k'
        return f'{val:.1f}k'
    return str(count)


def _cell_text_color(rgba: tuple[float, float, float, float]) -> str:
    """Choose black or white text based on WCAG relative background luminance."""
    r, g, b, _ = rgba
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return 'white' if luminance < 0.48 else 'black'


def _annotate_sample_sizes(
    ax,
    fig,
    rmse_vals: np.ndarray,
    count_vals: np.ndarray | None,
    cmap,
    norm,
) -> None:
    """Draw sample size ``N`` centered inside each populated scorecard cell."""
    if count_vals is None:
        return

    n_rows, n_cols = rmse_vals.shape
    if n_rows == 0 or n_cols == 0:
        return

    # Estimate cell dimensions in typographic points (1 inch = 72 pt) so font
    # size adapts smoothly across sparse and dense station/horizon grids.
    bbox = ax.get_position()
    fig_w_in, fig_h_in = fig.get_size_inches()
    cell_w_pt = (bbox.width * fig_w_in * 72.0) / max(n_cols, 1)
    cell_h_pt = (bbox.height * fig_h_in * 72.0) / max(n_rows, 1)

    # If vertical density is too extreme (< 5 pt per row, > ~110 rows), skip
    # text rather than painting illegible overlapping ink.
    if cell_h_pt < 5.0 or cell_w_pt < 8.0:
        return

    compact = cell_w_pt < 26.0
    labels: list[tuple[int, int, str, float]] = []
    max_chars = 1
    for r_idx in range(n_rows):
        for c_idx in range(n_cols):
            val = rmse_vals[r_idx, c_idx]
            cnt_raw = count_vals[r_idx, c_idx]
            if not np.isfinite(val) or not np.isfinite(cnt_raw):
                continue
            cnt = int(round(float(cnt_raw)))
            if cnt <= 0:
                continue
            txt = _format_sample_size(cnt, compact=compact)
            if txt:
                max_chars = max(max_chars, len(txt))
                labels.append((r_idx, c_idx, txt, float(val)))

    if not labels:
        return

    # Fit comfortably inside both cell height and cell width
    fs_h = cell_h_pt * 0.52
    fs_w = (cell_w_pt * 0.82) / max(max_chars * 0.60, 1.0)
    fontsize = float(np.clip(min(fs_h, fs_w), 5.0, 10.5))

    for r_idx, c_idx, txt, val in labels:
        rgba = cmap(norm(val))
        ax.text(
            c_idx + 0.5,
            r_idx + 0.5,
            txt,
            ha='center',
            va='center',
            fontsize=fontsize,
            color=_cell_text_color(rgba),
            clip_on=True,
        )


def _pivot_station_matrix(
    station_bins: pd.DataFrame,
    bin_width_hr: int,
    row_sort=None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Convert grouped ``(station_id, bin_start_hr)`` rows into aligned 2-D
    station x horizon DataFrames ``(rmse_df, count_df)`` with contiguous column
    bins ``0-W``, ``W-2W``, ...
    """
    min_start = int(station_bins['bin_start_hr'].min())
    max_start = int(station_bins['bin_start_hr'].max())
    bin_starts = list(range(min_start, max_start + bin_width_hr, bin_width_hr))

    piv_rmse = station_bins.pivot(
        index='station_id', columns='bin_start_hr', values='rmse'
    ).reindex(columns=bin_starts)

    piv_counts = station_bins.pivot(
        index='station_id', columns='bin_start_hr', values='n_points'
    ).reindex(columns=bin_starts)

    if row_sort is not None:
        ordered_idx = sorted(piv_rmse.index, key=row_sort)
    else:
        ordered_idx = sorted(piv_rmse.index, key=str)

    piv_rmse = piv_rmse.loc[ordered_idx]
    piv_counts = piv_counts.loc[ordered_idx]

    col_labels = [f'{b}-{b + bin_width_hr}' for b in bin_starts]
    return piv_rmse, piv_counts, col_labels


def _render_matplotlib_scorecard(
    prop,
    logger: Logger,
    var_entries: list[tuple],
    output_file: str,
    stride_sig: str,
    title_prefix: str | None = None,
    left_margin: float = 0.18,
    title_fontsize: int = 20,
    cbar_frac: float = 1.0,
    cbar_gap: float = 0.03,
) -> None:
    """Render a Matplotlib scorecard figure matching the exact formatting of
    ``plot_forecast_hours._make_scorecard`` with per-cell sample sizes ``N``.
    """
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not var_entries:
        return

    start_date_title, end_date_title = _format_dates_for_title(prop)
    n_vars = len(var_entries)
    grid_rows, grid_cols = 1, max(n_vars, 1)

    max_rows = max((entry[1].shape[0] for entry in var_entries), default=1)
    per_var_w = 7.0
    # Base 8 in panel height up to ~32 rows; expand gently for dense multi-bin grids
    panel_h = max(8.0, min(28.0, max_rows * 0.25))
    fig = plt.figure(
        figsize=(max(per_var_w * grid_cols, 9), panel_h * grid_rows + 1.8),
    )
    cbar_ratio = min(0.05, 0.40 / panel_h)
    gs = fig.add_gridspec(
        nrows=grid_rows + 1,
        ncols=grid_cols,
        height_ratios=[1] * grid_rows + [cbar_ratio],
        top=0.88,
        bottom=0.10,
        left=left_margin,
        right=0.96,
        hspace=0.6,
        wspace=0.32,
    )

    for j, entry in enumerate(var_entries):
        if len(entry) == 5:
            name_var, df, count_df, col_labels, _bin_w = entry
        else:
            name_var, df, col_labels, _bin_w = entry
            count_df = None

        ax = fig.add_subplot(gs[0, j])
        cax_cell = fig.add_subplot(gs[grid_rows, j])
        cax_cell.set_axis_off()
        cb_pos = cax_cell.get_position()
        cb_w = cb_pos.width * (cbar_frac if n_vars == 1 else min(cbar_frac, 0.94))
        cax = fig.add_axes(
            [
                cb_pos.x0 + (cb_pos.width - cb_w) / 2.0,
                cb_pos.y0 + cbar_gap,
                cb_w,
                cb_pos.height,
            ]
        )

        try:
            title_var, unit_suffix = _get_var_label_and_unit(name_var, logger)
            _, _, plain_unit = _VAR_META.get(name_var, (name_var, name_var, ''))

            try:
                target_err, _ = get_error_range(name_var, prop, logger)
            except Exception:
                target_err = None

            raw_vals = df.to_numpy(dtype=float)
            raw_counts = (
                count_df.to_numpy(dtype=float) if count_df is not None else None
            )
            finite = raw_vals[np.isfinite(raw_vals)]
            data_max = float(np.nanmax(finite)) if finite.size else 1.0
            if target_err is not None and target_err > 0:
                vmax = max(float(2.0 * target_err), data_max * 1.05)
            else:
                vmax = max(data_max * 1.05, 1e-2)

            cmap, norm, _mpl = _rmse_scorecard_cmap(vmax, target_err)
            data = np.ma.masked_invalid(raw_vals)

            mesh = ax.pcolormesh(
                np.arange(data.shape[1] + 1),
                np.arange(data.shape[0] + 1),
                data,
                cmap=cmap,
                norm=norm,
                edgecolors='white',
                linewidth=1.5,
            )
            ax.set_title(title_var, fontsize=18)

            n_cols = data.shape[1]
            step = int(np.ceil(n_cols / 16)) if n_cols > 16 else 1
            tick_pos = np.arange(0, n_cols, step) + 0.5
            tick_lab = [col_labels[i] for i in range(0, n_cols, step)]
            ax.set_xticks(tick_pos)
            ax.set_xticklabels(tick_lab, rotation=45, ha='right', fontsize=13)

            row_labels = [str(r) for r in df.index]
            n_rows = data.shape[0]
            max_labeled_rows = max(30, int(panel_h * 4))
            y_step = (
                int(np.ceil(n_rows / max_labeled_rows))
                if n_rows > max_labeled_rows
                else 1
            )
            y_fontsize = 12 if n_rows <= 35 else (10 if n_rows <= 65 else 8.5)
            ax.set_yticks(np.arange(0, n_rows, y_step) + 0.5)
            ax.set_yticklabels(
                [row_labels[i] for i in range(0, n_rows, y_step)],
                fontsize=y_fontsize,
            )
            ax.set_ylabel('Station ID', fontsize=18)
            ax.set_xlabel('Forecast horizon (hours)', fontsize=18)
            ax.tick_params(axis='x', labelsize=13)
            ax.set_ylim(0, n_rows)
            ax.invert_yaxis()
            ax.set_aspect('auto')

            # Annotate sample size N inside each square
            _annotate_sample_sizes(ax, fig, raw_vals, raw_counts, cmap, norm)

            # Sparse colorbar ticks + black divider line at target error
            if target_err is not None and 0 < target_err < vmax:
                raw_ticks = [
                    0.0,
                    target_err * 0.5,
                    target_err,
                    (target_err + vmax) * 0.5,
                    vmax,
                ]
                cb_ticks = [0.0]
                for tv in raw_ticks[1:]:
                    if abs(tv - cb_ticks[-1]) >= 0.12 * vmax:
                        cb_ticks.append(tv)
                    elif tv == target_err:
                        cb_ticks[-1] = target_err
                if target_err not in cb_ticks:
                    cb_ticks.append(target_err)
                    cb_ticks.sort()
            else:
                cb_ticks = list(np.linspace(0.0, vmax, 5))

            cbar = fig.colorbar(
                mesh,
                cax=cax,
                orientation='horizontal',
                ticks=cb_ticks,
            )
            cbar.ax.tick_params(labelsize=14 if n_vars > 1 else 15)
            cbar.ax.set_xticklabels([f'{v:.2f}' for v in cb_ticks])
            if target_err is not None and 0 < target_err < vmax:
                cbar.ax.axvline(target_err, color='black', linewidth=2)
                cbar.set_label(
                    f'RMSE {unit_suffix}  (pass \u2264 {target_err:.2f} {plain_unit})',
                    fontsize=15 if n_vars > 1 else 18,
                )
            else:
                cbar.set_label(
                    f'RMSE {unit_suffix}',
                    fontsize=15 if n_vars > 1 else 18,
                )
        except Exception as e_x:
            cax.set_visible(False)
            logger.error(
                'Caught exception building RMSE scorecard subplot for %s! Error: %s',
                name_var,
                e_x,
            )

    titlestr = (
        f'{prop.ofs.upper()} forecast RMSE, '
        f'{start_date_title} to {end_date_title}'
    )
    if title_prefix:
        titlestr = title_prefix + '\n' + titlestr
    fig.suptitle(titlestr, fontsize=title_fontsize, y=0.975)

    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    logger.debug('Writing file: %s', output_file)
    try:
        fig.savefig(output_file, dpi=150)
    except Exception as e_x:
        logger.error('Could not save RMSE scorecard %s! Error: %s', output_file, e_x)
    finally:
        plt.close(fig)
    logger.info('Wrote forecast-horizon RMSE scorecard: %s', output_file)


def collect_variable_horizon_tables(
    station_horizon_frames: list[pd.DataFrame],
    name_var: str,
    prop,
    stride_sig: str,
    logger: Logger,
) -> tuple[pd.DataFrame, int] | None:
    """Regroup 1-hour station accumulators for ``name_var`` into dynamic
    multi-hour bins, write the companion CSV tables, and return
    ``(station_bins_df, bin_width_hr)`` for final scorecard rendering.
    """
    valid_frames = [
        f for f in station_horizon_frames if f is not None and not f.empty
    ]
    if not valid_frames:
        return None

    raw_station_bins = pd.concat(valid_frames, ignore_index=True)
    if raw_station_bins.empty:
        return None

    _, save_name, _ = _VAR_META.get(name_var, (name_var, name_var, ''))
    bin_width_hr = select_horizon_bin_width(raw_station_bins['horizon_hr'].values)
    station_bins = _regroup_horizon_bins(raw_station_bins, bin_width_hr)

    has_cycle_sets = 'cycle_set' in station_bins.columns
    domain_agg: dict = {
        'sq_err_sum': ('sq_err_sum', 'sum'),
        'bias_sum': ('bias_sum', 'sum'),
        'n_points': ('n_points', 'sum'),
        'n_stations': ('station_id', 'nunique'),
    }
    if has_cycle_sets:
        domain_agg['cycle_set'] = (
            'cycle_set',
            lambda sets: frozenset().union(*sets),
        )
    else:
        domain_agg['n_cycles'] = ('n_cycles', 'max')

    domain_bins = (
        station_bins.groupby(['bin_start_hr', 'bin_end_hr'], as_index=False)
        .agg(**domain_agg)
        .sort_values('bin_start_hr')
        .reset_index(drop=True)
    )
    if has_cycle_sets:
        domain_bins['n_cycles'] = domain_bins['cycle_set'].map(len)
    domain_bins['bin_width_hr'] = int(bin_width_hr)
    domain_bins['rmse'] = np.sqrt(
        domain_bins['sq_err_sum'] / domain_bins['n_points']
    )
    domain_bins['bias'] = domain_bins['bias_sum'] / domain_bins['n_points']

    stats_dir = str(
        getattr(prop, 'data_skill_stats_path', None)
        or getattr(prop, 'visuals_1d_station_path', None)
        or '.'
    )
    os.makedirs(stats_dir, exist_ok=True)

    stn_csv = os.path.join(
        stats_dir,
        f'horizon_rmse_stations_{prop.ofs}_{save_name}_forecast_b_'
        f'stride-{stride_sig}_{prop.ofsfiletype}.csv',
    )
    dom_csv = os.path.join(
        stats_dir,
        f'horizon_rmse_domain_{prop.ofs}_{save_name}_forecast_b_'
        f'stride-{stride_sig}_{prop.ofsfiletype}.csv',
    )

    stn_out = station_bins[
        [
            'station_id',
            'station_name',
            'provider',
            'bin_start_hr',
            'bin_end_hr',
            'bin_width_hr',
            'rmse',
            'bias',
            'n_points',
            'n_cycles',
        ]
    ].sort_values(['station_id', 'bin_start_hr']).copy()
    stn_out['horizon_bin'] = (
        stn_out['bin_start_hr'].astype(str)
        + '-'
        + stn_out['bin_end_hr'].astype(str)
        + 'h'
    )
    stn_out['cycle_stride'] = stride_sig
    stn_out.to_csv(stn_csv, index=False)

    dom_out = domain_bins[
        [
            'bin_start_hr',
            'bin_end_hr',
            'bin_width_hr',
            'rmse',
            'bias',
            'n_points',
            'n_stations',
            'n_cycles',
        ]
    ].copy()
    dom_out['horizon_bin'] = (
        dom_out['bin_start_hr'].astype(str)
        + '-'
        + dom_out['bin_end_hr'].astype(str)
        + 'h'
    )
    dom_out['cycle_stride'] = stride_sig
    dom_out.to_csv(dom_csv, index=False)
    logger.info(
        'Saved forecast-horizon RMSE CSV tables (%dh bins): %s and %s',
        bin_width_hr,
        stn_csv,
        dom_csv,
    )
    return station_bins, bin_width_hr


def emit_horizon_rmse_scorecards(
    collected_by_var: dict[str, tuple[pd.DataFrame, int]],
    prop,
    stride_sig: str,
    logger: Logger,
) -> None:
    """Emit a single ``make_flag_images``-formatted Matplotlib PNG scorecard
    across all assessed variables (``wl``, ``temp``, ``salt``, ``cu``):
    ``{ofs}_rmse_scorecard_horizonbins_stride-{stride}_{filetype}.png``
    """
    if not collected_by_var:
        return

    out_dir = str(
        getattr(prop, 'visuals_horizon_path', None)
        or getattr(prop, 'visuals_1d_station_path', None)
        or '.'
    )
    os.makedirs(out_dir, exist_ok=True)

    # Include all assessed variables (wl, temp, salt, cu) in a single 1 x n_vars figure,
    # collapsing multi-bin ADCP current stations to 1 representative bin per station.
    var_order = [v for v in ('wl', 'temp', 'salt', 'cu') if v in collected_by_var]
    var_entries = []
    for nv in var_order:
        s_bins, bin_w = collected_by_var[nv]
        if nv == 'cu':
            s_bins = _select_one_bin_per_currents_station(s_bins, prop, logger)
            row_sort = _currents_row_sort_key
        else:
            row_sort = None
        if s_bins.empty:
            continue
        mat_df, count_df, col_labels = _pivot_station_matrix(
            s_bins, bin_w, row_sort=row_sort
        )
        if not mat_df.empty:
            var_entries.append((nv, mat_df, count_df, col_labels, bin_w))

    if not var_entries:
        return

    # Remove any leftover per-station currents PNGs from earlier runs so old
    # split files do not linger alongside the unified scorecard.
    legacy_prefix = f'{prop.ofs}_rmse_scorecard_currents_'
    legacy_suffix = f'_horizonbins_stride-{stride_sig}_{prop.ofsfiletype}.png'
    try:
        for fname in os.listdir(out_dir):
            if fname.startswith(legacy_prefix) and fname.endswith(legacy_suffix):
                try:
                    os.remove(os.path.join(out_dir, fname))
                    logger.info(
                        'Removed superseded per-station currents scorecard: %s',
                        fname,
                    )
                except OSError:
                    pass
    except OSError:
        pass

    out_png = os.path.join(
        out_dir,
        f'{prop.ofs}_rmse_scorecard_horizonbins_'
        f'stride-{stride_sig}_{prop.ofsfiletype}.png',
    )
    _render_matplotlib_scorecard(
        prop=prop,
        logger=logger,
        var_entries=var_entries,
        output_file=out_png,
        stride_sig=stride_sig,
        left_margin=0.18 if len(var_entries) == 1 else 0.09,
        title_fontsize=18,
        cbar_frac=1.0,
        cbar_gap=0.03,
    )
