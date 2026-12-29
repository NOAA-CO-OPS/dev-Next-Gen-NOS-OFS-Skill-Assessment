"""
Shared plotting utility functions for OFS skill assessment visualizations.

This module contains common utility functions used across multiple visualization
modules. Functions handle color palettes, marker styles, plot titles, error ranges,
and data gap detection.

Key Features:
    - Cubehelix color palettes (colorblind-accessible)
    - Marker symbol management for multiple time series
    - Plot title generation with station metadata
    - Target error range retrieval from configuration
    - Data gap detection for gap handling in plots

Functions:
    make_cubehelix_palette: Generate accessibility-optimized color palette
    get_markerstyles: Get list of distinct marker symbols
    get_title: Generate formatted plot title with metadata
    get_error_range: Retrieve target error ranges for variables
    find_max_data_gap: Find maximum consecutive NaN gap in data

Author: AJK
Created: Extracted from create_1dplot.py for modularity
"""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime
from math import ceil
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import requests
import seaborn as sns

from ofs_skill.obs_retrieval.currents_bins_override import (
    split_virtual_currents_id,
)
from ofs_skill.obs_retrieval.retrieve_t_and_c_station import get_station_depth
from ofs_skill.obs_retrieval.utils import resolve_asset_path
from ofs_skill.skill_assessment import nos_metrics

if TYPE_CHECKING:
    from logging import Logger

    from plotly.graph_objects import Figure


def make_cubehelix_palette(
    ncolors: int,
    start_val: float,
    rot_val: float,
    light_val: float
) -> tuple[list[str], list]:
    """
    Create custom cubehelix color palette for accessible plotting.

    The cubehelix palette linearly varies hue AND intensity so colors can be
    distinguished in greyscale, improving accessibility for colorblind users
    and printed materials.

    Args:
        ncolors: Number of discrete colors in palette (1 to ~1000)
                Should correspond to number of time series in plot
        start_val: Starting hue for color palette (0.0 to 3.0)
        rot_val: Rotations around hue wheel over palette range
                Larger absolute values = more different colors
                Can be positive or negative
        light_val: Intensity of lightest color (0.0=darker to 1.0=lighter)

    Returns:
        Tuple containing:
            - palette_hex: List of color values as HEX strings
            - palette_rgb: List of color values as RGB tuples

    Example:
        >>> palette_hex, palette_rgb = make_cubehelix_palette(5, 2.5, 0.9, 0.65)
        >>> len(palette_hex)
        5

    References:
        https://seaborn.pydata.org/generated/seaborn.cubehelix_palette.html
    """
    palette_rgb = sns.cubehelix_palette(
        n_colors=ncolors, start=start_val, rot=rot_val, gamma=1.0,
        hue=0.8, light=light_val, dark=0.15, reverse=False, as_cmap=False
    )
    # Convert RGB to HEX numbers (easier to handle than RGB)
    palette_hex = palette_rgb.as_hex()
    return palette_hex, palette_rgb


def get_markerstyles() -> list[str]:
    """
    Get list of marker symbols for multi-series plots.

    Returns a predefined list of distinct marker symbols that can be assigned
    to different time/data series in plots. This ensures each series has a
    unique visual marker.

    Returns:
        List of marker symbol names compatible with Plotly

    Example:
        >>> markers = get_markerstyles()
        >>> markers[0]
        'circle'

    Notes:
        - Returns 7 distinct marker types
        - Can be extended if more series types are needed
        - Previously used SymbolValidator but simplified to fixed list
    """
    return ['circle', 'square', 'diamond', 'cross', 'x', 'triangle-up', 'pentagon']


def model_cycle_label(filename) -> str:
    """Model cycle for hover text, from a filename-key entry.

    ``cbofs.t00z.20260101.stations.nowcast.nc`` gives ``01-01-2026 t00z``.
    STOFS names have no date, so it comes from the date directory:
    ``stofs_3d_pac.20261216/stofs_3d_pac.t12z.points.cwl.nc`` gives
    ``12-16-2026 t12z``. Without a date only the cycle is returned, and a
    missing entry (NaN) gives an empty string.
    """
    if not isinstance(filename, str):
        return ''
    folder, _, basename = filename.rpartition('/')
    parts = basename.split('.')
    for text in (parts[2], folder.rpartition('.')[2]):
        try:
            date = datetime.strptime(text, '%Y%m%d')
        except ValueError:
            continue
        return f"{date.strftime('%m-%d-%Y')} {parts[1]}"
    return parts[1]


def get_title(
    prop,
    node: str,
    station_id: tuple,
    name_var: str,
    logger: Logger
) -> str:
    """
    Generate formatted HTML plot title with station and run metadata.

    Creates a multi-line title including OFS name, station information,
    node ID (with the station-to-node great-circle distance in km when
    it can be resolved from the ctl files), NWS ID (for CO-OPS
    water-level / temp / salt stations), and date range. For currents
    plots (``name_var == 'cu'``) the title also carries an
    ``Obs depth / Model depth`` annotation produced by
    :func:`_build_depth_line`, with a ``Bin NN`` prefix for CO-OPS
    per-bin ADCP virtual IDs.

    Args:
        prop: Properties object containing run configuration.
            Must have: ``start_date_full``, ``end_date_full``, ``ofs``,
            and (for currents) ``control_files_path`` so the depth line
            can resolve obs/model depths from the station and model
            ctl files.
        node: Model node identifier (integer index as string).
        station_id: Tuple of (station_number, station_name, source).
            For ADCP per-bin plots ``station_number`` is the virtual ID
            ``{parent}_b{NN}``.
        name_var: Variable name. Controls whether the NWS SHEF lookup
            runs (wl/temp/salt) or the currents depth annotation runs
            (cu).
        logger: Logger instance for error messages.

    Returns:
        HTML-formatted title string with bold headers and proper spacing.

    Example:
        >>> title = get_title(prop, '123',
        ...     ('8454000', 'Providence', 'CO-OPS'), 'wl', logger)

    Notes:
        - Handles both ISO format (YYYY-MM-DDTHH:MM:SSZ) and legacy format.
        - Retrieves NWS SHEF code from NOAA API for CO-OPS non-currents
          stations.
        - Uses non-breaking spaces (&nbsp;) for proper spacing in HTML.
    """
    # If incoming date format is YYYY-MM-DDTHH:MM:SSZ, remove 'Z' and 'T'
    if 'Z' in prop.start_date_full and 'Z' in prop.end_date_full:
        start_date = prop.start_date_full.replace('Z', '')
        end_date = prop.end_date_full.replace('Z', '')
        start_date = start_date.replace('T', ' ')
        end_date = end_date.replace('T', ' ')
    # If the format is YYYYMMDD-HH:MM:SS, format correctly
    else:
        start_date = datetime.strptime(prop.start_date_full, '%Y%m%d-%H:%M:%S')
        end_date = datetime.strptime(prop.end_date_full, '%Y%m%d-%H:%M:%S')
        start_date = start_date.strftime('%Y-%m-%d %H:%M:%S')
        end_date = end_date.strftime('%Y-%m-%d %H:%M:%S')

    # Get the NWS ID (shefcode) if CO-OPS station
    # All CO-OPS stations have 7-digit ID
    if station_id[2] == 'CO-OPS' and name_var != 'cu':
        metaurl = 'https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/' +\
            str(station_id[0]) + '.json?units=metric'
        try:
            with urllib.request.urlopen(metaurl) as url:
                metadata = json.load(url)
            nws_id = metadata['stations'][0]['shefcode']
        except Exception as e:
            logger.error(f'Exception in get_title when getting nws id: {e}')
            nws_id = 'NA'
        nwsline = f'NWS ID:&nbsp;{nws_id}'
    else:
        nwsline = ''

    # Station-to-node distance, shown inline right after the node ID so
    # readers can judge how representative the matched node is.
    node_dist = build_node_dist_fragment(
        prop, station_id, name_var, logger
    )
    # Currents plots get an explicit "Obs depth | Model depth" annotation.
    # For CO-OPS ADCP virtual IDs (``{parent}_b{NN}``) a "Bin NN" prefix
    # is included. Obs depth is resolved from the CO-OPS bins endpoint
    # (with distance fallback for PICS bins); model depth comes from the
    # model_station.ctl last column (list_of_depths).
    depth_line = _build_depth_line(
        prop, station_id, name_var, logger
    )
    # Below the depth line: ADCP orientation / type (Side-Looking,
    # Upward-Looking, …) for CO-OPS currents stations only.
    adcp_type_line = _build_adcp_type_line(
        prop, station_id, name_var, logger
    )

    return f'<b>NOAA/NOS OFS Skill Assessment<br>' \
            f'{station_id[2]} station:&nbsp;{station_id[1]} ' \
            f'({station_id[0]})<br>' \
            f'OFS:&nbsp;{prop.ofs.upper()}&nbsp;&nbsp;&nbsp;Node ID:&nbsp;' \
            f'{node}{node_dist}&nbsp;&nbsp;&nbsp;' \
            + nwsline + depth_line + adcp_type_line + \
            f'<br>From:&nbsp;{start_date}' \
            f'&nbsp;&nbsp;&nbsp;To:&nbsp;' \
            f'{end_date}<b>'


def count_title_lines(title: str) -> int:
    """Return the number of visual lines an HTML plot title occupies.

    Titles built by :func:`get_title` use ``<br>`` tags to break the
    header, station, OFS/node, optional depth and ADCP-type lines, and
    the date range onto separate rows. Currents (``cu``) titles can add
    up to two extra rows (a depth line and an ADCP-type line) that
    scalar titles never have, so a fixed top margin tuned for scalar
    plots is too small and the title collides with the horizontal
    legend (issue #221).

    A title with N ``<br>`` separators spans N+1 lines. Empty inserts
    (e.g. an omitted depth/ADCP line) never emit a ``<br>``, so this
    count reflects the rows actually rendered.
    """
    if not title:
        return 1
    return title.count('<br>') + 1


# Pixel geometry of the band above the plot area. The title hangs from
# TITLE_TOP_PX in container space and grows downward; the horizontal
# legend stands on the plot area and grows upward. Only the top margin
# separates them, so it has to hold both blocks plus a visible gap or
# they meet in the middle (issue #136).
TITLE_TOP_PX = 20
TITLE_LINE_PX = 19          # 14 px title font x plotly's 1.3 line spacing
TITLE_LEGEND_GAP_PX = 14
LEGEND_ROW_PX = 22          # 12 px legend font x 1.3 plus the 5 px item gap
# Plotly reserves itemwidth (30) + 2 x itemGap (5) beside every entry,
# and puts another 5 px between entries.
LEGEND_ITEM_PAD_PX = 40
LEGEND_ITEM_GAP_PX = 5
# Per-character advance at 12 px. Sized for the widest of the fonts a
# browser substitutes when Open Sans is not installed rather than for
# Open Sans itself, because under-estimating text width under-reserves
# the band and brings the collision back.
LEGEND_CHAR_PX = 7.2


def legend_wrap_width_px(fig_width: int) -> float:
    """Width a horizontal legend wraps at, in pixels.

    Only valid for the anchoring the 1D time-series plots use
    (``x < 0``, ``xanchor='left'``, ``y > 1``): plotly then wraps at the
    left margin plus the plot width rather than at the plot width alone.
    Assumes the left/right margins are plotly's 80 px default, which is
    true at every caller today — a site that sets ``margin.l``/``r``
    needs its own width.
    """
    return fig_width - 80


def estimate_legend_rows(labels: list, max_width_px: float) -> int:
    """Rows a horizontal legend wraps the given entry labels onto.

    The row count follows the total width of the entry text, not the
    number of whichcasts. Once the entries do not all fit on one row
    plotly lays them out in uniform columns as wide as the widest entry,
    so one long label costs every column its width.

    Text width is deliberately rounded up: over-estimating costs a few
    pixels of plot area, under-estimating brings back the collision this
    sizing exists to prevent.
    """
    if not labels:
        return 0
    widths = [
        LEGEND_ITEM_PAD_PX + LEGEND_CHAR_PX * len(str(label))
        for label in labels
    ]
    single_row = sum(widths) + LEGEND_ITEM_GAP_PX * (len(widths) - 1)
    if single_row < max_width_px:
        return 1
    column_px = max(widths) + LEGEND_ITEM_GAP_PX
    per_row = max(1, int(max_width_px // column_px))
    return ceil(len(widths) / per_row)


def title_y_container(fig_height: float) -> float:
    """Container-space ``layout.title.y`` for a fixed pixel top offset.

    ``title.yref`` defaults to ``'container'``, so a hard-coded fraction
    moves the title as the figure height changes — which matters where
    the height scales with the number of plotted rows.
    """
    return 1.0 - TITLE_TOP_PX / fig_height


def top_margin_px(
    n_title_lines: int,
    n_legend_rows: int,
    fig_height: float,
    legend_yoffset: float,
    bottom_margin: int = 100,
) -> int:
    """Top margin that fits an n-line title above an n-row legend.

    The legend's bottom edge sits ``legend_yoffset - 1`` of the plot
    height above the plot area, so that slice of the band is unusable by
    either block and has to be added back.
    """
    title_block = TITLE_TOP_PX + n_title_lines * TITLE_LINE_PX
    legend_block = n_legend_rows * LEGEND_ROW_PX
    legend_lift = (legend_yoffset - 1.0) * (fig_height - bottom_margin)
    return ceil(
        title_block + TITLE_LEGEND_GAP_PX + legend_block + legend_lift
    )


def apply_title_band(
    fig: Figure,
    title_text: str,
    fig_height: float,
    fig_width: int,
    legend_yoffset: float,
    legend_rows: int | None = None,
    bottom_margin: int = 100,
    min_margin: int = 0,
) -> int:
    """Size the band above the plot area and apply it to ``fig``.

    Call this *after* the figure's own ``update_layout``: it owns
    ``margin.t`` and ``title.y`` so no site can compute the band and
    then quietly overwrite it with a stale literal (issue #136).

    ``legend_rows`` defaults to the rows the figure's own legend entries
    wrap onto. Pass a count where the block sharing the band is not the
    legend - the currents plots put a caption there instead - and
    ``min_margin`` where the band must not shrink below a known-good
    value. Returns the top margin it applied, in pixels.
    """
    if legend_rows is None:
        labels = [
            trace.name for trace in fig.data
            if trace.name and trace.showlegend is not False
        ]
        legend_rows = estimate_legend_rows(
            labels, legend_wrap_width_px(fig_width)
        )
    tmargin = max(
        min_margin,
        top_margin_px(
            count_title_lines(title_text),
            legend_rows,
            fig_height,
            legend_yoffset,
            bottom_margin,
        ),
    )
    fig.update_layout(margin_t=tmargin, title_y=title_y_container(fig_height))
    return tmargin


_COOPS_MDAPI_URL = 'https://api.tidesandcurrents.noaa.gov/mdapi/prod/'

# Cache parsed model_station.ctl lookups keyed by file path so we read
# each file at most once per process.
_MODEL_CTL_CACHE: dict[str, dict[str, float]] = {}

# Cache obs-side station.ctl parses:
#   {ctl_path: {station_id: (depth_m, hfb_m, mounting_type)}}.
_OBS_CTL_CACHE: dict[str, dict[str, tuple[float, float, str]]] = {}

# Cache station <-> node coordinate parses used for the title's
# station-to-node distance annotation:
#   {ctl_path: {station_id: (lat_deg, lon_deg)}}.
_MODEL_CTL_COORD_CACHE: dict[str, dict[str, tuple[float, float]]] = {}
_OBS_CTL_COORD_CACHE: dict[str, dict[str, tuple[float, float]]] = {}


def _invalidate_obs_station_depths(ctl_path: str) -> None:
    """Drop a cached parse so the next read re-parses the file on disk.

    ``_resolve_side_looking_depths`` (model-CTL writer) rewrites the
    obs station.ctl mid-pipeline to back-patch resolved depths for
    side-looking ADCPs; without this hook a plotting call that
    happened earlier in the same process would otherwise read the
    pre-backpatch (depth=0) entry from cache and produce a misleading
    plot title. The coordinate cache for the same file is dropped too,
    so every cached parse of a rewritten obs ctl is refreshed together.
    """
    _OBS_CTL_CACHE.pop(ctl_path, None)
    _OBS_CTL_COORD_CACHE.pop(ctl_path, None)


def _load_obs_station_depths(
    ctl_path: str,
) -> dict[str, tuple[float, float, str]]:
    """Return ``{station_id: (obs_depth_m, hfb_m, mounting_type)}`` from a CTL.

    Station control file format (2 lines per station)::

        <id> <source_id> "<name>"
          <lat> <lon> <zdiff> <obs_depth> <shift> [<hfb> [<mounting_type>]]

    The 4th space-separated token on the coord line is the observation
    depth in meters. The optional 6th token is ``height_from_bottom``
    (non-zero only for CO-OPS side-looking ADCPs); the optional 7th
    token is the canonical mounting symbol
    (``side``/``up``/``down``/``unknown``). Both are missing on legacy
    CTL files written before this change — defaults are 0.0 / ``''``.
    """
    if ctl_path in _OBS_CTL_CACHE:
        return _OBS_CTL_CACHE[ctl_path]
    result: dict[str, tuple[float, float, str]] = {}
    if not os.path.isfile(ctl_path):
        _OBS_CTL_CACHE[ctl_path] = result
        return result
    try:
        with open(ctl_path, encoding='utf-8') as fh:
            lines = fh.read().splitlines()
        for i in range(0, len(lines) - 1, 2):
            head = lines[i].split()
            coord = lines[i + 1].split()
            if not head or len(coord) < 4:
                continue
            station_id = head[0]
            try:
                depth = float(coord[3])
            except (TypeError, ValueError):
                continue
            hfb = 0.0
            if len(coord) >= 6:
                try:
                    hfb = float(coord[5])
                except (TypeError, ValueError):
                    hfb = 0.0
            mounting = ''
            if len(coord) >= 7:
                # Canonicalised at write time by
                # ``write_obs_ctlfile._emit_coops_currents_entries``.
                token = coord[6].strip().lower()
                if token in ('side', 'up', 'down'):
                    mounting = token
                # 'unknown' / anything else stays empty so the caller
                # gracefully omits the ADCP-type label.
            result[station_id] = (depth, hfb, mounting)
    except OSError:
        pass
    _OBS_CTL_CACHE[ctl_path] = result
    return result


def _load_model_station_depths(ctl_path: str) -> dict[str, float]:
    """Return ``{station_id: model_depth_m}`` parsed from a model ctl file.

    The model control file format is::

        <node> <layer> <lat> <lon> <station_id> <model_depth>

    and ``list_of_depths`` (the last column) is the depth of the nearest
    model layer that the paired data was sampled from. Missing files or
    malformed lines yield an empty dict.
    """
    if ctl_path in _MODEL_CTL_CACHE:
        return _MODEL_CTL_CACHE[ctl_path]
    result: dict[str, float] = {}
    if not os.path.isfile(ctl_path):
        _MODEL_CTL_CACHE[ctl_path] = result
        return result
    try:
        with open(ctl_path, encoding='utf-8') as fh:
            for raw in fh:
                parts = raw.split()
                if len(parts) < 6:
                    continue
                try:
                    result[parts[-2]] = float(parts[-1])
                except (TypeError, ValueError):
                    continue
    except OSError:
        pass
    _MODEL_CTL_CACHE[ctl_path] = result
    return result


# Spherical-Earth radius shared with the station-matching layer in
# ``model_processing.indexing`` (which derives its km-per-degree constant
# from the same sphere), so the title annotation agrees with the
# ``station_match_max_dist_km`` cutoff.
_EARTH_RADIUS_KM = 6371.0


def _haversine_km(
    lat1: float, lon1: float, lat2: float, lon2: float,
) -> float:
    """Great-circle distance in km between two lat/lon points (degrees).

    Uses the haversine formula on a spherical Earth
    (R = ``_EARTH_RADIUS_KM``) — the same approximation the
    station-matching layer in ``model_processing.indexing`` uses, so the
    title annotation agrees with the matching cutoff. The formula is
    periodic in longitude, so mixed -180..180 / 0..360 conventions are
    handled without explicit wrapping.
    """
    lat1_r, lon1_r, lat2_r, lon2_r = map(
        np.radians, (lat1, lon1, lat2, lon2))
    hav = (
        np.sin((lat2_r - lat1_r) / 2.0) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r)
        * np.sin((lon2_r - lon1_r) / 2.0) ** 2
    )
    return float(2.0 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(hav)))


def _load_model_node_coords(ctl_path: str) -> dict[str, tuple[float, float]]:
    """Return ``{station_id: (node_lat, node_lon)}`` from a model ctl file.

    The model control file format is::

        <node> <layer> <lat> <lon> <station_id> <shift/depth>

    where ``<lat>``/``<lon>`` are the coordinates of the matched model
    node (fields files) or model station point (stations files) — every
    writer branch in ``write_ofs_ctlfile`` emits the model-side
    coordinates, not the observation station's. Missing files or
    malformed lines yield an empty dict.
    """
    if ctl_path in _MODEL_CTL_COORD_CACHE:
        return _MODEL_CTL_COORD_CACHE[ctl_path]
    result: dict[str, tuple[float, float]] = {}
    # Only successful reads are cached: a missing file or transient read
    # error must not pin an empty parse for the rest of the process (the
    # ctl file may appear, or the read succeed, on a later call).
    if not os.path.isfile(ctl_path):
        return result
    try:
        with open(ctl_path, encoding='utf-8') as fh:
            for raw in fh:
                parts = raw.split()
                if len(parts) < 6:
                    continue
                try:
                    result[parts[-2]] = (float(parts[2]), float(parts[3]))
                except (TypeError, ValueError):
                    continue
    except OSError:
        return result
    _MODEL_CTL_COORD_CACHE[ctl_path] = result
    return result


def _load_obs_station_coords(ctl_path: str) -> dict[str, tuple[float, float]]:
    """Return ``{station_id: (lat, lon)}`` parsed from an obs station.ctl.

    Station control file format (2 lines per station)::

        <id> <source_id> "<name>"
          <lat> <lon> <zdiff> <obs_depth> <shift> [...]

    Missing files or malformed entries yield an empty dict.
    """
    if ctl_path in _OBS_CTL_COORD_CACHE:
        return _OBS_CTL_COORD_CACHE[ctl_path]
    result: dict[str, tuple[float, float]] = {}
    # Only successful reads are cached (see _load_model_node_coords).
    if not os.path.isfile(ctl_path):
        return result
    try:
        with open(ctl_path, encoding='utf-8') as fh:
            lines = fh.read().splitlines()
        for i in range(0, len(lines) - 1, 2):
            head = lines[i].split()
            coord = lines[i + 1].split()
            if not head or len(coord) < 2:
                continue
            try:
                result[head[0]] = (float(coord[0]), float(coord[1]))
            except (TypeError, ValueError):
                continue
    except OSError:
        return result
    _OBS_CTL_COORD_CACHE[ctl_path] = result
    return result


def get_station_node_distance_km(
    prop, station_id_val: str, name_var: str,
) -> float | None:
    """Great-circle distance (km) between a station and its matched node.

    Resolves the observation station's coordinates from
    ``{ofs}_{name_var}_station.ctl`` and the matched model node/point
    coordinates from ``{ofs}_{name_var}_model_station.ctl`` /
    ``{ofs}_{name_var}_model.ctl`` in ``prop.control_files_path``, then
    returns the haversine distance between them. The ctl file matching
    ``prop.ofsfiletype`` is preferred, so in a directory where both a
    stations and a fields run have written ctl files the distance always
    reflects the current run's matched location. Returns ``None`` when
    either coordinate cannot be resolved (missing/blank ctl file,
    unknown station ID) so callers can silently omit the annotation.
    """
    ctl_dir = getattr(prop, 'control_files_path', None)
    if not ctl_dir:
        return None

    obs_coords = _load_obs_station_coords(
        os.path.join(ctl_dir, f'{prop.ofs}_{name_var}_station.ctl')
    ).get(str(station_id_val))
    if obs_coords is None:
        return None

    # _model_station.ctl is written by stations runs, _model.ctl by fields
    # runs; try the current run's filetype first.
    if getattr(prop, 'ofsfiletype', '') == 'fields':
        suffixes = ('_model.ctl', '_model_station.ctl')
    else:
        suffixes = ('_model_station.ctl', '_model.ctl')

    node_coords = None
    for suffix in suffixes:
        node_coords = _load_model_node_coords(
            os.path.join(ctl_dir, f'{prop.ofs}_{name_var}{suffix}')
        ).get(str(station_id_val))
        if node_coords is not None:
            break
    if node_coords is None:
        return None

    return _haversine_km(*obs_coords, *node_coords)


def build_node_dist_fragment(prop, station_id, name_var, logger) -> str:
    """HTML fragment with the station-to-node distance for plot titles.

    Rendered inline right after the node ID, e.g.
    ``&nbsp;(2.3&nbsp;km&nbsp;from&nbsp;station)``. Distances that
    round to zero at one decimal are shown as ``<0.1 km``. Returns an
    empty string when the distance cannot be resolved — the title must
    never break over a missing annotation (hence the deliberately broad
    catch below).
    """
    try:
        dist_km = get_station_node_distance_km(
            prop, station_id[0], name_var)
    except Exception as ex:  # pylint: disable=broad-exception-caught
        logger.error(
            'Exception resolving station-to-node distance for %s: %s',
            station_id[0], ex)
        return ''
    if dist_km is None:
        return ''
    dist_str = '&lt;0.1' if dist_km < 0.05 else f'{dist_km:.1f}'
    return f'&nbsp;({dist_str}&nbsp;km&nbsp;from&nbsp;station)'


def _lookup_obs_depth(
    station_id_tuple, prop, name_var, logger,
) -> tuple[int | None, float, str] | None:
    """Return ``(bin_num, obs_depth_m, mounting_type)`` for a cu station.

    Source-of-truth precedence:

    1. **Obs station.ctl** (``{parent}_{name_var}_station.ctl``) — the
       canonical artefact written by ``_emit_coops_currents_entries``.
       The 7th coord-line token carries the mounting symbol
       (``side``/``up``/``down``/``unknown``); the 4th token is the
       depth (back-patched by ``_resolve_side_looking_depths`` for
       side-looking PICS ADCPs whose MDAPI per-bin ``depth`` is null).
    2. **MDAPI bins endpoint** — used only when the CTL did not carry
       the station (e.g. an out-of-band lookup before the CTL was
       written). Per-bin ``depth`` is always populated for up/down
       ADCPs but is null for side-looking; the helper does not invent
       an orientation here, leaving classification for the CTL-driven
       call site.

    Returns ``None`` when no depth can be resolved. ``bin_num`` is
    ``None`` for non-virtual IDs (NDBC/USGS/CHS).
    """
    parent_id_str, bin_num = split_virtual_currents_id(station_id_tuple[0])
    parent_id: str | None = parent_id_str if bin_num is not None else None

    # CTL is checked first — it embeds the canonical mounting symbol
    # and the depth resolution that the model-CTL writer has already
    # finalised (including the side-looking back-patch).
    ctl_dir = getattr(prop, 'control_files_path', None)
    if ctl_dir:
        ctl_path = os.path.join(
            ctl_dir, f'{prop.ofs}_{name_var}_station.ctl')
        table = _load_obs_station_depths(ctl_path)
        entry = table.get(str(station_id_tuple[0]))
        if entry is not None:
            depth_val, _hfb, mounting = entry
            return bin_num, float(depth_val), mounting

    # MDAPI fallback — only reached when the CTL did not contain the
    # station. We DO NOT default mounting to 'up' or invent 'side-looking'
    # here; that was the issue #141 root cause (every downward-looking
    # station was silently mislabelled).
    if bin_num is not None and station_id_tuple[2] == 'CO-OPS':
        try:
            payload = get_station_depth(
                parent_id, _COOPS_MDAPI_URL, logger)
        except (requests.exceptions.RequestException,
                ValueError, KeyError, TypeError) as exc:
            logger.warning(
                'Bin metadata lookup failed for %s: %s',
                station_id_tuple[0], exc)
            payload = None

        if payload and payload.get('bins'):
            for entry in payload['bins']:
                try:
                    entry_num = entry.get('num', entry.get('bin'))
                    if entry_num is None or int(entry_num) != bin_num:
                        continue
                    depth_val = entry.get('depth')
                    if depth_val is not None:
                        return bin_num, float(depth_val), ''
                except (TypeError, ValueError):
                    continue

    return None


def _build_depth_line(prop, station_id, name_var, logger):
    """HTML fragment showing obs + model depth (+ bin number) for cu plots.

    Returns an empty string for non-currents plots or when no depth info
    can be resolved. Format::

        <br>Bin NN — Obs depth X.X m  —  Model depth Y.Y m
    """
    if name_var != 'cu':
        return ''

    obs_info = _lookup_obs_depth(station_id, prop, name_var, logger)
    bin_num = None
    obs_depth: float | None = None
    if obs_info is not None:
        bin_num, obs_depth, _orientation = obs_info

    # Resolve model depth from the model_station.ctl / model.ctl file.
    model_depth: float | None = None
    ctl_dir = getattr(prop, 'control_files_path', None)
    if ctl_dir:
        for suffix in ('_model_station.ctl', '_model.ctl'):
            ctl_path = os.path.join(
                ctl_dir, f'{prop.ofs}_{name_var}{suffix}')
            table = _load_model_station_depths(ctl_path)
            if str(station_id[0]) in table:
                model_depth = table[str(station_id[0])]
                break

    if obs_depth is None and model_depth is None:
        return ''

    parts = []
    if bin_num is not None:
        parts.append(f'Bin&nbsp;{bin_num:02d}')
    if obs_depth is not None:
        parts.append(
            f'Obs&nbsp;depth&nbsp;{abs(obs_depth):.1f}&nbsp;m')
    if model_depth is not None:
        parts.append(
            f'Model&nbsp;depth&nbsp;{abs(model_depth):.1f}&nbsp;m')

    return '<br>' + '&nbsp;—&nbsp;'.join(parts)


def _format_adcp_orientation_label(raw: str) -> str:
    """Map a canonical mounting symbol to a human-readable ADCP type.

    Expected canonical inputs (written into the obs CTL 7th token by
    ``_emit_coops_currents_entries``): ``side``, ``up``, ``down``,
    ``unknown``. Legacy free-form MDAPI strings (``horizontal``,
    ``upward``, ...) are still recognised for backward compatibility
    with stale CTL files. Returns ``''`` when the input is empty,
    ``'unknown'``, or unrecognised — better silence than wrong
    attribution (issue #141).
    """
    if not raw:
        return ''
    low = raw.strip().lower()
    if not low or low == 'unknown':
        return ''
    if low == 'side' or low.startswith('horiz') or 'side' in low or \
            low == 'h':
        return 'Side-Looking ADCP'
    if low == 'up' or low.startswith('upward') or low == 'u':
        return 'Upward-Looking ADCP (bottom-mounted)'
    if low == 'down' or low.startswith('downward') or low == 'd':
        return 'Downward-Looking ADCP (top-mounted)'
    if low.startswith('vert') or low == 'v':
        return 'Vertical ADCP'
    return ''


def _build_adcp_type_line(prop, station_id, name_var, logger) -> str:
    """HTML fragment (``<br>Side-Looking ADCP``) for a CO-OPS ADCP station.

    Returns an empty string for non-currents plots, non-CO-OPS sources,
    or when the orientation cannot be resolved. ``_lookup_obs_depth`` is
    responsible for populating the raw orientation string (from MDAPI
    for vertical ADCPs, or from the station.ctl ``hfb`` presence for
    side-looking PICS ADCPs).
    """
    if name_var != 'cu':
        return ''
    if len(station_id) < 3 or station_id[2] != 'CO-OPS':
        return ''

    obs_info = _lookup_obs_depth(station_id, prop, name_var, logger)
    if obs_info is None:
        return ''
    label = _format_adcp_orientation_label(obs_info[2])
    if not label:
        return ''
    return f'<br>{label}'


def get_error_range(
    name_var: str,
    prop,
    logger: Logger
) -> tuple[float, float]:
    """
    Retrieve target error ranges for a given variable.

    Thin wrapper around ``nos_metrics.get_error_threshold`` that preserves
    the legacy ``(name_var, prop, logger)`` call signature used by all
    plotting modules.  If the CSV file does not exist, a default one is
    written so that downstream callers find it on subsequent runs.

    Args:
        name_var: Variable name ('salt', 'temp', 'wl', 'cu', 'ice_conc')
        prop: Properties object with path attribute for config location
        logger: Logger instance (unused but kept for consistency)

    Returns:
        Tuple of (X1, X2) where:
            - X1: Primary target error range
            - X2: Secondary target error range

    Default Values:
        - salt: X1=3.5, X2=0.5 (PSU)
        - temp: X1=3.0, X2=0.5 (°C)
        - wl: X1=0.15, X2=0.5 (m)
        - cu: X1=0.26, X2=0.5 (m/s)
        - ice_conc: X1=10, X2=0.5 (%)

    Example:
        >>> X1, X2 = get_error_range('wl', prop, logger)
        >>> X1
        0.15

    Notes:
        - Creates error_ranges.csv in conf/ if missing
        - File location: {prop.path}/conf/error_ranges.csv if present,
          otherwise conf/error_ranges.csv in the installation directory
    """
    config_path = resolve_asset_path(prop.path, 'conf', 'error_ranges.csv')

    # Delegate to the canonical implementation
    X1, X2 = nos_metrics.get_error_threshold(name_var, config_path)

    # Preserve legacy behaviour: write a default CSV when no file exists
    if not os.path.isfile(config_path):
        errordata = [
            ['salt', 3.5, 0.5],
            ['temp', 3, 0.5],
            ['wl', 0.15, 0.5],
            ['cu', 0.26, 0.5],
            ['ice_conc', 10, 0.5],
        ]
        df = pd.DataFrame(errordata, columns=['name_var', 'X1', 'X2'])
        df.to_csv(config_path, index=False)

    return X1, X2


def error_axis_limits(
    errors,
    x1: float,
    *,
    exceed_frac: float = 0.05,
) -> tuple[list[float], list[float]]:
    """
    Choose y-axis limits for the error time-series panel (issue #228).

    Default remains ``+/- 4 * x1``. When a significant fraction of the
    series falls outside that band, expand to the series min/max so
    clipped spikes remain visible.

    Args:
        errors: Iterable of model-minus-obs error values
        x1: Primary target error range for the variable
        exceed_frac: Fraction of points outside ``+/- 4*x1`` that triggers
            expansion (default 5%)

    Returns:
        ``(range, tickvals)`` suitable for Plotly ``yaxis`` config
    """
    default = 4.0 * float(x1)
    default_range = [-default, default]
    default_ticks = [
        -4 * x1, -3 * x1, -2 * x1, -x1, 0.0, x1, 2 * x1, 3 * x1, 4 * x1,
    ]

    arr = np.asarray(list(errors), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or float(np.mean(np.abs(arr) > default)) < exceed_frac:
        return default_range, default_ticks

    y_min = float(np.min(arr))
    y_max = float(np.max(arr))
    pad = 0.02 * max(y_max - y_min, default)
    y_min -= pad
    y_max += pad

    # Keep multiples of x1 that fall inside the expanded window.
    k_lo = int(np.floor(y_min / x1))
    k_hi = int(np.ceil(y_max / x1))
    ticks = [k * x1 for k in range(k_lo, k_hi + 1)]
    if len(ticks) > 11:
        step = int(np.ceil(len(ticks) / 9))
        ticks = [k * x1 for k in range(k_lo, k_hi + 1, step)]
        if 0.0 not in ticks and y_min <= 0.0 <= y_max:
            ticks.append(0.0)
            ticks.sort()

    return [y_min, y_max], ticks


def find_max_data_gap(arr: pd.Series) -> int:
    """
    Find maximum consecutive NaN gap in time series data.

    Identifies the longest sequence of consecutive NaN values in a pandas
    Series. Used to determine whether to connect gaps in line plots.

    Args:
        arr: Pandas Series containing data with potential NaN gaps

    Returns:
        Integer count of maximum consecutive NaNs

    Example:
        >>> import pandas as pd
        >>> data = pd.Series([1.0, 2.0, np.nan, np.nan, np.nan, 3.0])
        >>> find_max_data_gap(data)
        3

    Notes:
        - Returns 0 for empty arrays
        - A difference of 1 between NaN indices indicates consecutive gaps
        - Used to set connectgaps parameter in Plotly plots
    """
    if len(arr) == 0:
        return 0

    # Find indices of nans. Then difference indices to locate consecutive nans
    # A difference of 1 means consecutive nans, and a data gap is present
    gap_check = (np.diff(np.argwhere(arr.isnull()), axis=0))
    max_count = 0
    current_count = 0
    for x in gap_check:
        if x == 1:  # value of 1 indicates data gap
            current_count += 1
        else:
            max_count = max(max_count, current_count)
            current_count = 0
    max_count = max(max_count, current_count)  # Handle case where array ends with 1s
    return max_count
