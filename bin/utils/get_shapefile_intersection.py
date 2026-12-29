"""
Compute the spatial intersection of two to four OFS shapefiles and build an
observation-station inventory restricted to the common overlap region.

Outputs, written under the working directory given by -p:
    {ofs_extents_dir}/{ofs1}_{ofs2}[_{ofs3}[_{ofs4}]]_overlap.shp
    {control_files_dir}/inventory_all_{ofs1}_{ofs2}[_{ofs3}[_{ofs4}]]_overlap.csv

@author: PL
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

from ofs_skill.obs_retrieval.filter_inventory import filter_inventory
from ofs_skill.obs_retrieval.ofs_geometry import ofs_geometry
from ofs_skill.obs_retrieval.ofs_inventory_stations import retrieving_inventories
from ofs_skill.obs_retrieval.utils import (
    Utils,
    init_root_logger,
    resolve_asset_path,
)

_ORDINALS = ('first', 'second', 'third', 'fourth')
_LON_360_EPS = 1e-3
# Half-width (degrees) around the 180 deg antimeridian used to weld jagged
# unstructured-mesh triangle edges when converting [-180, 180] global extents
# (such as stofs_2d_glo) into [0, 360].
_ANTIMERIDIAN_WELD_BAND_DEG = 0.35


def _resolve_ofs_shapefile(ofs_name, shape_path):
    """Resolve {ofs_name}.shp inside shape_path and reject any value that
    escapes that directory via ``..`` or an absolute prefix."""
    base = Path(shape_path).resolve()
    candidate = (base / f'{ofs_name}.shp').resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError(
            f'OFS name {ofs_name!r} resolves outside {base}'
        ) from exc
    return candidate


def _normalize_shp_inputs(shp1, shp2, shp3, shp4, shps):
    """Normalize 2 to 4 OFS shapefile names while preserving 2-model naming."""
    if shps is not None:
        raw = [str(s).strip() for s in shps if s is not None and str(s).strip()]
    else:
        raw = [
            str(s).strip()
            for s in (shp1, shp2, shp3, shp4)
            if s is not None and str(s).strip()
        ]

    if len(raw) < 2 or len(raw) > 4:
        raise ValueError(
            f'Expected between 2 and 4 OFS shapefile names, got {len(raw)}.'
        )

    if len(raw) == 2:
        return raw

    unique = list(dict.fromkeys(raw))
    if len(unique) == 1:
        return [unique[0], unique[0]]
    return unique


def _ensure_wgs84_gdfs(gdfs, shp_names, logger):
    """Normalize all input GeoDataFrames to EPSG:4326 geographic degrees."""
    fallback_crs = next((g.crs for g in gdfs if g.crs is not None), None)
    out = []
    for name, gdf in zip(shp_names, gdfs):
        if gdf.crs is None:
            if fallback_crs is not None:
                logger.warning(
                    'Shapefile %s has no CRS; adopting CRS from sibling input.',
                    name,
                )
                gdf = gdf.set_crs(fallback_crs)
            else:
                gdf = gdf.set_crs(4326)
        if gdf.crs.to_epsg() != 4326:
            logger.info('Reprojecting %s to EPSG:4326...', name)
            gdf = gdf.to_crs(4326)
        out.append(gdf)
    return out


def _uses_0_360_longitudes(gdf):
    """Return True if gdf uses the [0, 360] longitude convention rather than [-180, 180].

    Requires minx >= -1.0 in addition to maxx > 180.001 so a global [-180, 180]
    shapefile with a small buffer overshoot (e.g. [-180.05, 180.05]) is still
    recognized as [-180, 180].
    """
    if gdf.empty:
        return False
    minx, _, maxx, _ = gdf.total_bounds
    return bool(minx >= -1.0 and maxx > 180.0 + _LON_360_EPS)


def _geom_180_to_360(geom, weld_band=_ANTIMERIDIAN_WELD_BAND_DEG):
    """Convert a [-180, 180] geometry into [0, 360], welding across 180 deg."""
    if geom is None or geom.is_empty:
        return geom
    if not geom.is_valid:
        geom = geom.buffer(0)

    minx, miny, maxx, maxy = geom.bounds
    if minx >= 0.0:
        return geom
    if maxx <= 0.0:
        return translate(geom, xoff=360.0)

    y_lo = min(-90.0, miny - 1.0)
    y_hi = max(90.0, maxy + 1.0)
    west = shapely.clip_by_rect(geom, minx - 1.0, y_lo, 0.0, y_hi)
    east = shapely.clip_by_rect(geom, 0.0, y_lo, maxx + 1.0, y_hi)
    west_shifted = translate(west, xoff=360.0) if not west.is_empty else west

    parts = [p for p in (east, west_shifted) if p is not None and not p.is_empty]

    # Unstructured global mesh shapefiles (such as stofs_2d_glo) omit or clip
    # triangles straddling +-180 deg, leaving a jagged triangle-width gap along
    # x = 180 even when individual vertices touch +-180.0. Bridge only latitudes
    # where ocean exists on BOTH sides of 180 deg so land holes (e.g. Chukotka,
    # Fiji) remain intact while the Pacific Ocean stays a single polygon.
    if not east.is_empty and not west_shifted.is_empty:
        east_band = shapely.clip_by_rect(
            east, 180.0 - weld_band, y_lo, 180.0 + 1e-6, y_hi
        )
        west_band = shapely.clip_by_rect(
            west_shifted, 180.0 - 1e-6, y_lo, 180.0 + weld_band, y_hi
        )
        if not east_band.is_empty and not west_band.is_empty:
            shifts = np.linspace(0.0, 2.0 * weld_band, 9)
            east_dilated = unary_union(
                [translate(east_band, xoff=float(dx)) for dx in shifts]
            )
            west_dilated = unary_union(
                [translate(west_band, xoff=float(-dx)) for dx in shifts]
            )
            seam_bridge = shapely.clip_by_rect(
                east_dilated.intersection(west_dilated),
                180.0 - weld_band,
                y_lo,
                180.0 + weld_band,
                y_hi,
            )
            if not seam_bridge.is_empty:
                parts.append(seam_bridge)

    merged = unary_union(parts)
    return merged if merged.is_valid else merged.buffer(0)


def _geom_360_to_180(geom):
    """Convert a non-antimeridian-crossing [0, 360] geometry back to [-180, 180]."""
    if geom is None or geom.is_empty:
        return geom
    if not geom.is_valid:
        geom = geom.buffer(0)

    minx, miny, maxx, maxy = geom.bounds
    if maxx <= 180.0:
        return geom
    if minx >= 180.0:
        return translate(geom, xoff=-360.0)

    y_lo = min(-90.0, miny - 1.0)
    y_hi = max(90.0, maxy + 1.0)
    east = shapely.clip_by_rect(geom, minx - 1.0, y_lo, 180.0, y_hi)
    west = shapely.clip_by_rect(geom, 180.0, y_lo, maxx + 1.0, y_hi)
    parts = []
    if not east.is_empty:
        parts.append(east)
    if not west.is_empty:
        parts.append(translate(west, xoff=-360.0))
    merged = unary_union(parts)
    return merged if merged.is_valid else merged.buffer(0)


def _harmonize_input_longitudes(gdfs, shp_names, logger):
    """Align longitude conventions when mixing [0, 360] and [-180, 180] extents."""
    flags_360 = [_uses_0_360_longitudes(g) for g in gdfs]
    if not any(flags_360):
        return gdfs, False

    aligned = []
    for name, gdf, is_360 in zip(shp_names, gdfs, flags_360):
        non_empty = [
            geom for geom in gdf.geometry if geom is not None and not geom.is_empty
        ]
        dissolved = unary_union(non_empty) if non_empty else None
        if not is_360 and dissolved is not None and not dissolved.is_empty:
            logger.info(
                'Converting %s extent from [-180, 180] to [0, 360] longitudes '
                'for dateline-consistent intersection...',
                name,
            )
            dissolved = _geom_180_to_360(dissolved)
        new_gdf = gpd.GeoDataFrame(
            {'geometry': [dissolved] if dissolved is not None else []},
            crs=gdf.crs,
        )
        aligned.append(new_gdf)
    return aligned, True


def _extract_Polygons(geom):
    """Return list of non-empty Polygon parts from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if not p.is_empty]
    if hasattr(geom, 'geoms'):
        polys = []
        for sub in geom.geoms:
            polys.extend(_extract_Polygons(sub))
        return polys
    return []


def _finalize_overlap_longitudes(intersection_gdf, worked_in_360, logger):
    """Dissolve overlap into a single 1-row feature and normalize output longitudes.

    IMPORTANT: Do NOT call .explode() on the returned GeoDataFrame. Downstream
    ofs_geometry reads only ``shape.shapeRecords()[0]``, so all polygon parts
    must live inside that single dissolved record.
    """
    polys = []
    for geom in intersection_gdf.geometry:
        polys.extend(_extract_Polygons(geom))
    if not polys:
        return intersection_gdf.iloc[0:0], 0

    merged = unary_union(polys)
    if not merged.is_valid:
        merged = merged.buffer(0)

    if worked_in_360 and not merged.is_empty:
        minx, miny, maxx, maxy = merged.bounds
        y_lo = min(-90.0, miny - 1.0)
        y_hi = max(90.0, maxy + 1.0)
        antimeridian_strip = box(180.0 - 0.05, y_lo, 180.0 + 0.05, y_hi)
        crosses_antimeridian = (
            minx < 180.0 - _LON_360_EPS
            and maxx > 180.0 + _LON_360_EPS
            and not merged.intersection(antimeridian_strip).is_empty
        )
        if crosses_antimeridian:
            logger.info(
                'Overlap crosses the 180° antimeridian; keeping [0, 360] '
                'longitude convention.'
            )
        elif maxx > 180.0:
            logger.info(
                'Overlap does not cross 180°; converting longitudes back to '
                '[-180, 180].'
            )
            merged = _geom_360_to_180(merged)

    final_polys = _extract_Polygons(merged)
    if not final_polys:
        return intersection_gdf.iloc[0:0], 0

    # Order MultiPolygon parts largest-area-first so the primary ocean domain
    # is always polygon 0.
    final_polys.sort(key=lambda p: p.area, reverse=True)
    single_geom = (
        final_polys[0] if len(final_polys) == 1 else MultiPolygon(final_polys)
    )
    out_gdf = gpd.GeoDataFrame(
        {'geometry': [single_geom]}, crs=intersection_gdf.crs
    )
    return out_gdf, len(final_polys)


def _largest_exterior_geo_tuple(intersection_gdf):
    """Build (ofs_mask, lat_1, lat_2, lon_1, lon_2) from the largest-area exterior ring."""
    polys = []
    for geom in intersection_gdf.geometry:
        polys.extend(_extract_Polygons(geom))
    if not polys:
        return None
    largest = max(polys, key=lambda p: p.area)
    ofs_mask = [(float(x), float(y)) for x, y in largest.exterior.coords]
    xs = [pt[0] for pt in ofs_mask]
    ys = [pt[1] for pt in ofs_mask]
    return ofs_mask, min(ys), max(ys), min(xs), max(xs)


# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-branches,too-many-statements
def get_shapefile_intersection(
    shp1=None,
    shp2=None,
    home_path=None,
    stationowner='co-ops,ndbc,usgs,chs',
    logger=None,
    config_file=None,
    *,
    shp3=None,
    shp4=None,
    shps=None,
):
    """Find the common overlap across 2 to 4 OFS shapefiles, write it as a new
    shapefile, then retrieve an observation-station inventory inside the overlap."""
    if home_path is None:
        raise TypeError(
            "get_shapefile_intersection() missing required argument: 'home_path'"
        )

    # --- Logger Setup ---
    if logger is None:
        logger = init_root_logger(home_path)

    logger.info('--- Starting Overlap Process ---')

    try:
        shp_names = _normalize_shp_inputs(shp1, shp2, shp3, shp4, shps)
    except ValueError as exc:
        logger.error('Invalid OFS argument list: %s', exc)
        sys.exit(1)

    dir_params = Utils(config_file).read_config_section('directories', logger)

    # --- Shapefile Setup & Loading ---
    # The input shapefiles are shipped assets, so they resolve from the working
    # directory first and the installation second. Everything this script
    # writes goes to the working directory only.
    shape_path = resolve_asset_path(home_path, dir_params['ofs_extents_dir'])
    output_shape_path = os.path.join(
        home_path, dir_params['ofs_extents_dir']
    )
    control_files_path = os.path.join(
        home_path, dir_params['control_files_dir']
    )

    shp_paths = []
    try:
        for name in shp_names:
            shp_paths.append(_resolve_ofs_shapefile(name, shape_path))
    except ValueError as exc:
        logger.error('Invalid OFS argument: %s', exc)
        sys.exit(1)

    gdfs = []
    for idx, (name, shp_file) in enumerate(zip(shp_names, shp_paths)):
        ordinal = _ORDINALS[idx] if idx < len(_ORDINALS) else f'#{idx + 1}'
        logger.info('Loading %s shapefile: %s...', ordinal, name)
        try:
            gdfs.append(gpd.read_file(shp_file))
        except (OSError, ValueError) as exc:
            logger.error('Error loading %s: %s', shp_file, exc)
            sys.exit(1)

    # Pin inputs to EPSG:4326 before inspecting longitude conventions so
    # projected coordinates are never misread as 0-360° degrees.
    gdfs = _ensure_wgs84_gdfs(gdfs, shp_names, logger)
    gdfs, worked_in_360 = _harmonize_input_longitudes(gdfs, shp_names, logger)

    # --- Spatial Intersection ---
    intersection_gdf = gdfs[0]
    for step_idx, (name, gdf_next) in enumerate(
        zip(shp_names[1:], gdfs[1:]), start=1
    ):
        if step_idx == 1:
            logger.info('Calculating intersection...')
        else:
            logger.info('Intersecting result with %s...', name)

        intersection_gdf = gpd.overlay(
            intersection_gdf[['geometry']],
            gdf_next[['geometry']],
            how='intersection',
            keep_geom_type=False,
        )

        if intersection_gdf.empty:
            logger.error(
                'No common overlapping area was found across OFS domains '
                '(%s). No output created. Exiting!',
                ', '.join(shp_names[: step_idx + 1]),
            )
            sys.exit(1)

    intersection_gdf, n_poly_parts = _finalize_overlap_longitudes(
        intersection_gdf, worked_in_360, logger
    )
    if intersection_gdf.empty:
        logger.error(
            'No common overlapping area was found across OFS domains '
            '(%s). No output created. Exiting!',
            ', '.join(shp_names),
        )
        sys.exit(1)

    # Downstream ofs_geometry keeps only the largest polygon — warn when the
    # dissolved overlap has multiple disconnected polygon parts.
    if n_poly_parts > 1:
        logger.warning(
            'Intersection produced %d disconnected polygon parts; downstream '
            'ofs_geometry will use the largest polygon only.',
            n_poly_parts,
        )

    # Pin the output to EPSG:4326. ofs_geometry reads point coordinates
    # without consulting the .prj file, so we cannot rely on it to handle
    # non-WGS84 inputs correctly.
    if intersection_gdf.crs is None:
        intersection_gdf = intersection_gdf.set_crs(4326)
    elif intersection_gdf.crs.to_epsg() != 4326:
        intersection_gdf = intersection_gdf.to_crs(4326)

    # --- Save New Shapefile ---
    logger.info('Saving overlapping areas to %s...', output_shape_path)
    new_ofs = f"{'_'.join(shp_names)}_overlap"

    if not os.path.isdir(output_shape_path) and output_shape_path != shape_path:
        logger.warning(
            'Creating %s. A working-directory ofs_extents/ takes precedence '
            'over the installation copy, so copy any other shapefiles you '
            'need into it.',
            output_shape_path,
        )

    try:
        intersection_gdf = intersection_gdf[['geometry']]
        os.makedirs(output_shape_path, exist_ok=True)
        out_shp_path = os.path.join(output_shape_path, f'{new_ofs}.shp')
        intersection_gdf.to_file(out_shp_path)
        logger.info('Successfully saved %s.shp!', new_ofs)
    except (OSError, ValueError) as exc:
        logger.error('Error saving to %s: %s', output_shape_path, exc)
        sys.exit(1)

    # --- Inventory Retrieval ---
    # retrieving_inventories accepts %Y-%m-%d directly. The format differs
    # from the rest of the codebase because we bypass
    # ofs_inventory_stations.parameter_validation, which expects %Y%m%d.
    start_date = datetime.now().strftime('%Y-%m-%d')
    end_date = start_date
    try:
        logger.info('Initializing geometry and retrieving inventories...')
        geo = ofs_geometry(new_ofs, home_path, logger, config_file)

        # Guard against unpatched ofs_geometry installations where
        # get_response_1 / get_response_2 can select a dense interior land hole
        # (inherited from stofs_2d_glo) instead of the outer ocean boundary.
        expected_geo = (
            _largest_exterior_geo_tuple(intersection_gdf)
            if isinstance(geo, tuple | list) and geo and geo[0] is not None
            else None
        )
        if expected_geo is not None:
            got_area = Polygon(geo[0]).area if len(geo[0]) >= 3 else 0.0
            exp_area = (
                Polygon(expected_geo[0]).area
                if len(expected_geo[0]) >= 3
                else 0.0
            )
            if exp_area > 0.0 and got_area < 0.9 * exp_area:
                logger.warning(
                    'ofs_geometry selected a sub-ring/hole (area %.2f sq deg) '
                    'smaller than the primary overlap exterior (area %.2f sq deg); '
                    'using the primary overlap exterior.',
                    got_area,
                    exp_area,
                )
                geo = expected_geo

        dataset_final = retrieving_inventories(
            geo,
            start_date,
            end_date,
            new_ofs,
            stationowner,
            logger,
            config_file=config_file,
        )

        logger.info(
            'Searching for and filtering duplicate stations in inventory '
            'file...'
        )
        dataset_final = filter_inventory(dataset_final, [], logger)
        logger.info('Duplicate station filter complete!')

        os.makedirs(control_files_path, exist_ok=True)
        inventory_file_path = os.path.join(
            control_files_path, f'inventory_all_{new_ofs}.csv'
        )

        if os.path.exists(inventory_file_path):
            logger.warning(
                'Overwriting existing inventory file: %s',
                inventory_file_path,
            )

        dataset_final.to_csv(inventory_file_path)
        logger.info('Final Inventory saved as: %s', inventory_file_path)

    except Exception:
        logger.exception(
            'Error creating inventory file inventory_all_%s.csv', new_ofs
        )
        sys.exit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            'Find the overlapping area across two to four OFS shapefiles, '
            'save the intersection as a new shapefile, and build an '
            'observation-station inventory inside the overlap.'
        ),
    )

    parser.add_argument(
        '-o1',
        '--ofs1',
        required=True,
        help='First OFS to overlap',
    )
    parser.add_argument(
        '-o2',
        '--ofs2',
        required=True,
        help='Second OFS to overlap',
    )
    parser.add_argument(
        '-o3',
        '--ofs3',
        required=False,
        help='Optional third OFS to overlap',
    )
    parser.add_argument(
        '-o4',
        '--ofs4',
        required=False,
        help='Optional fourth OFS to overlap',
    )
    parser.add_argument(
        '-p',
        '--home_path',
        required=True,
        help=(
            'Working directory. The overlap shapefile and the inventory CSV '
            'are written here; the input shapefiles are read from here '
            'when present and from the installation otherwise.'
        ),
    )
    parser.add_argument(
        '-so',
        '--station_owner',
        required=False,
        default='co-ops,ndbc,usgs,chs',
        help=(
            'Comma-separated station providers to include. Valid choices: '
            "'co-ops', 'ndbc', 'usgs', 'chs' "
            "(default: 'co-ops,ndbc,usgs,chs')."
        ),
    )
    parser.add_argument(
        '-c',
        '--config',
        required=False,
        help='Path to configuration file',
    )

    args = parser.parse_args()

    get_shapefile_intersection(
        shp1=args.ofs1.lower(),
        shp2=args.ofs2.lower(),
        home_path=args.home_path,
        stationowner=args.station_owner,
        logger=None,
        config_file=args.config,
        shp3=args.ofs3.lower() if args.ofs3 else None,
        shp4=args.ofs4.lower() if args.ofs4 else None,
    )
