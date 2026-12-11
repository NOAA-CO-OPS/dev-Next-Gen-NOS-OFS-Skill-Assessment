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

from ofs_skill.obs_retrieval.filter_inventory import filter_inventory
from ofs_skill.obs_retrieval.ofs_geometry import ofs_geometry
from ofs_skill.obs_retrieval.ofs_inventory_stations import retrieving_inventories
from ofs_skill.obs_retrieval.utils import (
    Utils,
    init_root_logger,
    resolve_asset_path,
)

_ORDINALS = ('first', 'second', 'third', 'fourth')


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

    # --- Spatial Intersection ---
    intersection_gdf = gdfs[0]
    for step_idx, (name, gdf_next) in enumerate(
        zip(shp_names[1:], gdfs[1:]), start=1
    ):
        if intersection_gdf.crs != gdf_next.crs:
            if intersection_gdf.crs is not None and gdf_next.crs is not None:
                logger.warning(
                    'CRS mismatch detected for %s. Reprojecting to match %s...',
                    name,
                    shp_names[0],
                )
                gdf_next = gdf_next.to_crs(intersection_gdf.crs)
            elif intersection_gdf.crs is None and gdf_next.crs is not None:
                logger.warning(
                    'Base shapefile (%s) has no CRS; adopting CRS from %s.',
                    shp_names[0],
                    name,
                )
                intersection_gdf = intersection_gdf.set_crs(gdf_next.crs)

        if step_idx == 1:
            logger.info('Calculating intersection...')
            intersection_gdf = gpd.overlay(
                intersection_gdf, gdf_next, how='intersection'
            )
        else:
            logger.info('Intersecting result with %s...', name)
            intersection_gdf = gpd.overlay(
                intersection_gdf[['geometry']],
                gdf_next[['geometry']],
                how='intersection',
            )

        if intersection_gdf.empty:
            logger.error(
                'No common overlapping area was found across OFS domains '
                '(%s). No output created. Exiting!',
                ', '.join(shp_names[: step_idx + 1]),
            )
            sys.exit(1)

    # Downstream ofs_geometry keeps only the largest polygon — warn when the
    # intersection produces multiple features or a mixed geometry type so
    # disconnected legitimate pieces aren't silently dropped without notice.
    if len(intersection_gdf) > 1:
        logger.warning(
            'Intersection produced %d separate features; downstream '
            'ofs_geometry will use the largest polygon only.',
            len(intersection_gdf),
        )
    if 'GeometryCollection' in set(intersection_gdf.geom_type.unique()):
        logger.warning(
            'Intersection contains a GeometryCollection (mixed geometry '
            'types). Inspect the output before relying on the inventory.'
        )

    # Pin the output to EPSG:4326. ofs_geometry reads point coordinates
    # without consulting the .prj file, so we cannot rely on it to handle
    # non-WGS84 inputs correctly.
    if intersection_gdf.crs is None:
        try:
            intersection_gdf = intersection_gdf.to_crs(4326)
        except ValueError:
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
        # Drop the overlay-suffixed metadata columns (OBJECTID_1/_2,
        # Shape_Leng_1/_2, Shape_Area_1/_2, BUFF_DIST_1/_2, ...) before
        # write. The DBF format silently truncates field names to 10 chars,
        # which can collide _1/_2 pairs into a single column. The overlap
        # polygon is the only attribute any downstream consumer needs.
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
