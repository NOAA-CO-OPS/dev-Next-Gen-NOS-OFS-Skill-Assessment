"""
Extract geometric extent from OFS shapefile.

This module reads a shapefile of the OFS extent and extracts the polygon
boundaries and min/max lat/lon coordinates. Used to filter station inventory
to within the OFS domain.
"""

from logging import Logger

import numpy as np  # Ensure numpy is imported
import shapefile
import shapely
from shapely.geometry import Polygon

from ofs_skill.obs_retrieval import utils

# Stations this close (degrees) outside the extent polygon are kept.
EXTENT_BUFFER_DEG = 0.04


def normalize_longitudes(longitudes):
    """Convert longitudes > 180 to -180..180 range."""
    lons = np.array(longitudes, dtype=float).copy()
    mask = lons > 180
    lons[mask] -= 360
    return lons


def to_extent_longitudes(longitudes, lon_2: float) -> np.ndarray:
    """
    Convert -180..180 station longitudes to the convention of an OFS extent.

    An extent that crosses the date line is kept in 0..360 (see
    ofs_geometry), which shows as a maximum longitude above 180. Only then
    are the longitudes converted; otherwise they are returned unchanged.

    Args:
        longitudes: Station longitude(s), -180..180
        lon_2: Maximum longitude of the OFS extent

    Returns:
        Array of longitudes comparable with the extent
    """
    lons = np.asarray(longitudes, dtype=float)
    return lons % 360 if lon_2 > 180 else lons


def split_longitude_bounds(
    lon_1: float,
    lon_2: float,
) -> list[tuple[float, float]]:
    """
    Express extent longitude bounds as one or two -180..180 ranges.

    Station services take -180..180 bounding boxes, so an extent that
    crosses the date line needs one request on each side of it.

    Args:
        lon_1: Minimum longitude of the OFS extent
        lon_2: Maximum longitude of the OFS extent

    Returns:
        List of (min_lon, max_lon): two if the extent crosses the date
        line, otherwise the input bounds
    """
    if lon_1 < 180 < lon_2:
        return [(lon_1, 180.0), (-180.0, lon_2 - 360)]
    return [(lon_1, lon_2)]


def stations_within_extent(longitudes, latitudes, ofs_mask) -> np.ndarray:
    """
    Flag stations inside the OFS extent polygon, buffered by 0.04 degrees.

    Args:
        longitudes: Station longitudes, -180..180
        latitudes: Station latitudes
        ofs_mask: List of (lon, lat) tuples from ofs_geometry

    Returns:
        Boolean array, True for stations inside the buffered polygon
    """
    polygon = Polygon(ofs_mask)
    lons = to_extent_longitudes(longitudes, polygon.bounds[2])
    buffered = polygon.buffer(EXTENT_BUFFER_DEG)
    shapely.prepare(buffered)
    return shapely.contains_xy(
        buffered, lons, np.asarray(latitudes, dtype=float))


def get_response_1(
    first: dict
) -> tuple[float, float, float, float, list[tuple[float, float]]] | None:
    """
    Extract largest polygon from shapefile (first search method).

    Searches through nested coordinate structures to find the largest polygon
    and extracts its bounding box.

    Args:
        first: GeoInterface dictionary from shapefile

    Returns:
        Tuple of (min_lat, max_lat, min_lon, max_lon, polygon_coords)
        Returns None if coordinate structure is invalid
    """
    i_1, i_2, size = [], [], []
    for i in range(len(first['coordinates'])):

        if len(first['coordinates'][i]) > 1:
            for j in range(len(first['coordinates'][i])):
                i_1.append(i)
                i_2.append(j)
                size.append(len(first['coordinates'][i][j]))

        else:
            i_1.append(i)
            i_2.append(0)
            size.append(len(first['coordinates'][i][0]))

    # This is the largest polygon found:
    ofs_mask = first['coordinates'][i_1[size.index(max(size))]][
        i_2[size.index(max(size))]
    ]

    # This little loop here is just to grab the largest and smallest lat and lon
    xx_list, yy_list = [], []
    for i in ofs_mask[:]:
        if isinstance(i, tuple):
            xx_list.append(i[0])
            yy_list.append(i[1])
        else:
            return None

    return (min(yy_list), max(yy_list), min(xx_list), max(xx_list), ofs_mask)


def get_response_2(
    first: dict
) -> tuple[float, float, float, float, list[tuple[float, float]]] | None:
    """
    Extract largest polygon from shapefile (second search method).

    Alternative search method for simpler coordinate structures. Returns
    min/max lat/lon and largest polygon.

    Args:
        first: GeoInterface dictionary from shapefile

    Returns:
        Tuple of (min_lat, max_lat, min_lon, max_lon, polygon_coords)
        Returns None if coordinate structure is invalid
    """
    i_1, size = [], []
    for i in range(len(first['coordinates'])):
        i_1.append(i)
        size.append(len(first['coordinates'][i]))

    # This is the largest polygon found:
    ofs_mask = first['coordinates'][i_1[size.index(max(size))]]

    # This little loop here is just to grab the largest and smallest lat and lon
    xx_list, yy_list = [], []
    for i in ofs_mask[:]:
        if isinstance(i, tuple):
            xx_list.append(i[0])
            yy_list.append(i[1])
        else:
            return None

    return (min(yy_list), max(yy_list), min(xx_list), max(xx_list), ofs_mask)


def get_largest_exterior(
    first: dict
) -> tuple[float, float, float, float, list[tuple[float, float]]]:
    """
    Extract the largest polygon exterior ring from a shapefile shape.

    Only exterior rings are candidates; holes never are. get_response_1 and
    get_response_2 pick the ring with the most points among exteriors AND
    holes, which selects a land hole for a global mesh extent such as
    stofs_2d_glo (its 241,976-point Americas hole outnumbers the exterior's
    67,797 points). ofs_geometry uses it for stofs_2d_glo only.

    Args:
        first: GeoInterface dictionary (Polygon or MultiPolygon) from shapefile

    Returns:
        Tuple of (min_lat, max_lat, min_lon, max_lon, polygon_coords)
    """
    if first['type'] == 'Polygon':
        exteriors = [first['coordinates'][0]]
    elif first['type'] == 'MultiPolygon':
        exteriors = [polygon[0] for polygon in first['coordinates']]
    else:
        raise ValueError(f"Unsupported geometry type: {first['type']}")

    ofs_mask = [
        tuple(point)
        for point in max(
            exteriors,
            key=lambda ring: (Polygon(ring).area if len(ring) >= 3 else 0.0, len(ring)),
        )
    ]
    xx_list = [point[0] for point in ofs_mask]
    yy_list = [point[1] for point in ofs_mask]

    return (min(yy_list), max(yy_list), min(xx_list), max(xx_list), ofs_mask)


def ofs_geometry(
    ofs: str,
    path: str,
    logger: Logger,
    config_file=None,
) -> tuple[list[tuple[float, float]], float, float, float, float]:
    """
    Read OFS shapefile and extract geometric extent.

    This function reads a shapefile of the OFS extent and extracts the polygon
    mask and bounding box coordinates. If multiple polygons exist in the
    shapefile, the largest one is selected.

    Args:
        ofs: OFS name (must match .shp filename in ofs_extents folder)
        path: Base path containing ofs_extents directory
        logger: Logger instance

    Returns:
        Tuple of (ofs_mask, lat_1, lat_2, lon_1, lon_2) where:
            - ofs_mask: List of (lon, lat) tuples defining polygon
            - lat_1: Minimum latitude
            - lat_2: Maximum latitude
            - lon_1: Minimum longitude
            - lon_2: Maximum longitude
        Longitudes are -180..180, except for a STOFS extent that crosses the
        date line (stofs_3d_pac): that one stays in 0..360, so lon_2 is
        above 180.

    Raises:
        Exception: If shapefile cannot be read or processed

    Note:
        This script grabs the largest polygon in the shapefile. Ideally there
        would be only 1 polygon, however that is not always the case. If data
        retrieval is incomplete, check that the shapefile covers the entire
        study area.
    """
    try:
        dir_params = utils.Utils(config_file).read_config_section('directories', logger)
        ofs_extents_path = utils.resolve_asset_path(
            path,
            dir_params['ofs_extents_dir'],
        )

        shape = shapefile.Reader(r'' + ofs_extents_path + '/' + ofs + '.shp')
        first = shape.shapeRecords()[0].shape.__geo_interface__

        # This little loop here is just to make sure we grab the largest polygon
        # in the shapefile in case there is more than one polygon
        # (this is true for the ofs shapefile masks on Tides and Currents due to
        # poor resolution of the shapefiles available.
        # which ends up creating multiple polygons (parts of the mesh that are
        # not connected to the rest of the mesh).

        # i_1,i_2,size are saving the indexes and size of all the polygons, then
        # at the end we grab the index of the largest polygon with:
        # [i_1[size.index(max(size))]] [i_2[size.index(max(size))]]

        # The global STOFS-2D-Global extent (and any overlap shapefile derived
        # from it) has land holes whose vertex counts can outnumber the outer
        # ocean boundary, so select among exterior rings by polygon area.
        ofs_lower = ofs.lower()
        use_exterior_only = (
            'stofs_2d_glo' in ofs_lower or ofs_lower.endswith('_overlap')
        )
        response_1 = (
            get_largest_exterior(first)
            if use_exterior_only
            else get_response_1(first)
        )
        if response_1 is not None:
            lat_1, lat_2, lon_1, lon_2, ofs_mask = (
                response_1[0],
                response_1[1],
                response_1[2],
                response_1[3],
                response_1[4],
            )
        else:
            response_2 = get_response_2(first)
            if response_2 is None:
                raise ValueError(
                    'Neither get_response_1 nor get_response_2 could parse '
                    'the shapefile polygon structure.'
                )
            lat_1, lat_2, lon_1, lon_2, ofs_mask = (
                response_2[0],
                response_2[1],
                response_2[2],
                response_2[3],
                response_2[4],
            )

        # --- NORMALIZE LONGITUDES ONLY FOR STOFS MODELS ---
        # An extent that crosses the date line must stay in 0..360:
        # converting it vertex by vertex folds the polygon, which then
        # spans -180..180 and encloses the wrong region.
        crosses_date_line = lon_1 < 180 < lon_2
        if 'stofs' in ofs.lower() and not crosses_date_line:
            norm_lons = normalize_longitudes([pt[0] for pt in ofs_mask])
            ofs_mask = [(float(lon), pt[1]) for lon, pt in zip(norm_lons, ofs_mask)]
            lon_1 = float(min(norm_lons))
            lon_2 = float(max(norm_lons))

    except Exception as ex:
        raise Exception(
            'Errors happened when reading a shapefile of the ofs '
            + 'extents and creating outputs for '
            + ofs_extents_path
            + '/'
            + ofs
            + '.shp -- '
            + str(ex)
        ) from ex

    logger.info('ofs_geometry.py ran sucessfully')

    return ofs_mask, lat_1, lat_2, lon_1, lon_2
