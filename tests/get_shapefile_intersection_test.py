"""
Test script to verify spatial joins and check for excluded stations.
"""


import geopandas as gpd
import pandas as pd


def check_inventories_spatially(new_csv_path, ofs1_csv, ofs2_csv, overlap_shp_path, lon_col='X', lat_col='Y'):
    """
    1. Checks if the newly generated inventory fits inside the overlap shapefile.
    2. Checks the original OFS1/OFS2 inventories to report which stations were excluded.
    """
    print(f'Loading overlapping shapefile from: {overlap_shp_path}')
    overlap_gdf = gpd.read_file(overlap_shp_path)

    # Correctly buffer the geometry column so it remains a GeoDataFrame
    overlap_gdf.geometry = overlap_gdf.geometry.buffer(0.04)

    # ==========================================
    # PART 1: Verify the NEW inventory
    # ==========================================
    print('\n--- 1. VERIFYING NEW INVENTORY ---')
    print(f'Loading new inventory from: {new_csv_path}')
    new_df = pd.read_csv(new_csv_path)

    try:
        new_stations_gdf = gpd.GeoDataFrame(
            new_df,
            geometry=gpd.points_from_xy(new_df[lon_col], new_df[lat_col]),
            crs='EPSG:4326'
        )
    except KeyError:
        print(f"Error: Could not find columns '{lon_col}' or '{lat_col}' in the CSV.")
        return

    if new_stations_gdf.crs != overlap_gdf.crs:
        new_stations_gdf = new_stations_gdf.to_crs(overlap_gdf.crs)

    points_in_polygon = gpd.sjoin(new_stations_gdf, overlap_gdf, predicate='within')

    total_new = len(new_stations_gdf)
    new_inside = len(points_in_polygon)
    new_outside = total_new - new_inside

    print(f'Total stations in NEW inventory: {total_new}')
    print(f'Stations successfully inside overlap: {new_inside}')

    if new_outside == 0:
        print('✅ SUCCESS: All stations in the new CSV fall inside the overlapping shapefile!')
    else:
        print(f'❌ WARNING: {new_outside} stations in your new CSV are OUTSIDE the overlapping area!')


    # ==========================================
    # PART 2: Find EXCLUDED stations from OFS1 & OFS2
    # ==========================================
    print('\n--- 2. CHECKING EXCLUDED STATIONS ---')
    print('Loading original OFS1 and OFS2 inventories...')

    try:
        df1 = pd.read_csv(ofs1_csv)
        df1['Source'] = 'OFS1' # Tag them so we know where they came from

        df2 = pd.read_csv(ofs2_csv)
        df2['Source'] = 'OFS2'

        # Combine the original inventories
        original_df = pd.concat([df1, df2], ignore_index=True)
        # Drop duplicates in case a station existed in both original inventories
        original_df = original_df.drop_duplicates(subset=[lon_col, lat_col])

    except FileNotFoundError as e:
        print(f'Could not load original CSVs for exclusion check: {e}')
        return

    original_stations_gdf = gpd.GeoDataFrame(
        original_df,
        geometry=gpd.points_from_xy(original_df[lon_col], original_df[lat_col]),
        crs='EPSG:4326'
    )

    if original_stations_gdf.crs != overlap_gdf.crs:
        original_stations_gdf = original_stations_gdf.to_crs(overlap_gdf.crs)

    # Perform the spatial join on the original combined data
    original_in_polygon = gpd.sjoin(original_stations_gdf, overlap_gdf, predicate='within')

    # Excluded stations are the ones whose index is NOT in the 'inside' list
    excluded_stations = original_stations_gdf[~original_stations_gdf.index.isin(original_in_polygon.index)]

    total_original = len(original_stations_gdf)
    total_excluded = len(excluded_stations)

    print(f'Total unique stations in original OFS1/OFS2 inventories: {total_original}')
    print(f'Stations EXCLUDED (fell outside overlap): {total_excluded}')

    if total_excluded > 0:
        out_file = 'excluded_stations_report.csv'
        # Drop the geometry column to keep the CSV clean before saving
        excluded_stations.drop(columns=['geometry']).to_csv(out_file, index=False)
        print(f"📄 Saved a detailed list of the {total_excluded} excluded stations to '{out_file}'")


# ==========================================
# Run the test
# ==========================================
if __name__ == '__main__':
    # The output from your intersection script
    new_csv = 'control_files/inventory_all_necofs_stofs_3d_atl_overlap.csv'
    my_shp = 'ofs_extents/necofs_stofs_3d_atl_overlap.shp'

    # Provide the paths to the original inventories so the script can see what was left behind
    # (Update these paths to match your actual filenames!)
    original_ofs1_csv = 'control_files/inventory_all_necofs.csv'
    original_ofs2_csv = 'control_files/inventory_all_stofs_3d_atl.csv'

    # Run the double-check
    check_inventories_spatially(
        new_csv_path=new_csv,
        ofs1_csv=original_ofs1_csv,
        ofs2_csv=original_ofs2_csv,
        overlap_shp_path=my_shp,
        lon_col='X',
        lat_col='Y'
    )
