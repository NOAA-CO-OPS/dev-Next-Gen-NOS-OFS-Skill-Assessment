# -*- coding: utf-8 -*-
"""
Created on Wed Feb 19 08:13:16 2025

@author: PWL
"""
import os
import sys
import argparse
import logging
import logging.config
import requests
from datetime import datetime, timedelta
import pandas as pd
#import logging

# Scripts:
from pathlib import Path
parent_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(parent_dir))
from obs_retrieval import ofs_geometry
from obs_retrieval import utils

def parameter_validation(argu_list, logger):
    """ Parameter validation """

    start_date, end_date, path, ofs, ofs_extents_path = (
        str(argu_list[0]),
        str(argu_list[1]),
        str(argu_list[2]),
        str(argu_list[3]),
        str(argu_list[4]))

    # start_date and end_date validation
    try:
        start_dt = datetime.strptime(start_date, "%Y-%m-%dT%H:%M:%SZ")
        end_dt = datetime.strptime(end_date, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as ex:
        error_message = f"""Error: {str(ex)}. Please check Start Date -
        {start_date}, End Date - '{end_date}'. Abort!"""
        logger.error(error_message)
        print(error_message)
        sys.exit(-1)

    if start_dt > end_dt:
        error_message = f"""End Date {end_date} is before Start Date
        {start_date}. Abort!"""
        logger.error(error_message)
        sys.exit(-1)

    # path validation
    if not os.path.exists(ofs_extents_path):
        error_message = f"""ofs_extents/ folder is not found. Please
        check path - {path}. Abort!"""
        logger.error(error_message)
        sys.exit(-1)

    # ofs validation
    if not os.path.isfile(f"{ofs_extents_path}/{ofs}.shp"):
        error_message = f"""Shapefile {ofs}.shp is not found at the
        folder {ofs_extents_path}. Abort!"""
        logger.error(error_message)
        sys.exit(-1)

def check_overlap(box1, box2):
    """
    Checks if two bounding boxes overlap.

    Args:
        box1: A tuple or list representing the first bounding box in the format
        (x_min, y_min, x_max, y_max).
        box2: A tuple or list representing the second bounding box in the format
        (x_min, y_min, x_max, y_max).

    Returns:
        True if the bounding boxes overlap, False otherwise.
    """

    if (float(box1[0]) <= float(box2[2])
        and float(box1[2]) >= float(box2[0])
        and float(box1[1]) <= float(box2[3])
        and float(box1[3]) >= float(box2[1])):
        return True
    else:
        return False


def ofs_inventory_gliders(ofs, start_date_full, end_date_full, path, logger):
    if logger is None:
        log_config_file = "conf/logging.conf"
        log_config_file = os.path.join(os.getcwd(), log_config_file)

        # Check if log file exists
        if not os.path.isfile(log_config_file):
            sys.exit(-1)

        # Create logger
        logging.config.fileConfig(log_config_file)
        logger = logging.getLogger("root")
        logger.info("Using log config %s", log_config_file)

    logger.info("--- Starting Glider Retrieval ---")

    dir_params = utils.Utils().read_config_section(
        "directories", logger
    )

    # Parameter validation
    ofs_extents_path = os.path.join(path, dir_params['ofs_extents_dir'])
    argu_list = (start_date_full, end_date_full, path, ofs, ofs_extents_path)
    parameter_validation(argu_list, logger)

    # Path and dir set-up
    control_files_path = os.path.join(
        path,dir_params["control_files_dir"])
    os.makedirs(control_files_path,exist_ok = True)

    # This is adding +- 3 days to make sure when the data is sliced
    # is have data from beginning to end
    start_date_full = start_date_full.replace("-", "")
    end_date_full = end_date_full.replace ( "-" , "" )
    start_date_full = start_date_full.replace("Z", "")
    end_date_full = end_date_full.replace ( "Z" , "" )
    start_date = start_date_full.split("T")[0]
    end_date = end_date_full.split("T")[0]
    start_date_full = start_date_full.replace("T", "-")
    end_date_full = end_date_full.replace ( "T" , "-" )

    start_dt = datetime.strptime(start_date, "%Y%m%d") - timedelta(days=3)
    end_dt = datetime.strptime(end_date, "%Y%m%d") + timedelta(days=3)

    start_date = start_dt.strftime("%Y%m%d")
    end_date = end_dt.strftime("%Y%m%d")

    # Get spatial bounds for ofs to filter response
    geo = ofs_geometry.ofs_geometry(ofs, path, logger)

    # Set URL to query
    url = "https://gliders.ioos.us/status/api/index.php?cat=datasets&mode=all"
    # Get response (deployments)
    response = requests.get(url)
    deployments = response.json()
    logger.info(f"Found {deployments['total_records']} total glider deployments!")

    # Loop through deployments and filter by lat & lon,
    # then by start and end dates
    index_all = []
    inventory = []
    for index, item in enumerate(deployments['records']):
        if item['lon_min'] is not None:
            box_ofs = (geo[-2], geo[-4], geo[-1], geo[-3])
            box_glider = (item['lon_min'],
                          item['lat_min'],
                          item['lon_max'],
                          item['lat_max'])
            if check_overlap(box_ofs, box_glider) == True:
                # Now check if dates are available
                start_dt_glider = datetime.strptime(
                        item['start_date'],"%Y-%m-%d %H:%M:%S")
                end_dt_glider = datetime.strptime(
                    item['end_date'],"%Y-%m-%d %H:%M:%S")
                if ((start_dt >= start_dt_glider and end_dt <= end_dt_glider)
                    or
                    (start_dt <= start_dt_glider and end_dt >= end_dt_glider)
                    or
                    (start_dt >= start_dt_glider and start_dt <= end_dt_glider)
                    or
                    (end_dt >= start_dt_glider and end_dt <= end_dt_glider)
                    ):
                    logger.info(f"{ofs} and glider trajectory "
                                f"{item['dataset_id']} overlap in space "
                                f"and time")
                    index_all.append(index)
                    row = {'ofs': ofs,
                           'dataset_id': item['dataset_id'],
                           'delayed_mode': item['delayed_mode'],
                           'start_date': item['start_date'],
                           'end_date': item['end_date'],
                           'lat_min': item['lat_min'],
                           'lon_min': item['lon_min'],
                           'lat_max': item['lat_max'],
                           'lon_max': item['lon_max'],
                           'operator': item['operator'],
                           'num_profiles': item['num_profiles']
                           }
                    inventory.append(row)
    df = pd.DataFrame(inventory)
    filename = str(ofs) + '_glider_inventory.csv'
    savepath = os.path.join(control_files_path,filename)
    df.to_csv(savepath, index=False)
    #print(len(index_all))

# Execution:
if __name__ == "__main__":
    # Arguments:
    # Parse (optional and required) command line arguments
    parser = argparse.ArgumentParser(
        prog="python ofs_inventory_gliders.py",
        usage="%(prog)s",
        description="Make glider inventory",
    )

    parser.add_argument(
        "-o",
        "--OFS",
        required=True,
        help="""Choose from the list on the ofs_extents/ folder,
        you can also create your own shapefile, add it at the
        ofs_extents/ folder and call it here""",
    )
    parser.add_argument(
        "-p",
        "--Path",
        required=True,
        help="Working directory file path",
    )
    parser.add_argument(
        "-s",
        "--StartDate",
        required=True,
        help="Start Date_full YYYY-MM-DDThh:mm:ssZ e.g. '2023-01-01T12:34:00Z'",
    )
    parser.add_argument(
        "-e",
        "--EndDate",
        required=True,
        help="End Date_full YYYY-MM-DDThh:mm:ssZ e.g. '2023-01-01T12:34:00Z'",
    )

    args = parser.parse_args()
    ofs_inventory_gliders(
        args.OFS.lower(),
        args.StartDate,
        args.EndDate,
        args.Path,
        None)
