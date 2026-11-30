"""
prithvi_precip.data.era5
========================

Provides functionality to extract ERA5 training data for the Prithvi Precip model.
"""
import click
from calendar import monthrange
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import List, Union

import numpy as np
from pansat.time import to_datetime64, to_datetime
from rich.progress import Progress
import xarray as xr


LOGGER = logging.getLogger(__name__)


SURFACE_VARS = [
    "mean_surface_latent_heat_flux", #"EFLUX",
    ["volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4"], #GWETROOT",
    "mean_surface_sensible_heat_flux", #"HFLUX",
    ["leaf_area_index_high_vegetation","leaf_area_index_low_vegetation"], #LAI",
    "mean_surface_net_long_wave_radiation_flux",#LWGAB + #LWGEM",
    "mean_top_net_long_wave_radiation_flux", #LWTUP",
    "surface_pressure",# PS",
    "2m_dewpoint_temperature", #QV2M",
    "mean_sea_level_pressure", #SLP",
    "mean_surface_net_short_wave_radiation_flux",# SWGNT",
    "mean_top_downward_short_wave_radiation_flux", #SWTNT",
    "2m_temperature", #T2M",
    "total_cloud_cover", #TQI + TQL",
    "total_column_water", #TQI + TQL",
    "total_column_water_vapour", #TQV",
    "sea_surface_temperature", #"TS",
    "10m_u_component_of_wind",#U10M",
    "10m_v_component_of_wind",#V10M",
    #"Z0M"
    "sea_ice_cover", #FRACI
    "snow_depth",
    "total_precipitation_24hr"
]
#STATIC_SURFACE_VARS = [
#    "FRACI",
#    "FRLAND",
#    "FROCEAN",
#    "PHIS"
#]
VERTICAL_VARS = [
    #"CLOUD",
    "geopotential", #H",
    "potential_vorticity",
    "vertical_velocity", #OMEGA",
    "temperature", #PL",
    #"QI",
    #"QL",
    "specific_humidity", #QV",
    "temperature", #T",
    "u_component_of_wind", #U",
    "v_component_of_wind", #V"
]


_WEATHERBENCH_DATA = None

def open_weatherbench():
    global _WEATHERBENCH_DATA
    if _WEATHERBENCH_DATA is None:
        _WEATHERBENCH_DATA = xr.open_zarr(
            'gs://weatherbench2/datasets/era5_daily/1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr',
            consolidated=True

        )
    return _WEATHERBENCH_DATA


def download_dynamic(
        year: int,
        month: int,
        day: int,
        output_path: Path,
) -> None:
    """
    Download dynamic MERRA input data for a date given by year, month, and day.

    Args:
        year: The year
        day: The day
        output_path: A path object pointing to the directory to which to download the data.
    """
    start_time = to_datetime64(datetime(year, month, day))
    end_time = start_time + np.timedelta64(1, "D")
    time_steps = np.arange(start_time, end_time, np.timedelta64(1, "D"))

    vars_req = VERTICAL_VARS + SURFACE_VARS

    data = open_weatherbench().sel(time=start_time)

    layers = []
    for var in vars_req:
        if isinstance(var, (list, tuple)):
            data_v = sum([data[var_i].compute().data for var_i in var])
        else:
            data_v = data[var].compute().data
        if data_v.ndim == 2:
            data_v = data_v[None]
        layers.append(data_v)

    all_data = np.concatenate(layers, 0)
    all_data = np.transpose(all_data, (0, 2, 1))

    data = xr.Dataset({
        "time": data.time,
        "longitude": (("longitude",), data["longitude"].data),
        "latitude": (("latitude",), data["latitude"].data),
        "dynamic": (("levels", "latitude", "longitude"), all_data)
    })

    output_path = Path(output_path) / f"dynamic/{year:04}/{month:02}/{day:02}"
    output_path.mkdir(exist_ok=True, parents=True)

    encoding = {name: {"zlib": True} for name in data}
    date = to_datetime(data.time.data)
    output_file = date.strftime("era5_%Y%m%d%H%M%S.nc")
    data.to_netcdf(output_path / output_file, encoding=encoding)


@click.argument('year', type=int)
@click.argument('month', type=int)
@click.argument('days', nargs=-1, type=int, required=False)
@click.argument('output_path', type=click.Path(writable=True))
@click.option('--n_processes', default=1, type=int, help="Number of processes to use for extracting data.")
def extract_era5_data(
        year: int,
        month: int,
        days: List[int],
        output_path: Path,
        n_processes: int
) -> None:
    """
    Extract ERA5 input data fo the PrithviWxC model.

    YEAR and MONTH are required. DAY is optional and defaults to extracting data for
    all days of the month.
    """
    if days:
        LOGGER.info(f"Extracting ERA5  data for {year}-{month:02d} on days {', '.join(map(str, days))} to {output_path}.")
    else:
        LOGGER.info(f"Extracting ERA5  data for all days in {year}-{month:02d} to {output_path}.")

    if len(days) == 0:
        _, n_days = monthrange(year, month)
        days = list(range(1, n_days + 1))

    if n_processes > 1:
        LOGGER.info(f"Using {n_processes} processes for downloading data.")
        tasks = [(year, month, day, output_path) for day in days]

        with ProcessPoolExecutor(max_workers=n_processes) as executor, Progress() as progress:
            task_id = progress.add_task("Extracting data:", total=len(tasks))
            future_to_task = {executor.submit(download_dynamic, *task): task for task in tasks}
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    future.result()
                except Exception as e:
                    LOGGER.exception(f"Task {task} failed with error: {e}")
                finally:
                    progress.update(task_id, advance=1)
    else:
        with Progress() as progress:
            task_id = progress.add_task("Extracting data:", total=len(days))
            for day in days:
                try:
                    download_dynamic(year, month, day, output_path)
                except Exception as e:
                    LOGGER.exception(f"Error processing day {day}: {e}")
                finally:
                    progress.update(task_id, advance=1)
