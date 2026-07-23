"""
prithvi_precip.data.inmet
=========================

This module provides an interface to extract reference data from the Brazilian
Instituto Nacional de Meteorologia.
"""
from calendar import monthrange
from datetime import datetime, timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
from pathlib import Path
from scipy.stats import binned_statistic_2d
from typing import List

import click
import numpy as np
from pansat import TimeRange
from pansat.time import to_datetime, to_datetime64
from pansat.products.stations.inmet import station_data
from rich.progress import Progress
import xarray as xr

from ..domains import get_lon_lat_bins


LOGGER = logging.getLogger(__name__)


def extract_inmet_precip(
        year: int,
        month: int,
        day: int,
        domain: str,
        accumulate: int,
        granularity: int,
        output_path: Path
) -> None:
    """
    Load INMET data and resample to MERRA grid and desired accumulations.

    Args:
        year: int specifying the year.
        month: int specifying the month
        day: int specifying the day.
        domain: The domain over which to extract the data.
        granularity: The time interval at which to extract files in hours.
        accumulate: The accumulation period in hours.
        output_path: The path to which to write the extracted files.
    """
    output_path = Path(output_path)

    start_time = datetime(year, month, day, minute=0) - timedelta(hours=accumulate)
    end_time = start_time + timedelta(hours=23, minutes=59) + timedelta(hours=accumulate)
    time_range = TimeRange(start_time, end_time)

    recs = station_data.get(time_range)

    precip_fields = []
    rqi_fields = []
    time = []

    lon_bins, lat_bins = get_lon_lat_bins(domain)

    all_data = []
    for rec in recs:
        data = rec.open()
        time_mask = (
            (to_datetime64(start_time) <= data.time.data) *
            (data.time.data <= to_datetime64(end_time))
        )
        data = data[{"time": time_mask}]
        all_data.append(data)
    all_data = xr.concat(all_data, dim="station")
    print(all_data)

    if 1 < accumulate:
        time_shifted = all_data.time[:-(accumulate - 1)]
        all_data = all_data.rolling(time=accumulate, center=False).mean()[{"time": slice(accumulate - 1, None)}]
        all_data = all_data.assign_coords(time=time_shifted)

    encoding = {"surface_precip": {"dtype": np.float32, "zlib": True}}

    start_time = np.datetime64(f"{year}-{month:02}-{day:02}T00:00:00")
    end_time = start_time + np.timedelta64(1, "D")

    print(all_data.time.data)
    for time in np.arange(start_time, end_time, np.timedelta64(granularity, "h")):
        data_t = all_data.interp(time=time.astype("datetime64[ns]"), method="nearest")

        surface_precip = data_t.precipitation.data
        lons = data_t.longitude.data
        lats = data_t.latitude.data
        valid = 0.0 <= surface_precip
        surface_precip_r = binned_statistic_2d(
            lons[valid],
            lats[valid],
            surface_precip[valid],
            bins=(lon_bins, lat_bins)
        )[0].T

        lons = 0.5 * (lon_bins[1:] + lon_bins[:-1])
        lats = 0.5 * (lat_bins[1:] + lat_bins[:-1])
        precip_t = xr.Dataset({
            "time": data.time.data,
            "latitude": ("latitude", lats),
            "longitude": ("longitude", lons),
            "surface_precip": (("latitude", "longitude"), surface_precip_r),
        })
        date = to_datetime(data_t["time"].data)
        fname = date.strftime(f"inmet_{accumulate}/%Y/%m/%d/mrms_%Y%m%d%H%M.nc")
        output_file = output_path / fname
        output_file.parent.mkdir(exist_ok=True, parents=True)
        encoding = {"surface_precip": {"dtype": np.float32, "zlib": True}}
        precip_t.to_netcdf(output_file, encoding=encoding)


@click.argument('granularity', type=int)
@click.argument('accumulate', type=int)
@click.argument('year', type=int)
@click.argument('month', type=int)
@click.argument('days', nargs=-1, type=int, required=False)
@click.argument('output_path', type=click.Path(writable=True))
@click.option('--domain', default="merra", type=str, help="The domain over which to extract the data.")
@click.option('--n_processes', default=1, type=int, help="Number of processes to use for extracting data.")
def extract_precip(
        granularity: int,
        accumulate: int,
        year: int,
        month: int,
        days: List[int],
        domain: str,
        output_path: Path,
        n_processes: int
) -> None:
    """
    Extract INMET data for evaluating the PrithviWxC.

    YEAR and MONTH are required. DAY is optional and defaults to extracting data for
    all days of the month.
    """
    if days:
        LOGGER.info(f"Extracting INMET data for {year}-{month:02d} on days {', '.join(map(str, days))} to {output_path}.")
    else:
        LOGGER.info(f"Extracting INMET data for all days in {year}-{month:02d} to {output_path}.")

    if len(days) == 0:
        _, n_days = monthrange(year, month)
        days = list(range(1, n_days + 1))

    if n_processes > 1:
        LOGGER.info(f"Using {n_processes} processes for downloading data.")
        tasks = [(year, month, d, domain, granularity, accumulate, output_path) for d in days]

        with ProcessPoolExecutor(max_workers=n_processes) as executor, Progress() as progress:
            task_id = progress.add_task("Extracting data:", total=len(tasks))
            future_to_task = {executor.submit(extract_inmet_precip, *task): task for task in tasks}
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
            for d in days:
                try:
                    extract_inmet_precip(year, month, d, domain, granularity, accumulate, output_path)
                except Exception as e:
                    LOGGER.exception(f"Error processing day {d}: {e}")
                finally:
                    progress.update(task_id, advance=1)
