"""
prithvi_precip.data.gfs
========================

Functionality to extract precipitation forecasts from the NCEP Global
Forecast System (GFS) and resample them onto the MERRA2 grid.
"""
from calendar import monthrange
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import List, Optional

import click
import numpy as np
from pansat.time import TimeRange, to_datetime, to_datetime64
from pansat.products.model.gfs import GFSForecast
from rich.progress import Progress
from scipy.stats import binned_statistic_2d
import xarray as xr

from ..domains import get_lon_lat_bins


LOGGER = logging.getLogger(__name__)


def download_gfs_forecast(
        init_time: datetime,
        output_path: Path,
        steps: Optional[List[int]] = None,
        domain: str = "merra",
) -> None:
    """
    Download a GFS forecast, resample it to the MERRA grid, and store all
    requested lead times in a single file.

    GFS forecast files bundle every forecast variable into a single grib2
    file that is several hundred megabytes in size, of which only the
    accumulated total precipitation field ('tp') is extracted here. The raw
    downloaded files are deleted again after processing to avoid filling up
    the local pansat cache.

    Args:
        init_time: The initialization (reference) time of the GFS forecast
            cycle to extract.
        output_path: The path to which to write the extracted forecast.
        steps: A list of forecast lead times in hours to extract. Defaults
            to all lead times up to 96 hours (see
            'pansat.products.model.gfs.DEFAULT_STEPS').
        domain: The domain to which to resample the forecast fields.
    """
    LOGGER.info(
        "Extracting GFS forecast for initialization time %s.",
        init_time
    )

    product = GFSForecast(steps=steps)
    recs = product.find_files(TimeRange(init_time))
    recs = sorted(recs, key=product.get_step)

    if len(recs) == 0:
        LOGGER.info(
            "No GFS forecast files found for initialization time %s.",
            init_time
        )
        return None

    lon_bins, lat_bins = get_lon_lat_bins(domain)
    lons_r = 0.5 * (lon_bins[1:] + lon_bins[:-1])
    lats_r = 0.5 * (lat_bins[1:] + lat_bins[:-1])

    # The 'tp' field is the total precipitation accumulated since the start
    # of the forecast. Resampling every requested lead time onto the target
    # grid and differencing consecutive fields yields the precipitation
    # accumulated between two requested lead times.
    cumulative_prev = np.zeros((lats_r.size, lons_r.size), dtype=np.float32)

    valid_times = []
    precip_fields = []

    for rec in recs:
        step = product.get_step(rec)
        valid_time = product.get_valid_time(rec)

        if step == 0:
            # The analysis file does not contain a 'tp' field since no
            # precipitation has accumulated yet.
            cumulative_r = np.zeros((lats_r.size, lons_r.size), dtype=np.float32)
        else:
            try:
                rec = rec.get()
            except Exception:
                LOGGER.warning(
                    "Error downloading GFS forecast file %s.", rec
                )
                continue

            try:
                data = product.open(
                    rec, filter_by_keys={"shortName": "tp", "startStep": 0}
                )
                lons, lats = np.meshgrid(data.longitude.data, data.latitude.data)
                tp = data.tp.data
                valid = np.isfinite(tp)
                cumulative_r = binned_statistic_2d(
                    lons[valid],
                    lats[valid],
                    tp[valid],
                    bins=(lon_bins, lat_bins)
                )[0].T
            except Exception:
                LOGGER.warning(
                    "Error extracting precipitation from GFS forecast file %s.",
                    rec.local_path
                )
                continue
            finally:
                if rec.local_path is not None:
                    rec.local_path.unlink(missing_ok=True)

        precip_fields.append(cumulative_r - cumulative_prev)
        valid_times.append(to_datetime64(valid_time))
        cumulative_prev = cumulative_r

    if len(precip_fields) == 0:
        LOGGER.warning(
            "Could not extract any GFS forecast fields for initialization "
            "time %s.",
            init_time
        )
        return None

    data = xr.Dataset({
        "latitude": (("latitude",), lats_r),
        "longitude": (("longitude",), lons_r),
        "valid_time": (("valid_time",), np.stack(valid_times)),
        "surface_precip": (
            ("valid_time", "latitude", "longitude"), np.stack(precip_fields)
        ),
    })
    data["initialization_time"] = to_datetime64(init_time)
    data = data.sortby("valid_time")

    output_path = Path(output_path)
    output_path.mkdir(exist_ok=True, parents=True)
    encoding = {"surface_precip": {"dtype": np.float32, "zlib": True}}
    fname = to_datetime(init_time).strftime("gfs_forecast_%Y%m%d%H%M.nc")
    data.to_netcdf(output_path / fname, encoding=encoding)


@click.argument('year', type=int)
@click.argument('month', type=int)
@click.argument('days', nargs=-1, type=int, required=False)
@click.argument('output_path', type=click.Path(writable=True))
@click.option('--cycles', default="0,6,12,18", type=str, help="Comma-separated list of forecast cycles (UTC hour) to extract.")
@click.option('--steps', default=None, type=str, help="Comma-separated list of forecast lead times in hours to extract. Defaults to all lead times up to 96 hours.")
@click.option('--domain', default="merra", type=str, help="The domain to which to resample the forecast fields.")
@click.option('--n_processes', default=1, type=int, help="Number of processes to use for downloading data.")
def extract_gfs_precip(
        year: int,
        month: int,
        days: List[int],
        output_path: Path,
        cycles: str,
        steps: Optional[str],
        domain: str,
        n_processes: int
) -> None:
    """
    Extract GFS forecast precipitation for a given YEAR, MONTH, and optional DAYS.

    YEAR and MONTH are required. If YEAR is set to a value below 1000, data
    for the previous day is extracted, which is useful for scheduled,
    cron-based extraction. DAYS is optional and defaults to extracting data
    for all days of the month.
    """
    if year < 1000:
        yesterday = datetime.today() - timedelta(days=1)
        year = yesterday.year
        month = yesterday.month
        days = [yesterday.day]

    if days:
        LOGGER.info(f"Extracting GFS forecast data for {year}-{month:02d} on days {', '.join(map(str, days))} to {output_path}.")
    else:
        LOGGER.info(f"Extracting GFS forecast data for all days in {year}-{month:02d} to {output_path}.")

    if len(days) == 0:
        _, n_days = monthrange(year, month)
        days = list(range(1, n_days + 1))

    cycle_hours = [int(cycle) for cycle in cycles.split(",")]
    step_list = [int(step) for step in steps.split(",")] if steps else None

    output_path = Path(output_path)

    init_times = []
    for day in days:
        for hour in cycle_hours:
            init_times.append(datetime(year, month, day, hour))

    tasks = []
    for init_time in init_times:
        output_folder = output_path / f"{init_time.year:04}" / f"{init_time.month:02}" / f"{init_time.day:02}"
        tasks.append((init_time, output_folder, step_list, domain))

    if n_processes > 1:
        LOGGER.info(f"Using {n_processes} processes for downloading data.")
        with ProcessPoolExecutor(max_workers=n_processes) as executor, Progress() as progress:
            task_id = progress.add_task("Extracting data:", total=len(tasks))
            future_to_task = {executor.submit(download_gfs_forecast, *task): task for task in tasks}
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
            task_id = progress.add_task("Extracting data:", total=len(tasks))
            for task in tasks:
                try:
                    download_gfs_forecast(*task)
                except Exception as e:
                    LOGGER.exception(f"Error processing initialization time {task[0]}: {e}")
                finally:
                    progress.update(task_id, advance=1)
