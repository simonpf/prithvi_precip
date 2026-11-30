"""
prithvi_precip.cli
==================

Command line interface for extracting training and verification data for the Prithvi Precip model.
"""
import click
import logging

from rich.console import Console
from rich.logging import RichHandler

from prithvi_precip.data import (
    era5, geos, imerg, imerg_day, merra2, merra2_precip, era5_precip, mrms, stage4, spc, inmet
)
from prithvi_precip.obs import cpcir, goes, gpm, gridsat, gridsat_goes


# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler()]
)
logger = logging.getLogger("prithvi_precip")
console = Console()


LOGGER = logging.getLogger(__name__)

@click.group()
def prithvi_precip():
    """The command line interface for the 'prithvi_precip' package."""
    pass

prithvi_precip.command(name="extract_merra_data")(merra2.extract_merra_data)
prithvi_precip.command(name="extract_era5_data")(era5.extract_era5_data)
prithvi_precip.command(name="extract_static_merra_data")(merra2.extract_static_merra_data)
prithvi_precip.command(name="extract_imerg_precip")(imerg.extract_precip)
prithvi_precip.command(name="extract_imerg_day_precip")(imerg_day.extract_precip)
prithvi_precip.command(name="extract_merra2_precip")(merra2_precip.extract_precip)
prithvi_precip.command(name="extract_era5_precip")(era5_precip.extract_precip)
prithvi_precip.command(name="extract_geos_forecast")(geos.download_geos_forecasts)
prithvi_precip.command(name="extract_geos_data")(geos.extract_geos_data)
prithvi_precip.command(name="extract_geos_precip")(geos.extract_geos_precip_data)
prithvi_precip.command(name="extract_mrms_precip")(mrms.extract_precip)
prithvi_precip.command(name="extract_inmet_precip")(inmet.extract_precip)
prithvi_precip.command(name="extract_stage4_precip")(stage4.extract_precip)
prithvi_precip.command(name="extract_severe_weather")(spc.extract_training_data)
prithvi_precip.command(name="extract_cpcir_obs")(cpcir.extract_cpcir_observations)
prithvi_precip.command(name="extract_gridsat_goes_obs")(gridsat_goes.extract_goes_observations)
prithvi_precip.command(name="extract_gridsat_obs")(gridsat.extract_goes_observations)
prithvi_precip.command(name="extract_goes_obs")(goes.extract_goes_observations)
prithvi_precip.command(name="extract_gpm_obs")(gpm.process_sensor_data)
