"""
prithvi_precip.datasets.s2s
===========================

Datasets for loading WeatherBench ERA5 S2S trainin data.
"""
from datetime import datetime
from functools import partial
import logging
import os
from pathlib import Path
import shutil
from time import sleep
from typing import Dict, List, Iterator, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
import xarray as xr

from ..utils import (
    find_input_files,
    to_datetime,
    to_datetime64,
)


LOGGER = logging.getLogger(__name__)


NAN_REPLACEMENT = {
    119: -260, # Sea-Surface Temperature
    122: -0.5 # Sea Ice
}


def load_position_signal() -> xr.Dataset:
    """
    Load longitude and latitude coordinates.

    Args:
        data_dir: A path object containing the input data

    Return:
        A numpy.ndarray of shape [2 x n_lat x n_lon] containing the latitude and
        longitude coordinates expected by the Prithvi-WxC model.
    """
    lons = np.linspace(0, 360, 241)
    lons = 0.5 * (lons[1:] + lons[:-1])
    lats = np.linspace(-90, 90, 121)
    lons = np.deg2rad(lons)
    lats = np.deg2rad(lats)
    lons, lats = np.meshgrid(lons, lats, indexing="xy")
    return np.stack([lats, lons], axis=0).astype(np.float32)


def load_static_input(time: np.datetime64) -> np.ndarray:
    """
    Load all dynamic data from a given input file and return the data.

    Args:
        time: The time for which to load the static data.
        data_dir: The directory containing the training data.

    Return:
        A numpy ndarray containing all dynamic data for the given
    """
    pos_sig = load_position_signal()
    n_time = 4
    n_pos = pos_sig.shape[0]
    n_lat = pos_sig.shape[1]
    n_lon = pos_sig.shape[2]

    data = np.zeros((n_time + n_pos, n_lat, n_lon), dtype=np.float32)

    doy = time - time.astype("datetime64[Y]").astype(time.dtype)
    doy = doy.astype("timedelta64[D]").astype(int) + 1
    assert 0 <= doy <= 366

    hod = time - time.astype("datetime64[D]").astype(time.dtype)
    hod = hod.astype("timedelta64[h]").astype(int)
    assert 0 <= hod <= 24

    data[0:n_pos] = pos_sig
    #data[n_pos + 0] = np.cos(2 * np.pi * doy / 366)
    #data[n_pos + 1] = np.sin(2 * np.pi * doy / 366)
    #data[n_pos + 2] = np.cos(2 * np.pi * hod / 24)
    #data[n_pos + 3] = np.sin(2 * np.pi * hod / 24)

    return data.astype(np.float32)


def load_climatology(time: np.datetime64, data_dir: Path) -> np.ndarray:
    """
    Load climatology data.

    Args:
         time: A timestamp defining the time for which to load the input data.
         data_dir: The root directory containing the Prithvi-WxC training data.

    Return:
         A numpy array containing the climatology data for the given time.
    """
    date = time.astype("datetime64[s]").item()
    year = date.year
    doy = (date - datetime(year=year, month=1, day=1)).days
    # No climatology for leap years :(.
    doy = min(doy, 364)
    clim_file = Path(data_dir) / "climatology.nc"
    with xr.open_dataset(clim_file, engine="h5netcdf", chunks=None, cache=False) as data:
        clim = data[{"doy": doy}].load().climatology.data.astype(np.float32)
    data.close()
    return clim


class S2SERA5Data(Dataset):
    """
    A PyTorch Dataset for loading daily ERA5 data for long-range weather forecasts.
    """
    def __init__(
            self,
            training_data_path: Union[Path, str],
            input_time: int = 24,
            max_steps: int = 24,
            climate: bool = True,
            center_meridionally: bool = True,
            local_data: Optional[Path] = None,
            validation: bool = False,
            unbind: bool = False,
            all_lead_times: bool = False
    ):

        """
        Args:
            training_data_path (str): Path pointing to the directory containing the dynamic MERRA2
                input data in year/month/day folders.
            input_time: The time step in hours between the two input steps.
            climate: Whether or not to include climatology data in the input.
            center_meridionally: Whether to center input grids meridionally instad of removing the last row
                 (which is the default for the original Prithvi-WxC)
        """
        self.training_data_path = Path(training_data_path)
        self.input_times, self.input_files = find_input_files(self.training_data_path, source="era5")
        self.data_path = self.training_data_path.parent
        self.max_steps = max_steps
        self.climate = climate
        self.validation = validation

        with xr.open_dataset(self.training_data_path.parent / "scaling_factors.nc") as scaling_factors:
            self.sigma = torch.tensor(scaling_factors.input_sigma.data)[None, :, None, None]
            self.mu = torch.tensor(scaling_factors.input_mean.data)[None, :, None, None]
        scaling_factors.close()

        self.input_time = input_time
        self.time_step = input_time
        self.lead_times = 24

        self.input_indices, self.output_indices = self.calculate_valid_samples()
        self._pos_sig = None
        self.center_meridionally = center_meridionally

        self.local_data = None
        if local_data is not None:
            self.local_data = Path(local_data)

        if self.local_data is not None:
            self.split_and_copy_files()

        self.unbind = unbind
        self.all_lead_times = all_lead_times


    def split_and_copy_files(self) -> None:
        """
        Shards data across nodes and copies them to the location pointed to by self.local_data.
        """
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])

        LOGGER.info("Splitting data: %s %s %s", rank, local_rank, world_size)

        n_samples = len(self.input_indices)
        n_samples_local = n_samples // world_size
        start = rank * n_samples_local
        end = start + n_samples_local

        local_input_indices = self.input_indices[start:end]
        local_output_indices = self.output_indices[start:end]

        # Create directory for local data
        base_folder = self.training_data_path.parent.name

        if self.validation:
            training_local = self.local_data / base_folder / f"validation_data_{local_rank:02}"
        else:
            training_local = self.local_data / base_folder / f"training_data_{local_rank:02}"

        training_local.mkdir(exist_ok=True, parents=True)

        # Copy input and output samples.
        LOGGER.info(
            "Copying %s training files to local directory %s.",
            len(local_input_indices),
            training_local
        )
        input_files = []
        input_times = []
        for inds in local_input_indices:
            input_files += list(self.input_files[inds])
        input_files = set(input_files)

        output_files = []
        for inds in local_output_indices:
            out_inds = [ind for ind in inds if 0 <= ind]
            output_files += list(self.input_files[out_inds])
        output_files = set(output_files)
        
        all_files = input_files.union(output_files)

        for path in all_files:
            rel_path = Path(path)
            target_path = training_local / rel_path
            if not target_path.exists():
                target_path.parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(self.training_data_path / rel_path, target_path)

        if local_rank == 0 and not self.validation:
            LOGGER.info(
                "Copying static files to temporary directory."
            )
            climatology = training_local.parent / "climatology.nc"
            if not climatology.exists():
                shutil.copy2(
                    self.training_data_path.parent / "climatology.nc",
                    climatology,
                )
        else:
            if self.climate:
                climatology = training_local.parent / "climatology.nc"
                while not climatology.exists():
                    sleep(0.1)

        rank = int(os.environ.get("RANK", 0))

        self.training_data_path = training_local
        self.data_path = self.training_data_path.parent
        self.input_times, self.input_files = find_input_files(self.training_data_path, source="era5")
        #self.output_times, self.output_files = self.find_precip_files(
        #    self.training_data_path,
        #    reference_data=self.reference_data,
        #    accumulation_period=self.accumulation_period
        #)

        # Filter input and output times to ensure all processes have the same number of samples.
        input_times_new = []
        input_files_new = []
        for input_time, input_file in zip(self.input_times, self.input_files):
            if input_file in input_files:
                input_times_new.append(input_time)
                input_files_new.append(input_file)
        self.input_times = np.array(input_times_new)
        self.input_files = np.array(input_files_new)

        #output_times_new = []
        #output_files_new = []
        #for output_time, output_file in zip(self.output_times, self.output_files):
        #    if output_file in output_files:
        #        output_times_new.append(output_time)
        #        output_files_new.append(output_file)
        #self.output_times = output_times_new
        #self.output_files = output_files_new

        self.input_indices, self.output_indices = self.calculate_valid_samples()
        #assert len(self.input_indices) == n_samples_local

    def calculate_valid_samples(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        A tuple of index arrays containing the indices of input- and output files for all training data
        samples satifying the requested input and lead time combination.

        Return: A tuple '(input_indices, output_indices)' with `input_indices` of shape
            '(n_samples, n_input_times)' containing the indices of all the input files for each data
            samples. Similarly, 'output_indices' is a numpy.ndarray of shape '(n_samples, n_lead_times)'
            containing the corresponding file indices to load for the output data.
        """
        input_indices = []
        output_indices = []
        for ind, sample_time in enumerate(self.input_times):

            input_times = [sample_time - np.timedelta64(24, "h")]
            output_times = [
                sample_time + np.timedelta64(t_i * self.time_step, "h")
                for t_i in np.arange(1, self.max_steps + 1)
            ]
            valid_output_times = [t_o for t_o in output_times if t_o in self.input_times]
            valid = sample_time in self.input_times and any([t_i in self.input_times for t_i in input_times])

            if valid and len(valid_output_times) > 0:

                input_inds = []
                for input_time in input_times:
                    if not input_time in self.input_times:
                        input_inds.append(-1)
                    else:
                        input_inds.append(np.searchsorted(self.input_times, input_time))
                input_inds.append(ind)
                input_indices.append(input_inds)

                output_inds = []
                for output_time in output_times:
                    output_ind = np.searchsorted(self.input_times, output_time)
                    if self.input_times.size == output_ind or self.input_times[output_ind] != output_time:
                        output_inds.append(-1)
                    else:
                        output_inds.append(output_ind)
                output_indices.append(output_inds + [-1] * (self.max_steps - len(output_inds)))

        return np.array(input_indices), np.array(output_indices)

    def get_forecast_input_static(
            self,
            initialization_time: np.datetime64,
            forecast_steps: int
    ):
        """
        Get static forecast input.

        Returns static forecast input for all forecast steps.

        Args:
            initialization_time: The forecast initialization time.
            forecast_steps: The number of forecast steps.

        """
        time_steps = (
            initialization_time + (np.arange(forecast_steps) * self.lead_times[0]).astype("timedelta64[h]")
        )
        # Removes one row along lat dimension.
        if self.center_meridionally:
            center = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
            static_data = [center(torch.tensor(load_static_input(time))) for time in time_steps]
        else:
            pad = partial(nn.functional.pad, pad=((0, 0, 0, -1)))
            static_data = [pad(torch.tensor(load_static_input(time))) for time in time_steps]

        static_data = torch.stack(static_data)
        return static_data

    def get_forecast_input_climate(
            self,
            initialization_time: np.datetime64,
            forecast_steps: int
    ):
        """
        Get climatology input for forecast.

        Args:
            initialization_time: The forecast initialization time.
            forecast_steps: The number of forecast steps.

        """
        time_steps = (
            initialization_time + (np.arange(1, forecast_steps + 1) * self.lead_times[0]).astype("timedelta64[h]")
        )
        # Removes one row along lat dimension.
        if self.center_meridionally:
            center = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
            climates = [center(torch.tensor(load_climatology(time, self.data_path))) for time in time_steps]
        else:
            pad = partial(nn.functional.pad, pad=((0, 0, 0, -1)))
            climates = [pad(torch.tensor(load_climatology(time, self.data_path))) for time in time_steps]

        return torch.stack(climates)

    def __len__(self) -> int:
        """
        The number of samples in the dataset.
        """
        return len(self.input_indices)

    def __getitem__(self, ind: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and return a single data point from the dataset.
        """
        input_files = [self.input_files[ind] for ind in self.input_indices[ind]]
        input_times = [self.input_times[ind] for ind in self.input_indices[ind]]
        output_files = [
            self.input_files[ind] if 0 <= ind else None for ind in self.output_indices[ind]
        ]
        output_times = [self.input_times[ind] for ind in self.output_indices[ind]]

        dynamic_in = []
        for path in input_files:
            with xr.open_dataset(self.training_data_path / path, engine="h5netcdf", chunks=None, cache=False) as data:
                dynamic_in.append(torch.tensor(data.dynamic.load().data))
            data.close()

        static_times = input_times[-1] + np.arange(0, self.max_steps) * np.timedelta64(self.time_step, "h")
        static_in = [
            torch.tensor(load_static_input(static_time)) for static_time in static_times
        ]
        input_time = (input_times[1] - input_times[0]).astype("timedelta64[h]").astype(np.float32)
        lead_time = (output_times[0] - input_times[1]).astype("timedelta64[h]").astype(np.float32)

        dynamic_out = []
        for path in output_files:
            if path is None:
                dynamic_out.append(torch.nan * torch.zeros_like(dynamic_in[-1]))
            else:
                with xr.open_dataset(self.training_data_path / path, engine="h5netcdf", chunks=None, cache=False) as data:
                    dynamic_out.append(
                        torch.tensor(data.dynamic.load().data)
                    )
                    data.close()

        # Remove one row along lat dimension.
        if self.center_meridionally:
            transform = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
        else:
            transform = partial(nn.functional.pad, pad=((0, 0, 0, -1)))

        dynamic_in = torch.stack(dynamic_in, 0)
        static_in = torch.stack(static_in, 0)
        dynamic_out = torch.stack(dynamic_out)

        for ind, nan in NAN_REPLACEMENT.items():
            dynamic_in[:, ind] = torch.nan_to_num(dynamic_in[:, ind], nan=nan)
            dynamic_out[:, ind] = torch.nan_to_num(dynamic_out[:, ind], nan=nan)

        x = {
            "x": transform(dynamic_in),
            "static": transform(static_in),
            "input_time": torch.tensor(input_time),
            "lead_time": torch.tensor(lead_time)
        }

        if self.climate:
            climate = [torch.tensor(load_climatology(time, self.data_path)) for time in output_times]
            climate = torch.stack(climate, 0)
            x["climate"] = transform(climate)
            y = (transform(dynamic_out) - x["climate"]) / (self.sigma.to(dtype=torch.float32) + 1e-3)
        else:
            y = (transform(dynamic_out) - self.mu.to(dtype=torch.float32)) / (self.sigma.to(dtype=torch.float32) + 1e-3)

        targets = {
            "y": torch.unbind(y),
            "surface_precip": torch.unbind(y[:, -1]),
        }

        if self.unbind:
            x["x"] = torch.unbind(x["x"])

        if self.all_lead_times:
            lead_times = torch.arange(1, self.max_steps + 1) * x["lead_time"]
            x["lead_time"] = lead_times

        return x, targets


class S2SGPROFIRData(S2SERA5Data):
    """
    A PyTorch Dataset for loading daily ERA5 and GPROF-IR precipitation estimates.
    """
    def __init__(
            self,
            training_data_path: Union[Path, str],
            input_time: int = 24,
            max_steps: int = 24,
            climate: bool = True,
            center_meridionally: bool = True,
            local_data: Optional[Path] = None,
            validation: bool = False,
            unbind: bool = False,
            all_lead_times: bool = False
    ):

        """
        Args:
            training_data_path (str): Path pointing to the directory containing the dynamic MERRA2
                input data in year/month/day folders.
            input_time: The time step in hours between the two input steps.
            climate: Whether or not to include climatology data in the input.
            center_meridionally: Whether to center input grids meridionally instad of removing the last row
                 (which is the default for the original Prithvi-WxC)
        """
        training_data_path = Path(training_data_path)
        self.gprof_ir_times, self.gprof_ir_files = self.find_gprof_ir_files(training_data_path)
        super().__init__(
            training_data_path=training_data_path,
            input_time=input_time,
            max_steps=max_steps,
            climate=climate,
            center_meridionally=center_meridionally,
            local_data=local_data,
            validation=validation,
            unbind=unbind,
            all_lead_times=all_lead_times
        )
        input_indices = []
        output_indices = []
        for input_inds, output_inds in zip(
                self.input_indices,
                self.output_indices,
        ):
            output_times = [self.input_times[ind] for ind in output_inds]
            if all([time in self.gprof_ir_times for time in output_times]):
                input_indices.append(input_inds)
                output_indices.append(output_inds)

        self.input_indices = input_indices
        self.output_indices = output_indices


    def get_gprof_ir_path(self, era5_path: str)-> str:
        """
        Return relative path of GPROF-IR precipitation matching ERA5 file.

        Args:
            era5_path: The path pointing to an ERA5 file.
        """
        gprof_ir_path = era5_path.replace("dynamic", "gprof_ir_precip_24")
        gprof_ir_path = gprof_ir_path.replace("era5", "gprof_ir_precip")
        return gprof_ir_path[:-5] + ".nc"


    def find_gprof_ir_files(
            self,
            training_data_path: Path,
    ) -> np.ndarray:
        """
        Find precip files for training.
        """
        times = []
        files = []

        reference_data = "gprof_ir_precip"
        accumulation_period = 24
        pattern = f"{reference_data}_{accumulation_period}/**/{reference_data}*.nc"
        date_pattern = f"{reference_data.lower()}_%Y%m%d%H%M%S.nc"

        for path in sorted(list(training_data_path.glob(pattern))):
            try:
                date = datetime.strptime(path.name, date_pattern)
                date64 = to_datetime64(date)
                files.append(str(path.relative_to(training_data_path)))
                times.append(date64)
            except ValueError:
                continue

        times = np.array(times)
        files = np.array(files)
        return times, files


    def calculate_valid_samples(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        A tuple of index arrays containing the indices of input- and output files for all training data
        samples satifying the requested input and lead time combination.

        Return: A tuple '(input_indices, output_indices)' with `input_indices` of shape
            '(n_samples, n_input_times)' containing the indices of all the input files for each data
            samples. Similarly, 'output_indices' is a numpy.ndarray of shape '(n_samples, n_lead_times)'
            containing the corresponding file indices to load for the output data.
        """
        input_indices = []
        output_indices = []
        for ind, sample_time in enumerate(self.input_times):

            input_times = [sample_time - np.timedelta64(24, "h")]
            output_times = [
                sample_time + np.timedelta64(t_i * self.time_step, "h")
                for t_i in np.arange(1, self.max_steps + 1)
            ]
            valid_output_times = [t_o for t_o in output_times if t_o in self.input_times]
            valid = (
                sample_time in self.input_times and
                any([t_i in self.input_times for t_i in input_times]) and
                any([t_o in self.gprof_ir_times for t_o in output_times])
            )

            if valid and len(valid_output_times) > 0:
                input_inds = []
                for input_time in input_times:
                    if not input_time in self.input_times:
                        input_inds.append(-1)
                    else:
                        input_inds.append(np.searchsorted(self.input_times, input_time))
                input_inds.append(ind)
                input_indices.append(input_inds)

                output_inds = []
                for output_time in output_times:
                    output_ind = np.searchsorted(self.input_times, output_time)
                    if self.input_times.size == output_ind or self.input_times[output_ind] != output_time:
                        output_inds.append(-1)
                    else:
                        output_inds.append(output_ind)

                output_indices.append(output_inds)

        return np.array(input_indices), np.array(output_indices)

    def split_and_copy_files(self) -> None:
        """
        Shards data across nodes and copies them to the location pointed to by self.local_data.
        """
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])

        LOGGER.info("Splitting data: %s %s %s", rank, local_rank, world_size)

        n_samples = len(self.input_indices)
        n_samples_local = n_samples // world_size
        start = rank * n_samples_local
        end = start + n_samples_local

        local_input_indices = self.input_indices[start:end]
        local_output_indices = self.output_indices[start:end]

        # Create directory for local data
        base_folder = self.training_data_path.parent.name

        if self.validation:
            training_local = self.local_data / base_folder / f"validation_data_{local_rank:02}"
        else:
            training_local = self.local_data / base_folder / f"training_data_{local_rank:02}"

        training_local.mkdir(exist_ok=True, parents=True)

        # Copy input and output samples.
        LOGGER.info(
            "Copying %s training files to local directory %s.",
            len(local_input_indices),
            training_local
        )
        input_files = []
        input_times = []
        for inds in local_input_indices:
            input_files += list(self.input_files[inds])
        input_files = set(input_files)

        output_files = []
        for inds in local_output_indices:
            out_inds = [ind for ind in inds if 0 <= ind]
            output_files += list(self.input_files[out_inds])

        output_files = set(output_files)
        gprof_ir_files = set([self.get_gprof_ir_path(path) for path in output_files])

        all_files = input_files.union(output_files).union(gprof_ir_files)

        for path in all_files:
            rel_path = Path(path)
            target_path = training_local / rel_path
            source_path = self.training_data_path / rel_path
            if source_path.exists() and not target_path.exists():
                target_path.parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(source_path, target_path)

        if local_rank == 0 and not self.validation:
            LOGGER.info(
                "Copying static files to temporary directory."
            )
            climatology = training_local.parent / "climatology.nc"
            if not climatology.exists():
                shutil.copy2(
                    self.training_data_path.parent / "climatology.nc",
                    climatology,
                )
        else:
            if self.climate:
                climatology = training_local.parent / "climatology.nc"
                while not climatology.exists():
                    sleep(0.1)

        rank = int(os.environ.get("RANK", 0))

        self.training_data_path = training_local
        self.data_path = self.training_data_path.parent
        self.input_times, self.input_files = find_input_files(self.training_data_path, source="era5")
        #self.output_times, self.output_files = self.find_precip_files(
        #    self.training_data_path,
        #    reference_data=self.reference_data,
        #    accumulation_period=self.accumulation_period
        #)

        # Filter input and output times to ensure all processes have the same number of samples.
        input_times_new = []
        input_files_new = []
        for input_time, input_file in zip(self.input_times, self.input_files):
            if input_file in input_files:
                input_times_new.append(input_time)
                input_files_new.append(input_file)
        self.input_times = np.array(input_times_new)
        self.input_files = np.array(input_files_new)

        #output_times_new = []
        #output_files_new = []
        #for output_time, output_file in zip(self.output_times, self.output_files):
        #    if output_file in output_files:
        #        output_times_new.append(output_time)
        #        output_files_new.append(output_file)
        #self.output_times = output_times_new
        #self.output_files = output_files_new

        self.input_indices, self.output_indices = self.calculate_valid_samples()
        #assert len(self.input_indices) == n_samples_local


    def __getitem__(self, ind: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and return a single data point from the dataset.
        """
        input_files = [self.input_files[ind] for ind in self.input_indices[ind]]
        input_times = [self.input_times[ind] for ind in self.input_indices[ind]]
        output_files = [self.input_files[ind] if 0 <= ind else None for ind in self.output_indices[ind]]
        output_times = [
            input_times[-1] + np.timedelta64(t_i * self.time_step, "h")
            for t_i in np.arange(1, self.max_steps + 1)
        ]

        dynamic_in = []
        for path in input_files:
            with xr.open_dataset(self.training_data_path / path, engine="h5netcdf", chunks=None, cache=False) as data:
                dynamic_in.append(torch.tensor(data.dynamic.load().data))
            data.close()

        static_times = input_times[-1] + np.arange(0, self.max_steps) * np.timedelta64(self.time_step, "h")
        static_in = [
            torch.tensor(load_static_input(static_time)) for static_time in static_times
        ]
        input_time = (input_times[1] - input_times[0]).astype("timedelta64[h]").astype(np.float32)
        lead_time = (output_times[0] - input_times[1]).astype("timedelta64[h]").astype(np.float32)

        dynamic_out = []
        gprof_ir_precip = []

        shape = dynamic_in[-1][:, :-1].shape

        for path in output_files:

            if path is None:
                dynamic_out.append(torch.nan * torch.zeros_like(dynamic_in[-1]))
                gprof_ir_precip.append(torch.nan * torch.zeros_like(dynamic_in[-1][-1, :-1]))
            else:
                with xr.open_dataset(self.training_data_path / path, engine="h5netcdf", chunks=None, cache=False) as data:
                    dynamic_out.append(
                        torch.tensor(data.dynamic.load().data)
                    )
                    data.close()

                gprof_ir_path = self.training_data_path / self.get_gprof_ir_path(path)
                if gprof_ir_path.exists():
                    with xr.open_dataset(gprof_ir_path, engine="h5netcdf", chunks=None, cache=False) as data:
                        gprof_ir_precip.append(
                            torch.tensor(data.surface_precip.load().data)
                        )
                    data.close()
                else:
                    gprof_ir_precip.append(torch.nan * torch.zeros_like(dynamic_in[-1][-1, :-1]))

        # Remove one row along lat dimension.
        if self.center_meridionally:
            transform = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
        else:
            transform = partial(nn.functional.pad, pad=((0, 0, 0, -1)))

        dynamic_in = torch.stack(dynamic_in, 0)
        static_in = torch.stack(static_in, 0)
        dynamic_out = torch.stack(dynamic_out)
        gprof_ir_precip = torch.stack(gprof_ir_precip)

        for ind, nan in NAN_REPLACEMENT.items():
            dynamic_in[:, ind] = torch.nan_to_num(dynamic_in[:, ind], nan=nan)
            dynamic_out[:, ind] = torch.nan_to_num(dynamic_out[:, ind], nan=nan)

        x = {
            "x": transform(dynamic_in),
            "static": transform(static_in),
            "input_time": torch.tensor(input_time),
            "lead_time": torch.tensor(lead_time)
        }

        if self.climate:
            climate = [torch.tensor(load_climatology(time, self.data_path)) for time in output_times]
            climate = torch.stack(climate, 0)
            x["climate"] = transform(climate)
            y = (transform(dynamic_out) - x["climate"]) / (self.sigma.to(dtype=torch.float32) + 1e-3)
        else:
            y = (transform(dynamic_out) - self.mu.to(dtype=torch.float32)) / (self.sigma.to(dtype=torch.float32) + 1e-3)


        y[:, -1] = torch.nan
        targets = {
            "y": torch.unbind(y),
            "surface_precip": torch.unbind(gprof_ir_precip),
        }

        if self.unbind:
            x["x"] = torch.unbind(x["x"])

        if self.all_lead_times:
            lead_times = torch.arange(1, self.max_steps + 1) * x["lead_time"]
            x["lead_time"] = lead_times

        return x, targets


class S2SInputLoader(S2SERA5Data):
    """
    An input loader for Prithvi S2S forecasts.
    """
    def __init__(
            self,
            training_data_path: Union[Path, str],
            init_times: np.ndarray,
            input_time: int = 24,
            max_steps: int = 24,
            climate: bool = True,
            center_meridionally: bool = True,
            local_data: Optional[Path] = None,
            validation: bool = False,
            unbind: bool = False,
            all_lead_times: bool = False,
            batch_size: int = 1
    ):

        """
        Args:
            training_data_path (str): Path pointing to the directory containing the dynamic MERRA2
                input data in year/month/day folders.
            input_time: The time step in hours between the two input steps.
            climate: Whether or not to include climatology data in the input.
            center_meridionally: Whether to center input grids meridionally instad of removing the last row
                 (which is the default for the original Prithvi-WxC)
        """
        self.init_times = init_times
        super().__init__(
            training_data_path,
            input_time=input_time,
            max_steps=max_steps,
            climate=climate,
            center_meridionally=center_meridionally,
            local_data=local_data,
            validation=validation,
            unbind=unbind,
            all_lead_times=all_lead_times
        )
        self.batch_size = batch_size


    def calculate_valid_samples(self) -> np.ndarray:
        """
        Calculate the indices of valid forecasts input files.
        """
        input_indices = []
        for ind, sample_time in enumerate(self.input_times):
            if sample_time not in self.init_times:
                continue
            input_times = [sample_time + np.timedelta64(t_i * self.input_time, "h") for t_i in [-1, 0]]
            valid = all([t_i in self.input_times for t_i in input_times])
            if valid:
                prev_ind = np.searchsorted(self.input_times, input_times[0])
                input_indices.append([prev_ind, ind])
        return (np.array(input_indices),) * 2


    def __len__(self) -> int:
        """
        The number of samples in the dataset.
        """
        return len(self.input_indices)


    def load_input(self, ind: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and return a single data point from the dataset.
        """
        input_files = [self.input_files[ind] for ind in self.input_indices[ind]]
        input_times = [self.input_times[ind] for ind in self.input_indices[ind]]
        output_times = [self.input_times[ind] for ind in self.output_indices[ind]]

        dynamic_in = []
        for path in input_files:
            with xr.open_dataset(self.training_data_path / path, engine="h5netcdf", chunks=None, cache=False) as data:
                dynamic_in.append(torch.tensor(data.dynamic.load().data))
            data.close()

        static_times = input_times[-1] + np.arange(0, self.max_steps) * np.timedelta64(self.time_step, "h")
        static_in = [
            torch.tensor(load_static_input(static_time)) for static_time in static_times
        ]
        input_time = (input_times[1] - input_times[0]).astype("timedelta64[h]").astype(np.float32)
        lead_time = (np.array(self.lead_times)).astype("timedelta64[h]").astype(np.float32)

        # Remove one row along lat dimension.
        if self.center_meridionally:
            transform = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
        else:
            transform = partial(nn.functional.pad, pad=((0, 0, 0, -1)))

        dynamic_in = torch.stack(dynamic_in, 0)
        static_in = torch.stack(static_in, 0)

        for ind, nan in NAN_REPLACEMENT.items():
            dynamic_in[:, ind] = torch.nan_to_num(dynamic_in[:, ind], nan=nan)

        x = {
            "x": transform(dynamic_in),
            "static": transform(static_in),
            "input_time": torch.tensor(input_time),
            "lead_time": torch.tensor(lead_time)
        }

        if self.climate:
            climate = [torch.tensor(load_climatology(time, self.data_path)) for time in output_times]
            climate = torch.stack(climate, 0)
            x["climate"] = transform(climate)

        if self.unbind:
            x["x"] = torch.unbind(x["x"])

        if self.all_lead_times:
            lead_times = torch.arange(1, self.max_steps + 1) * x["lead_time"]
            x["lead_time"] = lead_times

        return input_times[-1], x

    def __getitem__(self, ind: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and return a single data point from the dataset.
        """

        if len(self) <= ind:
            raise ValueError(
                "Index %s exceeds size of dataset.", len(self)
            )

        batch_start = ind * self.batch_size
        batch_end = min(batch_start + self.batch_size, self.input_indices.shape[0])

        batch = {}
        init_times = []

        for sample_ind in range(batch_start, batch_end):
            init_time, inpt = self.load_input(sample_ind)
            init_times.append(init_time)
            for var, tnsr in inpt.items():
                batch.setdefault(var, []).append(tnsr)

        init_times = np.stack(init_times)
        valid_times = (
            init_times[:, None] +
            np.arange(1, self.max_steps + 1) * np.timedelta64(self.input_time, "h")[None]
        )

        batch = {
            name: torch.stack(tnsrs) for name, tnsrs in batch.items()
        }
        return init_times, valid_times, batch
