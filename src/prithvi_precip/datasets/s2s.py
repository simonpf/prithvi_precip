"""
prithvi_precip.datasets.s2s
===========================

Datasets for loading WeatherBench ERA5 S2S trainin data.
"""
from datetime import datetime
import logging
from pathlib import Path
from typing import Dict, List, Iterator, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
import xarray as xr

from ..utils import (
    find_input_files,
    load_climatology,
    load_static_input,
    load_dynamic_input,
    to_datetime,
    to_datetime64,
)


LOGGER = logging.getLogger(__name__)


NAN_REPLACEMENT = {
    108: -0.5 # Sea Ice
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
    lats = 0.5 * (lons[1:] + lons[:-1])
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

    data = np.zeros((n_time + n_pos, n_lat, n_lon))

    doy = time - time.astype("datetime64[Y]").astype(time.dtype)
    doy = doy.astype("timedelta64[D]").astype(int) + 1
    assert 0 <= doy <= 366

    hod = time - time.astype("datetime64[D]").astype(time.dtype)
    hod = hod.astype("timedelta64[h]").astype(int)
    assert 0 <= hod <= 24

    data[0:n_pos] = pos_sig
    data[n_pos + 0] = np.cos(2 * np.pi * doy / 366)
    data[n_pos + 1] = np.sin(2 * np.pi * doy / 366)
    data[n_pos + 2] = np.cos(2 * np.pi * hod / 24)
    data[n_pos + 3] = np.sin(2 * np.pi * hod / 24)

    return data.astype(np.float32)


class S2SInputData(Dataset):
    """
    A PyTorch Dataset for daily ERA5 data.
    """
    def __init__(
            self,
            training_data_path: Union[Path, str],
            input_time: int = 24,
            max_steps: int = 24,
            climate: bool = True,
            center_meridionally: bool = True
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

        self.input_time = input_time
        self.time_step = input_time
        self.lead_times = 24

        self.input_indices, self.output_indices = self.calculate_valid_samples()
        self._pos_sig = None
        self.center_meridionally = center_meridionally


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

            input_times = [sample_time - np.timedelta64(step, "h") for step in [0, 24]]
            output_times = [
                sample_time + np.timedelta64(t_i * self.time_step, "h")
                for t_i in np.arange(1, self.max_steps + 1)
            ]
            output_times = [t_o for t_o in output_times if t_o in self.input_times]
            valid = sample_time in self.input_times and any([t_i in self.input_times for t_i in input_times])

            if valid and len(output_times) > 0:

                input_inds = []
                for input_time in input_times:
                    if not input_time in self.input_times:
                        input_inds.append(-1)
                    else:
                        input_inds.append(np.searchsorted(self.input_times, input_times[0]))
                input_inds.append(ind)
                input_indices.append(input_inds)

                output_inds = []
                for output_time in output_times:
                    output_ind = np.searchsorted(self.input_times, output_time)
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
        output_files = [self.input_files[ind] for ind in self.output_indices[ind]]
        output_times = [self.input_times[ind] for ind in self.output_indices[ind]]


        dynamic_in = [
            torch.tensor(xr.load_dataset(self.training_data_path / path).dynamic.data)
            for path in input_files
        ]
        static_in = torch.tensor(load_static_input(input_times[-1]))
        input_time = (input_times[1] - input_times[0]).astype("timedelta64[h]").astype(np.float32)
        lead_time = (output_times[0] - input_times[1]).astype("timedelta64[h]").astype(np.float32)

        dynamic_out = [
            torch.tensor(xr.load_dataset(self.training_data_path / path).dynamic.data)
            for path in output_files
        ]
        #climate = [torch.tensor(load_climatology(time, self.data_path)) for time in output_times]

        # Remove one row along lat dimension.
        if self.center_meridionally:
            transform = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
        else:
            transform = partial(nn.functional.pad, pad=((0, 0, 0, -1)))

        dynamic_in = torch.stack(dynamic_in, 0)
        dynamic_out = torch.stack(dynamic_out)
        for ind, nan in NAN_REPLACEMENT:
            dynamic_in[:, ind] = np.nan_to_num(dynamic_in[:, ind], nan=nan)
            dynamic_out[:, ind] = np.nan_to_num(dynamic_out[:, ind], nan=nan)

        x = {
            "x": transform(dynamic_in),
            "static": transform(static_in),
            #"climate": transform(torch.tensor(climate[0])),
            "input_time": torch.tensor(input_time),
            "lead_time": torch.tensor(lead_time)
        }
        y = transform(dynamic_out)

        return x, y

