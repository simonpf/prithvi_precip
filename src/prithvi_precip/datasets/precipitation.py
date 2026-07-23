"""
prithvi_precip.datasets.precipitation
=====================================

Provides datasets for loading MERRA-2 data and precipitation fields as targets.
"""
from datetime import datetime
from functools import partial
import logging
from math import trunc
import os
from pathlib import Path
import shutil
from time import sleep
from typing import Dict, List, Optional, Union, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
import xarray as xr
from PrithviWxC.dataloaders.merra2 import output_scalers

from .merra2 import MERRAInputData
from ..data.merra2 import SURFACE_VARS, VERTICAL_VARS, LEVELS
from ..utils import (
    find_input_files,
    load_and_interp_climatology,
    load_dynamic_input,
    load_static_input,
    to_datetime64
)


LOGGER = logging.getLogger(__name__)


def roll_zonal(tensor: torch.Tensor, roll: int) -> torch.Tensor:
    """
    Roll a tensor zonally (along the last dimension) by 'roll' pixels.
    """
    return torch.roll(tensor, roll, dims=-1)


def flip_dim(tensor: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Flip a tensor along the given dimension.
    """
    return torch.flip(tensor, dims=(dim,))


def scale_tensor(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    """
    Scale a tensor spatially via an affine transform.
    """
    from torchvision.transforms.v2.functional import affine
    return affine(tensor, angle=0, translate=[0, 0], shear=0, scale=scale)


def _transform_data(
        inpt: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        roll: int,
        flip_v: bool,
        flip_h: bool,
        scale: float = 1.0
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """
    Transform data by applying zonal roll and meridional flipping.

    Args:
        inpt: The dictionary containing the input data.
        targets: A single tensor containing the target or a dictionary containing the targets
        roll: The number of pixels by which to roll the data zonally.
        flip_v: Whether or not to flip the data meridionally.
        flip_h: Whether or not to flip the data zonally.
        scale: Apply scaling to data

    Return:
        A tuple ``(inpt, target)`` containing the transformed input data.
    """
    coords = inpt["static"][:2]
    if 0 < roll:
        for var in ["x", "static", "climate"]:
            inpt[var] = roll_zonal(inpt[var], roll)
        if isinstance(targets, torch.Tensor):
            targets = roll_zonal(targets, roll)
        else:
            targets = {name: roll_zonal(tnsr, roll) for name, tnsr in targets.items()}

        inpt["static"][:2] = coords

    if flip_v:
        for var in ["x", "static", "climate"]:
            inpt[var] = flip_dim(inpt[var], -2)
        for var in ["x", "climate"]:
            inpt[var][..., 18, :, :] *= -1
            inpt[var][..., -14:, :, :] *= -1
        if isinstance(targets, torch.Tensor):
            targets = flip_dim(targets, -2)
        else:
            targets = {name: flip_dim(tnsr, -2) for name, tnsr in targets.items()}
        inpt["static"][:2] = coords

    if flip_h:
        for var in ["x", "static", "climate"]:
            inpt[var] = flip_dim(inpt[var], -1)
        for var in ["x", "climate"]:
            inpt[var][..., 17, :, :] *= -1
            inpt[var][..., -28:-14, :, :] *= -1
        if isinstance(targets, torch.Tensor):
            targets = flip_dim(targets, -1)
        else:
            targets = {name: flip_dim(tnsr, -1) for name, tnsr in targets.items()}
        inpt["static"][:2] = coords

    if scale != 1.0:
        for var in ["x", "static", "climate"]:
            inpt[var] = scale_tensor(inpt[var], scale)
        if isinstance(targets, torch.Tensor):
            targets = scale_tensor(targets[None], scale)[0]
        else:
            targets = {name: scale_tensor(tnsr[None], scale)[0] for name, tnsr in targets.items()}

    return inpt, targets


class DirectPrecipForecastDataset(MERRAInputData):
    """
    A PyTorch Dataset for loading precipitation forecast training data for direct forecasts without
    unrolling.
    """
    def __init__(
            self,
            training_data_path: Union[Path, str],
            input_time: Union[int, List[int]] = 3,
            lead_time: int = 3,
            accumulation_period: int = 3,
            max_steps: int = 24,
            climate: bool = True,
            sampling_rate: float = 1.0,
            reference_data: str = "imerg",
            center_meridionally: bool = True,
            validation: bool = False,
            local_data: Optional[Path] = None,
            augment: bool = False,
            source: str = "merra2",
            start_time: Optional[np.datetime64] = None,
            end_time: Optional[np.datetime64] = None
    ):
        """
        Args:
            training_data_path: The directory containing the dynamic input data.
            input_time: A single int or a list of ints specifying the time different between the two
                input timesteps.
            lead_time: The lead time step.
            accumulation_period: The precipitation accumulation period.
            max_steps: The maximum number of timesteps to forecast precipitation.
            climate: Whether to include climatology data in the input.
            sampling_rate: Sub- or super-sample dataset.
            reference_data: Name of the reference data source.
            center_meridionally: If True, will use mid-point averaging to reduce the latitude dimension
                of the input data by one. If False, will use negative paddgin.
            validation: Flat indicating whether the dataset is used to load validation or training data.
            local_data: An optional path pointing to a location to which to copy the training data. This should
                typically be node-local memory that can be accessed rapidly.
            augment: Whether or not to augment the input data using random zonal rolls and meridional flips.
            source: The source of the input data: 'merra2' or 'geos'
        """
        self.training_data_path = Path(training_data_path)
        self.data_path = self.training_data_path.parent
        if not isinstance(input_time, list):
            self.input_steps = [input_time]
        else:
            self.input_steps = input_time

        if lead_time is None:
            lead_time = self.input_steps[0]
            LOGGER.info(
                "No explicit lead time provided. Falling back to input step %s h.",
                lead_time
            )
        self.lead_time = lead_time

        self.accumulation_period = accumulation_period
        self.max_steps = max_steps
        self.climate = climate
        self.sampling_rate = sampling_rate
        self.reference_data = reference_data
        self.center_meridionally = center_meridionally
        self.validation = validation
        self.augment = augment

        self.local_data = None
        if local_data is not None:
            self.local_data = Path(local_data)
        self.source = source

        self.input_times, self.input_files = find_input_files(self.training_data_path, source=source)
        output_times, output_files = self.find_precip_files(
            self.training_data_path,
            reference_data=self.reference_data,
            accumulation_period=self.accumulation_period
        )
        if start_time is None:
            start_time = output_times.min()
        else:
            start_time = np.datetime64(start_time)
        if end_time is None:
            end_time = output_times.max()
        else:
            end_time = np.datetime64(end_time)
        mask = (start_time <= output_times) * (output_times <= end_time)
        self.output_times = output_times[mask]
        self.output_files = output_files[mask]
            
        self._pos_sig = None
        self.input_indices, self.output_indices = self.calculate_valid_samples()
        self.rng = np.random.default_rng(seed=42)

        if self.local_data is not None:
            self.split_and_copy_files()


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
            output_files += list(self.output_files[out_inds])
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
            climatology = training_local.parent / "climatology"
            if not climatology.exists():
                shutil.copytree(self.training_data_path.parent / "climatology", climatology, dirs_exist_ok=True)
            static_data = training_local.parent / "static"
            if not static_data.exists():
                shutil.copytree(self.training_data_path.parent / "static", static_data, dirs_exist_ok=True)
        else:
            static_data = training_local.parent / "static"
            while not static_data.exists():
                sleep(0.1)

        rank = int(os.environ.get("RANK", 0))

        self.training_data_path = training_local
        self.data_path = self.training_data_path.parent
        self.input_times, self.input_files = find_input_files(self.training_data_path, source="merra2")
        self.output_times, self.output_files = self.find_precip_files(
            self.training_data_path,
            reference_data=self.reference_data,
            accumulation_period=self.accumulation_period
        )

        # Filter input and output times to ensure all processes have the same number of samples.
        input_times_new = []
        input_files_new = []
        for input_time, input_file in zip(self.input_times, self.input_files):
            if input_file in input_files:
                input_times_new.append(input_time)
                input_files_new.append(input_file)
        self.input_times = input_times_new
        self.input_files = input_files_new

        output_times_new = []
        output_files_new = []
        for output_time, output_file in zip(self.output_times, self.output_files):
            if output_file in output_files:
                output_times_new.append(output_time)
                output_files_new.append(output_file)
        self.output_times = output_times_new
        self.output_files = output_files_new

        self.input_indices, self.output_indices = self.calculate_valid_samples()
        assert len(self.input_indices) == n_samples_local

    def find_precip_files(
            self,
            training_data_path: Path,
            reference_data: str,
            accumulation_period: int
    ) -> np.ndarray:
        """
        Find precip files for training.
        """
        times = []
        files = []

        prefix = f"{reference_data.lower()}"
        pattern = f"{reference_data.lower()}_{accumulation_period}/**/{prefix}*.nc"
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


    def worker_init_fn(self, w_id: int) -> None:
        """
        Seeds the dataset loader's random number generator.
        """
        seed = int.from_bytes(os.urandom(4), "big") + w_id
        self.rng = np.random.default_rng(seed)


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
            input_times = [sample_time - np.timedelta64(step, "h") for step in self.input_steps]

            output_times = [
                sample_time + np.timedelta64(t_i * self.lead_time, "h") for t_i in np.arange(0, self.max_steps + 1)
            ]
            output_times = [t_o for t_o in output_times if t_o in self.output_times]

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
                    output_ind = np.searchsorted(self.output_times, output_time)
                    output_inds.append(output_ind)
                output_indices.append(output_inds + [-1] * (1 + self.max_steps - len(output_inds)))

        return np.array(input_indices), np.array(output_indices)

    def __len__(self) -> int:
        """The number of samples in the dataset."""
        return trunc(len(self.input_indices) * self.sampling_rate)

    def load_data(
            self,
            index: int,
            roll: int,
            flip_v: bool,
            flip_h: bool,
            scale: float = 1.0
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Load input and target data.

        Args:
            The index of the sample.
            roll: The number of pixels by which to roll latitudes.
            flip_v: Whether or not to flip the data meridionally.
            flip_h: Whether or not to flip the data zonally.
            scale: Apply scaling to data
        """
        input_time = self.input_steps[0]
        input_indices = self.input_indices[index]
        if self.validation:
            step_ind = int(index * self.sampling_rate) % len(self.input_steps)
            input_indices = [input_indices[step_ind], input_indices[-1]]
            input_time = self.input_steps[step_ind]
        else:
            if 1 < len(self.input_steps):
                step_ind = self.rng.integers(len(self.input_steps))
                input_indices = [input_indices[step_ind], input_indices[-1]]
                input_time = self.input_steps[step_ind]

        input_files = [self.input_files[ind] for ind in input_indices]
        input_times = [self.input_times[ind] for ind in input_indices]

        dynamic_in = [load_dynamic_input(self.training_data_path / path) for path in input_files]

        static_time = input_times[-1]
        static_in = torch.tensor(load_static_input(static_time, self.data_path))

        # Remove one row along lat dimension.
        pad = partial(nn.functional.pad, pad=((0, 0, 0, -1)))

        if self.center_meridionally:
            transform = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
        else:
            transform = partial(nn.functional.pad, pad=((0, 0, 0, -1)))

        x = {
            "x": transform(torch.stack(dynamic_in, 0)),
            "static": transform(static_in),
            "input_time": torch.tensor(input_time).to(dtype=torch.float32),
        }

        # Apply perturbation to input
        if self.augment:
            d_x = x["x"][1] - x["x"][0]
            noise = 0.05 * torch.tensor(self.rng.normal(size=(2, d_x.shape[0], 1, 1)).astype(np.float32))
            x["x"] += noise * d_x

        inds = self.output_indices[index]
        inds = inds[0 <= inds]

        if self.validation:
            output_ind = inds[int(index * self.sampling_rate) % len(inds)]
        else:
            output_ind = self.rng.choice(inds)
        output_file = self.output_files[output_ind]
        output_time = self.output_times[output_ind]

        lead_time = (output_time - max(input_times)).astype("timedelta64[h]").astype(np.float32)
        x["lead_time"] = torch.tensor(lead_time).to(dtype=torch.float32)

        if self.climate:
            climate = load_and_interp_climatology(output_time, self.data_path)
            x["climate"] = transform(torch.tensor(climate))
            if self.augment:
                noise = 0.05 * torch.tensor(self.rng.normal(size=(d_x.shape[0], 1, 1)).astype(np.float32))
                x["climate"] += noise * d_x

        with xr.open_dataset(self.training_data_path / output_file, engine="h5netcdf", chunks=None, cache=False) as data:
            LOGGER.debug("Loading precip data from %s.", output_file)
            precip = torch.tensor(data.surface_precip.data.astype(np.float32))
            if self.reference_data.startswith("era5"):
                precip = 1e3 * precip
            if precip.shape[0] == 361:
                precip = 0.5 * (precip[1:] + precip[:-1])

        if self.augment and output_ind < (len(self.output_files) - 1):
            next_time = self.output_times[output_ind + 1]
            next_file = self.output_files[output_ind + 1]
            diff = int((next_time - output_time).astype("timedelta64[h]").astype("int64").item())
            if diff <= self.lead_time:
                frac = self.rng.random()
                with xr.open_dataset(self.training_data_path / next_file, engine="h5netcdf", chunks=None, cache=False) as data:
                    LOGGER.debug("Loading next precip data from %s.", output_file)
                    next_precip = torch.tensor(data.surface_precip.data.astype(np.float32))
                    if self.reference_data.startswith("era5"):
                        next_precip = 1e3 * next_precip
                    if next_precip.shape[0] == 361:
                        next_precip = 0.5 * (next_precip[1:] + next_precip[:-1])
                precip = frac * precip + (1.0 - frac) * next_precip
                x["lead_time"] = x["lead_time"] + torch.tensor((1.0 - frac) * diff)

        x, precip = _transform_data(x, precip, roll, flip_v=flip_v, flip_h=flip_h, scale=scale)
        return x, precip


    def __getitem__(self, ind: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and return a single data point from the dataset.
        """
        lower = trunc(ind / self.sampling_rate)
        upper = min(trunc((ind + 1) / self.sampling_rate), len(self.input_indices) - 1)
        if lower < upper and not self.validation:
            ind = self.rng.integers(lower, upper)
        else:
            ind = lower

        try:
            if self.validation:
                return self.load_data(ind, 0, flip_v=False, flip_h=False, scale=1.0)
            roll = 0
            flip_v = False
            flip_h = False
            scale = 1.0
            if self.augment:
                roll = self.rng.integers(0, 576)
                flip_v = 0.5 < self.rng.random()
                flip_h = 0.5 < self.rng.random()
                scale = self.rng.uniform(1.0, 1.2)
            return self.load_data(ind, roll, flip_v=flip_v, flip_h=flip_h, scale=scale)

        except Exception as exc:
            LOGGER.exception(
                "Encountered an error when load training sample %s. Falling back to another "
                " randomly-chosen sample.",
                ind
            )
            new_ind = np.random.randint(0, len(self))
            return self[new_ind]


class AutoregressivePrecipForecastDataset(DirectPrecipForecastDataset):
    """
    A PyTorch Dataset for loading precipitation forecast training data for autoregressive forecasts.
    """
    def __init__(
            self,
            training_data_path: Union[Path, str],
            scaling_factors: Union[Path, str],
            input_time: int = 3,
            lead_time: Optional[int] = None,
            accumulation_period: int = 3,
            max_steps: int = 24,
            climate: bool = True,
            sampling_rate: float = 1.0,
            reference_data: str = "imerg",
            center_meridionally: bool = True,
            validation: bool = False,
            local_data: Optional[Path] = None,
            augment: bool = False,
            source: str = "merra2",
            start_time: Optional[np.datetime64] = None,
            end_time: Optional[np.datetime64] = None
    ):
        """
        Args:
            training_data_path: The directory containing the dynamic input data.
            scaling_factors: Directory containing the scaling factors for the Prithvi-WxC model.
            input_time: The time difference between input samples.
            lead_time: The rollout timestep.
            accumulation_period: The precipitation accumulation period.
            max_steps: The maximum number of timesteps to forecast precipitation.
            climate: Whether to include climatology data in the input.
            sampling_rate: Sub- or super-sample dataset.
            reference_data: Name of the reference data source.
            center_meridionally: If True, will use mid-point averaging to reduce the latitude dimension
                of the input data by one. If False, will use negative paddgin.
            validation: Flat indicating whether the dataset is used to load validation or training data.
            local_data: An optional path pointing to a location to which to copy the training data. This should
                typically be node-local memory that can be accessed rapidly.
            augment: Whether or not to augment the input data using random zonal rolls and meridional flips.
            source: Name of the input dataset.
            start_time: Optional start time to limit the training data to.
            end_time: Optional end time to limit the training data to.
        """
        super().__init__(
            training_data_path=training_data_path,
            input_time=input_time,
            lead_time=lead_time,
            accumulation_period=accumulation_period,
            max_steps=max_steps,
            climate=climate,
            sampling_rate=sampling_rate,
            reference_data=reference_data,
            center_meridionally=center_meridionally,
            validation=validation,
            local_data=local_data,
            augment=augment,
            source=source,
            start_time=start_time,
            end_time=end_time
        )
        scaling_factors = Path(scaling_factors)
        if not scaling_factors.exists():
            raise ValueError(
                "scaling_factors must point to an existing directory and contain the PrithviWxC scaling factors."
            )
        self.output_sig = output_scalers(
            SURFACE_VARS,
            VERTICAL_VARS,
            LEVELS,
            str(scaling_factors / "anomaly_variance_surface.nc"),
            str(scaling_factors / "anomaly_variance_vertical.nc"),
        )[..., None, None] ** 0.5

    def __len__(self) -> int:
        """The number of samples in the dataset."""
        return trunc(len(self.input_indices) * self.sampling_rate)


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

            input_times = [sample_time - np.timedelta64(step, "h") for step in self.input_steps]
            output_times = [
                sample_time + np.timedelta64(t_i * self.lead_time, "h") for t_i in np.arange(1, self.max_steps + 1)
            ]
            output_times = [t_o for t_o in output_times if t_o in self.output_times]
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
                    output_ind = np.searchsorted(self.output_times, output_time)
                    output_inds.append(output_ind)
                output_indices.append(output_inds + [-1] * (self.max_steps - len(output_inds)))

        return np.array(input_indices), np.array(output_indices)


    def load_data(
            self,
            index: int,
            roll: int,
            flip_v: bool,
            flip_h: bool,
            scale: float = 1.0
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Load training data for a specific sample.

        Args:
            index: The index of the sample.
            roll: Roll data by that many pixels in zonal direction.
            flip_v: bool,
            flip_h: bool,
            scale: float = 1.0

        Return:
            A tuple containing the input and target data.
        """
        input_time = self.input_steps[0]
        input_indices = self.input_indices[index]
        if self.validation:
            step_ind = int(index * self.sampling_rate) % len(self.input_steps)
            input_indices = [input_indices[step_ind], input_indices[-1]]
            input_time = self.input_steps[step_ind]
        else:
            if 1 < len(self.input_steps):
                step_ind = self.rng.integers(len(self.input_steps))
                input_indices = [input_indices[step_ind], input_indices[-1]]
                input_time = self.input_steps[step_ind]

        input_files = [self.input_files[ind] for ind in input_indices]
        input_times = [self.input_times[ind] for ind in input_indices]

        dynamic_in = [load_dynamic_input(self.training_data_path / path) for path in input_files]

        static_times = input_times[-1] + np.arange(0, self.max_steps) * np.timedelta64(self.lead_time, "h")
        static_in = [
            torch.tensor(load_static_input(static_time, self.data_path)) for static_time in static_times
        ]

        if self.center_meridionally:
            transform = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
        else:
            transform = partial(nn.functional.pad, pad=(0, 0, 0, -1), mode="constant", value=0)

        x = {
            "x": transform(torch.stack(dynamic_in, 0)),
            "static": transform(torch.stack(static_in, 0)),
            "input_time": torch.tensor(input_time).to(dtype=torch.float32),
            "lead_time": torch.tensor(self.lead_time).to(dtype=torch.float32),
        }

        inds = self.output_indices[index]

        precip = []
        climates = []
        ys = []

        available_times = [
            self.output_times[out_ind] for out_ind in self.output_indices[index]
            if 0 <= out_ind
        ]
        output_indices = [
            out_ind for out_ind in self.output_indices[index] if 0 <= out_ind
        ]

        output_time = input_times[-1]

        for step in range(1, self.max_steps + 1):

            output_time += np.timedelta64(self.lead_time, "h")

            if self.climate:
                climates.append(torch.tensor(load_and_interp_climatology(output_time, self.data_path)))

            if output_time in available_times:
                output_ind = available_times.index(output_time)
                output_file = self.output_files[output_indices[output_ind]]
                with xr.open_dataset(self.training_data_path / output_file, engine="h5netcdf", chunks=None, cache=False) as data:
                    LOGGER.debug("Loading precip data from %s.", output_file)
                    precip_s = torch.tensor(data.surface_precip.data.copy().astype(np.float32))
                    if precip_s.ndim < 3:
                        precip_s = precip_s[None]

                    if self.reference_data.startswith("era5"):
                        precip_s = 1e3 * precip_s

                    if precip_s.shape[0] == 361:
                        precip_s = 0.5 * (precip_s[1:] + precip_s[:-1])

                    precip.append(precip_s)
            else:
                precip.append(torch.nan * torch.zeros((1, 360, 576)))


            if output_time in self.input_times:
                ind = np.searchsorted(self.input_times, output_time)
                y = load_dynamic_input(self.training_data_path / self.input_files[ind])
                if self.climate:
                    y = (y - climates[-1])
                y = y / self.output_sig
                ys.append(transform(y))
            else:
                ys.append(transform(torch.nan * torch.zeros_like(climates[-1])))

        if 0 < len(climates):
            x["climate"] = transform(torch.stack(climates, 0))

        targets = {
            "surface_precip": precip,
            "y": ys
        }

        any_valid_y = any([torch.isfinite(tnsr).any() for tnsr in targets["y"]])
        any_valid_precip = any([torch.isfinite(tnsr).any() for tnsr in targets["surface_precip"]])
        if (not any_valid_y) or (not any_valid_precip):
            LOGGER.info("No valid input in forecast %s.", input_times[-1])
            new_index = self.rng.integers(0, len(self))
            return self[new_index]

        return x, targets


class LongRangePrecipitationForecastDataset(DirectPrecipForecastDataset):
    """
    A PyTorch Dataset for loading precipitation forecast training data for direct forecasts with lead times
    of several weeks.
    """
    def __init__(
            self,
            training_data_path: Union[Path, str],
            input_time: int = 6,
            lead_time: Optional[int] = None,
            accumulation_period: int = 7,
            max_steps: int = 126,
            climate: bool = True,
            sampling_rate: float = 1.0,
            reference_data: str = "imerg_day",
            center_meridionally: bool = True,
            validation: bool = False,
            local_data: Optional[Path] = None,
            augment: bool = False,
            source: str = "merra2"
    ):
        """
        Args:
            training_data_path: The directory containing the dynamic input data.
            input_time: The time difference between input samples.
            lead_time: The rollout timestep.
            accumulation_period: The precipitation accumulation period.
            max_steps: The maximum number of timesteps to forecast precipitation.
            climate: Whether to include climatology data in the input.
            sampling_rate: Sub- or super-sample dataset.
            reference_data: Name of the reference data source.
            center_meridionally: If True, will use mid-point averaging to reduce the latitude dimension
                of the input data by one. If False, will use negative paddgin.
            validation: Flat indicating whether the dataset is used to load validation or training data.
            local_data: An optional path pointing to a location to which to copy the training data. This should
                typically be node-local memory that can be accessed rapidly.
            augment: Whether or not to augment the input data using random zonal rolls and meridional flips.
            source: Name of the input dataset.
        """
        super().__init__(
            training_data_path=training_data_path,
            input_time=input_time,
            lead_time=lead_time,
            accumulation_period=accumulation_period,
            max_steps=max_steps,
            climate=climate,
            sampling_rate=sampling_rate,
            reference_data=reference_data,
            center_meridionally=center_meridionally,
            validation=validation,
            local_data=local_data,
            augment=augment,
            source=source
        )

    def __len__(self) -> int:
        """The number of samples in the dataset."""
        return trunc(len(self.input_indices) * self.sampling_rate)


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

            input_times = [sample_time - np.timedelta64(step, "D") for step in self.input_steps]
            output_times = [
                sample_time + np.timedelta64(t_i * self.lead_time, "D") for t_i in np.arange(1, self.max_steps + 1)
            ]
            output_times = [t_o for t_o in output_times if t_o in self.output_times]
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
                    output_ind = np.searchsorted(self.output_times, output_time)
                    output_inds.append(output_ind)
                output_indices.append(output_inds + [-1] * (self.max_steps - len(output_inds)))

        return np.array(input_indices), np.array(output_indices)


    def load_data(
            self,
            index: int,
            roll: int,
            flip_v: bool,
            flip_h: bool,
            scale: float = 1.0
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Load input and target data.

        Args:
            The index of the sample.
            roll: The number of pixels by which to roll latitudes.
            flip_v: Whether or not to flip the data meridionally.
            flip_h: Whether or not to flip the data zonally.
            scale: Apply scaling to data
        """
        input_time = self.input_steps[0]
        input_indices = self.input_indices[index]
        if self.validation:
            step_ind = int(index * self.sampling_rate) % len(self.input_steps)
            input_indices = [input_indices[step_ind], input_indices[-1]]
            input_time = self.input_steps[step_ind]
        else:
            if 1 < len(self.input_steps):
                step_ind = self.rng.integers(len(self.input_steps))
                input_indices = [input_indices[step_ind], input_indices[-1]]
                input_time = self.input_steps[step_ind]

        input_files = [self.input_files[ind] for ind in input_indices]
        input_times = [self.input_times[ind] for ind in input_indices]

        dynamic_in = [load_dynamic_input(self.training_data_path / path) for path in input_files]

        static_time = input_times[-1]
        static_in = torch.tensor(load_static_input(static_time, self.data_path))

        # Remove one row along lat dimension.
        pad = partial(nn.functional.pad, pad=((0, 0, 0, -1)))

        if self.center_meridionally:
            transform = lambda tnsr: 0.5 * (tnsr[..., 1:, :] + tnsr[..., :-1, :])
        else:
            transform = partial(nn.functional.pad, pad=((0, 0, 0, -1)))

        x = {
            "x": transform(torch.stack(dynamic_in, 0)),
            "static": transform(static_in),
            "input_time": torch.tensor(input_time).to(dtype=torch.float32),
        }

        # Apply perturbation to input
        if self.augment:
            d_x = x["x"][1] - x["x"][0]
            noise = 0.05 * torch.tensor(self.rng.normal(size=(2, d_x.shape[0], 1, 1)).astype(np.float32))
            x["x"] += noise * d_x

        inds = self.output_indices[index]
        inds = inds[0 <= inds]

        if self.validation:
            output_ind = inds[int(index * self.sampling_rate) % len(inds)]
        else:
            output_ind = self.rng.choice(inds)
        output_file = self.output_files[output_ind]
        output_time = self.output_times[output_ind]

        lead_time = (output_time - max(input_times)).astype("timedelta64[D]").astype(np.float32)
        x["lead_time"] = torch.tensor(lead_time).to(dtype=torch.float32)

        if self.climate:
            climate = load_and_interp_climatology(output_time, self.data_path)
            x["climate"] = transform(torch.tensor(climate))
            if self.augment:
                noise = 0.05 * torch.tensor(self.rng.normal(size=(d_x.shape[0], 1, 1)).astype(np.float32))
                x["climate"] += noise * d_x

        with xr.open_dataset(self.training_data_path / output_file, engine="h5netcdf", chunks=None, cache=False) as data:
            LOGGER.debug("Loading precip data from %s.", output_file)
            precip = torch.tensor(data.surface_precip.data.astype(np.float32))
            if self.reference_data.startswith("era5"):
                precip = 1e3 * precip
            if precip.shape[0] == 361:
                precip = 0.5 * (precip[1:] + precip[:-1])

        if self.augment and output_ind < (len(self.output_files) - 1):
            next_time = self.output_times[output_ind + 1]
            next_file = self.output_files[output_ind + 1]
            diff = int((next_time - output_time).astype("timedelta64[D]").astype("int64").item())
            if diff <= self.lead_time:
                frac = self.rng.random()
                with xr.open_dataset(self.training_data_path / next_file, engine="h5netcdf", chunks=None, cache=False) as data:
                    LOGGER.debug("Loading next precip data from %s.", output_file)
                    next_precip = torch.tensor(data.surface_precip.data.astype(np.float32))
                    if self.reference_data.startswith("era5"):
                        next_precip = 1e3 * next_precip
                    if next_precip.shape[0] == 361:
                        next_precip = 0.5 * (next_precip[1:] + next_precip[:-1])
                precip = frac * precip + (1.0 - frac) * next_precip
                x["lead_time"] = x["lead_time"] + torch.tensor((1.0 - frac) * diff)

        x, precip = _transform_data(x, precip, roll, flip_v=flip_v, flip_h=flip_h, scale=scale)
        return x, precip
