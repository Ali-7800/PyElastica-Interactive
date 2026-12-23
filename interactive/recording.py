"""Recorded simulations, stored as compressed NumPy files."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Rod:
    """Centerline of a rod at every recorded time.

    Attributes
    ----------
    times : numpy.ndarray
        Shape (n_frames,).
    position : numpy.ndarray
        Points along the rod. Shape (n_frames, 3, n_points).
    radius : numpy.ndarray
        Radius at each point. Shape (n_frames, n_points).
    """

    times: np.ndarray
    position: np.ndarray
    radius: np.ndarray

    def __post_init__(self):
        n_frames, dimension, n_points = self.position.shape
        if (
            dimension != 3
            or self.times.shape != (n_frames,)
            or self.radius.shape != (n_frames, n_points)
        ):
            raise ValueError(
                "expected times (n_frames,), position (n_frames, 3, n_points) and "
                f"radius (n_frames, n_points), not {self.times.shape}, "
                f"{self.position.shape} and {self.radius.shape}"
            )

    def frame(self, time):
        """Return the index of the recorded frame closest to a time."""
        return int(np.abs(self.times - time).argmin())


def save_recording(path, times, rods, curves=None):
    """Write rods that were recorded at the same times to an .npz file.

    Parameters
    ----------
    path : str or Path
    times : array_like
        Shape (n_frames,).
    rods : dict
        Maps the name of each rod to its (position, radius), shaped as in `Rod`.
        PyElastica stores radii per element, so interpolate them to the points.
    curves : dict, optional
        Maps the names of other quantities to their values at `times`.
    """
    times = np.asarray(times, dtype=np.float64)
    arrays = {"times": times}
    for name, (position, radius) in rods.items():
        rod = Rod(times, np.asarray(position), np.asarray(radius))
        # Single precision is far finer than what can be seen on screen
        arrays[f"{name}_position"] = rod.position.astype(np.float32)
        arrays[f"{name}_radius"] = rod.radius.astype(np.float32)
    for name, values in (curves or {}).items():
        values = np.asarray(values, dtype=np.float64)
        if values.shape != times.shape:
            raise ValueError(f"{name} needs one value per time, not {values.shape}")
        arrays[f"{name}_curve"] = values
    np.savez_compressed(path, **arrays)


def load_recording(path):
    """Return the rods in a file written by `save_recording`, by name."""
    with np.load(Path(path)) as file:
        names = [key[: -len("_position")] for key in file if key.endswith("_position")]
        return {
            name: Rod(
                file["times"],
                file[f"{name}_position"].astype(np.float64),
                file[f"{name}_radius"].astype(np.float64),
            )
            for name in names
        }


def load_curves(path):
    """Return the curves in a file written by `save_recording`, by name."""
    with np.load(Path(path)) as file:
        return {
            key[: -len("_curve")]: file[key] for key in file if key.endswith("_curve")
        }
