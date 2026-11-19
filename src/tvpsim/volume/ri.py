"""Empirical refractive index calculated from fractional double-bond conversion."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np

from .output import _write_json


@dataclass(frozen=True)
class RefractiveIndexModel:
    """Quadratic relation n(X) = aX² + bX + c at a specified wavelength.

    The default 460 nm projection uses the supplied 470 nm coefficients.
    For another optical relation, supply its coefficients and wavelength together.
    """

    a: float = -0.0177
    b: float = 0.0221
    c: float = 1.5377
    wavelength_nm: float = 460.0
    label: str = "Conversion-dependent refractive index"
    valid_conversion_range: tuple | None = None

    def __post_init__(self):
        values = [self.a, self.b, self.c, self.wavelength_nm]
        if not np.isfinite(values).all() or self.c <= 0 or self.wavelength_nm <= 0:
            raise ValueError("RI coefficients must be finite with positive intercept and wavelength")
        if self.valid_conversion_range is not None:
            low, high = self.valid_conversion_range
            if not 0 <= low < high <= 1:
                raise ValueError("Invalid fractional conversion calibration range")

    def evaluate(self, X, dtype="float32"):
        x = np.asarray(X, dtype=dtype)
        out = np.empty_like(x)
        with np.errstate(over="ignore", invalid="ignore"):
            np.multiply(x, self.a, out=out)
            np.add(out, self.b, out=out)
            np.multiply(out, x, out=out)
            np.add(out, self.c, out=out)
        if not np.isfinite(out).all() or np.any(out <= 0):
            raise ValueError("RI coefficients produce nonpositive or nonfinite refractive indices")
        return out


def _warn_ri(model, low, high):
    limits = model.valid_conversion_range
    if limits is not None and (low < limits[0] or high > limits[1]):
        warnings.warn(
            f"RI extrapolation: conversion range [{low:g}, {high:g}] exceeds "
            "the declared calibration range", RuntimeWarning, stacklevel=3,
        )


def _fill_index(conversion, index, model, chunk):
    low, high = float("inf"), float("-inf")
    for frame in range(len(conversion)):
        source = conversion[frame].reshape(-1)
        target = index[frame].reshape(-1)
        for start in range(0, source.size, chunk):
            values = source[start:start + chunk]
            target[start:start + chunk] = model.evaluate(values, index.dtype)
            low = min(low, float(values.min()))
            high = max(high, float(values.max()))
    _warn_ri(model, low, high)
    return dict(asdict(model), input="fractional conversion",
                evaluated_range=[low, high], temperature_dependence=False)


def derive_refractive_index(result, model=None, *, dtype="float32", chunk_voxels=1_000_000,
                            overwrite=False):
    """Store RI for a volume result. Optical intervals use finalize_interval_history."""
    model = model or RefractiveIndexModel()
    if dtype not in ("float32", "float64") or int(chunk_voxels) != chunk_voxels or chunk_voxels < 1:
        raise ValueError("Invalid RI output controls")
    chunk = int(chunk_voxels)
    conversion = result["conversion"]
    key = "refractive_index"
    path = None if result.directory is None else result.directory / "refractive_index.npy"
    if not overwrite and (key in result.fields or (path is not None and path.exists())):
        raise FileExistsError("Refractive index is already present")
    if path is not None and (
        "interval_history" in result.metadata or (path.parent / "interval_manifest.json").exists()
    ):
        raise ValueError(
            "Use finalize_interval_history(result, schedule, model, overwrite=True) "
            "to update both the RI field and the optical interval manifest."
        )

    entry = {"file": "refractive_index.npy", "units": "dimensionless"}
    if path is None:
        index = np.empty(conversion.shape, dtype=dtype)
        model_info = _fill_index(conversion, index, model, chunk)
    else:
        # Stage both products so a failed evaluation cannot truncate a saved map.
        with TemporaryDirectory(dir=path.parent, prefix=".tvpsim-ri-") as tmp:
            staging = Path(tmp)
            candidate = staging / path.name
            mapped = np.lib.format.open_memmap(candidate, mode="w+", dtype=dtype,
                                                shape=conversion.shape)
            try:
                model_info = _fill_index(conversion, mapped, model, chunk)
                mapped.flush()
            finally:
                mapped._mmap.close()

            metadata = dict(result.metadata, refractive_index_model=model_info,
                            fields={**result.metadata["fields"], key: entry})
            sidecar = staging / "metadata.json"
            _write_json(sidecar, metadata)
            old = result.fields.get(key)
            had_mapping = isinstance(old, np.memmap)
            if had_mapping:
                old._mmap.close()
            backup = staging / "old.npy"
            try:
                if path.exists():
                    if not overwrite:
                        raise FileExistsError("Refractive index is already present")
                    path.replace(backup)
                candidate.replace(path)
                sidecar.replace(path.parent / sidecar.name)
            except BaseException:
                if backup.exists():
                    backup.replace(path)
                elif not candidate.exists():
                    path.unlink(missing_ok=True)
                if had_mapping and path.exists():
                    result.fields[key] = np.load(path, mmap_mode="r", allow_pickle=False)
                raise
        index = np.load(path, mmap_mode="r", allow_pickle=False)
    result.fields[key] = index
    result.metadata["refractive_index_model"] = model_info
    result.metadata["fields"][key] = entry
    return index
