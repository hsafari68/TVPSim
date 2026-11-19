"""Bounded-memory conversion/RI histories on a selected physical-time interval.

Sparse reconstruction interpolates fractional conversion in time and evaluates
the refractive-index relation at the interpolated conversion.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import math
import os
import shutil
import uuid

import numpy as np

from .types import Grid3D, VolumeResult
from .ri import RefractiveIndexModel, _warn_ri
from .output import SnapshotWriter, _write_json, load_volume_result

INTERVAL_SCHEMA = "tvpsim.optical.interval/1"
OPTICAL_FIELDS = ("conversion", "refractive_index")


def _times(values, name, *, minimum=1):
    a = np.asarray(values, dtype=np.float64)
    if (a.ndim != 1 or len(a) < minimum or not np.isfinite(a).all()
            or np.any(a < 0.) or np.any(np.diff(a) <= 0.)):
        raise ValueError(f"{name} must be finite, nonnegative and strictly increasing")
    return a


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a positive integer")
    if not np.isfinite(value) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _dtype(value):
    if value not in ("float32", "float64"):
        raise ValueError("History dtype must be float32 or float64")
    return np.dtype(value)


def _regular(start, end, step, max_frames):
    count = int(math.floor((end-start)/step + 1.e-10))
    if count + 1 > max_frames:
        raise ValueError("Requested interval exceeds max_frames; increase the output spacing")
    a = start + np.arange(count+1, dtype=np.float64)*step
    return a[(a >= start) & (a <= end)]


@dataclass(frozen=True)
class IntervalSchedule:
    """Dense target times and the subset actually downloaded from the solver."""
    mode: str
    time_grid: str
    dense_times_s: tuple
    save_times_s: tuple
    keyframe_indices: tuple
    keyframe_stride: int
    protected_times_s: tuple

    def __post_init__(self):
        dense = _times(self.dense_times_s, "dense_times_s")
        saved = _times(self.save_times_s, "save_times_s")
        ids = np.asarray(self.keyframe_indices)
        if self.mode not in ("dense", "sparse") or self.time_grid not in ("light_frames", "uniform"):
            raise ValueError("Invalid interval mode or time_grid")
        _positive_integer(self.keyframe_stride, "keyframe_stride")
        if ids.ndim != 1 or len(ids) != len(saved) or ids.dtype.kind not in "iu":
            raise ValueError("keyframe_indices must index the dense target times")
        if np.any(ids < 0) or np.any(ids >= len(dense)) or np.any(np.diff(ids) <= 0):
            raise ValueError("keyframe_indices must be increasing and in range")
        if not np.array_equal(dense[ids], saved) or ids[0] != 0 or ids[-1] != len(dense)-1:
            raise ValueError("Both interval endpoints and all keyframe times must match dense times")
        if self.mode == "dense" and len(ids) != len(dense):
            raise ValueError("Dense mode must save every requested target time")
        protected = np.asarray(self.protected_times_s, dtype=float)
        if protected.ndim != 1 or not np.isfinite(protected).all():
            raise ValueError("Invalid protected times")
        if any(t not in saved for t in protected):
            raise ValueError("Protected times must be saved keyframes")

    @property
    def start_s(self):
        return float(self.dense_times_s[0])

    @property
    def end_s(self):
        return float(self.dense_times_s[-1])

    def summary(self):
        return {
            "mode": self.mode, "time_grid": self.time_grid,
            "interval_start_s": self.start_s, "interval_end_s": self.end_s,
            "target_frames": len(self.dense_times_s),
            "saved_frames": len(self.save_times_s),
            "keyframe_stride": self.keyframe_stride,
            "protected_times_s": list(self.protected_times_s),
            "simulation_starts_at_s": 0.0,
        }


def interval_schedule(light, *, start_s, end_s, mode="sparse",
                      time_grid="light_frames", interval_dt_s=0.05,
                      keyframe_stride=4, light_stop_s=None,
                      extra_keyframe_times_s=(), max_frames=1_000_000):
    """Plan inclusive interval snapshots without reading the 4D light array.

    light_frames: use chronological input frame boundaries, not stored-cycle
    indices. Both requested endpoints are added exactly. Beyond the input's
    end, interval_dt_s supplies the dark-output spacing.
    uniform: use start_s + k*interval_dt_s, plus the exact end.
    The physical shutter and explicit extra keyframes are always retained.
    Sparse saving does not increase the integration timestep or skip light.
    """
    start, end, step = map(float, (start_s, end_s, interval_dt_s))
    if not np.isfinite([start, end, step]).all() or start < 0 or end < start or step <= 0:
        raise ValueError("Require 0 <= start_s <= end_s and interval_dt_s > 0")
    stride = _positive_integer(keyframe_stride, "keyframe_stride")
    max_frames = _positive_integer(max_frames, "max_frames")
    if mode not in ("dense", "sparse"):
        raise ValueError("mode must be dense or sparse")
    if time_grid not in ("light_frames", "uniform"):
        raise ValueError("time_grid must be light_frames or uniform")
    if light_stop_s is not None and (not np.isfinite(light_stop_s) or light_stop_s < 0):
        raise ValueError("light_stop_s must be nonnegative and finite")
    extra = np.asarray(extra_keyframe_times_s, dtype=float)
    if (extra.ndim != 1 or not np.isfinite(extra).all()
            or np.any(extra < start) or np.any(extra > end)):
        raise ValueError("extra_keyframe_times_s must lie in the requested interval")
    shutter = min(light.end_s, float(light_stop_s)) if light_stop_s is not None else light.end_s
    from .solver import _schedule_time_tolerance
    tol = _schedule_time_tolerance(light, end)
    explicit_stop = light_stop_s is not None and float(light_stop_s) < light.end_s
    protect_stop = (start < shutter < end if explicit_stop else
                    start+tol < shutter < end-tol)
    anchors = np.unique(np.r_[start, end, extra,
                            [shutter] if protect_stop else []])
    if time_grid == "uniform":
        base = _regular(start, end, step, max_frames)
    else:
        base = np.asarray(light.edges_s, dtype=np.float64)
        base = base[(base > start) & (base < end)]
        if end > light.end_s:
            dark_start = max(start, light.end_s)
            base = np.r_[base, _regular(dark_start, end, step, max_frames)]
    # Match the solver's envelope for accumulated frame-edge roundoff. Explicit
    # anchors (including an off-grid shutter) are never rounded or merged.
    keep = np.ones(len(base), dtype=bool)
    at = np.searchsorted(anchors, base)
    for shift in (0, -1):
        ids = np.clip(at + shift, 0, len(anchors)-1)
        keep &= np.abs(base-anchors[ids]) > tol
    dense = np.unique(np.r_[anchors, base[keep]])
    if len(dense) > max_frames:
        raise ValueError("Requested interval exceeds max_frames")
    protected_ids = np.searchsorted(dense, anchors)
    ids = (np.arange(len(dense)) if mode == "dense" else
           np.unique(np.r_[np.arange(0, len(dense), stride), protected_ids]))
    return IntervalSchedule(mode, time_grid, tuple(dense), tuple(dense[ids]),
                            tuple(map(int, ids)), stride if mode == "sparse" else 1,
                            tuple(anchors))


def estimate_interval_storage(grid, schedule, *, dtype="float32",
                              reconstruct_fields=()):
    """Raw on-disk bytes, excluding small NPY headers, metadata and masks."""
    itemsize = _dtype(dtype).itemsize
    fields = tuple(reconstruct_fields)
    if len(set(fields)) != len(fields) or not set(fields) <= set(OPTICAL_FIELDS):
        raise ValueError("Reconstruct only unique conversion / refractive_index fields")
    n, k = len(schedule.dense_times_s), len(schedule.save_times_s)
    one = grid.size * itemsize
    # Direct snapshots: always X + n. Reconstructed products are additional.
    rebuilt = n*one*len(fields) if schedule.mode == "sparse" else 0
    return {"bytes_per_volume": one, "saved_frames": k, "dense_target_frames": n,
            "saved_conversion_bytes": k*one, "saved_ri_bytes": k*one,
            "reconstructed_bytes": rebuilt, "total_field_bytes": 2*k*one+rebuilt,
            "gpu_conversion_readback_bytes": k*one,
            "ri_extra_gpu_readback_bytes": 0}


def preflight_interval_output(directory, grid, schedule, *, dtype="float32",
                              reconstruct_fields=(), reserve_fraction=0.10):
    """Check available disk space for keyframes and any reconstructed fields."""
    if not np.isfinite(reserve_fraction) or not 0 <= reserve_fraction < 1:
        raise ValueError("reserve_fraction must be in [0, 1)")
    path = Path(directory).expanduser().resolve()
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    estimate = estimate_interval_storage(grid, schedule, dtype=dtype,
                                         reconstruct_fields=reconstruct_fields)
    # Both result masks plus header/JSON allowance; sparse source and optional
    # reconstructed products coexist. No credit for files that may be replaced.
    need = estimate["total_field_bytes"] + 2*grid.size + 2**20
    free = shutil.disk_usage(parent).free
    if need > free*(1-reserve_fraction):
        raise OSError(f"Interval output needs approximately {need/2**30:.3f} GiB "
                      f"plus the requested free-space reserve; {free/2**30:.3f} GiB free. "
                      "Use sparse mode, disable dense reconstruction, shorten the "
                      "interval, or choose another disk.")
    return dict(estimate, required_bytes_with_overhead=need, free_bytes=free,
                reserve_fraction=reserve_fraction)


def _safe_child(directory, name):
    p = (directory / name).resolve()
    if p.parent != directory:
        raise ValueError("History filenames must stay in the result directory")
    return p


def finalize_interval_history(result, schedule, model, *, dtype="float32",
                              chunk_voxels=1_000_000, flush_every_frames=1,
                              overwrite=False, progress=None):
    """Derive n at saved X times and write a portable optical-interval manifest.

    The RI file is calculated in chunks and linked from the metadata after writing.
    All arrays remain (time,z,y,x), on the original physical resin grid.
    """
    dt = _dtype(dtype)
    chunk = _positive_integer(chunk_voxels, "chunk_voxels")
    flush = _positive_integer(flush_every_frames, "flush_every_frames")
    if not isinstance(model, RefractiveIndexModel):
        raise TypeError("Supply an explicit RefractiveIndexModel")
    if result.directory is None:
        raise ValueError("Interval histories require a disk-backed simulation result")
    if not np.array_equal(result.times_s, np.asarray(schedule.save_times_s)):
        raise ValueError("Result times do not match the requested interval save schedule")
    X = result["conversion"]
    if X.shape != (len(result.times_s), *result.grid.shape_zyx):
        raise ValueError("Invalid conversion history shape")
    directory = Path(result.directory).resolve()
    path = directory / "refractive_index.npy"
    manifest_path = directory / "interval_manifest.json"
    if not overwrite and (path.exists() or manifest_path.exists()
                          or "refractive_index" in result.fields):
        raise FileExistsError("Interval/RI products exist; close their mappings before replacing")
    if shutil.disk_usage(directory).free < X.size*dt.itemsize + 2**20:
        raise OSError("Not enough free disk for saved refractive-index frames")
    temp = directory / ("ri.partial-"+uuid.uuid4().hex+".npy")
    target = None
    low, high = float("inf"), float("-inf")
    try:
        target = np.lib.format.open_memmap(temp, mode="w+", dtype=dt, shape=X.shape)
        for frame in range(len(X)):
            src, dst = X[frame].reshape(-1), target[frame].reshape(-1)
            for begin in range(0, src.size, chunk):
                x = np.asarray(src[begin:begin+chunk])
                dst[begin:begin+len(x)] = model.evaluate(x, dtype)
                low, high = min(low, float(x.min())), max(high, float(x.max()))
            del dst, src
            if (frame+1) % flush == 0:
                target.flush()
            if progress is not None:
                progress(frame+1, len(X))
        _warn_ri(model, low, high)
        target.flush()
        target._mmap.close()
        target = None
        old = result.fields.pop("refractive_index", None)
        if isinstance(old, np.memmap) and not old._mmap.closed:
            old._mmap.close()
        os.replace(temp, path)
    finally:
        if target is not None and not target._mmap.closed:
            target._mmap.close()
        if temp.exists():
            temp.unlink()
    result.fields["refractive_index"] = np.load(path, mmap_mode="r", allow_pickle=False)
    grid = result.grid
    lower = np.asarray(grid.origin_zyx_m)[::-1]*1000.
    pitch = np.asarray(grid.spacing_zyx_m)[::-1]*1000.
    upper = lower + pitch*np.asarray(grid.shape_zyx)[::-1]
    np.save(directory/"dense_times_s.npy", np.asarray(schedule.dense_times_s), allow_pickle=False)
    np.save(directory/"keyframe_indices.npy", np.asarray(schedule.keyframe_indices, np.int64),
            allow_pickle=False)
    manifest = {
        "schema": INTERVAL_SCHEMA, "bundle_status": "complete",
        **schedule.summary(), "axis_order": "time,z,y,x",
        "coordinate_frame": "fixed resin/material grid; not rotated per saved time",
        "time_reference": "elapsed simulation time from zero; not shifted to interval start",
        "sample_semantics": "state at the stated time; no automatic frame/angle offset",
        "times_s_file": "times_s.npy", "dense_times_s_file": "dense_times_s.npy",
        "keyframe_indices_file": "keyframe_indices.npy",
        "conversion_file": "conversion.npy", "ri_file": "refractive_index.npy",
        "resin_mask_file": result.metadata.get("resin_mask_file"),
        "shape_zyx": list(grid.shape_zyx), "voxel_size_xyz_mm": pitch.tolist(),
        "bounds_min_xyz_mm": lower.tolist(), "bounds_max_xyz_mm": upper.tolist(),
        "conversion_units": "fraction", "ri_units": "dimensionless",
        "stored_samples": "direct simulated conversion followed by RI polynomial",
        "missing_samples": "linear conversion in physical time, then RI polynomial",
        "outside_interval": "error; neither extrapolated nor held automatically",
        "refractive_index_model": asdict(model),
        "optical_input": copy.deepcopy(result.metadata.get("optical_input", {})),
        "material": asdict(result.material),
        "optical_feedback": False,
    }
    result.metadata["refractive_index_model"] = dict(
        asdict(model), input="fractional conversion", evaluated_range=[low, high],
        temperature_dependence=False)
    result.metadata["fields"]["refractive_index"] = {
        "file": "refractive_index.npy", "units": "dimensionless"}
    result.metadata["interval_history"] = dict(schedule.summary(),
        manifest_file="interval_manifest.json", interpolation="linear X then n(X)")
    _write_json(directory/"metadata.json", result.metadata)
    _write_json(manifest_path, manifest)
    return IntervalHistory(result, manifest, np.asarray(schedule.dense_times_s),
                           owns_result=False)


class IntervalHistory:
    """Read-only keyframes with bounded-memory sampling at any in-interval time.

    frame_at allocates one requested volume, not a 4D history. slice_at only
    reads the requested plane from the two bracketing conversion maps.
    """
    def __init__(self, result, manifest, dense_times, *, owns_result=False):
        self.result, self.manifest = result, manifest
        self.grid, self.times_s = result.grid, _times(result.times_s, "saved times")
        self.dense_times_s = _times(dense_times, "dense target times")
        self.model = RefractiveIndexModel(**manifest["refractive_index_model"])
        self.directory = Path(result.directory).resolve()
        self._owns_result = owns_result
        self._closed = False

    def _bracket(self, time_s):
        if self._closed or "conversion" not in self.result.fields:
            raise RuntimeError("History is closed")
        t = float(time_s)
        if not np.isfinite(t):
            raise ValueError("time_s must be finite")
        tol = 16*np.finfo(float).eps*max(1., abs(t), self.times_s[-1])
        if t < self.times_s[0]-tol or t > self.times_s[-1]+tol:
            raise ValueError(f"t={t:g} is outside saved interval "
                             f"[{self.times_s[0]:g}, {self.times_s[-1]:g}]; no extrapolation")
        t = min(max(t, self.times_s[0]), self.times_s[-1])
        right = int(np.searchsorted(self.times_s, t))
        if right < len(self.times_s) and abs(self.times_s[right]-t) <= tol:
            return right, right, 0.
        if right and abs(self.times_s[right-1]-t) <= tol:
            return right-1, right-1, 0.
        left = right-1
        return left, right, float((t-self.times_s[left])/
                                 (self.times_s[right]-self.times_s[left]))

    def _chunk(self, time_s, begin, end, *, dtype="float32"):
        dt = _dtype(dtype)
        i, j, weight = self._bracket(time_s)
        x0 = self.result["conversion"][i].reshape(-1)[begin:end]
        if i == j:
            return np.array(x0, dtype=dt, copy=True)
        x1 = self.result["conversion"][j].reshape(-1)[begin:end]
        return ((1.-weight)*np.asarray(x0, np.float64)
                + weight*np.asarray(x1, np.float64)).astype(dt)

    def frame_at(self, time_s, field="refractive_index", *, dtype="float32",
                 chunk_voxels=1_000_000):
        if field not in OPTICAL_FIELDS:
            raise ValueError("Select conversion or refractive_index")
        chunk = _positive_integer(chunk_voxels, "chunk_voxels")
        self._bracket(time_s)
        out = np.empty(self.grid.shape_zyx, dtype=_dtype(dtype))
        flat = out.reshape(-1)
        for begin in range(0, out.size, chunk):
            x = self._chunk(time_s, begin, begin+chunk, dtype=dtype)
            flat[begin:begin+len(x)] = x if field == "conversion" else self.model.evaluate(x, dtype)
        return out

    def slice_at(self, time_s, field="refractive_index", *, axis="z", index=None,
                 dtype="float32"):
        if field not in OPTICAL_FIELDS or axis not in ("z", "y", "x"):
            raise ValueError("Select conversion/RI and axis z/y/x")
        dt = _dtype(dtype)
        k = "zyx".index(axis)
        index = self.grid.shape_zyx[k]//2 if index is None else index
        if isinstance(index, bool) or int(index) != index or not 0 <= index < self.grid.shape_zyx[k]:
            raise IndexError("Slice index out of bounds")
        select = [slice(None)]*3
        select[k] = int(index)
        i, j, w = self._bracket(time_s)
        a = self.result["conversion"][i][tuple(select)]
        x = (np.array(a, dtype=dt, copy=True) if i == j else
             ((1.-w)*np.asarray(a, np.float64)
              + w*np.asarray(self.result["conversion"][j][tuple(select)], np.float64)).astype(dt))
        return x if field == "conversion" else self.model.evaluate(x, dtype)

    def close(self):
        if self._owns_result:
            self.result.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def load_interval_history(directory):
    """Reopen a saved interval using read-only memory maps."""
    root = Path(directory).expanduser().resolve()
    meta = json.loads((root/"interval_manifest.json").read_text())
    if meta.get("schema") != INTERVAL_SCHEMA or meta.get("bundle_status") != "complete":
        raise ValueError("Not a complete optical interval history")
    result = load_volume_result(root)
    try:
        dense = np.load(_safe_child(root, meta["dense_times_s_file"]), allow_pickle=False)
        ids = np.load(_safe_child(root, meta["keyframe_indices_file"]), allow_pickle=False)
        IntervalSchedule(meta["mode"], meta["time_grid"], tuple(dense),
                         tuple(result.times_s), tuple(ids), meta["keyframe_stride"],
                         tuple(meta["protected_times_s"]))
        if tuple(meta["shape_zyx"]) != result.grid.shape_zyx:
            raise ValueError("Interval grid disagrees with result grid")
        for field, key in (("conversion", "conversion_file"), ("refractive_index", "ri_file")):
            if field not in result.fields or meta[key] != result.metadata["fields"][field]["file"]:
                raise ValueError("Interval field metadata disagree")
        if meta["refractive_index_model"] != {
                k: result.metadata["refractive_index_model"][k]
                for k in asdict(RefractiveIndexModel())}:
            raise ValueError("RI model metadata disagree")
        return IntervalHistory(result, meta, dense, owns_result=True)
    except Exception:
        result.close()
        raise


def reconstruct_interval_history(history, directory, *, times_s=None,
                                 fields=OPTICAL_FIELDS, dtype="float32",
                                 chunk_voxels=1_000_000, flush_every_frames=1,
                                 overwrite=False, progress=None):
    """Write dense X/RI from keyframes, using only chunk-sized working arrays.

    No simulation rerun. Saving fewer solver snapshots does not make this final
    dense product small; use frame_at() to avoid materializing it.
    """
    fields = tuple(fields)
    if not fields or len(set(fields)) != len(fields) or not set(fields) <= set(OPTICAL_FIELDS):
        raise ValueError("Select unique conversion / refractive_index output fields")
    dt = _dtype(dtype)
    chunk = _positive_integer(chunk_voxels, "chunk_voxels")
    flush = _positive_integer(flush_every_frames, "flush_every_frames")
    times = _times(history.dense_times_s if times_s is None else times_s, "target times")
    for t in times:
        history._bracket(t)
    path = Path(directory).expanduser().resolve()
    source = history.directory
    if path == source or path in source.parents:
        raise ValueError("Reconstruction must not replace its source or an ancestor")
    config = SimpleNamespace(times_s=tuple(times), fields=fields, directory=path,
                             dtype=dtype, overwrite=overwrite, flush_every_snapshots=flush)
    meta = copy.deepcopy(history.result.metadata)
    # A reconstructed history is a postprocessing product, not new solver states.
    meta.pop("interval_history", None)
    meta["output"] = dict(times_s=times.tolist(), fields=list(fields),
                         directory=str(path), dtype=dtype, overwrite=overwrite,
                         flush_every_snapshots=flush)
    meta["postprocessing"] = {
        "type": "linear conversion interpolation then RI polynomial",
        "source_directory": str(source), "source_times_s": history.times_s.tolist(),
        "source_solver_diagnostics": history.result.diagnostics,
        "not_independent_simulated_states": True,
        "no_extrapolation": True,
    }
    writer = None
    try:
        writer = SnapshotWriter(config, history.grid, meta)
        for frame, t in enumerate(times):
            for begin in range(0, history.grid.size, chunk):
                x = history._chunk(t, begin, begin+chunk, dtype=dtype)
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite conversion in source history")
                if "conversion" in fields:
                    writer.arrays["conversion"][frame].reshape(-1)[begin:begin+len(x)] = x
                if "refractive_index" in fields:
                    n = history.model.evaluate(x, dtype)
                    if not np.isfinite(n).all() or np.any(n <= 0):
                        raise ValueError("RI polynomial produced invalid values")
                    writer.arrays["refractive_index"][frame].reshape(-1)[begin:begin+len(x)] = n
            if (frame+1) % flush == 0:
                for a in writer.arrays.values():
                    a.flush()
            if progress is not None:
                progress(frame+1, len(times))
        mask_name = history.result.metadata.get("resin_mask_file")
        if mask_name:
            shutil.copyfile(_safe_child(source, mask_name), writer.stage/"resin_mask.npy")
            meta["resin_mask_file"] = "resin_mask.npy"
        diagnostics = {"product": "interpolated optical history",
                       "source_saved_frames": len(history.times_s),
                       "reconstructed_frames": len(times),
                       "not_new_solver_steps": True}
        return writer.finish(diagnostics, history.result.material)
    except Exception as exc:
        if writer is not None:
            writer.abort(exc)
        raise


class _PlaneVolume:
    def __init__(self, history, time_s, field, dtype):
        self.history, self.time, self.field, self.dtype = history, time_s, field, dtype

    def __getitem__(self, select):
        axes = [k for k, value in enumerate(select) if not isinstance(value, slice)]
        if len(axes) != 1:
            raise ValueError("The timeline adapter reads one plane at a time")
        k = axes[0]
        return self.history.slice_at(self.time, self.field, axis="zyx"[k],
                                     index=select[k], dtype=self.dtype)


class _TimelineSeries:
    def __init__(self, history, times, field, dtype):
        self.history, self.times, self.field, self.dtype = history, times, field, dtype

    def __getitem__(self, index):
        return _PlaneVolume(self.history, self.times[index], self.field, self.dtype)


def plot_interval_timeline(history, field="refractive_index", *, times_s,
                           axis="z", index=None, dtype="float32",
                           show_interpolation_note=False, **kwargs):
    """Horizontal layout, interpolating only the displayed 2D planes.

    flip_horizontal/flip_vertical are display-only options forwarded to the
    slice plotter. The stored keyframes and reconstructed optical maps retain
    their original orientation.
    """
    from .plotting import plot_slice_timeline
    if field not in OPTICAL_FIELDS:
        raise ValueError("Select conversion or refractive_index")
    _dtype(dtype)
    times = _times(times_s, "plot times")
    for t in times:
        history._bracket(t)
    view = VolumeResult(times, {field: _TimelineSeries(history, times, field, dtype)},
                        history.grid, history.result.material, {},
                        history.result.metadata)
    show = kwargs.pop("show", True)
    note = "linear X(t), then n(X) between saved times"
    if show_interpolation_note:
        title = kwargs.get("figure_title")
        if title is None:
            title = (kwargs.get("field_titles") or {}).get(field)
        kwargs["figure_title"] = ((title + " | ") if title else "") + note
    fig = plot_slice_timeline(view, field, times_s=times, axis=axis, index=index,
                              show=False, **kwargs)
    fig._tvpsim_interpolation = note
    if show:
        from matplotlib import pyplot as plt
        plt.show()
    return fig


def compare_interval_histories(reference, candidate, *, times_s=None,
                               chunk_voxels=1_000_000, resin_only=True):
    """Full-volume interpolation errors at specified times, in bounded chunks.

    For a dense reference, choose its actually saved times. Returns plain records
    suitable for pandas/CSV; no error report or figure is exported automatically.
    """
    if reference.grid != candidate.grid:
        raise ValueError("Reference and candidate must have exactly the same grid")
    if asdict(reference.result.material) != asdict(candidate.result.material):
        raise ValueError("Reference and candidate material parameters differ")
    if asdict(reference.model) != asdict(candidate.model):
        raise ValueError("Reference and candidate RI models differ")
    for key in ("boundaries", "schedule_sha256", "resin_mask_sha256"):
        if reference.result.metadata.get(key) != candidate.result.metadata.get(key):
            raise ValueError(f"Reference and candidate {key} differ")
    for key in ("light_end_s", "delivered_light_scale", "factor_to_W_m2"):
        a = reference.result.metadata.get("optical_input", {}).get(key)
        b = candidate.result.metadata.get("optical_input", {}).get(key)
        if a != b:
            raise ValueError(f"Reference and candidate exposure differs: {key}")
    chunk = _positive_integer(chunk_voxels, "chunk_voxels")
    times = _times(reference.times_s if times_s is None else times_s, "comparison times")
    mask = None
    if resin_only:
        names = [h.manifest.get("resin_mask_file") for h in (reference, candidate)]
        if not all(names):
            raise ValueError("resin_only comparison requires both saved resin masks")
        a = np.load(_safe_child(reference.directory, names[0]), mmap_mode="r", allow_pickle=False)
        b = np.load(_safe_child(candidate.directory, names[1]), mmap_mode="r", allow_pickle=False)
        try:
            if not np.array_equal(a, b):
                raise ValueError("Reference and candidate resin masks differ")
            mask = np.array(a, dtype=bool, copy=True).reshape(-1)
        finally:
            a._mmap.close(); b._mmap.close()
        if not mask.any():
            raise ValueError("Empty comparison resin mask")
    records = []
    for t in times:
        sums = {name: [0., 0., 0.] for name in OPTICAL_FIELDS}
        count = 0
        for begin in range(0, reference.grid.size, chunk):
            x = reference._chunk(t, begin, begin+chunk, dtype="float64")
            y = candidate._chunk(t, begin, begin+chunk, dtype="float64")
            if mask is not None:
                active = mask[begin:begin+len(x)]
                x, y = x[active], y[active]
            count += len(x)
            for name, diff in (("conversion", x-y),
                               ("refractive_index", reference.model.evaluate(x, "float64")
                                - candidate.model.evaluate(y, "float64"))):
                if len(diff):
                    row = sums[name]
                    row[0] += float(np.abs(diff).sum())
                    row[1] += float(np.dot(diff, diff))
                    row[2] = max(row[2], float(np.abs(diff).max()))
        record = {"time_s": float(t), "voxels": count}
        for field, (abssum, square, maximum) in sums.items():
            record.update({field+"_mae": abssum/count,
                           field+"_rmse": math.sqrt(square/count),
                           field+"_max_abs": maximum})
        records.append(record)
    return records
