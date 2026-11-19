"""Sparse selected-field NPY output, staged commits and reproducibility metadata."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import shutil
import uuid
import warnings
import numpy as np
from .types import VolumeResult,Grid3D,FIELD_UNITS
from ..parameters import Material

SCHEMA='tvpsim.volume.result/0.4.6'

def _write_json(path,data):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf8')
    os.replace(tmp,path)

class SnapshotWriter:
    def _check_destination(self):
        if not self.output.overwrite:
            raise FileExistsError(f'{self.path} exists. Choose another directory or set overwrite=True.')
        try:
            metadata = _read_metadata(self.path / 'metadata.json')
        except ValueError:
            metadata = {}
        if metadata.get('schema') != SCHEMA:
            raise FileExistsError(f'{self.path} is not a recognized TVPSim result directory.')

    def __init__(self,output,grid,metadata):
        self.output=output;self.grid=grid;self.meta=metadata;self.arrays={};self.stage=None;self.path=None
        shape=(len(output.times_s),*grid.shape_zyx)
        self.bytes_needed=int(np.prod(shape))*np.dtype(output.dtype).itemsize*len(output.fields)
        if output.directory is not None:
            self.path=Path(output.directory).expanduser().resolve()
            if self.path.exists():
                self._check_destination()
            self.path.parent.mkdir(parents=True,exist_ok=True)
            if shutil.disk_usage(self.path.parent).free<self.bytes_needed+1024**2:
                raise OSError(f'Not enough free disk for {self.bytes_needed/2**30:.2f} GiB of selected snapshots')
            self.stage=self.path.with_name(self.path.name+'.partial-'+uuid.uuid4().hex[:10]);self.stage.mkdir()
            _write_json(self.stage/'metadata.json',dict(metadata,bundle_status='in_progress'))
        for name in output.fields:
            if self.stage is None:self.arrays[name]=np.empty(shape,dtype=output.dtype)
            else:self.arrays[name]=np.lib.format.open_memmap(self.stage/(name+'.npy'),mode='w+',dtype=output.dtype,shape=shape)
    def write(self,index,data):
        for name,arr in self.arrays.items():arr[index]=data[name]
        if (index+1)%self.output.flush_every_snapshots==0:
            for arr in self.arrays.values():
                if isinstance(arr,np.memmap):arr.flush()
    def finish(self,diagnostics,material):
        self.meta.update(diagnostics=diagnostics,bundle_status='complete',
                         fields={name:{'file':name+'.npy','units':FIELD_UNITS[name]} for name in self.arrays})
        if self.stage is not None:
            for arr in self.arrays.values():arr.flush();arr._mmap.close()
            np.save(self.stage/'times_s.npy',np.asarray(self.output.times_s,float),allow_pickle=False)
            _write_json(self.stage/'metadata.json',self.meta)
            backup=None
            if self.path.exists():
                self._check_destination()
                backup=self.path.with_name(self.path.name+'.replaced-'+uuid.uuid4().hex[:8]);os.replace(self.path,backup)
            try:os.replace(self.stage,self.path)
            except Exception:
                if backup is not None and not self.path.exists():os.replace(backup,self.path)
                raise
            if backup is not None:
                try:shutil.rmtree(backup)
                except OSError as exc:
                    warnings.warn(f"New output committed, but old backup could not be removed: {backup}: {exc}", RuntimeWarning)
            self.arrays={name:np.load(self.path/(name+'.npy'),mmap_mode='r',allow_pickle=False) for name in self.arrays}
        return VolumeResult(np.asarray(self.output.times_s,float),self.arrays,self.grid,material,diagnostics,self.meta,self.path)
    def abort(self,message):
        for arr in self.arrays.values():
            if isinstance(arr,np.memmap) and not arr._mmap.closed:
                try:arr.flush()
                finally:arr._mmap.close()
        if self.stage is not None and self.stage.exists():
            try:_write_json(self.stage/'metadata.json',dict(self.meta,bundle_status='failed',failure=str(message)))
            except OSError:pass  # Preserve the original failure (e.g., a full disk).

def _read_metadata(path):
    try:
        meta = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Cannot read result metadata {path}: {exc}') from exc
    if not isinstance(meta, dict):
        raise ValueError(f'Result metadata must contain a JSON object: {path}')
    return meta


def _result_metadata_at(root):
    # Both sidecar names occur in saved result directories.
    for name in ('metadata.json', 'simulation_metadata.json'):
        path = root/name
        if path.is_file():
            meta = _read_metadata(path)
            if meta.get('schema') == SCHEMA:
                return path, meta
    return None


def resolve_volume_result(directory, *, max_depth=3):
    """Find a native completed result without choosing an arbitrary/latest run.

    Accepts a run folder, its metadata/NPY file, or a parent with one unambiguous
    completed child run up to max_depth levels below. Search stops at a result
    folder (so its dense_reconstructed product does not compete with its parent).
    Multiple runs produce a list of exact paths; partial/replaced runs are ignored.
    Return the path of the matching metadata file.
    """
    path = Path(directory).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f'Result path does not exist: {path}')
    if isinstance(max_depth, bool) or int(max_depth) != max_depth or max_depth < 0:
        raise ValueError('max_depth must be a nonnegative integer')
    if path.is_file():
        if path.suffix.lower() not in ('.json', '.npy'):
            raise ValueError('Pass a TVPSim result folder, metadata JSON or field NPY file')
        root = path.parent
    else:
        root = path
    found = _result_metadata_at(root)
    if found is not None:
        metadata_path, meta = found
        if meta.get('bundle_status') != 'complete':
            raise ValueError(f'Result is not complete ({meta.get("bundle_status", "unknown")}): {root}')
        return metadata_path
    candidates = []
    # Bounded directory-only search: no large array is read or copied here.
    for current, dirs, _ in os.walk(root, followlinks=False):
        current = Path(current)
        depth = len(current.relative_to(root).parts)
        dirs[:] = sorted(d for d in dirs if '.partial-' not in d and '.replaced-' not in d
                         and not d.startswith('.') and d != '__pycache__'
                         and not (current/d).is_symlink())
        if current != root:
            try:
                item = _result_metadata_at(current)
            except ValueError:
                item = None  # unrelated malformed child; never use it as a candidate
            if item is not None:
                dirs[:] = []
                if item[1].get('bundle_status') == 'complete':
                    candidates.append(item[0])
        if depth >= max_depth:
            dirs[:] = []
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        choices = '\n'.join('  '+str(p.parent) for p in candidates)
        raise ValueError(f'Multiple completed TVPSim runs were found under {root}. '
                         f'Set RESULT_DIR to one exact run folder; no run was selected:\n{choices}')
    hint = 'Set RESULT_DIR to the simulation output folder.'
    if any((root / name).is_file() for name in ('metadata.json', 'simulation_metadata.json')):
        raise ValueError(f'No recognized TVPSim result metadata in {root}. {hint}')
    raise FileNotFoundError(
        f'No TVPSim result found under {root} (search depth {max_depth}). {hint} '
        'For standalone NPY fields, use load_volume_arrays with their grid and save times.'
    )


def _local_file(root, filename):
    if not isinstance(filename, str) or not filename:
        raise ValueError('Result file entries must be nonempty local filenames')
    path = (root/filename).resolve()
    if path.parent != root:
        raise ValueError('Invalid output path in metadata: field files must be inside the run folder')
    return path


def _validate_times(values):
    times = np.asarray(values, dtype=np.float64)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(times < 0) or np.any(np.diff(times) <= 0)):
        raise ValueError('Saved times must be finite, nonnegative and strictly increasing')
    return times


def _close_mappings(arrays):
    for a in arrays:
        if isinstance(a, np.memmap) and not a._mmap.closed:
            a._mmap.close()


def load_volume_result(directory, *, max_depth=3):
    """Load saved fields and metadata, including from a uniquely resolved child run.

    Field volumes and the optional resin mask are opened as read-only memory maps.
    """
    metadata_path = resolve_volume_result(directory, max_depth=max_depth)
    root = metadata_path.parent
    meta = _read_metadata(metadata_path)
    try:
        grid = Grid3D(**meta['grid'])
        material = Material(**meta['material']).validate()
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Invalid grid/material in {metadata_path}: {exc}') from exc
    times_path = root/'times_s.npy'
    if times_path.is_file():
        times = _validate_times(np.load(times_path, allow_pickle=False))
    elif meta.get('output', {}).get('times_s') is not None:
        # Some volumes store their saved timestamps in metadata only.
        times = _validate_times(meta['output']['times_s'])
    else:
        raise FileNotFoundError(f'Missing saved times: {times_path}; no output.times_s in metadata')
    entries = meta.get('fields')
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f'No saved field entries in {metadata_path}')
    arrays, mask = {}, None
    try:
        for name, entry in entries.items():
            if name not in FIELD_UNITS or not isinstance(entry, dict) or 'file' not in entry:
                raise ValueError(f'Invalid field entry {name!r} in {metadata_path}')
            p = _local_file(root, entry['file'])
            a = np.load(p, mmap_mode='r', allow_pickle=False)
            arrays[name] = a
            if a.shape != (len(times), *grid.shape_zyx):
                raise ValueError(f'Output shape disagrees with metadata for {name}: {a.shape}')
            if a.dtype.kind not in 'fiu':
                raise ValueError(f'{name} is not a real numeric field')
        mask_name = meta.get('resin_mask_file')
        if mask_name is not None:
            mask = np.load(_local_file(root, mask_name), mmap_mode='r', allow_pickle=False)
            if mask.shape != grid.shape_zyx:
                raise ValueError('Resin mask shape disagrees with metadata')
        return VolumeResult(times, arrays, grid, material, meta.get('diagnostics', {}), meta, root, mask)
    except Exception:
        _close_mappings([*arrays.values(), mask])
        raise


def load_volume_arrays(directory, *, grid, times_s=None, field_files=None, resin_mask_file=None):
    """Load standalone TZYX arrays using an explicit grid and saved times.

    times_s accepts a vector, a path to an NPY time vector, or None to read
    times_s.npy in the field directory. Native units are conversion fraction,
    mol/m^3, kelvin and dimensionless refractive index.
    """
    if not isinstance(grid, Grid3D):
        raise TypeError('Pass an explicit Grid3D; physical spacing/origin cannot be inferred from NPY')
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    native = _result_metadata_at(root)
    if native is not None:
        raise ValueError('Native result metadata exists; use load_volume_result so completion is checked')
    if times_s is None:
        times_path = root/'times_s.npy'
        if not times_path.is_file():
            raise FileNotFoundError('No times_s.npy: explicitly supply actual saved times_s; frame indices are not seconds')
        times_s = np.load(times_path, allow_pickle=False)
    elif isinstance(times_s, (str, Path)):
        times_path = Path(times_s)
        if not times_path.is_absolute():
            times_path = root/times_path
        times_s = np.load(times_path, allow_pickle=False)
    times = _validate_times(times_s)
    if field_files is None:
        field_files = {f: f+'.npy' for f in FIELD_UNITS if (root/(f+'.npy')).is_file()}
    if not isinstance(field_files, dict) or not field_files or not set(field_files) <= set(FIELD_UNITS):
        raise ValueError('field_files must map saved native field names to local NPY filenames')
    arrays, mask = {}, None
    try:
        for name, filename in field_files.items():
            a = np.load(_local_file(root, str(filename)), mmap_mode='r', allow_pickle=False)
            arrays[name] = a
            if a.shape != (len(times), *grid.shape_zyx) or a.dtype.kind not in 'fiu':
                raise ValueError(f'{name} must have real numeric TZYX shape {(len(times), *grid.shape_zyx)}, got {a.shape}')
        if resin_mask_file is not None:
            mask = np.load(_local_file(root, str(resin_mask_file)), mmap_mode='r', allow_pickle=False)
            if mask.shape != grid.shape_zyx:
                raise ValueError('Resin mask shape mismatch')
        metadata = {'schema': 'tvpsim.visualization.arrays/0.4.13', 'material': None,
                    'source': 'Standalone NPY fields with explicit grid and save times',
                    'grid': asdict(grid), 'fields': {k: {'file': str(v), 'units': FIELD_UNITS[k]}
                                                    for k, v in field_files.items()}}
        return VolumeResult(times, arrays, grid, None, {}, metadata, root, mask)
    except Exception:
        _close_mappings([*arrays.values(), mask])
        raise
