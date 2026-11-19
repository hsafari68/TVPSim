"""Local physical fluence-rate input; no ray tracing or secondary attenuation.

TVPSim reads TomoPrint bundles directly using memory-mapped arrays.
Compact rotations reuse source frames without copying a 4D array.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import warnings
import copy
import numpy as np
from .types import Grid3D
from ..kinetics import absorption_per_PI

class LightSequence3D:
    """Piecewise-constant local scalar fluence rate. Dark outside the schedule.

    frames: (stored_frame,z,y,x), float32/float64. edges_s: logical N+1 edges.
    source_indices maps each logical frame into frames. No initial zero frame.
    Optional source_right_indices/source_right_weights reconstruct an omitted
    optical frame once, then hold it for that same logical exposure interval.
    This does not interpolate light at chemical substeps or change their timing.
    Validation is lazy, once per stored frame, not every repeated exposure.
    """
    def __init__(self, frames, edges_s, source_indices=None, *, units='mW/cm^2',
                 source_right_indices=None, source_right_weights=None):
        self.frames=np.asanyarray(frames)
        if self.frames.ndim!=4 or self.frames.dtype not in (np.float32,np.float64) or not all(self.frames.shape):
            raise ValueError('frames must be nonempty float32/64 (frame,z,y,x)')
        self.edges_s=np.array(edges_s,dtype=np.float64,copy=True)
        if self.edges_s.ndim!=1 or len(self.edges_s)<2 or not np.isfinite(self.edges_s).all() or self.edges_s[0]!=0. or np.any(np.diff(self.edges_s)<=0):
            raise ValueError('Frame edges start at 0 and must be finite and strictly increasing')
        count=len(self.edges_s)-1
        ids=np.arange(count) if source_indices is None else np.asarray(source_indices)
        if ids.shape!=(count,) or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=len(self.frames)):
            raise ValueError('Invalid logical-to-stored source indices')
        self.source_indices=np.array(ids,dtype=np.int64,copy=True)
        self.source_right_indices=None; self.source_right_weights=None
        self._frame_indices=self.source_indices
        self._interpolation_recipes={}
        if (source_right_indices is None)!=(source_right_weights is None):
            raise ValueError('Supply both right source indices and interpolation weights')
        if source_right_indices is not None:
            right=np.asarray(source_right_indices)
            raw_weights=np.asarray(source_right_weights)
            if raw_weights.dtype.kind not in 'iuf':
                raise ValueError('Interpolation weights must have a real numeric dtype')
            weights=np.asarray(raw_weights,dtype=np.float64)
            if right.shape!=(count,) or right.dtype.kind not in 'iu' or np.any(right<0) or np.any(right>=len(self.frames)):
                raise ValueError('Invalid right source indices')
            if weights.shape!=(count,) or not np.isfinite(weights).all() or np.any(weights<0.) or np.any(weights>1.):
                raise ValueError('Interpolation weights must be finite and between 0 and 1')
            self.source_right_indices=np.array(right,dtype=np.int64,copy=True)
            self.source_right_weights=np.array(weights,dtype=np.float64,copy=True)
            self._frame_indices=self.source_indices.copy()
            # Ordinary rows keep their original bank IDs, preserving repeat
            # caching. Virtual IDs identify only actual interpolated frames.
            for logical,(left,r,w) in enumerate(zip(self.source_indices,right,weights)):
                if w==1.:
                    self._frame_indices[logical]=r
                elif w>0. and left!=r:
                    virtual=len(self.frames)+len(self._interpolation_recipes)
                    self._frame_indices[logical]=virtual
                    self._interpolation_recipes[virtual]=(int(left),int(r),float(w))
            self.source_right_indices.flags.writeable=False
            self.source_right_weights.flags.writeable=False
            self._frame_indices.flags.writeable=False
        if units not in ('mW/cm^2','W/m^2'): raise ValueError('Specify local fluence rate units mW/cm^2 or W/m^2, not integrated dose')
        self.units=units; self.factor_to_W_m2=10. if units=='mW/cm^2' else 1.
        self._validated=set(); self._last_id=None; self._last_frame=None
        self.edges_s.flags.writeable=False; self.source_indices.flags.writeable=False

    @property
    def shape_zyx(self): return self.frames.shape[1:]
    @property
    def end_s(self): return float(self.edges_s[-1])
    @property
    def interpolated_frame_count(self): return len(self._interpolation_recipes)

    def schedule_sha256(self):
        """Fingerprint the physical time slots and every reconstruction weight."""
        digest=hashlib.sha256(self.edges_s.tobytes()+self.source_indices.tobytes())
        if self.source_right_indices is not None:
            digest.update(b'linear_in_optical_time')
            digest.update(self.source_right_indices.tobytes())
            digest.update(self.source_right_weights.tobytes())
        return digest.hexdigest()

    @classmethod
    def repeat(cls, frames, frame_durations_s, rotations=1, **kwargs):
        if int(rotations)!=rotations or rotations<1: raise ValueError('rotations must be a positive integer')
        n=len(frames); d=np.broadcast_to(np.asarray(frame_durations_s,float),(n,))
        if not np.isfinite(d).all() or np.any(d<=0): raise ValueError('Positive finite frame durations required')
        edges=np.r_[0.,np.cumsum(np.tile(d,int(rotations)))]
        return cls(frames,edges,np.tile(np.arange(n),int(rotations)),**kwargs)

    def at_index(self,t):
        if t<0 or t>=self.end_s: return -1
        return int(self._frame_indices[np.searchsorted(self.edges_s,t,side='right')-1])

    def _source_frame(self,index):
        if not 0<=index<len(self.frames): raise IndexError(index)
        data=np.asarray(self.frames[index])
        if index not in self._validated:
            if not np.isfinite(data).all() or np.any(data<0): raise ValueError(f'Nonfinite/negative fluence rate in source frame {index}')
            self._validated.add(index)
        needs_cast=data.dtype!=np.float32
        data=np.ascontiguousarray(data,dtype=np.float32)
        if needs_cast and not np.isfinite(data).all(): raise ValueError('Fluence rate overflows float32 optical storage')
        return data

    def frame(self,index):
        if index==self._last_id: return self._last_frame
        if index==-1:
            data=np.zeros(self.shape_zyx,dtype=np.float32)
        elif index in self._interpolation_recipes:
            left,right,w=self._interpolation_recipes[index]
            a=self._source_frame(left).ravel();b=self._source_frame(right).ravel()
            data=np.empty(self.shape_zyx,dtype=np.float32)
            flat=data.ravel()
            # One output volume plus bounded arithmetic scratch, never a 4D
            # expansion. Float64 interpolation avoids extreme float32 sums.
            for start in range(0,flat.size,262144):
                stop=min(flat.size,start+262144)
                flat[start:stop]=(np.asarray(a[start:stop],dtype=np.float64)*(1.-w)
                                  +np.asarray(b[start:stop],dtype=np.float64)*w)
        else:
            data=self._source_frame(index)
        self._last_id,self._last_frame=index,data
        return data

@dataclass
class TomoPrintBundle:
    light: LightSequence3D
    grid: Grid3D
    resin_mask: np.ndarray
    target_mask: np.ndarray
    metadata: dict
    path: Path
    metadata_sha256: str

    def input_provenance(self):
        """Return optical input metadata for the saved run record."""
        optional = {key: copy.deepcopy(self.metadata[key])
                    for key in ('material', 'calibration', 'run_metadata', 'wavelength_nm')
                    if key in self.metadata}
        return {
            'tomoprint_bundle': str(self.path),
            'tomoprint_metadata_sha256': self.metadata_sha256,
            'optical_coupling': 'prescribed_local_fluence_rate',
            'upstream_optical_metadata_policy': 'provenance_only',
            'upstream_optical_parameters_applied': False,
            'upstream_optical_metadata': optional,
            'input_units': self.light.units,
            'stored_frames': len(self.light.frames),
            'logical_frames': len(self.light.source_indices),
            'interpolated_logical_frames': self.light.interpolated_frame_count,
            'temporal_storage_mode': self.metadata.get('dose_export_repeat_mode','expanded_time_series'),
            'temporal_interpolation': ('linear_in_optical_time; held over original exposure interval'
                                       if self.light.interpolated_frame_count else 'none'),
            'source_light_end_s': self.light.end_s,
        }

    def check_material(self, material, *, rtol=.05, allow_mismatch=False):
        """Compare declared input optics with a material when matching is required."""
        issues=[]
        expected_mu=absorption_per_PI(material)*material.PI0/1000.  # m^-1 -> mm^-1
        mu=self.metadata.get('material',{}).get('mu')
        if mu is not None and not np.isclose(float(mu),expected_mu,rtol=rtol,atol=1e-12):
            issues.append(f'TomoPrint mu={mu:g} mm^-1; calibrated CQ model mu0={expected_mu:.8g} mm^-1')
        calibration=self.metadata.get('calibration',{})
        run=self.metadata.get('run_metadata',{})
        wavelength=run.get('wavelength_nm', calibration.get('wavelength_nm', self.metadata.get('wavelength_nm')))
        if wavelength is not None and abs(float(wavelength)-material.wavelength_nm)>1.:
            issues.append(f'TomoPrint calibration wavelength={wavelength} nm; kinetic optical coefficient uses {material.wavelength_nm} nm')
        if issues:
            msg='Optical input mismatch: '+'; '.join(issues)+'. Regenerate a physically matched bundle; no automatic scaling is applied.'
            if not allow_mismatch: raise ValueError(msg)
            warnings.warn(msg+' Explicit mismatch override is active.',RuntimeWarning,stacklevel=2)
        if wavelength is None:
            warnings.warn('Bundle does not declare wavelength_nm. Confirm wavelength, spectrum and projector calibration; record wavelength_nm in TomoPrint run_metadata.',RuntimeWarning,stacklevel=2)
        return {'expected_mu0_mm_inv':expected_mu,'declared_mu_mm_inv':mu,
                'declared_wavelength_nm':wavelength,'issues':issues,'mismatch_override':bool(allow_mismatch)}



def _grid_from_tomoprint_metadata(meta):
    """Build a ZYX grid in metres from independently rounded XYZ bounds and pitch."""
    if meta.get('coordinate_units') != 'mm':
        raise ValueError('Expected explicit millimeter geometry')
    shape = tuple(meta['shape_zyx'])
    pitch = np.asarray(meta['voxel_size_xyz_mm'], dtype=np.float64)
    low = np.asarray(meta['bounds_min_xyz_mm'], dtype=np.float64)
    high = np.asarray(meta['bounds_max_xyz_mm'], dtype=np.float64)
    for name, value in (('voxel_size_xyz_mm', pitch),
                        ('bounds_min_xyz_mm', low), ('bounds_max_xyz_mm', high)):
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError(f'{name} must contain three finite XYZ values')
    grid = Grid3D(shape, tuple(pitch[::-1] * 1e-3),
                  tuple(low[::-1] * 1e-3))
    with np.errstate(over='ignore', invalid='ignore'):
        expected_extent = np.asarray(grid.shape_zyx[::-1], dtype=np.float64) * pitch
        extent = high - low
        residual = extent - expected_extent
        tolerance = 8. * np.finfo(np.float32).eps * np.maximum(
            np.maximum(np.abs(high), np.abs(low)), expected_extent)
    valid = (np.isfinite(expected_extent) & np.isfinite(extent)
             & (expected_extent > 0.) & (extent > 0.)
             & (np.abs(residual) <= tolerance))
    if not np.all(valid):
        details = '; '.join(
            f'{axis}: bounds extent={extent[k]:.12g} mm, '
            f'shape*pitch={expected_extent[k]:.12g} mm, '
            f'error={residual[k]:.12g} mm '
            f'({residual[k]/pitch[k]:.8g} voxels), '
            f'allowed roundoff={tolerance[k]:.12g} mm'
            for k, axis in enumerate('XYZ') if not valid[k]
        )
        raise ValueError(
            'Bounds/pitch/shape mismatch beyond float32 geometry roundoff. '
            + details + '. Check the grid metadata and array axis order.'
        )
    return grid


def _compact_integer(value,name,minimum=0):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<minimum:
        raise ValueError(f'compact_hybrid {name} must be an integer >= {minimum}')
    return int(value)


def _validate_compact_hybrid(meta,light,load):
    """Validate an explicit hybrid recipe without reading any 3D light field."""
    info=meta.get('compact_hybrid')
    if not isinstance(info,dict): raise ValueError('Missing compact_hybrid metadata')
    n=len(light.source_indices);k=len(light.frames)
    fpr=_compact_integer(info.get('frames_per_rotation'),'frames_per_rotation',1)
    start=_compact_integer(info.get('dynamic_start_index'),'dynamic_start_index')
    stride=_compact_integer(info.get('dynamic_stride'),'dynamic_stride',1)
    static=_compact_integer(info.get('stored_static_frame_count'),'stored_static_frame_count')
    dynamic=_compact_integer(info.get('stored_dynamic_frame_count'),'stored_dynamic_frame_count')
    onset=info.get('dynamic_start_time_s')
    if isinstance(onset,bool) or not isinstance(onset,(float,int)) or not np.isfinite(onset):
        raise ValueError('compact_hybrid dynamic_start_time_s must be finite')
    if start>n or not np.isclose(light.edges_s[start],onset,rtol=0.,atol=1e-12):
        raise ValueError('Dynamic onset must be its declared original physical frame edge')
    if static!=min(start,fpr) or static+dynamic!=k:
        raise ValueError('compact_hybrid stored frame counts disagree with the bank')
    if info.get('static_prefix_repeated') is not (start>fpr):
        raise ValueError('compact_hybrid static_prefix_repeated disagrees with the prefix')
    expected_interpolation='none' if stride==1 else 'linear_in_optical_time'
    if info.get('interpolation')!=expected_interpolation:
        raise ValueError('compact_hybrid interpolation disagrees with dynamic_stride')
    if meta.get('state_alignment')!='frame_start':
        raise ValueError('compact_hybrid requires optical states sampled at frame_start')
    optical=np.asarray(load(meta.get('optical_times_s_file','optical_times_s.npy')))
    angles=np.asarray(load(meta.get('unwrapped_rotation_angles_rad_file','unwrapped_rotation_angles_rad.npy')))
    stored=np.asarray(load(meta.get('stored_frame_indices_file','stored_frame_indices.npy')))
    stored_times=np.asarray(load(meta.get('stored_frame_times_s_file','stored_frame_times_s.npy')))
    if (optical.shape!=(n,) or not np.isfinite(optical).all()
            or not np.allclose(optical,light.edges_s[:-1],rtol=0.,atol=1e-12)):
        raise ValueError('compact_hybrid optical times must match original frame-start times')
    if angles.shape!=(n,) or not np.isfinite(angles).all():
        raise ValueError('Invalid compact_hybrid original rotation angles')
    if stored.shape!=(k,) or stored.dtype.kind not in 'iu' or np.any(stored<0) or np.any(stored>=n):
        raise ValueError('Invalid stored-to-original frame indices')
    nonlinear=np.arange(start,n,stride,dtype=np.int64)
    if len(nonlinear) and nonlinear[-1]!=n-1: nonlinear=np.r_[nonlinear,n-1]
    expected_stored=np.r_[np.arange(static,dtype=np.int64),nonlinear]
    if len(nonlinear)!=dynamic or not np.array_equal(stored,expected_stored):
        raise ValueError('Stored nonlinear keyframes must follow dynamic_stride and retain both endpoints')
    if (stored_times.shape!=(k,) or not np.isfinite(stored_times).all()
            or not np.allclose(stored_times,optical[stored],rtol=0.,atol=1e-12)):
        raise ValueError('Stored optical times disagree with their original logical frames')
    left = light.source_indices
    right = light.source_right_indices
    weights = light.source_right_weights
    # Static rotations address the same phase in the saved frame bank.
    phase = np.arange(start, dtype=np.int64) % fpr
    if not (np.array_equal(left[:start], phase) and np.array_equal(right[:start], phase)):
        raise ValueError('Static prefix mapping must preserve the original rotation phase')
    if start:
        delta = angles[:start] - angles[stored[phase]]
        if np.any(np.abs(np.arctan2(np.sin(delta), np.cos(delta))) > 1e-10):
            raise ValueError('Static prefix rotation angles disagree with the reused source fields')

    # At saved times both indices address the same keyframe. Between them, the
    # physical time offset determines the linear interpolation weight.
    logical = np.arange(start, n, dtype=np.int64)
    positions = np.searchsorted(nonlinear, logical)
    exact = nonlinear[positions] == logical
    expected_right = static + positions
    expected_left = expected_right - (~exact).astype(np.int64)
    if not (np.array_equal(left[start:], expected_left)
            and np.array_equal(right[start:], expected_right)):
        raise ValueError('Nonlinear interpolation must use adjacent saved keyframes and never cross the onset')

    if np.any(weights[:start] != 0.) or np.any(weights[start:][exact] != 0.):
        raise ValueError('Expected zero interpolation weight at a stored or repeated frame')
    between = logical[~exact]
    if between.size:
        first = stored_times[left[between]]
        second = stored_times[right[between]]
        expected = (optical[between] - first) / (second - first)
        if not np.allclose(weights[between], expected, rtol=1e-12, atol=1e-12):
            raise ValueError('Interpolation weights disagree with original optical sample times')


def load_tomoprint_bundle(directory):
    """Read field layout, units, grid, masks and schedule; optics are provenance.

    The solver takes wavelength and kinetics from the supplied Material. For
    standalone NPY data, load_light_array() accepts an explicit grid and schedule.
    """
    root=Path(directory).expanduser().resolve()
    raw=(root/'metadata.json').read_bytes(); meta=json.loads(raw)
    schema=meta.get('schema')
    if schema not in tuple(f'tomoprint.tvpsim.temporal.v{v}' for v in (1,2,3,4)):
        raise ValueError('Expected a TomoPrint physical temporal v1/v2/v3/v4 bundle, not normalized optimization dose')
    required={'producer':'tomoprint','bundle_status':'complete','axis_order':'frame,z,y,x',
              'dose_4d_units':'mW/cm^2 local fluence rate','dose_values_are_final':True,
              'runtime_scaling_required':False,'fluence_scale_factor':1.}
    for key,value in required.items():
        if meta.get(key)!=value: raise ValueError(f'Invalid or missing physical bundle field {key}: {meta.get(key)!r}')
    def path(name):
        p=(root/name).resolve()
        if p.parent!=root: raise ValueError('Bundle file references must stay in the bundle directory')
        return p
    opened=[];frames=None;success=False
    def load(name):
        array=np.load(path(name),mmap_mode='r',allow_pickle=False)
        opened.append(array)
        if not isinstance(array,np.ndarray): raise ValueError('Expected an NPY array, not an archive')
        return array
    try:
        frames=load(meta.get('dose_4d_file','dose_4d.npy'))
        shape=tuple(meta['shape_zyx'])
        if frames.ndim!=4 or frames.shape[1:]!=shape or frames.dtype!=np.float32:
            raise ValueError('Dose array shape/dtype disagrees with metadata')
        mode=meta.get('dose_export_repeat_mode','expanded_time_series')
        chronological=schema in ('tomoprint.tvpsim.temporal.v3','tomoprint.tvpsim.temporal.v4')
        if chronological and (meta.get('schedule_type')!='chronological' or meta.get('repeat_cycle') is not False):
            raise ValueError('Chronological physical bundles must declare schedule_type=chronological and repeat_cycle=false')
        if schema=='tomoprint.tvpsim.temporal.v3' and mode!='expanded_time_series':
            raise ValueError('Temporal v3 requires expanded_time_series storage')
        if (schema=='tomoprint.tvpsim.temporal.v4')!=(mode=='compact_hybrid'):
            raise ValueError('compact_hybrid storage requires temporal v4 schema')
        right=None;weights=None
        if mode=='compact_repeat':
            edges=load(meta.get('expanded_frame_times_s_file','expanded_frame_times_s.npy'))
            ids=load(meta.get('expanded_source_frame_indices_file','expanded_source_frame_indices.npy'))
            durations=load(meta.get('expanded_frame_durations_s_file','expanded_frame_durations_s.npy'))
            if int(meta.get('stored_frame_count',len(frames)))!=len(frames) or len(frames)!=int(meta['frames_per_rotation']):
                raise ValueError('Invalid compact stored frame counts')
        elif mode in ('expanded_time_series','compact_hybrid'):
            edges=load(meta.get('frame_times_s_file','frame_times_s.npy'))
            durations=load(meta.get('frame_durations_s_file','frame_durations_s.npy'))
            if mode=='compact_hybrid':
                ids=load(meta.get('frame_source_indices_file','frame_source_indices.npy'))
                right=load(meta.get('frame_source_right_indices_file','frame_source_right_indices.npy'))
                weights=load(meta.get('frame_source_right_weights_file','frame_source_right_weights.npy'))
            else:
                ids=np.arange(len(frames))  # Each expanded row stores one logical frame.
        else: raise ValueError('Unsupported temporal storage mode')
        if durations.shape!=(len(edges)-1,) or not np.allclose(np.diff(edges),durations,rtol=1e-11,atol=1e-12):
            raise ValueError('Frame durations disagree with interval edges')
        light=LightSequence3D(frames,edges,ids,source_right_indices=right,source_right_weights=weights)
        if not np.isclose(meta['total_exposure_time_s'],light.end_s,rtol=1e-12):
            raise ValueError('Logical schedule disagrees with metadata')
        if chronological:
            if (_compact_integer(meta.get('stored_frame_count'),'stored_frame_count',1)!=len(frames)
                    or _compact_integer(meta.get('logical_frame_count'),'logical_frame_count',1)!=len(ids)
                    or meta.get('primary_dose_4d_shape')!=list(frames.shape)):
                raise ValueError('Chronological bundle frame counts disagree with its arrays')
        elif int(meta.get('logical_frame_count', len(ids))) != len(ids):
            raise ValueError('Logical frame count disagrees with the frame schedule')
        if mode=='compact_hybrid': _validate_compact_hybrid(meta,light,load)
        grid = _grid_from_tomoprint_metadata(meta)
        resin=np.array(load(meta.get('resin_mask_file','resin_mask_zyx.npy')),dtype=bool,copy=True)
        target=np.array(load(meta.get('target_mask_file','target_mask_zyx.npy')),dtype=bool,copy=True)
        if resin.shape!=shape or target.shape!=shape or not resin.any() or np.any(target&~resin):
            raise ValueError('Invalid resin/target masks; target is not a resin mask')
        result=TomoPrintBundle(light,grid,resin,target,meta,root,hashlib.sha256(raw).hexdigest())
        success=True
        return result
    finally:
        for array in opened:
            if success and array is frames: continue
            if isinstance(array,np.memmap): array._mmap.close()
            elif hasattr(array,'close'): array.close()


def load_light_array(path, *, grid, units, frame_durations_s=None, rotations=1,
                     edges_s=None, source_indices=None):
    """Memory-map a raw local-fluence-rate NPY without any producer metadata.

    Required: explicit Grid3D and rate units ('mW/cm^2' or 'W/m^2').
    Timing: either frame_durations_s + integer rotations, OR logical edges_s
    with optional source_indices. A raw array alone cannot specify timing,
    physical spacing, masks, or whether its values are rates vs integrated dose.
    Values are checked lazily once per stored frame when used by the solver.
    The original NPY is opened read-only; compact repeats do not copy the 4D data.
    """
    if not isinstance(grid, Grid3D):
        raise TypeError('grid must be an explicitly specified Grid3D')
    if edges_s is not None:
        if frame_durations_s is not None or rotations != 1:
            raise ValueError('edges_s supplies the full schedule; do not also specify frame_durations_s or rotations')
    elif frame_durations_s is None:
        raise ValueError('Specify frame_durations_s or edges_s; array timing is never guessed')
    elif source_indices is not None:
        raise ValueError('Custom source_indices require explicit logical edges_s')
    frames = np.load(Path(path).expanduser(), mmap_mode='r', allow_pickle=False)
    try:
        if not isinstance(frames, np.ndarray):
            raise ValueError('Expected one NPY array, not an NPZ archive')
        if frames.ndim != 4 or frames.shape[1:] != grid.shape_zyx:
            raise ValueError('Expected (frame,z,y,x) NPY matching the supplied Grid3D shape')
        if edges_s is not None:
            return LightSequence3D(frames, edges_s, source_indices, units=units)
        return LightSequence3D.repeat(frames, frame_durations_s, rotations, units=units)
    except Exception:
        if isinstance(frames, np.memmap):
            frames._mmap.close()
        elif hasattr(frames, 'close'):
            frames.close()
        raise
