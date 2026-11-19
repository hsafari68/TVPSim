"""Explicit SI geometry, physical boundary conditions and output controls."""
from dataclasses import dataclass, field
from pathlib import Path
import math
import numpy as np

FACE_NAMES = ('z_min','z_max','y_min','y_max','x_min','x_max','wall')
FIELD_COLUMNS = {'M':0, 'PI':1, 'Z':2, 'R':3, 'T':4, 'conversion':5}
FIELD_UNITS = {'M':'mol/m^3 (C=C)', 'PI':'mol/m^3 (CQ)', 'Z':'mol/m^3 (O2)',
               'R':'mol/m^3 (lumped radicals)', 'T':'K', 'conversion':'fraction',
               'refractive_index':'dimensionless'}

@dataclass(frozen=True)
class Grid3D:
    """Cell-centered Cartesian grid; arrays ZYX, vectors explicitly ZYX in SI.

    origin_zyx_m is the lower cell EDGE, not its center. No array permutation
    or implicit display flip is applied to data supplied by TomoPrint.
    """
    shape_zyx: tuple
    spacing_zyx_m: tuple
    origin_zyx_m: tuple = (0., 0., 0.)

    def __post_init__(self):
        if len(self.shape_zyx)!=3 or any(int(n)!=n or n<1 for n in self.shape_zyx):
            raise ValueError('shape_zyx requires three positive integers')
        for v,name in [(self.spacing_zyx_m,'spacing'),(self.origin_zyx_m,'origin')]:
            if len(v)!=3 or not np.isfinite(v).all():
                raise ValueError(f'{name} requires three finite SI coordinates')
        if min(self.spacing_zyx_m)<=0: raise ValueError('Voxel spacings must be positive')
        object.__setattr__(self,'shape_zyx',tuple(map(int,self.shape_zyx)))
        object.__setattr__(self,'spacing_zyx_m',tuple(map(float,self.spacing_zyx_m)))
        object.__setattr__(self,'origin_zyx_m',tuple(map(float,self.origin_zyx_m)))

    @property
    def size(self): return math.prod(self.shape_zyx)

    def centres_m(self, axis):
        k = 'zyx'.index(axis) if isinstance(axis,str) else int(axis)
        return self.origin_zyx_m[k]+(np.arange(self.shape_zyx[k])+.5)*self.spacing_zyx_m[k]

@dataclass(frozen=True)
class FaceBoundary:
    """Boundary at the cell FACE: no_flux, fixed, or a series-resistance robin.

    Oxygen: value mol/m3, transfer m/s. Heat: value K, transfer W/m2/K.
    No-flux is the default; specifying a wall models a staircase interface.
    """
    mode: str = 'no_flux'
    value: float = 0.
    transfer: float = 0.
    def __post_init__(self):
        if self.mode not in ('no_flux','fixed','robin'): raise ValueError('Unknown boundary mode')
        if not np.isfinite([self.value,self.transfer]).all() or min(self.value,self.transfer)<0:
            raise ValueError('Boundary values and transfers must be finite and nonnegative')

@dataclass(frozen=True)
class Boundaries3D:
    """Per-face dictionaries; absent faces are no-flux. `wall` denotes resin-mask interfaces."""
    oxygen: dict = field(default_factory=dict)
    temperature: dict = field(default_factory=dict)

    def pack(self, material):
        out=np.zeros((2,7,3),dtype=np.float64)
        for col,entries in enumerate((self.oxygen,self.temperature)):
            unknown=set(entries)-set(FACE_NAMES)
            if unknown: raise ValueError(f'Unknown boundary faces: {unknown}')
            for name,b in entries.items():
                if not isinstance(b,FaceBoundary): raise TypeError('Use FaceBoundary objects')
                if col==1 and b.mode!='no_flux' and b.value<=0: raise ValueError('Boundary temperature must be positive Kelvin')
                out[col,FACE_NAMES.index(name)]=[('no_flux','fixed','robin').index(b.mode),b.value,
                    b.transfer/(material.rho_Cp if col==1 else 1.)]
        return out

@dataclass(frozen=True)
class Solver3DConfig:
    backend: str = 'cpu'
    dt_max_s: float = .05
    initial_temperature_K: float = 295.
    thermal: str = 'transient'  # transient, isothermal, adiabatic (no heat transport)
    reaction_tolerance: float = 1e-8
    reaction_max_iterations: int = 60
    retry_halvings: int = 5
    check_every_steps: int = 32  # scalar GPU status only; no species readback
    gpu_context: str = 'glfw'
    gpu_transport: str = 'auto'  # per-axis solver selection on large grids
    gpu_linear_tolerance: float = 1e-12
    gpu_linear_refinements: int = 3  # maximum FP32 correction solves, with FP64 residual acceptance
    gpu_profile_steps: int = 0  # number of sampled steps; 0 disables profiling
    gpu_profile_start_step: int = 8  # exclude initial compilation/cache warm-up
    gpu_profile_stride: int = 1  # use >1 to distribute samples across the run
    light_prefetch_frames: int = 2  # GPU-only bounded CPU staging; 0 disables
    light_scale: float = 1.0  # factor applied to the local input fluence rate
    light_scale_note: str = ''  # optional description of the fluence-rate multiplier
    light_stop_s: float | None = None  # optional earlier shutter closure; never extends the optical schedule
    dt_dark_max_s: float | None = None  # None keeps dt_max_s; larger dark steps need a convergence check
    gpu_light_buffers: int = 2  # rotate uploads to avoid immediate read/write reuse
    gpu_memory_limit_mb: float | None = None  # explicit user memory budget
    verbose: bool = True
    initial_radical_concentration: float = 0.0  # mol/m^3; used when initial_state is absent

    def validate(self):
        if not np.isfinite(self.initial_radical_concentration) or self.initial_radical_concentration < 0:
            raise ValueError('initial_radical_concentration must be finite and nonnegative (mol/m^3)')
        if self.backend not in ('cpu','gpu'): raise ValueError('Choose cpu or gpu explicitly')
        if self.thermal not in ('transient','isothermal','adiabatic'): raise ValueError('Invalid thermal mode')
        if not np.isfinite([self.dt_max_s,self.initial_temperature_K,self.reaction_tolerance]).all(): raise ValueError('Nonfinite solver setting')
        if self.dt_max_s<=0 or self.initial_temperature_K<=0 or not 0<self.reaction_tolerance<1: raise ValueError('Invalid time, temperature or tolerance')
        for name in ('reaction_max_iterations','check_every_steps'):
            v=getattr(self,name)
            if int(v)!=v or v<1: raise ValueError(f'{name} must be a positive integer')
        if int(self.retry_halvings)!=self.retry_halvings or self.retry_halvings<0: raise ValueError('retry_halvings must be nonnegative integer')
        if int(self.gpu_light_buffers)!=self.gpu_light_buffers or not 1<=self.gpu_light_buffers<=8:raise ValueError('gpu_light_buffers must be 1..8')
        if self.gpu_context not in ('egl','glfw'): raise ValueError('GPU context is egl or glfw')
        if self.gpu_transport not in ('auto','stencil','cached_thomas','cr','mixed_cr','mixed_pcr','pcr','thomas'): raise ValueError('GPU transport is auto, stencil, cached_thomas, cr, mixed_cr, mixed_pcr, pcr, thomas')
        if not np.isfinite(self.gpu_linear_tolerance) or not 1e-15<=self.gpu_linear_tolerance<=1e-5: raise ValueError('gpu_linear_tolerance must be 1e-15..1e-5')
        if int(self.gpu_linear_refinements)!=self.gpu_linear_refinements or not 1<=self.gpu_linear_refinements<=8: raise ValueError('gpu_linear_refinements must be 1..8')
        if int(self.gpu_profile_steps)!=self.gpu_profile_steps or self.gpu_profile_steps<0: raise ValueError('gpu_profile_steps must be a nonnegative integer')
        if int(self.gpu_profile_start_step)!=self.gpu_profile_start_step or self.gpu_profile_start_step<0:raise ValueError('gpu_profile_start_step must be a nonnegative integer')
        if int(self.gpu_profile_stride)!=self.gpu_profile_stride or self.gpu_profile_stride<1:raise ValueError('gpu_profile_stride must be a positive integer')
        if int(self.light_prefetch_frames)!=self.light_prefetch_frames or not 0<=self.light_prefetch_frames<=4:raise ValueError('light_prefetch_frames must be 0..4')
        if not np.isfinite(self.light_scale) or self.light_scale<0: raise ValueError('light_scale must be finite and nonnegative')
        if not isinstance(self.light_scale_note,str): raise TypeError('light_scale_note must be a string')
        if self.light_stop_s is not None and (not np.isfinite(self.light_stop_s) or self.light_stop_s<0): raise ValueError('light_stop_s must be finite and nonnegative')
        if self.dt_dark_max_s is not None and (not np.isfinite(self.dt_dark_max_s) or self.dt_dark_max_s<=0): raise ValueError('dt_dark_max_s must be finite and positive')
        if self.gpu_memory_limit_mb is not None and (not np.isfinite(self.gpu_memory_limit_mb) or self.gpu_memory_limit_mb<=0):
            raise ValueError('gpu_memory_limit_mb must be positive')
        return self

@dataclass(frozen=True)
class Output3DConfig:
    times_s: tuple = (0.,10.,20.,30.,40.)
    fields: tuple = ('conversion',)
    directory: str | Path | None = None  # None keeps ONLY requested snapshots in RAM
    dtype: str = 'float32'  # state remains FP64
    overwrite: bool = False
    flush_every_snapshots: int = 1

    def validate(self):
        times=np.asarray(self.times_s,dtype=float)
        if times.ndim!=1 or not len(times) or not np.isfinite(times).all() or np.any(times<0) or np.any(np.diff(times)<=0):
            raise ValueError('Output times must be finite, nonnegative, strictly increasing')
        if not self.fields or len(set(self.fields))!=len(self.fields) or not set(self.fields)<=set(FIELD_COLUMNS):
            raise ValueError('Select unique output fields from M, PI, Z, R, T, conversion; derive RI separately')
        if self.dtype not in ('float32','float64'): raise ValueError('Output dtype is float32 or float64')
        if int(self.flush_every_snapshots)!=self.flush_every_snapshots or self.flush_every_snapshots<1: raise ValueError('Invalid flush interval')
        return self

@dataclass
class VolumeResult:
    times_s: np.ndarray
    fields: dict
    grid: Grid3D
    material: object
    diagnostics: dict
    metadata: dict
    directory: Path | None = None
    resin_mask: object = None  # runtime mask for RAM-only summaries; disk results also save the mask

    def __getitem__(self,key):
        if key not in self.fields: raise KeyError(f'{key} was not saved; available: {tuple(self.fields)}')
        return self.fields[key]

    @property
    def conversion(self): return self['conversion']

    def close(self):
        """Release mappings before overwriting the same directory on Windows."""
        for array in (*self.fields.values(), self.resin_mask):
            if isinstance(array, np.memmap) and not array._mmap.closed:
                if array.mode != 'r':
                    array.flush()
                array._mmap.close()
        self.fields.clear()
        self.resin_mask = None
