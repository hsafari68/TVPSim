"""Persistent FP64 volume state, checked transport and selected readback."""
from importlib.resources import files
import math
import time
import numpy as np
from ._gl import GLCompute,SSBO
from .types import FIELD_COLUMNS
from ..parameters import pack_material

class GPUVolumeKernel:
    def __init__(self,state,mask,material,grid,config,boundaries):
        self.gl=None
        try:
            self.gl=g=GLCompute(config.gpu_context);self.grid=grid;self.config=config
            self.material=material; self.step_count=0;self.profiled_steps=0; self.profiling=False; self.upload_s=0.; self._labels={}
            from ..kinetics import free_volume
            self.inverse_initial_f=1.0/free_volume(material.M0,config.initial_temperature_K,pack_material(material))
            self.max_D_bound=material.D_oxygen*math.exp(min(600.,material.Az*self.inverse_initial_f))
            self.alpha=material.thermal_conductivity/material.rho_Cp
            self.n=grid.size;self.thermal=('transient','isothermal','adiabatic').index(config.thermal)
            self.bc=boundaries.pack(material);self.active_axes=[];self.algorithms={};self.fallback_algorithms={}
            from .stencil import plan_stencil,StencilTransport
            self.stencil=None;self.cached=None
            shared=g.integer(0x8262);lanes=g.integer(0x90EB)
            for axis,length in enumerate(grid.shape_zyx):
                if length==1 and not np.any(self.bc[:,2*axis:2*axis+2,0]):continue
                self.active_axes.append(axis);cap=max(32,1<<(length-1).bit_length())
                fallback=('cr',cap) if cap<=lanes and 64*cap<=shared else ('thomas',64)
                self.fallback_algorithms[axis]=fallback
                mode=config.gpu_transport
                if mode in ('auto','stencil'):
                    plan=plan_stencil(.5*config.dt_max_s,grid.spacing_zyx_m[axis],self.max_D_bound,
                                      self.alpha,self.thermal,self.bc,axis,length,config.gpu_linear_tolerance)
                    mode='stencil' if plan.eligible else fallback[0]
                per_lane=48 if mode in ('mixed_cr','mixed_pcr') else 64
                shared_bytes=per_lane*cap+(16 if mode in ('mixed_cr','mixed_pcr') else 0)
                ok=cap<=lanes and shared_bytes<=shared
                if config.gpu_transport in ('pcr','cr','mixed_cr','mixed_pcr') and not ok:raise ValueError(f'{mode} line length {length} needs {cap} lanes / {shared_bytes} shared bytes; device allows {lanes} / {shared}; use auto or thomas')
                self.algorithms[axis]=('stencil',128) if mode=='stencil' else (('cached_thomas',64) if mode=='cached_thomas' else ((mode,cap) if ok and mode!='thomas' else ('thomas',64)))
            use_thomas=config.gpu_transport in ('auto','cached_thomas') or any(v[0]=='thomas' for v in self.algorithms.values()) or (
                config.gpu_transport in ('auto','stencil') and any(v[0]=='thomas' for v in self.fallback_algorithms.values()))
            work_bytes=self.n*(32 if use_thomas else 8)  # reused as one selected-output staging buffer
            segment_bytes=sum(self.n*4 for axis,v in self.algorithms.items() if v[0]=='stencil' and self.thermal==0)
            factor_peak_bytes=sum((2*self.n+self.n//grid.shape_zyx[a])*8 for a in self.active_axes) if config.gpu_transport in ('auto','cached_thomas') else 0
            required=2*self.n*40+self.n*8+self.n*4*config.gpu_light_buffers+self.n*4+work_bytes+segment_bytes+factor_peak_bytes+4096
            if self.n*40>g.integer64(0x90DE):raise MemoryError('One FP64 state buffer exceeds GL_MAX_SHADER_STORAGE_BLOCK_SIZE; reduce domain resolution')
            if self.n>np.iinfo(np.int32).max//5:raise MemoryError('Grid exceeds the shader signed-index range')
            if config.gpu_memory_limit_mb is not None and required>config.gpu_memory_limit_mb*2**20:
                raise MemoryError(f'GPU buffers need about {required/2**20:.1f} MiB, exceeding your declared budget')
            self.line_ids={axis:np.flatnonzero(np.any(mask,axis=axis).ravel()).astype(np.int32) for axis in self.active_axes}
            self.line_buffers={axis:g.allocate(ids.nbytes,data=ids) for axis,ids in self.line_ids.items()}
            required+=sum(ids.nbytes for ids in self.line_ids.values())
            if config.gpu_memory_limit_mb is not None and required>config.gpu_memory_limit_mb*2**20:
                raise MemoryError('Device buffer estimate including active line indices exceeds the declared GPU memory budget')
            self.oxygen_scale=max(material.Z0,float(np.max(self.bc[0,:,1])),0. if state is None else float(np.max(state[:,2])),1e-24)
            self.constants=g.allocate(72*8,0,np.r_[pack_material(material),self.bc.ravel()])
            self.state=g.allocate(self.n*40,1,None if state is None else np.ascontiguousarray(state.T))
            self.saved=g.allocate(self.n*40)
            self.diffusion=g.allocate(self.n*8,2)
            self.light_buffers=[g.allocate(self.n*4) for _ in range(config.gpu_light_buffers)]
            self.light_slot=-1
            self.light=self.light_buffers[0]
            g.glBindBufferBase(SSBO,3,self.light)
            self.mask=g.allocate(self.n*4,4,np.asarray(mask.ravel(),np.uint32))
            self.flag=g.allocate(4,5,np.zeros(1,np.uint32))
            self.work=g.allocate(work_bytes,6)
            self._programs={};self.last_light=None;self.copies=0;self.upload_bytes=0;self.readback_bytes=0;self.dispatches=0
            self.reaction=self.program('volume_reaction.comp')
            self.diffusivity_program=self.program('volume_diffusivity.comp')
            self.transports={axis:self.program('volume_'+name+'.comp',cap) for axis,(name,cap) in self.algorithms.items() if name not in ('stencil','cached_thomas')}
            self.stencil=StencilTransport(self)
            from .cached import CachedThomas
            self.cached=CachedThomas(self)
            for axis,(name,_) in self.algorithms.items():
                if name=='stencil' and self.thermal==0:self.stencil.ensure_segments(axis)
            if state is None:
                self.dispatch(self.program('volume_initialize.comp'),(self.n+127)//128,
                              initialRadicals=float(config.initial_radical_concentration))
            self.info={'engine':'OpenGL FP64 / bounded local transport' if any(v[0]=='stencil' for v in self.algorithms.values()) else ('OpenGL FP64 state / refined mixed transport' if any(v[0] in ('mixed_cr','mixed_pcr') for v in self.algorithms.values()) else 'OpenGL FP64 compute'),'renderer':g.renderer,'GL_version':g.version,
                       'context':config.gpu_context,'state_dtype':'float64','optical_dtype':'float32',
                       'transport':{ 'zyx'[k]:v[0] for k,v in self.algorithms.items()},
                       'estimated_device_buffer_bytes':required,'light_upload_buffers':config.gpu_light_buffers,'shader_math':'64-bin FP64 exponential',
                       'mixed_pcr_preconditioner':('16-cell coupling span at moderate Courant numbers; full-span last-correction fallback' if any(v[0]=='mixed_pcr' for v in self.algorithms.values()) else None),
                       'active_transport_lines':{ 'zyx'[k]:len(v) for k,v in self.line_ids.items()},
                       'automatic_transport_policy':'warmed actual-grid per-axis timing for >=32768 voxels; coefficient-gated local inverses on smaller grids',
                       'thermal_segment_bytes':segment_bytes,
                       'linear_residual_tolerance':config.gpu_linear_tolerance,'linear_max_refinements':config.gpu_linear_refinements,
                       'software_renderer':any(x in g.renderer.lower() for x in ('llvmpipe','softpipe','software'))}
            if config.gpu_transport=='auto' and self.n>=32768:
                from .tuning import tune_transport
                self.info['transport_autotuning']=tune_transport(self)
                selected_cached={a for a,v in self.algorithms.items() if v[0]=='cached_thomas'}
                self.cached.release_except(selected_cached)
                for a in list(self.stencil.segments):
                    if self.algorithms[a][0]!='stencil':g.release_buffer(self.stencil.segments.pop(a))
                self.info['transport']={'zyx'[a]:v[0] for a,v in self.algorithms.items()}
                self.info['engine']='OpenGL FP64 / measured per-axis transport'
                self.stencil.calls=0;self.stencil.fallback_calls=0;self.stencil.history.clear()
                self.cached.builds=0;self.cached.solves=0
            self.info['estimated_peak_device_buffer_bytes']=required
            self.info['allocated_device_buffer_bytes']=sum(g.buffer_sizes.values())
        except Exception:
            self.close();raise

    def program(self,name,capacity=32,defines=()):
        key=(name,capacity,tuple(defines))
        if key not in self._programs:
            root=files('tvpsim').joinpath('shaders')
            source=root.joinpath(name).read_text().replace('// COMMON',root.joinpath('volume_common.glsl').read_text())
            source=source.replace('// TRANSPORT',root.joinpath('volume_transport.glsl').read_text())
            if name=='volume_cached_thomas.comp':
                source=source.replace('layout(std430,binding=7) readonly buffer ActiveLines { int activeLines[]; };',
                    'layout(std430,binding=7) readonly buffer ThermalFactors { double factors[]; };')
            source=source.replace('#define CAPACITY 32',f'#define CAPACITY {capacity}')
            source=source.replace('// DEFINES','\n'.join(f'#define {k} {v}' for k,v in defines))
            def literal(v):
                text=format(float(v),'.17g')
                if '.' not in text and 'e' not in text:text+='.0'
                return text+'lf'
            cases=' '.join(f'case {i}: return {literal(v)};' for i,v in enumerate(pack_material(self.material)))
            source=source.replace('double p(int i) { return constants[i]; }',
                                  'double p(int i) { switch(i) { '+cases+' } return constants[i]; }')
            if self.material.Ep==0 and self.material.Et==0 and self.material.Ez==0:
                source=source.replace('#version 430 core','#version 430 core\n#define ZERO_ACTIVATION',1)
            if not np.any(self.bc[0,:,0]):
                source=source.replace('#version 430 core','#version 430 core\n#define OXYGEN_NOFLUX',1)
            self._programs[key]=self.gl.compile(source,name)
            self._labels[self._programs[key]]=name.removeprefix('volume_').removesuffix('.comp')
        return self._programs[key]
    def dispatch(self,program,groups,**extra):
        self.gl.use(program,count=self.n,thermal=self.thermal,initialTemperature=self.config.initial_temperature_K,
                    shape=self.grid.shape_zyx,spacing=self.grid.spacing_zyx_m,
                    inverseInitialFreeVolume=self.inverse_initial_f,oxygenReference=self.oxygen_scale,**extra)
        label=self._labels.get(program,'compute')
        if 'axis' in extra:label+='_'+'zyx'[extra['axis']]
        if self.profiling:self.gl.timer_start(label)
        self.gl.dispatch(groups);self.dispatches+=1
        if self.profiling:self.gl.timer_stop()
    def checkpoint(self):
        self.gl.context.make_current();self.gl.copy(self.state,self.saved,self.n*40)
        self.gl.write(self.flag,np.zeros(1,np.uint32));self.copies+=1
    def restore(self):
        self.gl.copy(self.saved,self.state,self.n*40);self.gl.write(self.flag,np.zeros(1,np.uint32))
    def status(self):
        self.readback_bytes+=4
        return int(self.gl.read(self.flag,1,np.uint32)[0])
    def transport(self,h,reverse=False,refresh=True):
        if not self.active_axes:return
        if refresh:self.dispatch(self.diffusivity_program,(self.n+127)//128)
        for axis in (self.active_axes if reverse else self.active_axes[::-1]):
            self.axis_transport(h,axis)

    def axis_transport(self,h,axis,mode=None):
        name,cap=self.algorithms[axis]
        if mode is not None:
            name=mode
            cap=self.fallback_algorithms[axis][1] if mode=='cr' else 64
        if name=='stencil':
            plan=self.stencil.plan(h,axis)
            if plan.eligible:
                self.stencil.apply(h,axis,plan)
                return
            self.stencil.fallback_calls+=1
            name,cap=self.fallback_algorithms[axis]
        if name=='cached_thomas':
            self.cached.apply(h,axis)
            return
        lines=len(self.line_ids[axis])
        self.gl.glBindBufferBase(SSBO,7,self.line_buffers[axis])
        groups=lines if name in ('cr','pcr','mixed_cr','mixed_pcr') else (lines+63)//64
        self.dispatch(self.program('volume_'+name+'.comp',cap),groups,axis=axis,stepSize=h,lineCount=lines,
            linearTolerance=self.config.gpu_linear_tolerance,maxRefinements=self.config.gpu_linear_refinements,
            preconditionerSpan=16 if h*max(self.max_D_bound,self.alpha if self.thermal==0 else 0.)/self.grid.spacing_zyx_m[axis]**2<=2. else self.grid.shape_zyx[axis])

    def step(self,h,intensity,scale):
        self.profiling=(self.step_count>=self.config.gpu_profile_start_step and
            (self.step_count-self.config.gpu_profile_start_step)%self.config.gpu_profile_stride==0 and
            self.profiled_steps<self.config.gpu_profile_steps)
        if self.profiling:self.profiled_steps+=1
        self.step_count+=1
        # Holding a Python reference prevents id-reuse from eliding a new upload.
        if intensity is not self.last_light:
            self.light_slot=(self.light_slot+1)%len(self.light_buffers)
            self.light=self.light_buffers[self.light_slot]
            upload_start=time.perf_counter()
            self.gl.write(self.light,intensity.ravel())
            self.upload_s+=time.perf_counter()-upload_start
            self.gl.glBindBufferBase(SSBO,3,self.light)
            self.last_light=intensity;self.upload_bytes+=intensity.nbytes
        self.transport(.5*h)
        self.dispatch(self.reaction,(self.n+127)//128,stepSize=h,intensityScale=scale,
                      tolerance=self.config.reaction_tolerance,maxIterations=self.config.reaction_max_iterations)
        self.transport(.5*h,True,refresh=False)
    def snapshot(self,fields,dtype):
        self.profiling=False
        result={};typ='float' if dtype=='float32' else 'double'
        program=self.program('volume_pack_'+typ+'.comp')
        for name in fields:
            self.dispatch(program,(self.n+127)//128,field=FIELD_COLUMNS[name])
            array=self.gl.read(self.work,self.grid.shape_zyx,dtype)
            self.readback_bytes+=array.nbytes;result[name]=array
        return result
    def profile_summary(self):
        self.info['allocated_device_buffer_bytes']=sum(self.gl.buffer_sizes.values())
        self.info['actual_peak_requested_buffer_bytes']=self.gl.peak_buffer_bytes
        if self.stencil is not None:
            self.info['local_transport_details']=self.stencil.history
            self.info['local_transport_calls']=self.stencil.calls
            self.info['local_transport_fallback_calls']=self.stencil.fallback_calls
        if self.cached is not None:
            self.info['thermal_factor_builds']=self.cached.builds
            self.info['cached_thomas_sweeps']=self.cached.solves
        if not self.config.gpu_profile_steps:return {}
        return {'profiled_steps':self.profiled_steps,
                'profile_start_step':self.config.gpu_profile_start_step,'profile_stride':self.config.gpu_profile_stride,
                'gpu_kernels':self.gl.collect_timers(),'light_upload_host_s':self.upload_s,
                'note':'GPU timer queries cover sampled steps only; upload host time covers the whole run.'}
    def close(self):
        if self.gl is not None:self.gl.close();self.gl=None
