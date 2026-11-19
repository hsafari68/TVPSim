"""CPU reaction kinetics and conservative, line-implicit finite-volume transport."""
import numpy as np
import time
from ..kinetics import njit, HAS_NUMBA, reaction_cell, oxygen_diffusivity, harmonic
if HAS_NUMBA:
    from numba import prange
else:
    prange=range

@njit(cache=True)
def line_geometry(line,axis,shape):
    line=np.int64(line)  # prange may infer uint64; keep signed neighbor indices.
    nz,ny,nx=shape
    if axis==0: return line,nx*ny,nz
    if axis==1: return (line//nx)*nx*ny+line%nx,nx,ny
    return line*nx,1,nx

@njit(cache=True)
def conductance(D,dx,bc):
    if bc[0]==1.: return 2.*D/(dx*dx)
    if bc[0]==2. and bc[2]>0. and D>0.:
        return 1./(1./bc[2]+dx/(2.*D))/dx
    return 0.

@njit(cache=True)
def solve_line(state,D,mask,h,axis,shape,spacing,bc,alpha,thermal,line):
    start,stride,n=line_geometry(line,axis,shape)
    dx=spacing[axis]
    # Upper coefficient and reduced rhs for independent oxygen/heat systems.
    cp=np.empty((n,2)); rhs=np.empty((n,2))
    for k in range(n):
        i=start+k*stride
        for col in range(2 if thermal==0 else 1):
            c=2 if col==0 else 4
            a,b,u,d=0.,1.,0.,state[i,c]
            Di=D[i] if col==0 else alpha
            if mask[i]:
                for side in range(2):
                    neighbor=k+(-1 if side==0 else 1)
                    if 0<=neighbor<n and mask[start+neighbor*stride]:
                        Di2=D[start+neighbor*stride] if col==0 else alpha
                        q=h*harmonic(Di,Di2)/(dx*dx)
                        b+=q
                        if side==0: a=-q
                        else: u=-q
                    else:
                        face=2*axis+side if not 0<=neighbor<n else 6
                        q=h*conductance(Di,dx,bc[col,face])
                        b+=q;d+=q*bc[col,face,1]
            if k:
                b-=a*cp[k-1,col]; d-=a*rhs[k-1,col]
            cp[k,col]=u/b;rhs[k,col]=d/b
    for k in range(n-1,-1,-1):
        i=start+k*stride
        for col in range(2 if thermal==0 else 1):
            c=2 if col==0 else 4
            v=rhs[k,col]
            if k+1<n: v-=cp[k,col]*state[i+stride,c]
            state[i,c]=v

@njit(cache=True)
def sweep_serial(state,D,mask,h,axis,shape,spacing,bc,alpha,thermal):
    for line in range(state.shape[0]//shape[axis]):
        solve_line(state,D,mask,h,axis,shape,spacing,bc,alpha,thermal,line)

@njit(cache=True,parallel=True)
def sweep_parallel(state,D,mask,h,axis,shape,spacing,bc,alpha,thermal):
    for line in prange(state.shape[0]//shape[axis]):
        solve_line(state,D,mask,h,axis,shape,spacing,bc,alpha,thermal,line)

@njit(cache=True)
def fill_D(state,D,mask,p,T0):
    for j in range(len(D)):
        D[j]=oxygen_diffusivity(state[j,0],state[j,4],T0,p) if mask[j] else 0.

@njit(cache=True,parallel=True)
def fill_D_parallel(state,D,mask,p,T0):
    for j in prange(len(D)):
        D[j]=oxygen_diffusivity(state[j,0],state[j,4],T0,p) if mask[j] else 0.

@njit(cache=True)
def react_serial(state,mask,intensity,scale,h,p,thermal,tol,max_iterations):
    fail=0; worst=0.
    for j in range(len(mask)):
        if mask[j]:
            M,PI,Z,R,T,error=reaction_cell(state[j,0],state[j,1],state[j,2],state[j,3],state[j,4],h,float(intensity[j])*scale,p,thermal,tol,max_iterations)
            if error<0: fail=max(fail,j+1)
            else:
                state[j,0]=M;state[j,1]=PI;state[j,2]=Z;state[j,3]=R;state[j,4]=T
                worst=max(worst,error)
    return fail,worst

@njit(cache=True,parallel=True)
def react_parallel(state,mask,intensity,scale,h,p,thermal,tol,max_iterations):
    fail=0;worst=0.
    for j in prange(len(mask)):
        if mask[j]:
            M,PI,Z,R,T,error=reaction_cell(state[j,0],state[j,1],state[j,2],state[j,3],state[j,4],h,float(intensity[j])*scale,p,thermal,tol,max_iterations)
            if error<0: fail=max(fail,j+1)
            else:
                state[j,0]=M;state[j,1]=PI;state[j,2]=Z;state[j,3]=R;state[j,4]=T
                worst=max(worst,error)
    return fail,worst

class CPUVolumeKernel:
    def __init__(self,state,mask,material,grid,config,boundaries):
        from ..parameters import pack_material
        self.state=state.copy();self.mask=mask.ravel();self.p=pack_material(material)
        self.grid=grid;self.config=config;self.bc=boundaries.pack(material)
        self.D=np.empty(grid.size); self.shape=np.asarray(grid.shape_zyx,dtype=np.int64)
        self.spacing=np.asarray(grid.spacing_zyx_m);self.thermal=('transient','isothermal','adiabatic').index(config.thermal)
        self.alpha=material.thermal_conductivity/material.rho_Cp
        self.parallel=HAS_NUMBA and grid.size>=32768
        self.info={'engine':'CPU Numba' if HAS_NUMBA else 'CPU Python', 'parallel':self.parallel,
                   'transport':'factorized backward Euler; conservative face fluxes; exact Thomas lines',
                   'state_dtype':'float64'}
        self.failure=0;self.worst=0.;self.copies=0;self.saved=np.empty_like(self.state);self.step_count=0;self.profiled_steps=0;self.profiling=False;self.timings={}

    def checkpoint(self):
        self.saved[:]=self.state;self.failure=0;self.worst=0.;self.copies+=1
    def restore(self): self.state[:]=self.saved;self.failure=0;self.worst=0.
    def status(self): return self.failure
    def transport(self,h,reverse=False):
        start=time.perf_counter()
        (fill_D_parallel if self.parallel else fill_D)(self.state,self.D,self.mask,self.p,self.config.initial_temperature_K)
        self._record('diffusivity',start)
        sweep=sweep_parallel if self.parallel else sweep_serial
        for axis in ((0,1,2) if reverse else (2,1,0)):
            if self.shape[axis]==1 and not np.any(self.bc[:,2*axis:2*axis+2,0]): continue
            start=time.perf_counter()
            sweep(self.state,self.D,self.mask,h,axis,self.shape,self.spacing,self.bc,self.alpha,self.thermal)
            self._record('transport_'+'zyx'[axis],start)
    def step(self,h,intensity,scale):
        if self.failure: return
        self.profiling=(self.step_count>=self.config.gpu_profile_start_step and
            (self.step_count-self.config.gpu_profile_start_step)%self.config.gpu_profile_stride==0 and
            self.profiled_steps<self.config.gpu_profile_steps)
        if self.profiling:self.profiled_steps+=1
        self.step_count+=1
        self.transport(.5*h)
        react=react_parallel if self.parallel else react_serial
        start=time.perf_counter()
        fail,err=react(self.state,self.mask,intensity.ravel(),scale,h,self.p,self.thermal,self.config.reaction_tolerance,self.config.reaction_max_iterations)
        self._record('reaction',start)
        self.failure=fail;self.worst=max(self.worst,err)
        if not fail: self.transport(.5*h,True)
    def snapshot(self,fields,dtype):
        from .types import FIELD_COLUMNS
        out={}
        for name in fields:
            arr=1.-self.state[:,0]/self.p[0] if name=='conversion' else self.state[:,FIELD_COLUMNS[name]]
            out[name]=np.asarray(arr.reshape(self.grid.shape_zyx),dtype=dtype).copy()
        return out
    def _record(self,label,start):
        if self.profiling:
            row=self.timings.setdefault(label,{'calls':0,'cpu_s':0.})
            row['calls']+=1;row['cpu_s']+=time.perf_counter()-start
    def profile_summary(self):
        return {'profiled_steps':self.profiled_steps,
                'profile_start_step':self.config.gpu_profile_start_step,'profile_stride':self.config.gpu_profile_stride,'cpu_kernels':self.timings} if self.config.gpu_profile_steps else {}
    def close(self): pass
