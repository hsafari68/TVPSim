"""Native OpenGL bindings for volume compute shaders using a GLFW or EGL context."""
import ctypes as C
import os
import numpy as np
from ..gpu import _EGLContext, _GLFWContext

SSBO=0x90D2; COPY_READ=0x8F36;COPY_WRITE=0x8F37
UINT=C.c_uint; INT=C.c_int; SIZE=C.c_ssize_t; PTR=C.c_void_p

class GLCompute:
    def __init__(self, kind='glfw'):
        self.context=_EGLContext() if kind=='egl' else _GLFWContext()
        self._functions={};self.buffers=[];self.programs=[];self.buffer_sizes={};self.peak_buffer_bytes=0
        self.get_address=(lambda name:self.context.lib.eglGetProcAddress(name.encode())) if kind=='egl' else (lambda name:self.context.glfw.get_proc_address(name))
        self._bind('glGetString',C.c_char_p,UINT)
        self._bind('glGetIntegerv',None,UINT,C.POINTER(INT))
        self._bind('glGetInteger64v',None,UINT,C.POINTER(C.c_int64))
        self._bind('glGetError',UINT)
        self._bind('glGenBuffers',None,INT,C.POINTER(UINT))
        self._bind('glDeleteBuffers',None,INT,C.POINTER(UINT))
        self._bind('glBindBuffer',None,UINT,UINT)
        self._bind('glBindBufferBase',None,UINT,UINT,UINT)
        self._bind('glBufferData',None,UINT,SIZE,PTR,UINT)
        self._bind('glBufferSubData',None,UINT,SIZE,SIZE,PTR)
        self._bind('glGetBufferSubData',None,UINT,SIZE,SIZE,PTR)
        self._bind('glCopyBufferSubData',None,UINT,UINT,SIZE,SIZE,SIZE)
        self._bind('glMemoryBarrier',None,UINT)
        self._bind('glCreateShader',UINT,UINT)
        self._bind('glShaderSource',None,UINT,INT,C.POINTER(C.c_char_p),C.POINTER(INT))
        self._bind('glCompileShader',None,UINT)
        self._bind('glGetShaderiv',None,UINT,UINT,C.POINTER(INT))
        self._bind('glGetShaderInfoLog',None,UINT,INT,C.POINTER(INT),PTR)
        self._bind('glDeleteShader',None,UINT)
        self._bind('glCreateProgram',UINT)
        self._bind('glAttachShader',None,UINT,UINT)
        self._bind('glLinkProgram',None,UINT)
        self._bind('glGetProgramiv',None,UINT,UINT,C.POINTER(INT))
        self._bind('glGetProgramInfoLog',None,UINT,INT,C.POINTER(INT),PTR)
        self._bind('glDeleteProgram',None,UINT)
        self._bind('glGetUniformLocation',INT,UINT,C.c_char_p)
        self._bind('glUseProgram',None,UINT)
        self._bind('glUniform1i',None,INT,INT)
        self._bind('glUniform1d',None,INT,C.c_double)
        self._bind('glUniform1dv',None,INT,INT,C.POINTER(C.c_double))
        self._bind('glUniform3i',None,INT,INT,INT,INT)
        self._bind('glUniform3d',None,INT,C.c_double,C.c_double,C.c_double)
        self._bind('glDispatchCompute',None,UINT,UINT,UINT)
        self._bind('glFinish',None)
        self._bind('glGenQueries',None,INT,C.POINTER(UINT))
        self._bind('glDeleteQueries',None,INT,C.POINTER(UINT))
        self._bind('glBeginQuery',None,UINT,UINT)
        self._bind('glEndQuery',None,UINT)
        self._bind('glGetQueryObjectui64v',None,UINT,UINT,C.POINTER(C.c_uint64))
        self.timer_queries=[]
        self.renderer=self.glGetString(0x1F01).decode()
        self.version=self.glGetString(0x1F02).decode()
        if self.integer(0x821B)<4 or (self.integer(0x821B)==4 and self.integer(0x821C)<3):
            self.close();raise RuntimeError('3D GPU backend requires OpenGL >=4.3 with FP64')
        self.uniforms={};self.uniform_values={};self.active_program=None

    def _bind(self,name,result,*args):
        address=self.get_address(name)
        if not address: raise RuntimeError(f'Graphics driver does not expose {name}')
        factory=C.WINFUNCTYPE if os.name=='nt' else C.CFUNCTYPE
        fn=factory(result,*args)(address);self._functions[name]=fn;setattr(self,name,fn)
    def integer(self,name):
        value=INT();self.glGetIntegerv(name,C.byref(value));return value.value
    def integer64(self,name):
        value=C.c_int64();self.glGetInteger64v(name,C.byref(value));return value.value
    def check(self,where):
        e=self.glGetError()
        if e: raise RuntimeError(f'OpenGL error 0x{e:x} at {where} ({self.renderer})')
    def allocate(self,size,binding=None,data=None):
        buf=UINT();self.glGenBuffers(1,C.byref(buf));b=buf.value;self.buffers.append(b)
        self.glBindBuffer(SSBO,b)
        arr=None if data is None else np.ascontiguousarray(data)
        self.glBufferData(SSBO,int(size),None if arr is None else arr.ctypes.data,0x88EA)
        if binding is not None:self.glBindBufferBase(SSBO,binding,b)
        self.check('buffer allocation');self.buffer_sizes[b]=int(size);self.peak_buffer_bytes=max(self.peak_buffer_bytes,sum(self.buffer_sizes.values()));return b
    def release_buffer(self,b):
        if b in self.buffers:
            self.glDeleteBuffers(1,C.byref(UINT(b)))
            self.buffers.remove(b);self.buffer_sizes.pop(b,None)

    def write(self,b,data):
        self.glMemoryBarrier(0x2000|0x200)
        arr=np.ascontiguousarray(data);self.glBindBuffer(SSBO,b)
        self.glBufferSubData(SSBO,0,arr.nbytes,arr.ctypes.data)
    def read(self,b,shape,dtype):
        self.glMemoryBarrier(0x2000|0x200)
        arr=np.empty(shape,dtype=dtype);self.glBindBuffer(SSBO,b)
        self.glGetBufferSubData(SSBO,0,arr.nbytes,arr.ctypes.data)
        self.check('readback');return arr
    def copy(self,source,target,size):
        self.glMemoryBarrier(0x2000|0x200)  # shader storage + buffer update
        self.glBindBuffer(COPY_READ,source);self.glBindBuffer(COPY_WRITE,target)
        self.glCopyBufferSubData(COPY_READ,COPY_WRITE,0,0,int(size))
        self.glMemoryBarrier(0x2000|0x200)
    def copy_range(self,source,target,size,source_offset=0,target_offset=0):
        """Device-only field copy; no host mapping or concentration readback."""
        self.glMemoryBarrier(0x2000|0x200)
        self.glBindBuffer(COPY_READ,source);self.glBindBuffer(COPY_WRITE,target)
        self.glCopyBufferSubData(COPY_READ,COPY_WRITE,int(source_offset),int(target_offset),int(size))
        self.glMemoryBarrier(0x2000|0x200)

    def compile(self,source,label):
        sh=self.glCreateShader(0x91B9);data=source.encode();cp=C.c_char_p(data)
        self.glShaderSource(sh,1,C.byref(cp),None);self.glCompileShader(sh)
        ok=INT();self.glGetShaderiv(sh,0x8B81,C.byref(ok))
        if not ok.value:
            log=C.create_string_buffer(32768);self.glGetShaderInfoLog(sh,len(log),None,log);self.glDeleteShader(sh)
            raise RuntimeError(f'{label} compile failed on {self.renderer}:\n{log.value.decode()}')
        pr=self.glCreateProgram();self.glAttachShader(pr,sh);self.glLinkProgram(pr);self.glDeleteShader(sh)
        self.glGetProgramiv(pr,0x8B82,C.byref(ok))
        if not ok.value:
            log=C.create_string_buffer(32768);self.glGetProgramInfoLog(pr,len(log),None,log);self.glDeleteProgram(pr)
            raise RuntimeError(f'{label} link failed: {log.value.decode()}')
        self.programs.append(pr);return pr
    def use(self,program,**uniforms):
        if self.active_program!=program:
            self.glUseProgram(program);self.active_program=program
        for key,v in uniforms.items():
            ident=(program,key)
            comparable=tuple(v) if isinstance(v,(tuple,list,np.ndarray)) else v
            if ident in self.uniform_values and self.uniform_values[ident]==comparable:continue
            self.uniform_values[ident]=comparable
            if ident not in self.uniforms:self.uniforms[ident]=self.glGetUniformLocation(program,key.encode())
            loc=self.uniforms[ident]
            if loc<0:continue  # legitimately optimized away in specialized shader
            if isinstance(v,(tuple,list,np.ndarray)):
                if all(isinstance(a,(int,np.integer)) for a in v):self.glUniform3i(loc,*map(int,v))
                else:self.glUniform3d(loc,*map(float,v))
            elif isinstance(v,(int,np.integer)):self.glUniform1i(loc,int(v))
            else:self.glUniform1d(loc,float(v))
    def uniform_doubles(self,program,name,values):
        """Cache a parameter-only uniform vector, not a per-voxel field."""
        values=np.ascontiguousarray(values,dtype=np.float64)
        ident=(program,name);value_tuple=tuple(values)
        if self.uniform_values.get(ident)==value_tuple:return
        self.use(program)
        if ident not in self.uniforms:self.uniforms[ident]=self.glGetUniformLocation(program,name.encode())
        loc=self.uniforms[ident]
        if loc>=0:self.glUniform1dv(loc,len(values),values.ctypes.data_as(C.POINTER(C.c_double)))
        self.uniform_values[ident]=value_tuple

    def dispatch(self,groups):
        gx=int(groups) if int(groups)<=65535 else 1024
        gy=(int(groups)+gx-1)//gx
        if gy>65535:raise ValueError('Dispatch exceeds two-dimensional OpenGL limits')
        self.glDispatchCompute(gx,gy,1);self.glMemoryBarrier(0x2000)
    def timer_start(self,label):
        q=UINT();self.glGenQueries(1,C.byref(q))
        self.timer_queries.append((q.value,str(label)))
        self.glBeginQuery(0x88BF,q.value)  # GL_TIME_ELAPSED, asynchronous until collect
    def timer_stop(self):self.glEndQuery(0x88BF)
    def collect_timers(self):
        totals={}
        for query,label in self.timer_queries:
            ns=C.c_uint64();self.glGetQueryObjectui64v(query,0x8866,C.byref(ns))
            row=totals.setdefault(label,{'calls':0,'gpu_s':0.})
            row['calls']+=1;row['gpu_s']+=ns.value*1e-9
        if totals and all(row['gpu_s']<=row['calls']*1.01e-9 for row in totals.values()):
            return {'timing_valid':False,'reason':'Driver returns dummy one-nanosecond timer results; do not interpret as GPU throughput.'}
        for row in totals.values():row['mean_ms']=1000.*row['gpu_s']/row['calls']
        return totals
    def close(self):
        if getattr(self,'context',None) is None:return
        self.context.make_current()
        for pr in self.programs:self.glDeleteProgram(pr)
        if self.timer_queries:
            ids=(UINT*len(self.timer_queries))(*[q for q,_ in self.timer_queries]);self.glDeleteQueries(len(ids),ids)
        if self.buffers:
            self.glDeleteBuffers(len(self.buffers),(UINT*len(self.buffers))(*self.buffers))
        self.context.close();self.context=None
