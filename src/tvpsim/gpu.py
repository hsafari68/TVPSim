"""OpenGL 4.3 double-precision solver for the illuminated slab."""
from importlib.resources import files
import ctypes as ct
from ctypes.util import find_library
import os
import time
import numpy as np

_GLFW_USERS = 0


class _GLFWContext:
    def __init__(self):
        global _GLFW_USERS
        import glfw
        self.glfw = glfw
        if not glfw.init():
            raise RuntimeError("GLFW cannot initialize. Check the graphics driver and desktop display; use backend='cpu' explicitly if needed.")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        self.window = glfw.create_window(16, 16, "TVPSim FTIR", None, None)
        if not self.window:
            if _GLFW_USERS == 0:
                glfw.terminate()
            raise RuntimeError("OpenGL 4.3 context creation failed. Update GPU drivers; macOS OpenGL does not support this compute backend.")
        _GLFW_USERS += 1
        self.make_current()

    def make_current(self):
        self.glfw.make_context_current(self.window)

    def close(self):
        global _GLFW_USERS
        self.glfw.destroy_window(self.window)
        _GLFW_USERS -= 1
        if _GLFW_USERS == 0:
            self.glfw.terminate()


class _EGLContext:
    """Surfaceless Linux OpenGL context."""
    def __init__(self):
        library = find_library("EGL")
        if library is None:
            raise RuntimeError("libEGL unavailable; gpu_context='egl' requires Linux EGL")
        E = self.lib = ct.CDLL(library)
        E.eglGetProcAddress.argtypes = [ct.c_char_p]
        E.eglGetProcAddress.restype = ct.c_void_p
        address = E.eglGetProcAddress(b"eglGetPlatformDisplayEXT")
        if not address:
            raise RuntimeError("Surfaceless EGL display extension unavailable")
        get_display = ct.CFUNCTYPE(ct.c_void_p, ct.c_uint, ct.c_void_p, ct.POINTER(ct.c_int))(address)
        self.display = get_display(0x31DD, None, None)
        E.eglInitialize.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]
        E.eglInitialize.restype = ct.c_uint
        major, minor = ct.c_int(), ct.c_int()
        if not E.eglInitialize(self.display, ct.byref(major), ct.byref(minor)):
            raise RuntimeError("EGL initialization failed")
        E.eglBindAPI.argtypes = [ct.c_uint]
        E.eglBindAPI.restype = ct.c_uint
        if not E.eglBindAPI(0x30A2):
            raise RuntimeError("EGL OpenGL API unavailable")
        attrs = (ct.c_int*7)(0x3040, 0x0008, 0x3033, 1, 0x3024, 8, 0x3038)
        E.eglChooseConfig.argtypes = [ct.c_void_p, ct.POINTER(ct.c_int), ct.POINTER(ct.c_void_p), ct.c_int, ct.POINTER(ct.c_int)]
        E.eglChooseConfig.restype = ct.c_uint
        config, count = ct.c_void_p(), ct.c_int()
        if not E.eglChooseConfig(self.display, attrs, ct.byref(config), 1, ct.byref(count)) or not count.value:
            raise RuntimeError("EGL configuration unavailable")
        E.eglCreateContext.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_int)]
        E.eglCreateContext.restype = ct.c_void_p
        self.context = E.eglCreateContext(self.display, config, None, (ct.c_int*1)(0x3038))
        if not self.context:
            raise RuntimeError("EGL context creation failed")
        E.eglMakeCurrent.argtypes = [ct.c_void_p]*4
        E.eglMakeCurrent.restype = ct.c_uint
        self.make_current()

    def make_current(self):
        if not self.lib.eglMakeCurrent(self.display, None, None, self.context):
            raise RuntimeError("Cannot make EGL context current")

    def close(self):
        E = self.lib
        E.eglMakeCurrent(self.display, None, None, None)
        E.eglDestroyContext.argtypes = [ct.c_void_p, ct.c_void_p]
        E.eglDestroyContext(self.display, self.context)
        # Do not terminate a display shared by another live model.


class GPUKernel:
    """Persistent context with one independent slab per workgroup.

    A fit reuses compiled programs and allocated buffers. run_batch executes
    different material candidates in parallel, including finite differences.
    """
    def __init__(self, context="glfw", kernel="auto", steps_per_dispatch=128, profile=False):
        self.algorithm = "compatible" if kernel == "auto" else kernel
        self.steps_per_dispatch = int(steps_per_dispatch)
        self.profile = profile
        self.timer_query = None
        if context == "egl":
            if "OpenGL.GL" in __import__("sys").modules and os.environ.get("PYOPENGL_PLATFORM") != "egl":
                raise RuntimeError("Restart Python and set PYOPENGL_PLATFORM=egl before importing OpenGL")
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
            self.context = _EGLContext()
        elif context == "glfw":
            self.context = _GLFWContext()
        else:
            raise ValueError("gpu_context must be glfw or egl")
        self.buffers, self.programs, self.buffer_sizes = [], {}, [0]*4
        try:
            from OpenGL import GL
            self.GL = GL
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            version = GL.glGetString(GL.GL_VERSION).decode()
            self.shared_limit = int(GL.glGetIntegerv(GL.GL_MAX_COMPUTE_SHARED_MEMORY_SIZE))
            self.lane_limit = int(GL.glGetIntegerv(GL.GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS))
            self.info = {"engine": "OpenGL FP64 compute", "renderer": renderer, "GL_version": version,
                         "context": context, "algorithm": "Coherent buffer state; conservative Thomas transport; parallel cell reactions; batched independent slabs",
                         "transcendentals": "Range-reduced FP64 exponential"}
            self.buffers = [int(x) for x in np.atleast_1d(GL.glGenBuffers(4))]
        except Exception:
            self.close()
            raise

    def prepare(self, n):
        self.context.make_current()
        capacity = max(64, 1 << (int(n)-1).bit_length()) if self.algorithm == "parallel" else 128
        if capacity > self.lane_limit:
            raise ValueError("The GPU does not support the required workgroup size")
        if self.algorithm == "parallel" and 80*capacity+32 > self.shared_limit:
            raise ValueError("Parallel GPU transport exceeds this device's shared-memory limit")
        key = (self.algorithm, capacity)
        if key not in self.programs:
            GL = self.GL
            filename = "ftir_1d.comp" if self.algorithm == "parallel" else "ftir_1d_compatible.comp"
            source = files("tvpsim").joinpath("shaders/"+filename).read_text()
            source = source.replace("#define CELL_CAPACITY 64", f"#define CELL_CAPACITY {capacity}")
            shader = GL.glCreateShader(GL.GL_COMPUTE_SHADER)
            GL.glShaderSource(shader, source)
            GL.glCompileShader(shader)
            if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
                message = GL.glGetShaderInfoLog(shader).decode()
                GL.glDeleteShader(shader)
                raise RuntimeError(f"FTIR GPU shader compilation failed ({self.info['renderer']}; "
                                   f"OpenGL {self.info['GL_version']}; {n} cells):\n{message}")
            program = GL.glCreateProgram()
            GL.glAttachShader(program, shader)
            GL.glLinkProgram(program)
            GL.glDeleteShader(shader)
            if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
                message = GL.glGetProgramInfoLog(program).decode()
                GL.glDeleteProgram(program)
                raise RuntimeError(f"FTIR GPU shader linking failed ({self.info['renderer']}; "
                                   f"OpenGL {self.info['GL_version']}; {n} cells):\n{message}")
            uniforms = {name: GL.glGetUniformLocation(program, name) for name in
                        ("nz", "ns", "nt", "candidateCount", "firstStep", "lastStep", "maxIterations", "tolerance")}
            self.programs[key] = (program, uniforms)
        self.info["gpu_kernel"] = self.algorithm
        self.info["algorithm"] = ("Fused oxygen/thermal scalar cyclic reduction; coherent buffer species; batched independent slabs"
                                  if self.algorithm == "parallel" else "Conservative Thomas transport; coherent buffers; batched independent slabs")
        return self.programs[key]

    def run_batch(self, materials, experiments, ends, levels, output_steps, tol, iterations):
        started = time.perf_counter()
        self.context.make_current()
        GL = self.GL
        materials = np.atleast_2d(materials)
        experiments = np.atleast_2d(experiments)
        count, n, ns, nt = len(materials), int(experiments[0, 0]), len(ends), len(output_steps)
        if len(experiments) != count or np.any(experiments[:, 0] != n):
            raise ValueError("GPU candidates must use the same spatial and temporal grid")
        program, uniforms = self.prepare(n)
        inputs = np.ascontiguousarray(np.r_[np.c_[materials, experiments].ravel(), ends, levels,
                                            output_steps.astype(float)], dtype=np.float64)
        sizes = [inputs.nbytes, count*n*5*8, count*(12*n+12)*8, count*nt*n*5*8]
        for binding, (buffer, size) in enumerate(zip(self.buffers, sizes)):
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, buffer)
            if self.buffer_sizes[binding] < size:
                GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, size, None, GL.GL_DYNAMIC_COPY)
                self.buffer_sizes[binding] = size
            if binding == 0:
                GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, inputs.nbytes, inputs)
            GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, binding, buffer)
        GL.glUseProgram(program)
        for name, value in (("nz", n), ("ns", ns), ("nt", nt), ("candidateCount", count), ("maxIterations", iterations)):
            GL.glUniform1i(uniforms[name], value)
        GL.glUniform1d(uniforms["tolerance"], tol)
        upload_finished = time.perf_counter()
        if self.profile:
            if self.timer_query is None:
                self.timer_query = int(np.atleast_1d(GL.glGenQueries(1))[0])
            GL.glBeginQuery(GL.GL_TIME_ELAPSED, self.timer_query)
        # Bound kernel duration for Windows display-driver responsiveness.
        for start in range(0, max(ns, 1), self.steps_per_dispatch):
            GL.glUniform1i(uniforms["firstStep"], start)
            GL.glUniform1i(uniforms["lastStep"], min(start+self.steps_per_dispatch, ns))
            GL.glDispatchCompute(count, 1, 1)
            GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT | GL.GL_BUFFER_UPDATE_BARRIER_BIT)
        if self.profile:
            GL.glEndQuery(GL.GL_TIME_ELAPSED)
        submitted = time.perf_counter()
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self.buffers[2])
        # Read the convergence information at the end of the work buffer.
        status_offset = count*n*12*8
        status_bytes = count*12*8
        status = np.frombuffer(GL.glGetBufferSubData(GL.GL_SHADER_STORAGE_BUFFER,
                              status_offset, status_bytes), dtype=np.float64).reshape(count, 12)
        self.last_status = status.copy()
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self.buffers[3])
        fields = np.frombuffer(GL.glGetBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, sizes[3]),
                               dtype=np.float64).copy().reshape(count, nt, n, 5)
        finished = time.perf_counter()
        if self.profile:
            # PyOpenGL's NumPy wrapper lacks the uint64 mapping on some installs.
            from OpenGL.raw.GL.VERSION.GL_3_3 import glGetQueryObjectui64v
            nanoseconds = ct.c_uint64()
            glGetQueryObjectui64v(self.timer_query, GL.GL_QUERY_RESULT, ct.byref(nanoseconds))
            # Software renderers may return a one-nanosecond placeholder.
            resolved = nanoseconds.value > 1
            self.info.update(last_gpu_dispatch_interval_s=nanoseconds.value*1e-9 if resolved else None,
                             gpu_timer_status="available" if resolved else "unavailable")
        self.info.update(last_batch_wall_s=finished-started, last_batch_candidates=count,
                         last_upload_wall_s=upload_finished-started,
                         last_submit_wall_s=submitted-upload_finished,
                         last_wait_and_read_wall_s=finished-submitted,
                         last_dispatch_count=(max(ns,1)+self.steps_per_dispatch-1)//self.steps_per_dispatch)
        return fields, status[:, 0].astype(int), status[:, 2].copy()

    def failure_description(self, index=0):
        """Actual local residuals retained when a GPU reaction is rejected."""
        row = self.last_status[index]
        return (f"GPU {self.info['renderer']}; cell {int(row[3])}; "
                f"M/R/O2 residuals={row[4]:.3g}/{row[5]:.3g}/{row[6]:.3g}; "
                f"tolerance={row[8]:.3g}; dt={row[9]:.3g} s; iterations={int(row[10])}")

    def run(self, p, e, ends, levels, output_steps, tol, iterations):
        fields, status, worst = self.run_batch(p, e, ends, levels, output_steps, tol, iterations)
        return fields[0], int(status[0]), float(worst[0])

    def close(self):
        if getattr(self, "GL", None) is not None:
            self.context.make_current()
            if self.timer_query is not None:
                self.GL.glDeleteQueries(1, [self.timer_query])
                self.timer_query = None
            if self.buffers:
                self.GL.glDeleteBuffers(len(self.buffers), self.buffers)
                self.buffers = []
            for program, _ in self.programs.values():
                self.GL.glDeleteProgram(program)
            self.programs = {}
        if getattr(self, "context", None) is not None:
            self.context.close()
            self.context = None
