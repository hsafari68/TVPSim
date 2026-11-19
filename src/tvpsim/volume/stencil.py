"""Local inverses for directional backward Euler transport.

A bound on oxygen diffusivity sets the Jacobi iteration count. Heat transport
uses an even-reflected geometric convolution on no-flux segments. Both use a
double-precision residual test before accepting a step.
"""
from dataclasses import dataclass
import math
import numpy as np
from ._gl import SSBO


@dataclass(frozen=True)
class StencilPlan:
    eligible: bool
    oxygen_iterations: int = 0
    heat_radius: int = 0
    heat_ratio: float = 0.
    heat_weight0: float = 1.
    heat_tail: float = 0.
    oxygen_courant_bound: float = 0.
    heat_courant: float = 0.
    reason: str = ''


def plan_stencil(h, dx, max_D, alpha, thermal, bc, axis, length, tolerance):
    """Conservative cost/validity gate; rejection chooses an exact line solver.

    Az >= 0 and the normalized free-volume law imply D <= D0 exp(Az/f0).
    Jacobi's infinity-norm contraction is bounded by 2q/(1+2q), including
    nonnegative fixed/Robin face conductances. The final residual is checked
    separately; these estimates never substitute for that acceptance test.
    """
    q = h * max_D / (dx*dx)
    qt = h * alpha / (dx*dx) if thermal == 0 else 0.
    if not np.isfinite([q, qt]).all() or min(q, qt) < 0:
        return StencilPlan(False, reason='nonfinite Courant bound')
    n = 0
    if q > 0:
        gamma = (2.*q)/(1.+2.*q)
        if gamma >= 1.:
            return StencilPlan(False, reason='oxygen contraction too weak')
        n = max(1, math.ceil(math.log(tolerance/(64.*(1.+4.*q))) / math.log(gamma)))
        if n > 8:
            return StencilPlan(False, reason='oxygen would need more than 8 local iterations')
    ratio, weight0, radius, tail = 0., 1., 0, 0.
    if thermal == 0:
        if length > 65535:
            return StencilPlan(False, reason='segment index exceeds 16-bit capacity')
        if np.any(bc[1, [2*axis, 2*axis+1, 6], 0] != 0):
            return StencilPlan(False, reason='thermal faces are not all no-flux')
        if qt > 0 and length > 1:
            root = math.sqrt(1.+4.*qt)
            ratio = (2.*qt)/(1.+2.*qt+root)
            weight0 = 1./root
            target = tolerance/(64.*(1.+4.*qt))
            # tau_R = 2*w0*r**(R+1)/(1-r); discarded pair weight.
            radius = max(0, math.ceil(math.log(target*(1.-ratio)/(2.*weight0))/math.log(ratio))-1)
            if radius > 64:
                return StencilPlan(False, reason='heat inverse would need a radius above 64 cells')
            tail = 2.*weight0*ratio**(radius+1)/(1.-ratio)
    return StencilPlan(True, n, radius, ratio, weight0, tail, q, qt)


class StencilTransport:
    """GPU-resident segment geometry and parameter-only thermal kernel cache."""
    def __init__(self, owner):
        self.owner = owner
        self.segments = {}
        self.history = {}
        self.calls = 0
        self.fallback_calls = 0
        self.plan_cache = {}
        self.weight_cache = {}

    def plan(self, h, axis):
        o = self.owner
        key=(float(h),axis)
        if key not in self.plan_cache:
            if len(self.plan_cache)>256:self.plan_cache.clear()
            self.plan_cache[key]=plan_stencil(h,o.grid.spacing_zyx_m[axis],o.max_D_bound,
                o.alpha,o.thermal,o.bc,axis,o.grid.shape_zyx[axis],o.config.gpu_linear_tolerance)
        return self.plan_cache[key]

    def ensure_segments(self, axis):
        o = self.owner
        if axis not in self.segments:
            buf = o.gl.allocate(o.n*4)
            self.segments[axis] = buf
            o.gl.glBindBufferBase(SSBO, 6, buf)
            lines = o.n // o.grid.shape_zyx[axis]
            o.dispatch(o.program('volume_segments.comp'), (lines+127)//128,
                       axis=axis, lineCount=lines)
            o.gl.glBindBufferBase(SSBO, 6, o.work)
        return self.segments[axis]

    def apply(self, h, axis, plan):
        o = self.owner
        self.calls += 1
        self.history['zyx'[axis]] = {
            'oxygen_iterations': plan.oxygen_iterations,
            'oxygen_courant_upper_bound': plan.oxygen_courant_bound,
            'heat_radius': plan.heat_radius,
            'heat_courant': plan.heat_courant,
            'heat_inverse_discarded_weight_bound': plan.heat_tail,
            'operator': 'directional backward Euler',
            'acceptance': 'FP64 residual of original directional system',
        }
        if plan.oxygen_iterations:
            iterations = plan.oxygen_iterations
            halo = iterations+1  # extra layer makes neighbor residuals exact too
            length=o.grid.shape_zyx[axis]
            needed=1<<(length+2*halo-1).bit_length()
            batch, slots = (1,min(128,max(32,needed))) if axis==2 else (8,min(32,max(16,needed)))
            core = slots-2*halo
            lines = o.n // o.grid.shape_zyx[axis]
            tiles = (o.grid.shape_zyx[axis]+core-1)//core
            definitions = (('JACOBI_STEPS', iterations), ('HALO', halo),
                           ('BATCH', batch), ('SLOTS', slots), ('LOCAL_SIZE', batch*slots))
            pr = o.program('volume_oxygen_local.comp', defines=definitions)
            o.dispatch(pr, ((lines+batch-1)//batch)*tiles,
                       axis=axis, stepSize=h, tilesPerLine=tiles,
                       linearTolerance=o.config.gpu_linear_tolerance)
            o.gl.copy_range(o.work, o.state, o.n*8, 0, 2*o.n*8)
        if o.thermal == 0 and plan.heat_radius:
            o.gl.glBindBufferBase(SSBO, 7, self.ensure_segments(axis))
            key=(plan.heat_ratio,plan.heat_weight0,plan.heat_radius)
            if key not in self.weight_cache:
                if len(self.weight_cache)>256:self.weight_cache.clear()
                self.weight_cache[key]=plan.heat_weight0*np.power(plan.heat_ratio,np.arange(1,plan.heat_radius+1))
            program=o.program('volume_heat_green.comp')
            o.gl.uniform_doubles(program,'heatWeights',self.weight_cache[key])
            o.dispatch(program, (o.n+127)//128,axis=axis,heatRadius=plan.heat_radius)
            # Distinct dispatch: no in-place neighbor-read/write race.
            o.dispatch(o.program('volume_heat_residual.comp'), (o.n+127)//128,
                       axis=axis, stepSize=h,
                       linearTolerance=o.config.gpu_linear_tolerance)
            o.gl.copy_range(o.work, o.state, o.n*8, 0, 4*o.n*8)
