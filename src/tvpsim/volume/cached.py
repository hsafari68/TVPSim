"""Reuse exact thermal Thomas factors while a directional operator is unchanged."""
from ._gl import SSBO


class CachedThomas:
    def __init__(self,owner):
        self.owner=owner
        self.factors={}
        self.builds=0
        self.solves=0

    def apply(self,h,axis):
        o=self.owner;lines=len(o.line_ids[axis])
        if axis not in self.factors:
            self.factors[axis]={'buffer':o.gl.allocate((2*o.n+lines)*8),'step':None}
        record=self.factors[axis]
        if record['step']!=h:
            # Exact cache key. No timestep rounding or lagging of coefficients.
            o.gl.glBindBufferBase(SSBO,6,record['buffer'])
            o.gl.glBindBufferBase(SSBO,7,o.line_buffers[axis])
            o.dispatch(o.program('volume_heat_factor.comp'),(lines+63)//64,
                       axis=axis,stepSize=h,lineCount=lines)
            o.gl.glBindBufferBase(SSBO,6,o.work)
            record['step']=h;self.builds+=1
        o.gl.glBindBufferBase(SSBO,7,record['buffer'])
        o.dispatch(o.program('volume_cached_thomas.comp'),(lines+63)//64,
                   axis=axis,stepSize=h,lineCount=lines)
        self.solves+=1

    def release_except(self,axes):
        for axis in list(self.factors):
            if axis not in axes:
                self.owner.gl.release_buffer(self.factors.pop(axis)['buffer'])
