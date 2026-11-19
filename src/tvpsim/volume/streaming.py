"""Bounded prefetch of optical frames from disk during GPU integration."""
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
import numpy as np

class FrameStream:
    def __init__(self,light,indices,ahead=0):
        self.light=light;self.indices=indices;self.ahead=int(ahead)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='tvpsim-light') if ahead else None
        self.pending=OrderedDict();self.last_id=None;self.last_frame=None
        self.dark=None
    def _read(self,index):
        # Explicit bounded copy is intentional: a memmap view alone does not
        # fault pages into memory until the later synchronous graphics upload.
        return np.array(self.light.frame(index),dtype=np.float32,order='C',copy=True)
    def get(self,position):
        index=int(self.indices[position])
        if not self.pool:return self.light.frame(index)
        if index==self.last_id:return self.last_frame
        if index==-1:
            if self.dark is None:self.dark=np.zeros(self.light.shape_zyx,np.float32)
            self.last_id,self.last_frame=index,self.dark
            return self.dark
        future=self.pending.pop(index,None)
        data=(future if future is not None else self.pool.submit(self._read,index)).result()
        upcoming=[]
        for item in self.indices[position+1:]:
            key=int(item)
            if key!=index and key not in upcoming and key>=0:upcoming.append(key)
            if len(upcoming)>=self.ahead:break
        for key in list(self.pending):
            if key not in upcoming:
                self.pending.pop(key).cancel()
        for key in upcoming:
            if key not in self.pending:self.pending[key]=self.pool.submit(self._read,key)
        self.last_id,self.last_frame=index,data
        return data
    def close(self):
        if self.pool:self.pool.shutdown(wait=True,cancel_futures=True)
        self.pending.clear();self.last_frame=None;self.dark=None
