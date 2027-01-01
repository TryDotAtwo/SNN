# SPDX-License-Identifier: Apache-2.0
"""Capture I/O with an existing one-warp service. Synchronous host contract."""
import numpy as np
import cupy as cp
import choice

def pinned(a):
    return np.frombuffer(cp.cuda.alloc_pinned_memory(a.nbytes),dtype=a.dtype,count=a.size).reshape(a.shape)

class HostReplay:
    """Same shapes, detached CPU output. One caller at a time as in Bound."""
    def __init__(self,b,action):
        if action not in ("outputs","both") or b.graph is None:raise ValueError("capture")
        self.bound=b;self.kernel=b.kernel;self.kind=b.kind
        self.host=pinned(b.out);self.input=pinned(b.raw) if action=="both" else None
        self.host_bytes=self.host.nbytes+(self.input.nbytes if self.input is not None else 0)
        self.reserved_bytes=memoryview(self.host.base.base).nbytes+(memoryview(self.input.base.base).nbytes if self.input is not None else 0)
        self.path="resident";self.action=action
        self.stream=s=cp.cuda.Stream(non_blocking=True)
        rt=cp.cuda.runtime
        cp.cuda.get_current_stream().synchronize()
        with s:
            s.begin_capture()
            try:
                if self.input is not None:
                    rt.memcpyAsync(b.raw.data.ptr,self.input.ctypes.data,b.raw.nbytes,rt.memcpyHostToDevice,s.ptr)
                b.pipeline()
                rt.memcpyAsync(self.host.ctypes.data,b.out.data.ptr,b.out.nbytes,rt.memcpyDeviceToHost,s.ptr)
            finally:self.graph=s.end_capture()
    def predict(self,x):
        if isinstance(x,cp.ndarray):return self.bound.predict(x)
        if self.bound.world:x=x[:,:1]
        if x.shape!=self.bound.raw.shape:raise ValueError("input layout")
        if self.input is not None:np.copyto(self.input,x,casting="unsafe")
        else:
            a=np.ascontiguousarray(x,dtype=np.float32)
            self.bound.raw.set(a,stream=self.stream)
        self.graph.launch(self.stream)
        self.stream.synchronize()
        return self.host.copy()

def prepare(bound,*,remaining,history=(),action=None):
    """Re-use a ready binding. With no matched cost data keep ordinary replay."""
    if remaining<1:raise ValueError("positive horizon")
    if action is None:
        select=choice.schedule(history,["original","outputs","both"],remaining) if history else dict(action="original")
        action=select["action"]
    else:select=dict(action=action,explicit=True)
    if action not in ("original","outputs","both"):raise ValueError("host I/O plan")
    if action=="original" or getattr(bound,"path",None)=="generic":
        select["used"]="original";return bound,select
    try:
        out=HostReplay(bound,action)
        select.update(used=action,host_bytes=out.host_bytes,reserved_bytes=out.reserved_bytes)
        return out,select
    except (RuntimeError,ValueError,NotImplementedError,AttributeError,MemoryError) as exc:
        select.update(used="original",failure=type(exc).__name__)
        return bound,select
