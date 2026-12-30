# SPDX-License-Identifier: Apache-2.0
"""Logical graphs are uniform rings of warp tiles. Width changes the graph."""
from pathlib import Path
import numpy as np


def reference(x, params, width):
    weights, drive, threshold, decay, gains = params
    w = len(weights)
    n, t, channels = x.shape
    assert width > 0 and w % width == 0
    # Native A fragments: row g or g+8 and columns 2j+{0,1} (+8).
    a = weights.reshape(w,8,4,2,2,2).transpose(0,4,1,3,2,5).reshape(w,16,16).astype('f')
    drive, threshold, decay = [p.reshape(w,32,4) for p in params[1:4]]
    index = np.arange(w*128).reshape(w,32,4) % channels
    v = u = tensor = scalar = np.zeros((n,w,32,4),'f')
    back, local, edge = gains
    result = np.empty((n,t,w,8,32),np.uint8)
    for k in range(t):
        b = tensor.reshape(n,w,8,4,2,2).transpose(0,1,4,3,5,2).reshape(n,w,16,8)
        z = (a @ b).reshape(n,w,2,8,4,2).transpose(0,1,3,4,2,5).reshape(n,w,32,4)
        peer = np.roll(tensor.reshape(n,w//width,width,32,4),1,axis=2)
        peer = np.roll(peer,-1,axis=3).reshape(tensor.shape)
        u = decay*u + local*tensor + edge*peer
        v = decay*v + z + back*scalar + drive*x[:,k,index]
        scalar = (u>=threshold).astype('f')
        tensor = (v>=threshold).astype('f')
        u[scalar!=0] = 0
        v[tensor!=0] = 0
        result[:,k] = np.concatenate((tensor,scalar),axis=-1).swapaxes(-1,-2)
    return np.packbits(result,axis=-1,bitorder='little').view(np.uint32)[...,0]


class Liquid:
    def __init__(self, params):
        self.w = len(params[0])
        self.params = tuple(np.ascontiguousarray(p, np.float16 if i==0 else np.float32)
                            for i,p in enumerate(params))
        if [p.size for p in self.params] != [256*self.w]+[128*self.w]*3+[3] or not self.w:
            raise ValueError('invalid fragment sizes')
        self.kernel = None
        self.info = {}
        try:
            import cupy as cp
            self.cp = cp
            device = cp.cuda.Device()
            if int(device.compute_capability) < 80:
                self.info['fallback']='mma shape requires compute capability >=8.0'
                return
            source = Path(__file__).with_name('liquid.cu').read_text()
            kernel = cp.RawKernel(source,'liquid',options=('--fmad=false',))
            kernel.compile()
            self.gpu = tuple(cp.asarray(p) for p in self.params)
            self.info.update(kernel.attributes)
            self.kernel = kernel
        except Exception as error:
            self.info['fallback']=type(error).__name__+': '+str(error)[:500]

    def blocks_per_sm(self,width):
        if width<1 or self.w%width or self.kernel is None:
            return 0
        if width*32 > self.kernel.max_threads_per_block:
            return 0
        from cupy_backends.cuda.api import driver
        return driver.occupancyMaxActiveBlocksPerMultiprocessor(
            self.kernel.kernel.ptr,32*width,128*width)

    def run(self,x,width):
        x=np.ascontiguousarray(x,dtype='f')
        n,t,c=x.shape
        if min(n,t,c,width)<1 or self.w%width:
            raise ValueError('invalid shape or graph')
        if not self.blocks_per_sm(width):
            return reference(x,self.params,width)
        cp=self.cp
        buf=cp.empty((n,t,self.w,8),dtype=cp.uint32)
        self.kernel((n*(self.w//width),),(32*width,),
                    (cp.asarray(x),*self.gpu,buf,*map(np.int32,(t,self.w,c,c))),
                    shared_mem=128*width)
        return buf.get()
