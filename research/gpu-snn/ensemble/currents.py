# SPDX-License-Identifier: Apache-2.0
"""Optional trainable current in a terminal hybrid expert."""
import numpy as np
import cupy as cp
from engine3 import Engine,N,F
from train3 import adam
from contacts3 import ContactModel,Expert

# The timescale and coupling ranges follow the constrained SpArch control.
BOUNDS=np.array([[np.exp(-1/5),np.exp(-1/30),0.,0.],
                 [np.exp(-1/25),np.exp(-1/120),1.,2.]],np.float32)

class Current(ContactModel):
    def __init__(self,p,kind,mode,start=None):
        if kind not in ("direct","factor") or mode not in ("spike","both"):
            raise ValueError("full BPTT with direct or folded weights")
        super().__init__(p,kind,2,start=start)
        if not p.gpu.adaptive:raise ValueError("adaptive build")
        self.policy=mode
        scale=1.-p.gpu.profile["leak"]
        if not 0<scale<=1:raise ValueError("need a dissipative initial leak")
        self.scale=cp.asarray([1.,scale,scale],F)[:,None]
        self.coeff=cp.zeros((3,N),F)
        self.coeff[0]=cp.asarray(self.rng.uniform(BOUNDS[0,1],BOUNDS[1,1],N),F)
        if start is not None and hasattr(start,"adapt"):
            self.coeff[...]=start.adapt/self.scale
            if mode=="spike" and bool(cp.any(self.coeff[1])):raise ValueError("cannot discard membrane coupling")
        self.low,self.high=cp.asarray(BOUNDS[:,1:,None])
        self.active=cp.asarray([1.,float(mode=="both"),1.],F)[:,None]
        self.first=cp.zeros_like(self.coeff);self.second=cp.zeros_like(self.coeff)
    def copy_weights(self):return super().copy_weights()+(self.coeff*self.scale,)
    def forward_args(self,weights):
        return dict(adapt=weights[5])
    def train_args(self,w,x,y,m):
        effective,kw=super().train_args(w,x,y,m)
        return effective,dict(kw,adapt=self.coeff*self.scale)
    def extra_update(self,ctx,dg,mass,c1,c2):
        super().extra_update(ctx,dg,mass,c1,c2)
        g=ctx[1]["dadapt"].sum(0)*self.scale
        adam(g,mass,c1,c2,self.active,self.coeff,self.first,self.second)
        cp.clip(self.coeff,self.low,self.high,out=self.coeff)

class Fitted(Expert):
    def __init__(self,p,w,name):
        super().__init__(p,w[:5],name)
        self.adapt=w[5]
        if not p.gpu.adaptive or not p.end or any(x is not None for x in w[3:5]):
            raise ValueError("adaptive terminal expert with direct contacts required")
        if self.adapt.shape!=(3,N) or self.adapt.dtype!=F or not self.adapt.flags.c_contiguous:
            raise ValueError("kinetic layout")
    def forward_args(self,weights):return dict(adapt=self.adapt)

