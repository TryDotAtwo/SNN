# SPDX-License-Identifier: Apache-2.0
"""Joint training of independent resident experts and the recurrent upper layer."""
import math
import cupy as cp
from cells import CellExpert
from engine3 import F,N

def project(model,ix,period,record,*,features=False):
    p=model.p
    w,a,h=model.params
    raw=p.x[ix]
    x=cp.tanh(raw@a[:-1]+a[-1])
    effective,args=model.train_args(w,x,p.y[ix],p.mask[ix])
    # Keep spike resolution for prefix credit even on terminal tasks.
    z,ctx=p.gpu.forward(effective,x,False,model.native if record else 0,**args)
    if p.end:
        # Counts are exactly representable in float32 under the uint16 contract.
        acc=cp.cumsum(z,axis=1,dtype=F)
        times=cp.minimum(cp.arange(period,p.t+period,period),p.t)-1
        z=acc[:,times,:]/F(math.sqrt(p.t))
    z=z-p.centre
    if features:return z
    score=(z@h[:-1]+h[-1])*p.ys+p.y0
    return score,(raw,x,z,ctx) if record else None

def send_credit(model,ix,period,gradient,mass,expected=None):
    p=model.p
    replay,(raw,x,z,ctx)=project(model,ix,period,True)
    if expected is not None and not cp.array_equal(replay,expected):
        raise ArithmeticError("gradient replay changed messages")
    dy=gradient*p.ys
    flat=dy.reshape(-1,p.k)
    dh=cp.vstack((z.reshape(-1,N).T@flat,flat.sum(0)))
    if p.end:
        # First take the adjoint of cumulative counts in k dimensions.
        # Each spike contributes to all following prefixes including its own.
        suffix=cp.cumsum(dy[:,::-1],axis=1)[:,::-1]
        dy=suffix[:,cp.arange(p.t)//period,:]/F(math.sqrt(p.t))
    signal=dy@model.params[2][:-1].T
    dg,dx=p.gpu.backward(ctx,signal)
    grad=(model.input_gradient(x,dx)*(1-x*x)).reshape(-1,32)
    da=cp.vstack((raw.reshape(-1,p.d).T@grad,grad.sum(0)))
    model.finish_step(ctx,dg,da,dh,mass)

class Joint:
    """Each distinct parameter set gets one optimizer update per batch.
    Repeated placements tie weights and sum their loss derivatives.
    This is the independent, zero-return training graph only.
    """
    def __init__(self,models,upper,period):
        self.models=list(models);self.upper=upper;self.period=period
        p=self.models[0].p
        if not 1<=period<=p.t or upper.p.t!=(math.ceil(p.t/period) if p.end else p.t):
            raise ValueError("time axis")
        if upper.p.d!=len(self.models)*p.k or upper.p.fit!=p.fit or upper.p.end!=p.end:
            raise ValueError("message axes")
        self.groups={};self.checked=False
        for i,m in enumerate(self.models):
            if (m.p.t,m.p.fit,m.p.k,m.p.end)!=(p.t,p.fit,p.k,p.end):
                raise ValueError("unaligned problem")
            self.groups.setdefault(m,[]).append(i)
        if hasattr(upper,"input_adjoint"):raise ValueError("upper adjoint already bound")

    def batch(self,ix,mode):
        if mode not in ("joint","local","frozen"):raise ValueError("training schedule")
        m=self.upper;p=m.p
        scores={a:project(a,ix,self.period,False)[0] for a in self.groups}
        msg=cp.concatenate([scores[a] for a in self.models],axis=2)
        x=(msg-p.mu)/p.sd
        if mode=="joint":
            def propagate(flat):
                # Called before the peer zeros first-tick recurrent credit
                # and before Adam modifies the input projection.
                credit=(flat@m.params[0][:-1].T)/p.sd
                self.credit=credit.reshape(len(ix),p.t,len(self.models),p.k)
            m.input_adjoint=propagate
        try:
            loss=m.step(ix,inputs=x)
        finally:
            if mode=="joint":del m.input_adjoint
        if mode=="joint":
            mass=p.mask[ix].sum()
            for a,positions in self.groups.items():
                g=self.credit[:,:,positions[0],:]
                if len(positions)>1:
                    g=cp.take(self.credit,cp.asarray(positions),axis=2).sum(2)
                send_credit(a,ix,self.period,g,mass,None if self.checked else scores[a])
            self.checked=True
            del self.credit
        elif mode=="local":
            for a in self.groups:a.step(ix)
        return loss

    def export(self):
        frozen={m:CellExpert(m.p,m.copy_weights(),m.plan) for m in self.groups}
        return [frozen[m] for m in self.models]
