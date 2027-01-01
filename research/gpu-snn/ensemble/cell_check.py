# SPDX-License-Identifier: Apache-2.0
"""Independent adjoint on recorded voltages, plus a real first projection."""
import numpy as np
import cupy as cp
from engine3 import F,N
from cells import CellModel,Plan
import oracle3

def check(p,base):
    g=p.gpu
    b=min(2,p.fit);t=min(p.t,p.segment+1)
    x=cp.ascontiguousarray(p.initial_projection(b)[:,:t])
    ref=base.forward(base.base,x,False,0)[0]
    err=cp.sin(cp.arange(b*t*N,dtype=F)).reshape(b,t,N)
    summary={}
    for law,banks,slope in [("pre",0,"fast"),("post",1,"box"),("softpre",4,"fast"),("pre",N//32,"box")]:
        plan=Plan(law,banks,slope,"factor")
        m=CellModel(p,plan)
        w=m.copy_weights()
        at_zero=g.forward(w[0],x,False,0,adapt=w[5],mix=w[6])[0]
        if not bool(cp.array_equal(ref,at_zero)):raise ArithmeticError("input identity")
        kin=(m.scale*(m.low+(m.high-m.low)*cp.arange(1,N+1,dtype=F)[None]/(N+1))).astype(F)
        mix=m.mix
        if mix is not None:
            mix=cp.roll(mix,1,axis=0)+cp.asarray(m.rng.standard_normal(mix.shape)/np.sqrt(32),F)
            m.mix=mix
        z,ctx=g.forward(g.base,x,False,2,adapt=kin,mix=mix,rule=plan.rule,box=slope=="box")
        dw,dx=g.backward(ctx,err)
        v=ctx[1]["v"].get();h=ctx[1]["trace"].get()
        rho,a,k=kin.get().astype(np.float16).astype(float)
        next_=(h.astype(float)*rho).astype(np.float16).astype(float)
        next_=(next_+k*z.get()).astype(np.float16).astype(float)
        membrane=v*(1-z.get()) if plan.rule==1 else v
        next_=(next_+a*membrane.astype(float)).astype(np.float16)
        if np.any(h[:,0]) or not np.array_equal(h[:,1:],next_[:,:-1]):raise ArithmeticError("adaptive history")
        refs=[oracle3.reference(g.base.get(),g.portal,v[j],err[j].get(),adapt=kin.get(),
                   trace=h[j],rule=plan.rule,box=slope=="box",banks=max(banks,1)) for j in range(b)]
        du=np.stack([r[1] for r in refs])
        pairs=[("w",dw,np.sum([r[0] for r in refs],axis=0)),
               ("current",ctx[1]["dadapt"].sum(0),np.sum([r[2] for r in refs],axis=0)),
               ("input",dx,du)]
        if mix is not None:
            reduced=m.input_gradient(x,dx)
            pairs.extend([("encoder",reduced,du.astype(float)@mix.get().T),
                          ("mix",m.dm,x.get().reshape(-1,32).astype(float).T@du.reshape(b*t,-1))])
        errors={}
        for name,value,want in pairs:
            delta=np.linalg.norm(value.get()-want)/max(np.linalg.norm(want),np.finfo("f").tiny)
            if not np.isfinite(delta) or delta>t*np.finfo(np.float16).eps:raise ArithmeticError((plan.name,name,delta))
            errors[name]=float(delta)
        summary[plan.name]=dict(relative_l2=errors,identity=True,trace=True,ticks=t)
    return summary
