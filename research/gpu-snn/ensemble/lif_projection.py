# SPDX-License-Identifier: Apache-2.0
"""Fit a one-state LIF student using teacher states as regressors during training only."""
from pathlib import Path
import math
import numpy as np
import cupy as cp
from engine3 import F,N,NW
from cells import CellExpert,REFERENCE

moments=cp.RawKernel(Path(__file__).with_suffix(".cu").read_text(),"moments")

def to_lif(model,fit_x=None,*,batch=None,normalized=False):
    """Project a fixed expert to the original input and hard reset.
    fit_x may be a streamed sequence store. Never calibrate on validation
    or test data. Omission returns the plain weight-copy control.
    """
    if not isinstance(model,CellExpert):raise ValueError("expected a trained cell expert")
    p=model.p
    w,a,h,_,_=model.weights
    student=w.copy()
    res=dict(calibrated=fit_x is not None)
    if fit_x is not None:
        if batch is None:batch=p.gpu.wave
        if batch<=0 or len(fit_x.shape)!=3 or fit_x.shape[1:]!=(p.t,p.d):raise ValueError("calibration layout")
        records=fit_x.shape[0]
        if records<1:raise ValueError("missing calibration inputs")
        # Limit peak history, including repeated and mixed inputs, spikes
        # and all 5 FP64 sufficient statistics for each cell and replica.
        width=32*max(model.plan.banks,1)
        need=p.t*(4*N+N//8+4*(2*p.d+64+width))+5*8*N+(1 if p.end else p.t)*4*N
        free=cp.cuda.runtime.memGetInfo()[0]+cp.get_default_memory_pool().free_bytes()
        batch=min(batch,records,p.gpu.wave,free//need)
        if batch<1:raise MemoryError("one teacher replay does not fit")
        moments.compile()
        warp=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["warpSize"]
        maximum=moments.attributes["max_threads_per_block"]
        block=min(maximum,math.gcd(N,maximum))
        if block<warp:block=warp
        totals=cp.zeros((5,N),cp.float64)
        for i in range(0,records,batch):
            z=cp.asarray(fit_x[i:min(i+batch,records)],F)
            if not normalized:z=(z-p.mu)/p.sd
            x=cp.ascontiguousarray(cp.tanh(z@a[:-1]+a[-1]))
            y,ctx=p.gpu.forward(w,x,p.end,2,adapt=model.adapt,mix=model.mix,rule=model.plan.rule)
            q=ctx[1];b=len(z)
            partial=cp.empty((b,5,N),cp.float64)
            moments(((N+block-1)//block,b),(block,),
                 (q["v"],q["trace"],x,q["x"],w[NW:],np.int32(b),np.int32(p.t),np.int32(N),
                  np.int32(model.plan.banks),np.int32(model.plan.rule==2),partial))
            totals+=partial.sum(0)
            del z,x,y,ctx,q,partial
        sx,sy,xx,xy,yy=totals/(records*p.t)
        var=xx-sx*sx
        old=w[NW:NW+N].astype(cp.float16).astype(cp.float64)
        high=float(np.nextafter(np.float16(1),np.float16(0)))
        leak=cp.clip(cp.where(var>0,(xy-sx*sy)/cp.where(var>0,var,1.),old),0.,high)
        offset=sy-leak*sx
        # NW is the trained leak offset. Bias arrays are not contiguous
        # between the tensor groups and the CUDA cells.
        student[NW:NW+N]=leak.astype(F)
        student[3072:4608]+=offset[:1536].astype(F)
        student[5504:5952]+=offset[1536:].astype(F)
        def mse(a,b):return float((yy+xx*a*a+b*b-2*xy*a-2*sy*b+2*sx*a*b).mean())
        before=mse(old,0.)
        after=mse(leak,offset)
        realized=student[NW:NW+N].astype(cp.float16).astype(cp.float64)
        shift=cp.concatenate([(student[l:r].astype(cp.float16).astype(cp.float64)-
             w[l:r].astype(cp.float16).astype(cp.float64)) for l,r in ((3072,4608),(5504,5952))])
        if not bool(cp.all(cp.isfinite(student))) or after>before+np.finfo(float).eps*float(yy.max()+1):
            raise ArithmeticError("projection residual increased")
        res.update(fit=records,ticks=p.t,batch=batch,drive_mse=before,continuous_mse=after,
                   rounded_mse=mse(realized,shift),moved=int((realized!=old).sum()))
    weights=(student,a,h,None,None,cp.zeros((3,N),F),None)
    return CellExpert(p,weights,REFERENCE),res
