# SPDX-License-Identifier: Apache-2.0
"""Readout evidence, return synapses, and conditional routing. No test labels in fitting."""
import math
import numpy as np
import cupy as cp
from scipy.optimize import minimize_scalar

F=cp.float32



_project=cp.RawKernel(r'''
extern "C" __global__ void project(const float* x,const float* p,float* y,int d){
    unsigned lane=threadIdx.x, row=blockIdx.x;
    float a=p[32*d+lane];
    for(int i=0;i<d;++i) a=fmaf(x[(size_t)row*d+i],p[32*i+lane],a);
    y[(size_t)row*32+lane]=tanhf(a);
}
''',"project")


def encode(x,p):
    x=cp.ascontiguousarray(x,dtype=F)
    n,t,d=x.shape
    out=cp.empty((n,t,32),dtype=F)
    _project((n*t,),(32,),(x,p,out,np.int32(d)))
    return out


def design(data,stop,seed):
    """Train-only input scale. Differential current bounded by the LIF threshold."""
    n,t,d=data.shape
    x=cp.asarray(data,dtype=F)
    a=x[:stop].reshape(-1,d)
    mu=a.mean(0,dtype=cp.float64).astype(F)
    sd=a.std(0,dtype=cp.float64).astype(F)
    if d<=32:
        proj=cp.eye(d,dtype=F)[:,cp.arange(32)%d]
    else:
        # Isotropic second moment for a shared dense projection.
        proj=cp.asarray(np.random.default_rng(seed).choice([-1.,1.],size=(d,32)),dtype=F)/math.sqrt(d)
    proj=proj/cp.where(sd>0,sd,F(1))[:,None]
    bias=-mu@proj
    affine=cp.ascontiguousarray(cp.vstack([proj,bias]),dtype=F)
    x=encode(x,affine)
    return x,affine


def quantize_time(t,terminal,limit=None):
    # Minimize max(publications, worst waiting ticks) with uniform slots.
    # Among ties use the shorter wait. For a per-step decision emit every tick.
    a=math.isqrt(t)
    period=min({max(1,a),min(t,a+1)},key=lambda p:(max(p,math.ceil(t/p)),p))
    if limit is not None: period=min(period,int(limit))
    return (period if terminal else 1),period


def views(w,width,t):
    # Log-uniform coverage of resolvable integration lengths [1,T].
    g=w//width
    return cp.repeat(1.-1./cp.exp(cp.linspace(0.,math.log(t),g,dtype=F)),width).astype(F)


def ridge(x,y):
    """Type-II evidence, common noise scale, flat intercept. Return raw weights."""
    n,d=x.shape
    if n<2: raise ValueError("need two fitted labels")
    mean=x.mean(0,dtype=cp.float64)
    target=y.mean(0,dtype=cp.float64)
    s=x.std(0,dtype=cp.float64)
    s=cp.where(s>0,s,1.)
    a=((x-mean)/s).astype(F)
    b=(y-target).astype(F)
    # Float32 dot products. The spectrum model cannot resolve directions
    # below single precision relative to its leading singular energy.
    gram=(a.T@a).astype(cp.float64)
    xy=(a.T@b).astype(cp.float64)
    eig,U=cp.linalg.eigh(gram)
    v=U.T@xy
    values=eig.get()
    scale=max(float(values[-1]),1.)
    keep=values>scale*np.finfo(np.float32).eps
    keep[:max(0,len(keep)-(n-1))]=False
    g=values[keep]
    base=float(cp.sum(b*b,dtype=cp.float64))
    if not len(g) or not base:
        W=cp.zeros((d,y.shape[1]),dtype=F)
        return cp.vstack([W,target.astype(F)]),None
    projection=(v*v).sum(1).get()[keep]/g
    # Residual is never allowed to be negative from Gram roundoff.
    residual=max(base-projection.sum(),base*np.finfo(np.float32).eps)
    dof=n-1
    def objective(z):
        lam=math.exp(z)
        return np.log1p(g/lam).sum()+dof*math.log(residual+(projection*(lam/(g+lam))).sum())
    low=math.log(scale*np.finfo(np.float32).eps)
    high=math.log(scale/np.finfo(np.float32).eps)
    z=minimize_scalar(objective,bounds=(low,high),method="bounded").x
    lam=math.exp(min((low,z,high),key=objective))
    inv=cp.where(cp.asarray(keep),1./(cp.maximum(eig,0)+lam),0.)
    W=(U@(inv[:,None]*v))/s[:,None]
    return cp.ascontiguousarray(cp.vstack([W,target-mean@W]),dtype=F),lam


def poly(x):
    return cp.concatenate((x,x*x,x*cp.roll(x,-1,axis=1)),axis=1)


def fold(x):
    n,d=x.shape
    if d%32: x=cp.pad(x,((0,0),(0,32-d%32)))
    return x.reshape(n,-1,32).sum(1)


def teacher(x,y,seed):
    """Train synapses from pooled spike counts to distributed class/response codes."""
    k=y.shape[1]
    code=cp.asarray(np.random.default_rng(seed).normal(size=(k,32)),dtype=F)
    wanted=(y-y.mean(0))@code
    pooled=fold(x)
    beta,lam=ridge(pooled,wanted)
    drive=pooled@beta[:-1]+beta[-1]
    # Unit LIF threshold. Match drive RMS to half a threshold and center
    # the training signal halfway between quiescent and immediate reset.
    rms=drive.std(0)
    beta*=cp.where(rms>0,.5/cp.maximum(rms,cp.finfo(F).tiny),0.)
    beta[-1]+=.5
    return beta,lam


def flags(z0,z1,y,width):
    """Exact selection on two isolated local trajectories and a joint surrogate."""
    n,w=z0.shape
    y=y-y.mean(0)
    def value(z):
        a=z.reshape(n,-1,width).sum(-1)
        a-=a.mean(0)
        dot=a.T@y
        var=(a*a).sum(0)
        # Reduction of multivariate SSE from the expert's best local affine fit.
        return (dot*dot).sum(1)/cp.where(var>0,var,1.)
    local=value(z1)>value(z0)
    # Use a common hidden input teacher at the midpoint. For an isolated
    # switch +/- Delta/2 both quadratic terms are identical. The residual
    # inner product gives the exact sign of that switch before refitting.
    a=fold((z0+z1)*.5)
    B,_=ridge(a,y)
    err=y-(a@B[:-1]+B[-1])
    grad=err@B[:-1].T
    delta=(z1-z0)*grad[:,cp.arange(w)%32]
    joint=delta.reshape(n,-1,width).sum((0,2))>0
    return cp.repeat(local,width),cp.repeat(joint,width)


def specialize(z,h,width):
    # Each expert selects the firing channel with the largest absolute
    # training covariance with its local count. Gates still vary at runtime.
    a=z.reshape(len(z),-1,width).sum(2)
    corr=(a-a.mean(0)).T@(h-h.mean(0))
    channel=cp.abs(corr).argmax(1).astype(cp.uint32)
    return cp.repeat(channel,width)


def local_models(x,y,width):
    n,w=x.shape
    g=w//width
    a=x.reshape(n,g,width).sum(-1)
    m=a.mean(0)
    b=a-m
    var=(b*b).sum(0)
    slope=(b.T@(y-y.mean(0)))/cp.where(var>0,var,1.)[:,None]
    offset=y.mean(0)-m[:,None]*slope
    # Exact SSE including the offset and data-dependent variance.
    risk=(y*y).sum()-n*(y.mean(0)**2).sum()-(var[:,None]*slope*slope).sum(1)
    best=int(cp.argmin(risk))
    repeated=cp.repeat(slope,width,axis=0)
    avg=cp.vstack([repeated/g,offset.mean(0)])
    vote=cp.vstack([repeated,offset])
    return avg,vote,best


def readouts(device,z,x,y,row,width,seed,classification,all_heads=True):
    # x and y consist solely of fitted rows. row() extracts the same rows
    # from a hidden sequence without exposing a test label.
    k=y.shape[-1]
    syn,lam=teacher(x,y,seed)
    h=device.head(z,syn)
    coef,h_lam=ridge(row(h),y)
    models={"spiking":dict(kind=3,k=k,syn=syn,coeff=coef,lam=h_lam,input_lambda=lam)}
    if not all_heads: return models
    coef,d_lam=ridge(x,y)
    models["linear"]=dict(kind=0,k=k,coeff=coef,lam=d_lam)
    mean_x=x@coef[:-1]+coef[-1]
    sd=mean_x.std(0)
    gain=cp.where(sd>0,1./cp.maximum(sd,cp.finfo(F).tiny),1.)
    models["output_if"]=dict(kind=2,k=k,coeff=coef,stats=cp.stack([mean_x.mean(0),gain]))
    nonlin,n_lam=ridge(poly(x),y)
    models["polynomial"]=dict(kind=1,k=k,coeff=nonlin,lam=n_lam)
    avg,vote,best=local_models(x,y,width)
    models["mean"]=dict(kind=0,k=k,coeff=avg)
    if classification:
        models["vote"]=dict(kind=4,k=k,coeff=vote,groups=x.shape[1]//width)
    z.local=(vote,width,best)
    return models


def diversity(x,y,local,classification):
    """Pair disagreement and optimal selection ceiling without E x E storage."""
    vote,width,best=local
    n,w=x.shape
    g=w//width
    k=y.shape[1]
    slope=vote[:w:width]
    offsets=vote[w:]
    # Materialize only as many simultaneous expert scores as fit alongside
    # the live inputs, scores, squared distances and decisions.
    free=cp.cuda.runtime.memGetInfo()[0]
    batch=max(1,min(n,free//(g*(4*k*3+4*4))))
    total=cp.zeros(9,cp.float64)
    count=cp.zeros(g,cp.float64)
    for start in range(0,n,batch):
        a=x[start:start+batch].reshape(-1,g,width).sum(-1)
        truth=y[start:start+batch]
        q=a[:,:,None]*slope[None]+offsets[None]
        loss=((q-truth[:,None,:])**2).mean(-1)
        mean=q.mean(1)
        total[0]+=loss.mean(1).sum()
        total[1]+=((mean-truth)**2).mean(-1).sum()
        total[2]+=loss.min(1).sum()
        total[3]+=loss[:,best].sum()
        count+=loss.sum(0)
        if classification:
            ok=q.argmax(2)==truth.argmax(1)[:,None]
            wrong=g-ok.sum(1)
            total[4]+=(wrong==g).sum()
            total[5]+=(wrong*(wrong-1)).sum()/max(g*(g-1),1)
            total[6]+=wrong.sum()/g
            total[7]+=(~ok[:,best]).sum()
            total[8]+=(wrong*(g-wrong)*2).sum()/max(g*(g-1),1)
    a,b,c,d,e,f,h,u,v=map(float,(total/n).get())
    out=dict(experts=g,mean_individual_mse=a,mean_pool_mse=b,diversity_mse=a-b,
             oracle_mse=c,train_selected_mse=d,expert_mse_sd=float(count.std()/n))
    if classification: out.update(all_wrong=e,pair_both_wrong=f if g>1 else None,
                                  error_rate=h,selected_error=u,
                                  pair_different_correctness=v if g>1 else None)
    return out
