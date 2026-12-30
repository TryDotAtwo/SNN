# SPDX-License-Identifier: Apache-2.0
"""Batched competition on independent trajectories, before graph coupling."""
from time import perf_counter
import math
import cupy as cp
import numpy as np
from device import wait
from learn import ridge
F=cp.float32


def express(dev,genome):
    """Four genes per CUDA group. Unit spikes remain unit inputs to MMA."""
    dna=genome.reshape(-1,dev.groups,4)
    w=len(dna)
    weights=dev.weights[:w].copy()
    a=weights[:,-dev.groups*32:].reshape(w,dev.groups,32)
    a*=cp.where(dna[:,:,0]>0,-1.,1.).astype(F)[:,:,None]*cp.exp2(dna[:,:,1,None])
    # Keep the model in the exponent bin on either side of the original
    # time constant, threshold and |return|. No dataset-dependent bounds.
    leak=cp.power(F(dev.decay),cp.exp2(-dna[:,:,2]))
    threshold=cp.exp2(dna[:,:,3])
    pair=cp.stack((leak.reshape(w,-1,2),threshold.reshape(w,-1,2)),axis=2)
    packed=cp.ascontiguousarray(pair,dtype=cp.float16).view(cp.float32).reshape(w,-1)
    return dict(weights=weights,filters=packed)


def child(genomes,donors,mutation):
    cross,flip,step=mutation
    base=genomes if donors is None else cp.where(cross,genomes[donors],genomes)
    a=base.copy()
    a[:,:,:,0]=cp.where(flip,1-a[:,:,:,0],a[:,:,:,0])
    a[:,:,:,1:]=cp.clip(a[:,:,:,1:]+step,-1,1)
    return a


def local_value(a,y0):
    u=a-a.mean(0)
    var=(u*u).sum(0)
    return ((u.T@y0)**2).sum(1)/cp.where(var>0,var,1)


def contributions(a,b,y):
    """Individual replacement gains, with all other members and decoder fixed.

    If r=y-f(a), replacing e adds d_e W_e. The reduction in squared error
    is 2<r,d_e W_e>-||d_e W_e||^2. Removal sets the input to its train mean.
    Simultaneous swaps need not be additive. Report their realized net effect.
    """
    weights,_=ridge(a,y)
    B=weights[:-1]
    residual=y-a@B-weights[-1]
    norm=(B*B).sum(1)
    d=b-a
    gain=2*((d.T@residual)*B).sum(1)-(d*d).sum(0)*norm
    q=a-a.mean(0)
    value=2*((q.T@residual)*B).sum(1)+(q*q).sum(0)*norm
    accepted=gain>0
    after=residual-(d*accepted[None])@B
    total=((residual**2).sum()-(after**2).sum())
    return accepted,value,dict(sum_individual_gain=float(cp.maximum(gain,0).sum()),
                                simultaneous_gain=float(total))


def population(study,base,recipe,policies=("local","marginal","evolution")):
    """One shared initial child, then three equally long selection policies.

    Binary recombination can combine at most 2**d founder lineages in d
    steps. Give it the minimum depth covering the CUDA groups of one warp,
    plus one common founding mutation. This is a finite comparison budget,
    not a convergence claim. All scores use fitting rows only.
    """
    width,w=recipe["width"],recipe["w"]
    g,k=w//width,study.dev.groups
    rng=np.random.default_rng(study.seed)
    dims=(g,width,k)
    y=study.Y
    target=y-y.mean(0)
    depth=(k-1).bit_length()+1
    tags=tuple(policies)
    if not tags or set(tags)-{"local","marginal","evolution"}:
        raise ValueError("unknown replacement policy")
    parents=cp.zeros(dims+(4,),F)
    observed=study.fitrows(base["message"]).reshape(len(y),g,width).sum(2)
    previous={tag:(parents,observed,None) for tag in tags}
    summary={tag:[] for tag in tags}
    start=perf_counter()
    for generation in range(depth):
        # One expected polarity change per warp. RMS step one exponent unit
        # in each real gene family jointly over the k groups of the warp.
        mutation=(cp.asarray(rng.integers(0,2,dims+(1,),dtype=np.uint8),dtype=cp.bool_),
                  cp.asarray(rng.integers(0,k,dims)==0),
                  cp.asarray(rng.standard_normal(dims+(3,),dtype=np.float32))/math.sqrt(k))
        nxt={}
        shared={}
        for tag,(par,a,scores) in previous.items():
            donors=None
            if tag=="evolution" and scores is not None and g>1:
                self_id=cp.arange(g)
                # A cyclic derangement lets every parent enter the same
                # number of tournaments, without a fixed order of opponents.
                other=cp.asarray((np.arange(g)+rng.integers(1,g))%g)
                donors=cp.where(scores[other]>scores,other,self_id)
            key=(id(par),donors is None)
            before=perf_counter()
            if key not in shared:
                proposal=child(par,donors,mutation)
                attempt=study.dev.job(study.x[:study.fit],**dict(recipe,**express(study.dev,proposal)))
                study.dev.run(attempt)
                b=study.fitrows(attempt["message"]).reshape(len(y),g,width).sum(2)
                shared[key]=(proposal,b)
                del attempt
                reused=False
            else:
                proposal,b=shared[key]
                reused=True
            stats={}
            if tag=="local":
                accept=local_value(b,target)>local_value(a,target)
                value=None
            else:
                accept,value,stats=contributions(a,b,y)
            par2=cp.where(accept[:,None,None,None],proposal,par)
            a2=cp.where(accept[None],b,a)
            nxt[tag]=(par2,a2,value)
            wait()
            summary[tag].append(dict(accepted=int(accept.sum()),reused_forward=reused,
                donor_crosses=0 if donors is None else int(((donors!=cp.arange(g))&accept).sum()),
                seconds=perf_counter()-before,**stats))
        # Parent tensors of different generations are not published.
        previous=nxt
        del shared
    wait()
    result={tag:item[0] for tag,item in previous.items()}
    change={tag:dict(polarity=int(dna[:,:,:,0].sum()),
                     gain=int((dna[:,:,:,1]!=0).sum()),tau=int((dna[:,:,:,2]!=0).sum()),
                     threshold=int((dna[:,:,:,3]!=0).sum())) for tag,dna in result.items()}
    return result,dict(generations=depth,experts=g,genes_per_warp=4*k,changes=change,
                       history=summary,seconds=perf_counter()-start)


def bridges(study,z,width):
    """Fit a sparse external donor for each receiver from earlier messages.

    Rank by the squared alignment of a standardized donor at s-1 with the
    residual projected onto a receiver's decoder direction at s. This is
    a structure-learning proxy. No future output enters the deployed graph.
    """
    src=z["message"][:study.fit]
    x=study.fitrows(src)
    if src.shape[1]>1:
        prev=cp.zeros_like(src)
        prev[:,1:]=src[:,:-1]
        a=study.fitrows(prev)
        mode="lag_one"
    else:
        a=x
        mode="same_window_training_association"
    w=x.shape[1]
    beta,_=ridge(x,study.Y)
    residual=study.Y-x@beta[:-1]-beta[-1]
    a=a-a.mean(0)
    var=(a*a).sum(0)
    score=(beta[:-1]@(residual.T@a))**2/cp.where(var>0,var,1)[None]
    owner=cp.arange(w)//width
    score[owner[:,None]==owner[None]]=-cp.inf
    val=score.max(1)
    # With no informative correlation use the same ring as the sparse control.
    idx=cp.where(val>0,score.argmax(1),(cp.arange(w)-width)%w)
    return idx.get(),dict(learned=int((val>0).sum()),time=mode,
                          unique_donor_warps=int(cp.unique(idx).size))
