# SPDX-License-Identifier: Apache-2.0
"""Fit direct, recurrent, hierarchical, and addressed heads on fitting rows."""
import math
import cupy as cp
import numpy as np
from learn import fold, ridge
F=cp.float32


def grouped(msg,width):
    return msg.reshape(len(msg),-1,width).sum(2)


def affine(x,y,seed):
    code=cp.asarray(np.random.default_rng(seed).normal(size=(y.shape[1],32)),dtype=F)
    teacher=(y-y.mean(0))@code
    beta,lam=ridge(x,teacher)
    p=x@beta[:-1]+beta[-1]
    # Unit firing threshold. Place the training drive half way to it and
    # set one RMS deviation equal to the distance to threshold.
    sd=p.std(0)
    beta[-1]-=p.mean(0)
    beta*=.5/cp.where(sd>0,sd,1)
    beta[-1]+=.5
    return beta,lam


def previous(study,h):
    if study.end:
        return h[:study.fit,-2] if h.shape[1]>1 else cp.zeros_like(h[:study.fit,-1])
    past=cp.zeros_like(h[:study.fit])
    past[:,1:]=h[:study.fit,:-1]
    return study.fitrows(past)


def decoder(study,z,syn):
    h=study.dev.head(z,syn)
    selected=study.fitrows(h)
    coeff,lam=ridge(selected,study.Y)
    return dict(kind=3,k=study.k,coeff=coeff,syn=syn,lam=lam,
                active_traces=int((selected.std(0)>0).sum()))


def model(study,z,width,kind):
    width=width or 1
    x=study.fitrows(z["message"])
    if kind=="linear":
        beta,lam=ridge(x,study.Y)
        return dict(kind=0,k=study.k,coeff=beta,lam=lam)
    raw=fold(grouped(x,width))
    syn=cp.zeros((70,32),F)
    syn[65,1]=width
    if kind=="hierarchy":
        # One intermediate LIF per district. It integrates disjoint sets of
        # complete experts. Its memory spans the geometric mean between one
        # slot and the upper decay time in slots.
        keep=math.exp(-math.sqrt(-math.log(z.j.leak))) if 0<z.j.leak<1 else 0.
        sd=raw.std(0)
        syn[66]=.5/cp.where(sd>0,sd,1)
        syn[67]=.5-raw.mean(0)*syn[66]
        syn[68]=1.-keep
        syn[69]=keep
        syn[65,0]=3
        middle=study.dev.head(z,syn)
        features=study.fitrows(middle)
        del middle
    else:
        features=raw
    beta,lam=affine(features,study.Y,study.seed)
    syn[:33]=beta
    if kind!="ring":
        # Bootstrap with a strictly causal spike history. Refit the complete
        # recurrent map, then roll out autonomously and refit only the decoder.
        syn[65,0]=2 if kind=="hierarchy" else 1
        first=study.dev.head(z,syn)
        prior=previous(study,first)
        beta,lam=affine(cp.concatenate((features,prior),axis=1),study.Y,study.seed)
        syn[:32]=beta[:32]
        syn[32]=beta[-1]
        syn[33:65]=beta[32:-1]
        del prior,first
    else:
        syn[65,0]=0
    result=decoder(study,z,syn)
    result.update(input_lambda=lam,recurrence_nonzero=int(cp.count_nonzero(syn[33:65])),
                  recurrence_norm=float(cp.linalg.norm(syn[33:65])),
                  cells=64 if kind=="hierarchy" else 32)
    return result


def controller(study,z,width,trained,period):
    """A fit-only one-step residual teacher for a causal return policy.

    Each upper district can address one complete expert, using a vector
    projection of the expected next residual onto its normalized output
    direction. For final-only tasks every eligible prefix predicts the final
    residual. No target, answer residual or future message is read online.
    """
    h=study.dev.head(z,trained["syn"])[:study.fit]
    fit_h=study.fitrows(h)
    error=study.Y-fit_h@trained["coeff"][:-1]-trained["coeff"][-1]
    group=grouped(study.fitrows(z["message"]),width)
    directions=(group-group.mean(0)).T@(study.Y-study.Y.mean(0))
    norms=cp.linalg.norm(directions,axis=1)
    directions/=cp.where(norms>0,norms,1)[:,None]
    q=period//z.j.emit
    eligible=cp.arange(q-1,h.shape[1]-1,q)
    if study.end:
        state=h[:,eligible].reshape(-1,32)
        target=cp.repeat(error,len(eligible),axis=0)
    else:
        # For each return use the first next-step training target only.
        valid=study.trainmask[:,eligible+1]
        state=h[:,eligible][valid]
        e=cp.zeros((study.fit,h.shape[1],study.k),F)
        e[study.trainmask]=error
        target=e[:,eligible+1][valid]
    if len(state)>=2:
        coef,lam=ridge(state,target)
        address=coef@directions.T
    else:
        address=cp.zeros((33,len(directions)),F)
        lam=None
    ctrl=cp.concatenate((trained["syn"].ravel(),address.ravel()))
    return ctrl,dict(fit_pairs=len(state),address_nonzero=int(cp.count_nonzero(address)),
                     input_lambda=lam,packet_words=32,period=period)
