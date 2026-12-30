# SPDX-License-Identifier: Apache-2.0
"""Post-selection separation test. Output contains no identities or individual scores."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter as clock

import cupy as cp
import numpy as np
from scipy.signal import lfilter,istft
from threadpoolctl import threadpool_limits

import audio_tasks as audio
from compact_panel import _fit
from device import Device,Bundle,wait
import learn


def quality(samples,mask,estimate):
    scores=[]
    for (spectrum,ref,overlap),valid,z in zip(samples,mask,estimate):
        m=np.clip(z[valid],0.,1.)@audio.BANDS.T
        waves=np.stack([istft((spectrum*w).T,fs=audio.FS,nperseg=audio.W,
                       noverlap=audio.H,boundary=True)[1][:ref.shape[1]] for w in (m,1-m)])
        best=max(audio._sdr(ref,waves),audio._sdr(ref,waves[::-1]))
        scores.append([best-audio._sdr(ref,ref.sum(axis=0,keepdims=True)),overlap])
    return np.array(scores)


def roll(task,sync,index,device,seed):
    n=task["ntrain"]//2
    train=slice(index*n,(index+1)*n)
    held=(index+2)%3
    test=slice(held*n,(held+1)*n)
    t=task["x"].shape[1]
    def stack(key):
        aligned=sync[key][test]
        pad=[(0,0)]*aligned.ndim
        pad[1]=(0,t-aligned.shape[1])
        return np.concatenate([task[key][train],task[key][test],np.pad(aligned,pad)])
    x,y,mask=map(stack,("x","y","mask"))
    original=task["private"]["episodes"][test]
    aligned=sync["private"]["episodes"][test]
    slots={"staggered":{},"simultaneous":{}}
    def evaluate(key,pred):
        if not np.isfinite(pred).all(): raise ValueError(key)
        slots["staggered"][key]=quality(original,mask[n:2*n],pred[:n])
        slots["simultaneous"][key]=quality(aligned,mask[2*n:],pred[n:])

    # Same temporal index, no spectrum. Do not use the final duration.
    num=mask[:n].sum(0)[:,None]
    mean=y[:n][mask[:n]].mean(0)
    prior=np.divide(y[:n].sum(0),num,out=np.broadcast_to(mean,(t,len(mean))).copy(),where=num>0)
    evaluate("elapsed_only",np.broadcast_to(prior,y[n:].shape))
    train_task=dict(x=x[:n],y=y[:n],mask=mask[:n],ntrain=n,private={})
    predict,_=_fit("separation",train_task,seed)
    evaluate("compact",predict(x[n:],mask[n:]))

    valid=cp.asarray(mask[:n])
    target=cp.asarray(y[:n][mask[:n]])
    # Binary temporal resolution up to the longest observed record.
    raw=[x]
    for i in range(1,1+math.ceil(math.log2(t))):
        alpha=np.float32(2.**-i)
        raw.append(lfilter([alpha],np.array([1,alpha-1],np.float32),x,axis=1).astype(np.float32))
    bank=cp.asarray(np.concatenate(raw,axis=-1))
    del raw
    beta,_=learn.ridge(bank[:n][valid],target)
    estimates=bank[n:].reshape(2*n*t,-1)@beta[:-1]+beta[-1]
    evaluate("raw_ema",estimates.reshape(2*n,t,-1).get())
    del bank,estimates
    current,_=learn.design(x,n,seed)
    _,period=learn.quantize_time(t,False)
    for key,width in (("raw_upper",None),("connected",0),("warp",1),("view",1),("cta_view",2)):
        if width is None:
            z=Bundle(message=current,w=32,n=len(x),slots=t,t=t,leak=math.exp(-1/math.sqrt(t)))
        else:
            filt=learn.views(device.w,width,t) if "view" in key else None
            z=device.job(current,width,1,period,filters=filt)
            device.run(z)
        a=z["message"][:n][valid]
        model=learn.readouts(device,z,a,target,lambda h:h[:n][valid],width or 1,
                             seed,False,False)["spiking"]
        estimate=device.read(z,model)[n:].get()
        evaluate(key,estimate)
        if key=="view":
            lin,_=learn.ridge(a,target)
            estimate=device.read(z,dict(kind=0,k=y.shape[-1],coeff=lin))[n:].get()
            evaluate("view_linear",estimate)
        del z,a,estimate
    return slots


def report(folds):
    out={}
    for scenario in ("staggered","simultaneous"):
        keys=folds[0][scenario].keys()
        mat={k:np.stack([row[scenario][k][:,0] for row in folds]) for k in keys}
        row=dict(mean_overlap=float(np.mean([f[scenario]["view"][:,1] for f in folds])),
                 mixtures=int(mat["view"].size),scores={})
        for key,values in mat.items():
            fold_values=values.mean(1)
            gain=mat["view"]-values
            row["scores"][key]=dict(mean_db=float(values.mean()),min_fold_db=float(fold_values.min()),
                max_fold_db=float(fold_values.max()),view_gain_db=float(gain.mean()),
                folds_won_by_view=int((gain.mean(1)>0).sum()),fraction_won_by_view=float((gain>0).mean()))
        out[scenario]=row
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--revision",required=True)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    seed=42
    start=clock()
    with threadpool_limits(limits=1):
        task=audio.load("separation",seed)
        sync=audio.load("separation",seed,aligned=True)
        assert len(task["x"])==len(sync["x"])==3*(task["ntrain"]//2)
        device=Device(seed)
        folds=[]
        for i in range(3):
            folds.append(roll(task,sync,i,device,seed))
            print("completed fold",i+1,flush=True)
        summary=report(folds)
        value=dict(status="complete",revision=args.revision,task="separation",
                   scope="paired onset check, three rotations; fit on staggered mixtures",
                   seed=seed,source=task["meta"],gpu=device.name,summary=summary,elapsed_s=clock()-start)
        args.out.write_text(json.dumps(value,allow_nan=False,sort_keys=True))
        print("FINISHED",json.dumps(summary),flush=True)
