"""Apply the predeclared early and late encoders to disjoint time samples."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
from pulse import Pulse, coefficients, quantize, fit_centres
from pulse_voice import apply, read
from voice import Native, base
from voice_front import Front, logits
from fit import Fabric, need


def profile(branch):
    x=np.log1p(branch.astype('f8')).mean(axis=1)
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def two_levels(x):
    """Globally optimal scalar squared error per column, ties by lower split."""
    v=np.sort(x.astype('f8'),axis=0)
    n,h=v.shape
    need(n>=2,'need at least two observations')
    c=v.cumsum(axis=0)
    total=c[-1]
    i=np.arange(1,n,dtype='f8')[:,None]
    eligible=v[:-1]!=v[1:]
    # Between-class sum of squares after centering.
    obj=(n*c[:-1]-i*total)**2/(n*i*(n-i))
    ix=np.argmax(np.where(eligible,obj,-np.inf),axis=0)
    j=np.arange(h)
    lo=c[ix,j]/(ix+1)
    hi=(total-c[ix,j])/(n-ix-1)
    spread=np.where(eligible.any(axis=0),(hi-lo)/2,0.)
    return (v[ix,j]+v[ix+1,j])/2,spread


def candidate(name,source,f,raw,train,codec):
    if name=='front':
        front=Front(source/'encoders'/str(f)/'compact-weights.npz')
        centres=fit_centres(apply(front,front.parts(train)[0]))
        x,l,r=(apply(front,arr) for arr in front.parts(raw))
        z=2*(x>0).astype('i4')-1
        a,b=coefficients(centres,l,r)
        s=logits(x,l,r)
        reference=s[:,1]-s[:,0]
    else:
        threshold,spread=two_levels(profile(Front.parts(train)[0]))
        x,l,r=map(profile,Front.parts(raw))
        reference=(x*(r-l)).sum(1)
        z=2*(x>threshold).astype('i4')-1
        a=spread*(r-l)
        b=np.zeros(len(x))
    k,e,_=quantize(a,b,codec.w)
    fixed=(z*k).sum(1)
    scores={'distance':reference,'weighted':fixed}
    if name=='front':
        scores.update(binary=(z*np.sign(r-l).astype('i4')).sum(1),
                      intercept=fixed+2*e.sum(1),real=(z*a).sum(1))
    return z,k,scores

def run(f,opt,codec,receiver,writer):
    labels,raw=read(opt.fresh/'trials'/str(f),'test')
    _,train=read(opt.source/'trials'/str(f),'train')
    rng=np.random.default_rng(np.random.SeedSequence([base.SEED,f]))
    results={}
    for name in rng.permutation(['front','spectrum']):
        z,k,scores=candidate(name,opt.source,f,raw,train,codec)
        exact=np.empty(len(raw))
        elapsed=np.empty(len(raw),dtype='i8')
        zero=np.zeros(len(codec.keys),dtype='i4')
        for j in rng.permutation(len(raw)):
            packet=codec.packet(z[j]>0,k[j],zero)
            start=clock()
            answer=receiver(packet)
            elapsed[j]=clock()-start
            exact[j]=receiver.margin()
            need(np.isfinite(exact[j]) and answer==int(exact[j]>0),'GPU decision')
        scores['gpu']=exact
        delta=abs(codec.w*exact+.5-scores['weighted'])
        result=dict(n=len(raw),training_rows=len(train),integer_errors=int(np.sum(delta>=.5)),
                    maximum_error=float(delta.max()),class_errors=int(np.sum(
                        (exact>0)!=(scores['weighted']>0))))
        print('AGREEMENT',f,name,result,flush=True)
        results[str(name)]=result
        for key,value in scores.items():
            for i,r in enumerate(labels):
                writer.writerow([f,i,r['condition'],r['same_group'],r['target'],
                                str(name)+'_'+key,int(value[i]>0),value[i],-1,
                                elapsed[i] if key=='gpu' else -1])
    (opt.out/f'fold-{f}.json').write_text(json.dumps(results,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','fresh','build','folder','out'):
        p.add_argument(name,type=Path)
    opt=p.parse_args()
    fabric=Fabric(Path('connected'))
    codec=Pulse(opt.folder,fabric)
    opt.out.mkdir(exist_ok=True,parents=True)
    gpu=Native(opt.build,opt.folder/'weights.f32le',fabric.m,bias=-.5/codec.w)
    try:
        with (opt.out/'predictions.csv').open('w',newline='') as stream:
            table=csv.writer(stream)
            table.writerow('fold row condition same_group target model pred score encode_ns total_ns'.split())
            for f in range(3):
                run(f,opt,codec,gpu,table)
    finally:
        gpu.close()


if __name__=='__main__':
    main()
