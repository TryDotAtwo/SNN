"""Frozen representation-only cross-domain transfer; re-fit emitter, not transition state."""
import numpy as np,math,json
from pretrain_architecture_finite_actions_bench_20261231 import arrays,corpus,sh
from pretrain_architecture_finite_actions_20261231 import fitrow,fit_eval,evaluate
def report(models):
 train={k:corpus(k,'train') for k in models};heads={}
 for src,z in models.items():
    for dest,raw in train.items():
        if src==dest:continue
        X=np.frombuffer(raw,np.uint8);e0=fitrow(np.bincount(X,minlength=256));c1=np.bincount(np.frombuffer(train[src],np.uint8),minlength=256);c2=np.bincount(X,minlength=256)
        sr=np.argsort(-c1,kind='stable');rr=np.argsort(-c2,kind='stable');phi=np.arange(256);phi[rr]=sr
        for ver in ('cp','seed'):
            F,_=arrays(z[ver])
            for bind,G in [('literal',F),('frequency',F[phi])]:
                priced,LL,b,S,E=fit_eval(raw,G,4096,e0);heads[src+'->'+dest+':'+ver+':'+bind]=(dest,G,E,len(b),LL)
 hold={k:corpus(k,'eval') for k in models};out={}
 for name,(dest,F,E,cost,LL) in heads.items():
    raw=hold[dest];v=evaluate(raw,F,E,4096);out[name]=dict(bytes=cost,train_ll=LL,bpb=-v['ll']/(len(raw)*math.log(2)),ll=v['ll'])
 return out
