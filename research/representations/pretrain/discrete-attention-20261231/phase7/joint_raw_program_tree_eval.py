"""Evaluation for frozen complete-raw program trees; no scores enter the trainer."""
import math,time,collections
from raw_parametric_retrieval_eval import trace
from raw_parametric_retrieval_deploy import Decoder as Base,readwire
from joint_raw_program_tree_deploy import Decoder
def evaluate(ds,bg,K,basewire,ws):
    D,*_=readwire(basewire);res={};N=sum(map(len,ds));lps=[trace(bg,d,K) for d in ds]
    for k,w in ws.items():
        total=base_total=0.;by=collections.Counter();sites=collections.Counter();docspos=0;t=time.perf_counter()
        for d,L in zip(ds,lps):
            p=Base(basewire);q=Decoder(w,D);scope=q.active;g=0.
            for x,l in zip(d,L):
                z=p.observe(x,l);zz=q.observe(x,z);total+=zz;base_total+=z;by[scope]+=zz-z;g+=zz-z
                if x in D:
                    sites[scope]+=1;scope=q.active
            docspos+=g>1e-10
        res[k]=dict(raw_bpb=-total/N/math.log(2),base_bpb=-base_total/N/math.log(2),gain_nats=total-base_total,ref_contribution=by[2],literal_contribution=by[1],ref_segments=sites[2],literal_segments=sites[1],positive_docs=docspos,n_docs=len(ds),n_bytes=N,extra_tree_bytes=len(w),wall_cpu_reference=time.perf_counter()-t)
    return res
