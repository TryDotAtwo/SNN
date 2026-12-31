from pretrain_architecture_categorical_partition_codec_20261231 import PartLM,unpack_part,labels
"""Independent causal controls: interpolated Witten–Bell, exact explicit serial reference and portable replay."""
import numpy as np,math,time
from collections import defaultdict,Counter
def wb(model,raw,page=4096):
    probs=[[],[]];base=[]
    for t,y in enumerate(raw):
        if t%page==0:model.reset();h=[];tab=[defaultdict(Counter) for _ in range(3)];sizes=defaultdict(int)
        b=model.mass(y)/65536;model.observe(y);base.append(b);pr=b
        for d in range(3):
            if len(h)>=d:
                key=bytes(h[-d:]) if d else b'';c=tab[d][key];s=sizes[d,key];n=len(c)
                if n:pr=(c[y]+n*pr)/(s+n)
                c[y]+=1;sizes[d,key]+=1
            if d:probs[d-1].append(pr)
        h.append(y)
        if len(h)>2:h.pop(0)
    return np.array(base),np.array(probs)
def ticket_on(base,prob):
    h=prob/base-1;l=0;r=256
    while r-l>1:
        t=(l+r)//2
        if (h/(1+t/256*h)).sum()>0:l=t
        else:r=t
    f=lambda n:np.log1p(n/256*h).sum()
    return r if r<256 and f(r)>f(l) else l
def audit_part(model,cp,raw,page=4096,explicit=True):
    import time
    lm=PartLM(model,cp);t,e,ks,vs=unpack_part(cp);k=np.array(labels(ks,257));v=np.array(labels(vs,256))
    vals=np.frombuffer(raw,dtype=np.uint8).astype(int);kv=k[np.r_[256,vals[:-1]].astype(int)];kv[::page]=k[256];vv=v[vals];calls=0;pk=0;N=0.;B=0.;last=None
    left=1<<max(-e,0);inc=(1<<max(e,0))-left;T=time.perf_counter()
    for idx,y in enumerate(raw):
        if idx%page==0:lm.reset();start=idx
        a,b=lm.raw(y);micro=lm.B.mass(y);N+=math.log(b)-math.log(a);B+=math.log(65536)-math.log(micro)
        if explicit:
            if t and idx!=start:
                # Full direct O(T*page) comparison, shared original prefix only; all integer products.
                key=kv[start:idx]==kv[idx];hit=vv[start:idx]==vv[idx]
                D=left*(idx-start)+inc*int(key.sum());w=left*int(hit.sum())+inc*int((key&hit).sum())
                m=sum(1+256*lm.B.e[lm.B.state][z] for z in range(256) if v[z]==vv[idx])
                num=(256-t)*micro*D*m+t*65536*w*micro;den=256*65536*D*m
            else:num,den=micro,65536
            assert a*den==b*num;calls+=1
        lm.observe(y)
        if (idx+1)%page==0 or idx+1==len(raw):pk=max(pk,sum(len(c) for c in lm.g.values()))
    return dict(bytes=len(raw),gain=B-N,nats=N,bpb=N/(len(raw)*math.log(2)),direct_exact_targets=calls,peak_key_class_value_class_pairs=pk,seconds=time.perf_counter()-T)
