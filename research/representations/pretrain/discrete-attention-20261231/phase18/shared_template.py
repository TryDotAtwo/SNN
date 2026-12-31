"""Learned categorical emitter tying with exact causal lambda metadata.
One grouped-MDL proposal from full latent expected counts; full raw+wire acceptance.
"""
import gzip,math,time,hashlib,json
from collections import defaultdict,Counter
import numpy as np
from native_em import load_docs,split,nested,counts,score,proposals
from exact_repr import vec,mix,qwrite,qread,rank
from gsm_raw_arithmetic import uv
from gsm_arithmetic_deploy import Cursor,packbase
from mixed_native_deploy import unpack,Model as Common
from mixed_native_lm import cpwire,ArOffer
from pretrain_record_objects_offer import Offer
def codec(B,template,mode):
    keys=sorted(K for K in B if K[0]);Q=[template[K] for K in keys]
    qs=rank(Q);qi={q:i for i,q in enumerate(qs)};rkeys=[(*mix(*B[K][:2]),qi[q]) for K,q in zip(keys,Q)]
    w=bytearray(b'BGT1'+bytes([mode])+qwrite(tuple(sorted(B[(0,0)][2].items())),False)+uv(len(qs)))
    for q in qs:w+=qwrite(q,False)
    if mode:
        rs=rank(rkeys);ri={r:i for i,r in enumerate(rs)}
        w+=uv(len(rs))
        for a,b,i in rs:w+=uv(a)+uv(b)+uv(i)
        rows=[uv(ri[r]) for r in rkeys]
    else:rows=[uv(a)+uv(b)+uv(i) for a,b,i in rkeys]
    w+=uv(len(keys));pr=0;m0=-1
    for (m,h),r in zip(keys,rows):
        if m!=m0:pr=0;m0=m
        w+=bytes([m])+uv(h-pr)+r;pr=h
    return gzip.compress(w,mtime=0)
def decode(w):
    r=Cursor(gzip.decompress(w));assert r.take(4)==b'BGT1';mode=r.take(1)[0]
    c=Counter(dict(qread(r)));B={(0,0):(sum(c.values()),len(c),c)}
    Q=[qread(r) for _ in range(r.u())]
    if mode:R=[(r.u(),r.u(),r.u()) for _ in range(r.u())]
    prev=0;m0=-1
    for _ in range(r.u()):
        m=r.take(1)[0]
        if m!=m0:prev=0;m0=m
        h=prev+r.u();prev=h
        if mode:a,b,i=R[r.u()]
        else:a,b,i=r.u(),r.u(),r.u()
        q=Q[i];n=sum(c for y,c in q)
        C={y:a*c/n for y,c in q}
        B[(m,h)]=(a,b,C)
    assert r.i==len(r.b)
    return B
class TemplateModel(Common):
    def __init__(self,w):
        r=Cursor(w);assert r.take(4)==b'MNL3';n,flag,self.order=r.take(3);assert n==1
        self.a=r.take(1)[0]+1 if flag&1 else 0;self.b=r.take(1)[0]+1 if flag&2 else 0
        self.sys=[decode(r.field())]
        self.Ar=ArOffer(r.field(),r.field()) if self.a else None;self.Ob=Offer(r.field()) if self.b else None
        assert r.i==len(w);self.reset()
def newwire(B,template,aw,cw,ow):
    q=[codec(B,template,m) for m in (0,1)]
    w=[b'MNL3'+cpwire([z],256,256,1,aw,cw,ow)[4:] for z in q]
    return min(w,key=len),[len(z) for z in w]
def choose(B,R,template):
    keys=sorted(template);Q=rank([template[K] for K in keys]);qi={q:i for i,q in enumerate(Q)}
    W=[Counter() for q in Q]
    U=Counter()
    for K in keys:
        i=qi[template[K]];W[i].update(R.get(K,{}));U[i]+=1
    logQ=np.full((256,len(Q)),-np.inf,dtype=np.float64)
    I=defaultdict(list)
    for i,q in enumerate(Q):
        n=sum(c for y,c in q)
        for y,c in q:logQ[y,i]=math.log(c/n);I[y].append(i)
    I={y:np.array(a,dtype=np.int32) for y,a in I.items()}
    keep=np.zeros(len(Q),dtype=np.bool_);rep=np.arange(len(Q));removed=0;loss=0.;code=0;tested=0
    for i,(q,w) in enumerate(zip(Q,W)):
        sy=np.array([y for y,c in w.items() if c>0],np.int32);v=np.array([w[int(y)] for y in sy])
        old=float(v@logQ[sy,i]) if len(sy) else 0.
        if len(sy):
            ys=sorted(map(int,sy),key=lambda y:len(I[y]));cand=I[ys[0]]
            cand=cand[(cand<i)&keep[cand]]
            for y in ys[1:]:
                cand=cand[np.isfinite(logQ[y,cand])]
                if not len(cand):break
        else:cand=np.flatnonzero(keep)
        if len(cand):
            sc=v@logQ[np.ix_(sy,cand)] if len(sy) else np.zeros(len(cand))
            j=int(cand[np.argmax(sc)]);new=float(np.max(sc));tested+=len(cand)
            price=8*len(qwrite(q,False))*math.log(2.)
            if old-new<price:
                rep[i]=j;removed+=1;loss+=old-new;code+=len(qwrite(q,False));continue
        keep[i]=True
    out={K:Q[rep[qi[template[K]]]] for K in keys}
    return out,dict(templates=len(Q),removed=removed,raw_dict_bytes_removed=code,complete_nll_delta=loss,compared_candidates=tested,context_rows=len(keys))
def run():
    t=time.perf_counter();initial=open('shared_template_initial.bin','rb').read();B,a,b,o,A,O=unpack(initial);B=B[0];S=tuple(O.delimiters)
    aw=open('gsm_joint.bin','rb').read();cw=open('gsm_compose.bin','rb').read();ow=open('record_offer.bin','rb').read()
    F=[(s,d) for s,d in load_docs() if split(d)!=0 and nested(d)!=0]
    E=[proposals(d,aw,cw,ow) for s,d in F];R,l,ev,N=counts(F,E,B,S);print('E',l,N,'time',time.perf_counter()-t,flush=True)
    template={K:vec(c) for K,(n,z,c) in B.items() if K[0]}
    basewire,bs=newwire(B,template,aw,cw,ow)
    # stronger proved lossless WB codec, unchanged outer modules
    from exact_repr import pack as exact_pack
    from exact_repr_delta import pack as delta_pack
    exacts=[initial,b'MNL4'+cpwire([delta_pack(B,4)],256,256,1,aw,cw,ow)[4:]]
    # actual menu previously proved; reference all exact alternatives on same snapshot.
    for m in range(3):
        for p in (0,1):
            for d in (0,1):
                exacts.append(b'MNL4'+cpwire([exact_pack(B,4,m,p,d)],256,256,1,aw,cw,ow)[4:])
    reference=min(exacts,key=len)
    out,st=choose(B,R,template);wire,cs=newwire(B,out,aw,cw,ow);print('proposal',st,'wire',len(wire),'reference',len(reference),'seconds',time.perf_counter()-t,flush=True)
    model=TemplateModel(wire);Q=model.sys[0];z=score(F,E,Q,S);new=z['nll']+len(wire)*8*math.log(2);old=l+len(reference)*8*math.log(2)
    # no DEV: actual FIT priced acceptance compared to strongest offered exact codec
    res=dict(snapshot_sha=hashlib.sha256(initial).hexdigest(),initial_wire=len(initial),exact_reference_wire=len(reference),factored_equivalent_modes=bs,candidate_modes=cs,baseline_nll=l,candidate_nll=z['nll'],baseline_priced=old,candidate_priced=new,accepted=new<old,stats=st,time=time.perf_counter()-t,candidate_sha=hashlib.sha256(wire).hexdigest(),scope='FIT only; no external or conditional DEV')
    open('shared_template_candidate.bin','wb').write(wire)
    open('shared_template_result.json','w').write(json.dumps(res,indent=2));print('RESULT',res,flush=True)
if __name__=='__main__':run()
