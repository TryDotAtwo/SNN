"""Exact observed-path event DAG for arbitrary causal native segment providers.
Includes the frozen learned NFTR transducer, separate supplied arithmetic comparator
and causal object memory. No special routing by target value.
"""
import math,time,json,hashlib,itertools
from collections import defaultdict
import numpy as np
from native_em import load_docs,split,nested
from mixed_native_lm import proposals,base_arrays,ratios
from mixed_native_deploy import unpack
from gsm_arithmetic_deploy import packbase
from gsm_raw_arithmetic import field
from learned_native_fst import Native,AI
def lq(x):
    return math.log(x.numerator)-math.log(x.denominator) if x else -math.inf
def all_events(d,L,M,E,F):
    A=defaultdict(dict)
    for p,la,lb,ga,gb,ra,rb in ratios(d,L,M,E):
        if ga:A[p][0]=(min(len(d),p+la),ga,ra)
        if gb:A[p][1]=(min(len(d),p+lb),gb,rb)
    for p,a,b in F.sites(d):
        if p>=len(d):continue
        e=p
        while e<len(d) and d[e] in AI:e+=1
        if e==len(d):q=F.atom_prefix(a,b,d[p:e])
        elif d[e]==F.marker:
            e+=1;q=F.atom_exact(a,b,d[p:e])
        else:q=0;e+=1
        r=lq(q)-(L[e]-L[p]) if q else -math.inf
        A[p][2]=(e,F.gate/256,r)
    return A
def event_graph(d,A):
    pts={0,len(d)}
    for p,a in A.items():
        pts.add(p)
        for e,g,r in a.values():
            if math.isfinite(r):pts.add(e)
    pts=sorted(pts);idx={p:i for i,p in enumerate(pts)}
    return [{j:(idx.get(e,-1),g,r) for j,(e,g,r) in A.get(p,{}).items()} for p in pts[:-1]]
def fg(G,k,order,post=False):
    N=len(G)+1;F=[-math.inf]*N;F[0]=0.;edge=[]
    for i,s in enumerate(G):
        T=[];rem=0.
        for j in order:
            if j not in s:continue
            e,g,r=s[j];x=g*k[j]/256
            if not x:continue
            u=rem+math.log(x)+r;rem+=math.log1p(-x)
            T.append((j,e,u,g))
            if e>=0 and math.isfinite(u):F[e]=float(np.logaddexp(F[e],F[i]+u))
        F[i+1]=float(np.logaddexp(F[i+1],F[i]+rem));edge.append((T,rem))
    if not post:return F[-1]
    R=[-math.inf]*N;R[-1]=0.;S=[]
    for i in range(N-2,-1,-1):
        T,rem=edge[i];z=rem+R[i+1];m=F[i]-F[-1];failure=math.exp(m+z)
        for j,e,u,g in reversed(T):
            x=u+R[e] if e>=0 else -math.inf;w=math.exp(m+x)
            S.append((j,g,w,failure));failure+=w;z=float(np.logaddexp(z,x))
        R[i]=z
    assert abs(R[0]-F[-1])<1e-8
    return F[-1],S
def gatefit(G,order):
    k=tuple(256 if j in order else 0 for j in range(3));seen=set();trace=[]
    while k not in seen:
        seen.add(k);ss=[];g=0.
        for s,V in G:
            x,T=fg(V,k,order,True);g+=x;ss.extend(T)
        trace.append((k,g));A=np.array(ss).reshape(-1,4);new=list(k)
        for j in order:
            a=A[A[:,0]==j]
            if not len(a):new[j]=0;continue
            _,r,s,f=a.T
            def v(x):
                t=r*x/256
                return float(np.sum(s*np.log(t)+f*np.log1p(-t)))
            l=1;h=256
            while l<h:
                x=(l+h)//2
                if v(x+1)>v(x):l=x+1
                else:h=x
            new[j]=l
        if tuple(new)==k:break
        k=tuple(new)
    return max(trace,key=lambda x:x[1]),trace
def wire(base,order,k,aw,cw,ow,fw):
    active=[j for j in order if k[j]]
    W=b'MNL5'+bytes([len(active)])+b''.join(bytes([j,k[j]-1]) for j in active)+field(base)
    for j in active:
        W+=field(aw)+field(cw) if j==0 else field(ow if j==1 else fw)
    return W
def go():
    t=time.perf_counter();D=[(s,d) for s,d in load_docs() if split(d)!=0 and nested(d)!=0]
    w=open('shared_template_initial.bin','rb').read();B,a,b,o,A,O=unpack(w);B=B[0];S=tuple(O.delimiters)
    aw=open('gsm_joint.bin','rb').read();cw=open('gsm_compose.bin','rb').read();ow=open('record_offer.bin','rb').read();fw=open('learned_native_fst.bin','rb').read();F=Native.load(fw);base=packbase(B,4)
    G=[];nll=0.;by=defaultdict(float);ns=defaultdict(int);over=defaultdict(int)
    for s,d in D:
        L,M=base_arrays(d,B,S=S);E=proposals(d,aw,cw,ow);P=all_events(d,L,M,E,F)
        for z in P.values():
            over[tuple(sorted(z))]+=1
            for j in z:ns[j]+=1
        G.append((s,event_graph(d,P)));nll-=float(L[-1]);by[s]-=float(L[-1])
    print('graph',len(G),sum(len(g) for s,g in G),dict(ns),dict(over),'time',time.perf_counter()-t,flush=True)
    out=[]
    for r in range(4):
        for o in itertools.permutations(range(3),r):
            if r:(k,g),trail=gatefit(G,o)
            else:k=(0,0,0);g=0.;trail=[]
            W=wire(base,o,k,aw,cw,ow,fw);name='STOCH_'+''.join(str(j) for j in o)+'.bin'
            open(name,'wb').write(W)
            row=dict(order=o,gates=k,gain=g,wire=len(W),sha=hashlib.sha256(W).hexdigest(),nll=nll-g,priced=nll-g+len(W)*8*math.log(2),trace=trail,file=name)
            out.append(row);print(row,flush=True)
    best=min(out,key=lambda x:x['priced'])
    data=dict(arms=out,winner=best,base_nll=nll,base_by_source=dict(by),events=dict(ns),collisions={str(k):v for k,v in over.items()},seconds=time.perf_counter()-t,scope='FIT only; learned NFTR frozen prior; no old validation')
    open('stochastic_native_result.json','w').write(json.dumps(data,indent=2));print('RESULT',best,flush=True)
if __name__=='__main__':go()
