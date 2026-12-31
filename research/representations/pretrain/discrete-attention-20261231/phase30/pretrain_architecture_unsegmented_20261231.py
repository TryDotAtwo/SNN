"""ALL-SUFFIX causal native source: direct learned discrete read/write/stop mixture.
Raw labels absent. Actual compiled matching matrices are teacher-only; endpoint t-e always cuts source at historical observed boundary.
Companion replenish module supplies strong raw WB and exact wire helper.
"""
from fractions import Fraction as Q
from pretrain_architecture_replenish_20261231 import count_base,base_trace,encode_base,PAGE
import numpy as np
from collections import defaultdict
from time import perf_counter
import math,sys,re,urllib.request,hashlib,json,resource,base64
def lcp_matrix(raw):
    b=np.frombuffer(raw,np.uint8);n=len(b);assert n<2**16
    D=np.zeros((n+1,n+1),np.uint16)
    for t in range(n-1,-1,-1):D[t,:n]=np.where(b[t]==b,D[t+1,1:]+1,0)
    return b,D
def rectangle_page(raw,keep=False):
    b,D=lcp_matrix(raw);n=len(b);old=np.zeros(n+1,np.uint16);R=[None]*n;Krows=[];work=0;mxd=0;rawhits=0;ellmass=0
    for t in range(1,n):
        k=np.zeros_like(old);k[1:]=np.where(b[t-1]==b,old[:-1]+1,0);old=k
        if keep:Krows.append(k[:t].copy())
        ends=np.flatnonzero(k[1:t])+1
        if not len(ends):continue
        K=k[ends].astype(np.int64);L=np.minimum(D[t,ends].astype(np.int64),t-ends);mx=int(K.max());md=int(L.max());work+=len(K);rawhits+=int((L>0).sum());ellmass+=int(L.sum())
        C=np.bincount(K,minlength=mx+1);A=np.cumsum(C[::-1])[::-1]
        # occurrence weights from uniform-over-all-eligible-key-lengths then uniform occurrence; every mode sums one.
        U=np.concatenate([[0.],np.cumsum(1./A[1:])])/mx
        w1=U[K];w2=(K==mx).astype(float)/C[mx]
        v=np.maximum.accumulate(K[::-1]);w3=np.diff(np.concatenate([[0],v]))[::-1]/mx
        w4=np.zeros(len(K));w4[np.flatnonzero(K==mx)[-1]]=1.
        W=[w1,w2,w3,w4];assert all(abs(w.sum()-1)<1e-10 for w in W)
        P=np.zeros((4,md));F=P.copy()
        if md:
            cap=L==t-ends
            for i,w in enumerate(W):
                p=np.bincount(L,weights=w,minlength=md+1);P[i]=np.cumsum(p[::-1])[::-1][1:]
                F[i]=np.bincount(L[cap],weights=w[cap],minlength=md+1)[1:]
            assert np.all(P>=F-1e-12)
        R[t]=(P,F);mxd=max(mxd,md)
    return R,dict(eligible_starts=sum(x is not None for x in R),compared_end_pairs=work,matching_end_pairs=rawhits,max_matching_payload=mxd,total_each_source_lcp_lengths=ellmass,matching_edges=sum(r[0].shape[1] for r in R if r is not None))
def tiny_checks():
    from collections import Counter
    rawset=[b'ababaacba',b'aaaaaaaa',b'abcabaabc',bytes(range(9)),b'abacabadabacabad']
    k=0
    for raw in rawset:
        n=len(raw);R,_=rectangle_page(raw)
        for t in range(n):
            A=[r for r in range(1,t+1)if any(raw[e-r:e]==raw[t-r:t]for e in range(r,t))]
            if not A:assert R[t] is None;continue
            P,F=R[t];d0=P.shape[1]
            for j,(cho,latest) in enumerate(((A,False),([max(A)],False),(A,True),([max(A)],True))):
                W=Counter()
                for l in cho:
                    E=[e for e in range(l,t)if raw[e-l:e]==raw[t-l:t]]
                    if latest:E=E[-1:]
                    for e in E:W[e]+=Q(1,len(cho)*len(E))
                assert sum(W.values())==1
                for d in range(1,n-t+1):
                    p=sum(w for e,w in W.items()if e+d<=t and raw[e:e+d]==raw[t:t+d]);f=sum(w for e,w in W.items()if e+d==t and raw[e:e+d]==raw[t:t+d])
                    if d<=d0:assert abs(P[j,d-1]-float(p))<1e-14 and abs(F[j,d-1]-float(f))<1e-14
                    else:assert not p and not f
                    k+=2
    return k
def graph(raw,B):
    st=perf_counter();rows,stats=rectangle_page(raw);P=np.r_[0.,np.cumsum(B)];g=[]
    for t,row in enumerate(rows):
        if row is None:g.append(None);continue
        N,F=row;ds=np.arange(1,N.shape[1]+1);N=np.maximum(F,N);prefix_end=ds==len(raw)-t;z=P[t+ds]-P[t];g.append((N,F,ds,prefix_end,z))
    stats['sec']=perf_counter()-st
    return (g,-float(sum(B))),stats
def logsum(x):
    if not len(x):return -math.inf
    m=float(np.max(x));return m+math.log(float(np.exp(x-m).sum())) if math.isfinite(m) else -math.inf
def row_law(row,t,n,mix,h):
    N,F,d,terminal,z=row
    if not len(d):return np.zeros(0),np.zeros_like(N),np.zeros_like(N)
    unf=np.maximum(N-F,0.);raw=F+h*unf
    raw[:,terminal]=N[:,terminal]
    with np.errstate(divide='ignore',invalid='ignore'):
        survival=(d-1)*math.log1p(-h) if h<1 else np.where(d==1,0.,-math.inf)
        modes=np.log(mix[1:,None])+np.log(raw)+survival[None,:]-z[None,:]
        total=np.logaddexp.reduce(modes,axis=0)
    return total,modes,raw
def forward(G,q,ht,posterior=False):
    g,B=G;n=len(g);h=ht/256;mix=np.asarray(q)/256;base=math.log(mix[0]);a=np.full(n+1,-math.inf);a[0]=0.;vals=[None]*n
    for t,row in enumerate(g):
        b=base if row is not None else 0.
        a[t+1]=np.logaddexp(a[t+1],a[t]+b)
        if row is not None and len(row[2]):
            tot,modes,raw=row_law(row,t,n,mix,h);d=row[2];a[t+d]=np.logaddexp(a[t+d],a[t]+tot);vals[t]=(tot,modes,raw)
    Z=float(a[-1])
    if not posterior:return B-Z
    beta=np.full(n+1,-math.inf);beta[-1]=0.;C=np.zeros(5);succ=fail=0.;long=Counter()
    for t in range(n-1,-1,-1):
        row=g[t];b=base if row is not None else 0.;z=b+beta[t+1]
        if row is not None:
            C[0]+=math.exp(a[t]+z-Z)
            if vals[t] is not None:
                tot,modes,raw=vals[t];N,F,d,term,lb=row;v=beta[t+d];z=np.logaddexp(z,logsum(tot+v));r=np.exp(a[t]+modes+v[None,:]-Z);C[1:]+=r.sum(1);fail+=float((r*(d-1)[None,:]).sum())
                with np.errstate(divide='ignore',invalid='ignore'):stop=np.divide(h*np.maximum(N-F,0.),raw,out=np.zeros_like(N),where=raw>0)
                stop[:,term]=0.;succ+=float((r*stop).sum())
                long['native_expected_bytes']+=float((r*d[None,:]).sum());long['native_events']+=float(r.sum());long['native_len_ge2']+=float(r[:,d>=2].sum());long['native_len_ge8']+=float(r[:,d>=8].sum())
        beta[t]=z
    assert abs(float(beta[0])-Z)<1e-8,(beta[0],Z)
    return B-Z,C,succ,fail,long
from collections import Counter
def allscore(G,q,h,posterior=False):
    if not posterior:return sum(forward(g,q,h)for g in G)
    loss=succ=fail=0.;C=np.zeros(5);L=Counter()
    for g in G:
        z,c,s,f,b=forward(g,q,h,True);loss+=z;C+=c;succ+=s;fail+=f;L.update(b)
    return loss,C,succ,fail,L
def fit_simplex(C,D=256):
    keep=[i for i,x in enumerate(C)if x>0 or i==0];q=[0]*len(C)
    for i in keep:q[i]=1
    for _ in range(D-sum(q)):
        i=max(keep,key=lambda j:C[j]*math.log1p(1/q[j]));q[i]+=1
    return q
def fit_stop(s,f):
    if not s+f:return 0
    r=max(0,min(255,int(256*s/(s+f))));u=min(255,r+1)
    def loss(k):
        if not k and s:return math.inf
        return (0 if not s else -s*math.log(k/256))-f*math.log1p(-k/256)
    return r if loss(r)<=loss(u) else u
def cp(q,h):return b'USA1'+bytes(q[1:])+bytes([h])
def train(G,budget=100.):
    t=perf_counter();q=[52,51,51,51,51];h=128;log=[];best=allscore(G,[256,0,0,0,0],0);base=best;best_cp=([256,0,0,0,0],0);reason='wall'
    while perf_counter()-t<budget:
        loss,C,s,f,L=allscore(G,q,h,True);newq=fit_simplex(C);newh=fit_stop(s,f)
        log.append(dict(q=q,h=h,nats=loss,expected_branch=C.tolist(),hazard_stop=s,hazard_continue=f,posterior=L,time=perf_counter()-t))
        if loss<best:best=loss;best_cp=q,h
        print(json.dumps(dict(kind='EM',**log[-1])),flush=True)
        if q==newq and h==newh:reason='tickets stationary';break
        nxt=allscore(G,newq,newh)
        if nxt>loss+1e-8:reason='true replay rejected';break
        if nxt<best:best=nxt;best_cp=newq,newh
        if nxt>=loss-1e-8:reason='true replay tie';break
        q,h=newq,newh
    q,h=best_cp
    # Explicit branch deletion proposals, jointly returning its tickets to always-positive base,
    # true full score decides, no arbitrary dead support. Respect the same total CPU budget.
    trials=[]
    for i in range(1,5):
        if not q[i] or perf_counter()-t>=budget:continue
        p=q.copy();p[0]+=p[i];p[i]=0;z=allscore(G,p,h);trials.append((i,z))
        if z<best:best=z;q=p
    return q,h,dict(base_nats=base,fit_nats=best,fit_sec=perf_counter()-t,iterations=len(log),stop_reason=reason,drop_trials=trials,wire=len(cp(q,h)),cp_sha256=hashlib.sha256(cp(q,h)).hexdigest(),legend=['base','all-suffix counts','longest counts','all-suffix latest','longest latest'])
def source():
    url='https://www.gutenberg.org/cache/epub/8918/pg8918.txt';d=urllib.request.urlopen(url,timeout=30).read();p=re.search(rb'(?m)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n',d);q=re.search(rb'(?m)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',d);assert p and q
    r=d[p.end():q.start()];a,b=r[:262144],r[262144:327680];assert len(a)==262144 and len(b)==65536
    return a,b,dict(raw_size=len(d),raw_sha256=hashlib.sha256(d).hexdigest(),body_size=len(r),body_sha256=hashlib.sha256(r).hexdigest(),base_sha256=hashlib.sha256(a).hexdigest(),fit_sha256=hashlib.sha256(b).hexdigest(),base_bytes=len(a),fit_bytes=len(b),url=url)
def direct():
    global a,b,B,base,G,tab
    t=perf_counter();a,b,meta=source();print(json.dumps(dict(kind='SOURCE',**meta,sec=perf_counter()-t)),flush=True);print(json.dumps(dict(kind='CHECK',exact_direct_counts=tiny_checks())),flush=True)
    tab=count_base(a);B,ticket,stats=base_trace(b,tab);base=encode_base(tab,ticket);print(json.dumps(dict(kind='BASE',wire=len(base),cp_sha256=hashlib.sha256(base).hexdigest(),blend=ticket,contexts=len(tab),depth=max(map(len,tab)),**stats,wall=perf_counter()-t)),flush=True)
    G=[];stat=Counter()
    for i in range(0,len(b),PAGE):
        graph0,s=graph(b[i:i+PAGE],B[i:i+PAGE]);G.append(graph0);stat.update(s)
    print(json.dumps(dict(kind='GRAPH',**stat,wall=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
    q,h,fit=train(G,100.);print(json.dumps(dict(kind='DIRECT_FINAL',q=q,h=h,head_b64=base64.b64encode(cp(q,h)).decode(),**fit,wall=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
    return b,B,G,q,h,base
def frozen_run():
    # Rebuild frozen direct checkpoint graph on same declared TRAIN only, without refitting native tickets.
    a,b,meta=source();assert meta['raw_sha256']=='4f36b4b697ffd62ccec63117b922a2ac78bf4c45e12ebf931d68d5d34389b265' and meta['fit_sha256']=='7842cea505da04beb3f7b86cc795d7023615814170f13563f84f5d09d2db217b'
    tab=count_base(a);B,ticket,_=base_trace(b,tab);base=encode_base(tab,ticket);assert hashlib.sha256(base).hexdigest()=='c846f7cab77c3e36686ba7e16840d5f1946ac96d1733dbb18969b6f80099085a'
    G=[graph(b[i:i+PAGE],B[i:i+PAGE])[0]for i in range(0,len(b),PAGE)]
    q,h=[233,19,1,2,1],234;assert hashlib.sha256(cp(q,h)).hexdigest()=='c51b38aa6995642e8d4aa78b62a4c02007e7f66be95d3bde121a07414e750200'
    return b,B,G,q,h,base
if __name__=='__main__':
    direct()
