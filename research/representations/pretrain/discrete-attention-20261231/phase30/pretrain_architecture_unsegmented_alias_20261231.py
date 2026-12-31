"""Unsegmented learned address-pair proposal and exact full-grid (float arithmetic) observed likelihood selector.
Uses frozen posterior graph of trained all-suffix baseline. No reserve input.
"""
from collections import defaultdict,Counter
import numpy as np
import math,time,json,hashlib,struct,resource,base64
from pretrain_architecture_replenish_20261231 import allpages,var,PAGE
from pretrain_architecture_unsegmented_20261231 import lcp_matrix,row_law,logsum,frozen_run
def lse(a,b):
    if a==-math.inf:return b
    if b==-math.inf:return a
    if a<b:a,b=b,a
    return a+math.log1p(math.exp(b-a))
def cue_index(raw):
    # Shared TRAIN end-position classes; sentinel greater than all raw bytes prevents cross-page key material.
    to=[{}];link=[-1];length=[0];last=0;P=[]
    def add(x):
        nonlocal last
        s=len(to);to.append({});link.append(0);length.append(length[last]+1);p=last
        while p>=0 and x not in to[p]:to[p][x]=s;p=link[p]
        if p>=0:
            q=to[p][x]
            if length[p]+1==length[q]:link[s]=q
            else:
                c=len(to);to.append(to[q].copy());link.append(link[q]);length.append(length[p]+1)
                while p>=0 and to[p].get(x)==q:to[p][x]=c;p=link[p]
                link[s]=link[q]=c
        last=s;return s
    for page in allpages(raw):
        p=[-1];p.extend(add(x)for x in page);P.append(p);add(256)
    K={};O=defaultdict(lambda:defaultdict(list));A=[]
    for pg,page in enumerate(allpages(raw)):
        C=[[]for _ in page]
        for t in range(1,len(page)):
            s=P[pg][t]
            while s:
                lo=length[link[s]]+1
                if lo<=t:
                    x=page[t-lo:t]
                    if s in K:assert K[s]==x
                    else:K[s]=x
                    O[s][pg].append(t);C[t].append(s)
                s=link[s]
        A.append(C)
    # Repeated literal query addresses, not labels. Single occurrences excluded from this finite repeated-address proposal family.
    support={s:sum(map(len,o.values()))for s,o in O.items()};O={s:{p:np.asarray(a,np.int64)for p,a in O[s].items()}for s,n in support.items()if n>=2}
    C=sorted(O);K={s:K[s]for s in C};A=[[tuple(s for s in q if s in O)for q in x]for x in A]
    return K,O,A,{s:support[s] for s in C},dict(sam_states=len(to),repeat_cues=len(K),cue_occurrences=sum(support[s]for s in C),max_key_bytes=max(map(len,K.values())))
def posterior_graph(g,q,h):
    R,B=g;n=len(R);mix=np.asarray(q)/256;b=math.log(mix[0]);beta=np.full(n+1,-math.inf);beta[n]=0.;edges=[None]*n
    for t in range(n-1,-1,-1):
        r=R[t];v=b if r is not None else 0.;logs={t+1:v}
        if r is not None and len(r[2]):
            m,_,_=row_law(r,t,n,mix,h/256)
            for d,z in zip(r[2],m):
                if math.isfinite(z):u=int(t+d);logs[u]=lse(logs.get(u,-math.inf),float(z))
        beta[t]=logsum(np.array([v+beta[j]for j,v in logs.items()]))
        edges[t]=tuple((j,math.exp(v+beta[j]-beta[t]))for j,v in sorted(logs.items()))
        assert abs(sum(v for j,v in edges[t])-1)<1e-10
    a=np.zeros(n+1);a[0]=1.
    for t,r in enumerate(edges):
        for j,v in r:a[j]+=a[t]*v
    assert abs(a[-1]-1)<1e-8
    return edges,beta,a
def support_cap_log(d,forced):
    # Maximum single-atom completed payoff over a continuous stop ticket, only a proposal.
    if forced or d==1:return 0.
    return -math.log(d)+(d-1)*math.log1p(-1/d)
def proposal(raw,B,G,q,h):
    st=time.perf_counter();K,O,A,support,stats=cue_index(raw);C=defaultdict(lambda:[-math.inf,0]);P=[];newstarts=0;maxnew=0;sumdelay=0;maxdelay=0;pair_updates=0
    for pg,page in enumerate(allpages(raw)):
        n=len(page);edge,beta,visit=posterior_graph(G[pg],q,h);z=np.r_[0.,np.cumsum(B[pg*PAGE:pg*PAGE+n])]
        b,D=lcp_matrix(page);sparse=[None]*n
        for t in range(1,n):
            L=np.minimum(D[t,:t].astype(np.int64),t-np.arange(t));e=np.flatnonzero(L);ell=L[e];sparse[t]=(e.astype(np.uint16),ell.astype(np.uint16))
            if not A[pg][t] or not len(e) or visit[t]<=0:continue
            dmax=G[pg][0][t][0].shape[1] if G[pg][0][t] is not None else 0
            J=np.flatnonzero((ell>max(1,dmax))&(e>0))
            if not len(J):continue
            # Select actual strongest one supported new-length positive witness, no question/answer annotations.
            p=-math.inf;chosen=None
            for j in J:
                o=int(e[j]);d=int(ell[j])
                if not A[pg][o]:continue
                w=math.log(visit[t])+beta[t+d]-beta[t]-(z[t+d]-z[t])+support_cap_log(d,o+d==t or t+d==n)
                if w>p or(w==p and o>chosen[0]):p=w;chosen=(o,d)
            if chosen is None:continue
            o,d=chosen;newstarts+=1;maxnew=max(maxnew,d);sumdelay+=t-o;maxdelay=max(maxdelay,t-o)
            for x in A[pg][t]:
                for y in A[pg][o]:
                    if x==y or K[x].endswith(K[y])or K[y].endswith(K[x]):continue
                    a=min(x,y);b=max(x,y);v=C[a,b];v[0]=lse(v[0],float(p));v[1]+=1;pair_updates+=1
        P.append((edge,beta,visit,z,sparse))
    M=[]
    for (a,b),(v,n) in C.items():
        c=len(alias_pack(K[a],K[b],0,0,0))
        # Witness priority divided by actual cue visits and wire: proposal only, not certified global max.
        M.append((v-math.log(c*(support[a]+support[b])),a,b,n,c,v))
    M.sort(reverse=True)
    return K,O,P,M,dict(**stats,new_support_starts=newstarts,max_new_payload=maxnew,mean_witness_delay=sumdelay/newstarts if newstarts else None,max_delay=maxdelay,unique_pair_proposals=len(M),pair_updates=pair_updates,preflight_s=time.perf_counter()-st)
def compose_hit(edges,trig):
    n=len(edges);ids=set(trig);hit=[None]*(n+1);hit[n]={n:1.};ops=0
    for t in range(n-1,-1,-1):
        if t in ids:hit[t]={t:1.};continue
        z=defaultdict(float)
        for j,p in edges[t]:
            if p:
                for d,v in hit[j].items():z[d]+=p*v;ops+=1
        hit[t]=dict(z)
    out={}
    for t in trig:
        z=defaultdict(float)
        for j,p in edges[t]:
            for d,v in hit[j].items():z[d]+=p*v;ops+=1
        out[t]={d:math.log(v)for d,v in z.items()if v>0}
    return hit,out,ops
def source_hist(pos,E,t):
    if not len(E):return None
    if pos is None:return np.zeros(0),np.zeros(0)
    e,l=pos;i=np.searchsorted(E,e);ok=(i<len(E));good=np.flatnonzero(ok);ok[good]=E[i[good]]==e[good]
    e=e[ok].astype(np.int64);l=l[ok].astype(np.int64)
    if not len(l):return np.zeros(0),np.zeros(0)
    m=int(l.max());N=np.bincount(l,minlength=m+1);f=np.bincount(l[l==t-e],minlength=m+1)
    return np.cumsum(N[::-1])[::-1][1:]/len(E),f[1:]/len(E)
MODES=['global count','global latest','own count','own latest','direct all counts','direct longest counts','direct all latest','direct longest latest','alias count','alias latest']
def hist_mode(mode,t,A,B,R,pos):
    # t is trigger matching exactly one cue; ALL variants same causal trigger set.
    a=A[A<t];b=B[B<t]
    if mode<2:E=np.arange(t) # global substring continuation control; even beginning e=0 allowed
    elif mode<4:E=a if t in A else b
    elif mode<8:
        r=R[t]
        return None if r is None else (r[0][mode-4],r[1][mode-4])
    else:E=np.unique(np.r_[a,b])
    if mode%2:E=E[-1:]
    return source_hist(pos,E,t)
def extra_transfer(t,stats,p,hit,old):
    if stats is None:return {d:np.full(256,v)for d,v in old.items()}
    N,F=stats;HO=np.arange(256)/256;logh=np.log1p(-HO);edge,beta,a,z,sp=p;n=len(edge);out={}
    for i,(u,v) in enumerate(zip(N,F)):
        if not u:continue
        d=i+1;j=t+d;v=min(u,v)
        with np.errstate(divide='ignore'):
            a=(d-1)*logh+np.log(np.full(256,u)if j==n else v+HO*(u-v))+beta[j]-beta[t]-(z[j]-z[t])
        for k,p0 in hit[j].items():
            if p0:out[k]=np.logaddexp(out.get(k,-math.inf),a+math.log(p0))
    return out
def score_grid(trig,hit,old,new):
    n=len(hit)-1;nodes=sorted(trig)+[n];ix={t:i for i,t in enumerate(nodes)}
    # Work scratch fit within one actual raw-page LCP buffer. No output quality/physical speed claim for this proxy.
    block=max(1,min(256,((n+1)**2*2)//(len(nodes)*256*8)));R=np.zeros((256,256));lg=np.full(256,-math.inf);lg[1:]=np.log(np.arange(1,256)/256);lb=np.log1p(-np.arange(256)/256)
    for lo in range(0,256,block):
        hi=min(lo+block,256);A=np.full((len(nodes),hi-lo,256),-math.inf)
        for d,p in hit[0].items():
            if p:A[ix[d]]=math.log(p)
        for i,t in enumerate(nodes[:-1]):
            for j in set(old[t])|set(new[t]):
                o=old[t].get(j,-math.inf);z=new[t].get(j,None);w=o+lb[None,:] if z is None else np.logaddexp(o+lb[None,:],z[lo:hi,None]+lg[None,:]);A[ix[j]]=np.logaddexp(A[ix[j]],A[i]+w)
        R[lo:hi]=A[-1]
    assert np.max(abs(R[:,0]))<1e-8
    return R
def pair_fit(G,K,O,P,a,b,deadline):
    setup=[];ops=0
    for pg in sorted(set(O[a])|set(O[b])):
        A=O[a].get(pg,np.zeros(0,np.int64));B=O[b].get(pg,np.zeros(0,np.int64));trig=tuple(map(int,np.unique(np.r_[A,B])));p=P[pg]
        if not trig:continue
        hit,old,steps=compose_hit(p[0],trig);ops+=steps;setup.append((pg,A,B,trig,hit,old))
    def one(mode):
        r=np.zeros((256,256));upper=np.zeros(256);ready=[]
        for pg,A,B,trig,hit,old in setup:
            R=G[pg][0];p=P[pg];new={}
            for t in trig:
                s=hist_mode(mode,t,A,B,R,p[4][t]);new[t]=extra_transfer(t,s,p,hit,old[t])
                if new[t]:upper+=np.maximum(0,np.logaddexp.reduce(np.array(list(new[t].values())),axis=0))
            ready.append((trig,hit,old,new))
        cap=float(np.max(upper))
        # Safe real-law upper bound from nonnegative outgoing row sums; floating approximation used only as a proposal stop.
        for trig,hit,old,new in ready:r+=score_grid(trig,hit,old,new)
        p=np.unravel_index(np.argmax(r),r.shape);return float(r[p]),int(p[1]),int(p[0]),cap
    values=[]
    for m in list(range(8))+[8,9]:
        if time.perf_counter()>deadline:return None,dict(hit_ops=ops,partial_modes=values)
        v=one(m);values.append(v)
    c=max(range(8),key=lambda i:values[i][0]);aidx=max((8,9),key=lambda i:values[i][0])
    return (aidx,values[aidx],c,values[c]),dict(hit_ops=ops,modes=dict(zip(MODES,values)))
def replay_pair(raw,B,G,q,h,K,O,P,a,b,mode,ticket,haz):
    # Independent uncompressed full edited posterior graph replay, exact same observation likelihood (FP).
    total=0.;rows=0;postnative=0.;ld=0.;oldages=0.
    for pg in sorted(set(O[a])|set(O[b])):
        A=O[a].get(pg,np.zeros(0,np.int64));C=O[b].get(pg,np.zeros(0,np.int64));trig=set(map(int,np.unique(np.r_[A,C])));p=P[pg];edge,beta,ap,z,sp=p;n=len(edge);F=np.full(n+1,-math.inf);F[0]=0.;g=ticket/256;hh=haz/256
        for t,r in enumerate(edge):
            st=hist_mode(mode,t,A,C,G[pg][0],sp[t]) if t in trig else None
            v=math.log1p(-g)if st is not None else 0.
            for d,w in r:
                if w:F[d]=np.logaddexp(F[d],F[t]+v+math.log(w))
            if st is not None and g:
                N,E=st
                for i,(u,w) in enumerate(zip(N,E)):
                    if not u:continue
                    d=i+1;j=t+d;f=u if j==n else w+hh*max(0,u-w)
                    if f:
                        S=(d-1)*math.log1p(-hh)+math.log(f)+beta[j]-beta[t]-(z[j]-z[t])
                        F[j]=np.logaddexp(F[j],F[t]+math.log(g)+S)
                rows+=1
        total+=F[n]
    return total,rows
def alias_fit(RUN):
    raw,B,G,q,h,base=RUN;K,O,P,M,st=proposal(raw,B,G,q,h);print(json.dumps(dict(kind='ALIAS_PREFLIGHT',**st)),flush=True)
    t=time.perf_counter();deadline=t+100.;results=[];partial=None;best=None
    for v,a,b,n,w,c in M:
        if time.perf_counter()>=deadline:break
        r,s=pair_fit(G,K,O,P,a,b,deadline)
        if r is None:partial=dict(wire=w,query_occs=sum(len(x)for x in O[a].values())+sum(len(x)for x in O[b].values()),**s);break
        am,ar,cm,cr=r;wire=w;delta=ar[0]-max(cr[0],wire*8*math.log(2));J=dict(pair=[K[a].hex(),K[b].hex()],key_lengths=[len(K[a]),len(K[b])],support_witness=n,code_wire=wire,alias_mode=MODES[am],alias_gain=ar[0],alias_gate=ar[1],alias_stop=ar[2],best_control_mode=MODES[cm],control_gain=cr[0],control_gate=cr[1],control_stop=cr[2],paired_advantage=ar[0]-cr[0],net_gain_vs_off=ar[0]-wire*8*math.log(2),upper_proposal=v,**s)
        print(json.dumps(dict(kind='PAIR',**J,wall=time.perf_counter()-t)),flush=True);results.append(J)
        if best is None or delta>best[0]:best=delta,a,b,am,ar,cm,cr,J
    out=dict(considered=len(results),remaining=len(M)-len(results),partial=partial,fit_sec=time.perf_counter()-t,preflight=st,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if best:
        v,a,b,am,ar,cm,cr,J=best;ka,na=replay_pair(raw,B,G,q,h,K,O,P,a,b,am,ar[1],ar[2]);kc,nc=replay_pair(raw,B,G,q,h,K,O,P,a,b,cm,cr[1],cr[2]);assert abs(ka-ar[0])<1e-7 and abs(kc-cr[0])<1e-7
        ap=alias_pack(K[a],K[b],am,ar[1],ar[2]);cp=alias_pack(K[a],K[b],cm,cr[1],cr[2]);assert len(ap)==len(cp)==J['code_wire'];out['best']=dict(**J,alias_cp_b64=base64.b64encode(ap).decode(),control_cp_b64=base64.b64encode(cp).decode(),replay_alias_gain=ka,replay_control_gain=kc,alias_available_starts=na,control_available_starts=nc)
    print(json.dumps(dict(kind='ALIAS_FINAL',**out),sort_keys=True),flush=True);return out

def alias_pack(u,v,mode,gate,h):
    return b'ASA1'+bytes([mode,gate,h])+var(len(u))+u+var(len(v))+v
def hit_check():
    edge=[((i+1,1.),)if i==5 else ((i+1,.4),(i+2,.6))for i in range(6)]
    trig=[1,3];hit,old,_=compose_hit(edge,trig);H=np.arange(256)/256;raw={t:{t+1:1+H,t+2:.25+H/3}for t in trig};n={}
    for t,ex in raw.items():
        z={}
        for j,U in ex.items():
            for d,p in hit[j].items():z[d]=z.get(d,0)+p*U
        n[t]={d:np.log(v)for d,v in z.items()}
    grid=score_grid(trig,hit,old,n);c=0
    for h in (0,127,255):
        for g in (0,131,255):
            T=[0.] * 7;T[0]=1.;k=g/256
            for i,rows in enumerate(edge):
                for j,p in rows:T[j]+=T[i]*p*((1-k)if i in trig else 1.)
                if i in trig:
                    for j,p in raw[i].items():T[j]+=T[i]*k*p[h]
            assert abs(math.log(T[-1])-grid[h,g])<1e-12;c+=1
    return c

if __name__=='__main__':
    print(json.dumps(dict(kind='HIT_CHECK',count=hit_check())),flush=True);alias_fit(frozen_run())
