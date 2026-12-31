"""Fresh raw legal-corpus relational template induction. Untyped variable spans, no domain regex.
Imports shared suffix/direct/source-graph utilities. All archive/query counts causal; future bytes only observed training likelihood.
"""
import numpy as np,math,time,hashlib,json,base64,resource,bisect,itertools
from collections import defaultdict,Counter
from pretrain_architecture_replenish_20261231 import allpages,var,PAGE
from pretrain_architecture_unsegmented_20261231 import row_law,lcp_matrix,logsum
from pretrain_architecture_unsegmented_alias_20261231 import posterior_graph,compose_hit,lse,extra_transfer,score_grid
def suffix_lcp(x):
    n=len(x);sa=list(range(n));r=list(map(int,x));k=1
    while k<n:
        sa.sort(key=lambda i:(r[i],r[i+k]if i+k<n else -1));a=[0]*n;g=0
        for j in range(1,n):
            i=sa[j-1];l=sa[j];g+=int((r[i],r[i+k]if i+k<n else -1)!=(r[l],r[l+k]if l+k<n else -1));a[l]=g
        r=a
        if g==n-1:break
        k*=2
    rank=np.empty(n,np.int64)
    for i,j in enumerate(sa):rank[j]=i
    L=np.zeros(n,np.int64);k=0
    for i in range(n):
        j=int(rank[i])
        if not j:k=0;continue
        s=sa[j-1]
        while i+k<n and s+k<n and x[i+k]==x[s+k]:k+=1
        L[j]=k
        if k:k-=1
    return rank,L
class LCE:
    def __init__(self,x):
        self.n=n=len(x);self.rank,L=suffix_lcp(x);K=n.bit_length();S=np.empty((K,n),np.int64);S[0]=L
        for i in range(1,K):
            m=1<<(i-1);S[i]=S[i-1];S[i,:n-m]=np.minimum(S[i-1,:n-m],S[i-1,m:])
        self.S=S;self.log=np.array([max(0,i.bit_length()-1)for i in range(n+1)],np.int64)
    def __call__(self,a,b):
        a=np.asarray(a,np.int64);b=np.asarray(b,np.int64);x=self.rank[a];y=self.rank[b];u=np.minimum(x,y);v=np.maximum(x,y);d=v-u;k=self.log[d];j=np.minimum(u+1,self.n-1)
        z=np.minimum(self.S[k,j],self.S[k,v-(1<<k)+1]);return np.where(d,z,self.n-a)
def repeat_lengths(pages,reverse=False):
    X=[];starts=[]
    for raw in pages:starts.append(len(X));X.extend(raw[::-1]if reverse else raw);X.append(256)
    rank,L=suffix_lcp(X);R=np.maximum(L,np.r_[L[1:],0]);out=[]
    for p,raw in zip(starts,pages):
        n=len(raw);a=np.minimum(R[rank[p:p+n]],n-np.arange(n))
        out.append(np.r_[0,a[::-1]]if reverse else a)
    return out
def all_occ(raw,s,end=False):
    assert s;i=raw.find(s);a=[]
    while i>=0:a.append(i+len(s)if end else i);i=raw.find(s,i+1)
    return np.asarray(a,np.int64)
MOD=['first all-key count','first longest-key count','first all-key latest','first longest-key latest','all-close all-key count','all-close longest-key count','first no-key count','first no-key latest','all-close no-key count']
def relation_pack(B,E,C,mode,g):
    return b'RLM1'+bytes([mode,g])+b''.join(var(len(x))+x for x in (B,E,C))
def control_pack(B,E,mode,g,h):
    S=(B,E)if B else(E,);return b'ROC1'+bytes([mode,g,h])+b''.join(var(len(x))+x for x in S)
def legal_preflight(RUN):
    st=time.perf_counter();raw,logB,G,q,h,base=RUN;pages=list(allpages(raw));rp=repeat_lengths(pages);rs=repeat_lengths(pages,True);P=[];prop=defaultdict(lambda:[-math.inf,0,0,0,0]);wit=0;new=0;noC=0;noKey=0;visited=0;ops=0;Ecount={};bound=100.
    for pg,page in enumerate(pages):
        n=len(page);F=LCE(page);R=LCE(page[::-1]);ed,beta,visit=posterior_graph(G[pg],q,h);z=np.r_[0.,np.cumsum(logB[pg*PAGE:pg*PAGE+n])]
        P.append((ed,beta,visit,z,F,R));old=defaultdict(list)
        # Only candidate proposals time-limited; all page indices available for actual full score.
        if time.perf_counter()-st>=bound:continue
        for t in range(n):
            bx=page[t];prev=old[bx];old[bx].append(t);visited+=1
            if t<2 or visit[t]<=0 or not prev or rs[pg][t]==0:continue
            if time.perf_counter()-st>=bound:break
            p=np.asarray(prev,np.int64);L=np.minimum(F(t,p),t-p-1);D=G[pg][0][t];maxd=max(1,D[0].shape[1]if D is not None else 0)
            mask=(p>=2)&(L>maxd)&(rs[pg][p]>0);p=p[mask];L=L[mask];ops+=len(prev)
            if not len(p):continue
            new+=1
            v=beta[t+L]-beta[t]-(z[t+L]-z[t])+math.log(visit[t]);i=int(np.argmax(v));e=int(p[i]);d=int(L[i]);candidate=None
            # Shortest actual repeated C which first closes at that old payload end, and fully observed before t.
            for l in range(d,maxd,-1):
                c=e+l;inside=np.arange(e+1,c);cl=1+int(F(c,inside).max())if len(inside)else 1
                if cl<=rp[pg][c]and c+cl<=t:candidate=(l,page[c:c+cl]);break
            if candidate is None:noC+=1;continue
            d,C=candidate;bu=min(e-1,int(rs[pg][e]));eu=min(t-1,int(rs[pg][t]))
            if bu==0 or eu==0:noKey+=1;continue
            a=np.arange(1,bu+1);b=np.arange(1,eu+1);K=R(n-e+a[:,None],n-t+b[None,:]);m=int(K.max())
            if not m:noKey+=1;continue
            payoff=float(beta[t+d]-beta[t]-(z[t+d]-z[t])+math.log(visit[t]));wit+=1
            for x,y in np.argwhere(K==m):
                B=page[e-int(a[x]):e];E=page[t-int(b[y]):t]
                V=prop[B,E,C];V[0]=lse(V[0],payoff);V[1]+=1;V[2]=max(V[2],m);V[3]=max(V[3],d);V[4]=max(V[4],t-e)
    Q=[]
    for (B,E,C),(v,n,k,d,l)in prop.items():
        w=len(relation_pack(B,E,C,0,0))
        if E not in Ecount:Ecount[E]=sum(len(all_occ(p,E,True))for p in pages)
        Q.append((v-math.log(w*max(1,Ecount[E])),B,E,C,n,k,d,l,w))
    Q.sort(reverse=True)
    return pages,P,Q,dict(eligible_new_starts=new,closure_missing=noC,key_missing=noKey,witness_starts=wit,proposal_count=len(Q),considered_raw_starts=visited,endpoint_pair_visits=ops,distinct_query_anchors=len(Ecount),prep_s=time.perf_counter()-st)
def pair_weights(K,nC,mode):
    if not len(K):return np.zeros(0)
    m=int(K.max())
    if not m:return np.zeros_like(K,dtype=float)
    C=np.bincount(K,weights=nC,minlength=m+1);D=np.cumsum(C[::-1])[::-1]
    if mode%4==0:
        u=np.r_[0.,np.cumsum(1/D[1:])]/m;w=u[K]
    elif mode%4==1:w=(K==m).astype(float)/C[m]
    elif mode%4==2:
        z=np.maximum.accumulate(K[::-1]);w=np.diff(np.r_[0,z])[::-1]/m
    else:
        w=np.zeros(len(K));w[np.flatnonzero(K==m)[-1]]=1
    assert abs(float((w*nC).sum())-1)<1e-9
    return w
def relation_src(mode,t,Blen,Elen,Clen,be,cs,P):
    ed,beta,visit,z,F,R=P;n=len(ed);U=t-Clen;E=t-Elen;c=cs[cs<=U];p=be[be<U]
    first=mode in (0,1,2,3,6,7);addressed=mode<6
    if addressed:
        if E<=0:return None
        p=p[p>Blen]
    if not len(p)or not len(c):return None
    i=np.searchsorted(c,p,side='right');good=i<len(c);p=p[good];i=i[good]
    if not len(p):return None
    if addressed:
        k=R(n-(p-Blen),n-E);good=k>0;p=p[good];i=i[good];k=k[good]
    else:k=np.ones(len(p),np.int64)
    if not len(p):return None
    nC=np.ones(len(p),np.int64)if first else len(c)-i
    m=mode if mode<6 else {6:0,7:3,8:0}[mode]
    w=pair_weights(k,nC,m);L=F(t,p);dterm=n-t;out=defaultdict(float);aged=0
    for j,e in enumerate(p):
        if w[j]==0 or not L[j]:continue
        e=int(e);cap=int(L[j]);a=int(i[j]);d0=int(c[a])-e
        if first:
            d=min(d0,dterm)
            if cap>=d:out[d]+=float(w[j])
        else:
            # All matched complete values before terminal, then complete+pending terminal prefix exactly once.
            hi=min(e+cap,e+dterm-1,U);j2=np.searchsorted(c,hi,side='right')
            for x in c[a:j2]:out[int(x)-e]+=float(w[j])
            if cap>=dterm:
                nn=len(c)-np.searchsorted(c,e+dterm,side='left');out[dterm]+=float(w[j])*nn
    return dict(out),dict(eligible_values=int(nC.sum()),max_key=int(k.max()),oldest=int(t-p[0]),latest=int(t-p[-1]))
def transfer(t,src,P,H,old):
    if src is None:return old
    if not src[0]:return {}
    ed,beta,vi,z,F,R=P;D={}
    for d,m in src[0].items():
        if not m:continue
        j=t+d;s=math.log(m)+beta[j]-beta[t]-(z[j]-z[t])
        for u,p in H[j].items():
            if p:D[u]=lse(D.get(u,-math.inf),float(s)+math.log(p))
    return D
def gate_grid(trig,H,old,new):
    n=len(H)-1;nodes=sorted(trig)+[n];ix={t:i for i,t in enumerate(nodes)};V=np.full((len(nodes),256),-math.inf);l0=np.log1p(-np.arange(256)/256);l1=np.full(256,-math.inf);l1[1:]=np.log(np.arange(1,256)/256)
    for j,p in H[0].items():
        if p:V[ix[j]]=math.log(p)
    for i,t in enumerate(nodes[:-1]):
        for j in set(old[t])|set(new[t]):
            w=np.logaddexp(old[t].get(j,-math.inf)+l0,new[t].get(j,-math.inf)+l1);V[ix[j]]=np.logaddexp(V[ix[j]],V[i]+w)
    assert abs(V[-1,0])<1e-8
    return V[-1]
def trigger_setup(pages,P,E):
    out=[];ops=0
    for pg,page in enumerate(pages):
        T=all_occ(page,E,True);T=T[T<len(page)]
        if not len(T):continue
        trig=tuple(map(int,T));H,O,r=compose_hit(P[pg][0],trig);ops+=r;out.append((pg,trig,H,O))
    return out,ops
def score_relation(pages,P,setup,B,E,C,mode,details=False):
    v=np.zeros(256);A=Counter()
    for pg,trig,H,O in setup:
        page=pages[pg];be=all_occ(page,B,True);cs=all_occ(page,C);N={}
        for t in trig:
            rr=relation_src(mode,t,len(B),len(E),len(C),be,cs,P[pg]);N[t]=transfer(t,rr,P[pg],H,O[t])
            if rr is not None:
                A['available']+=1;A['matching_starts']+=bool(rr[0]);A['total_old_values']+=rr[1]['eligible_values'];A['key_len_max']=max(A['key_len_max'],rr[1]['max_key']);A['oldest_delay_max']=max(A['oldest_delay_max'],rr[1]['oldest']);A['matching_edges']+=len(rr[0]);A['longest_matched_value']=max(A['longest_matched_value'],max(rr[0],default=0))
        v+=gate_grid(trig,H,O,N)
    i=int(np.argmax(v));return float(v[i]),i,dict(A)
def offset_hist(t,be,Blen,Elen,P,mode):
    ed,beta,visit,z,F,R=P;n=len(ed);a=t-Elen
    if a<=0:return None
    p=be[(be<t)&(be>Blen)]
    if not len(p):return None
    k=R(n-(p-Blen),n-a);p=p[k>0];k=k[k>0]
    if not len(p):return None
    w=pair_weights(k,np.ones(len(p),np.int64),mode);L=np.minimum(F(t,p),t-p);m=int(L.max())
    N=np.bincount(L,weights=w,minlength=m+1);U=np.bincount(L[L==t-p],weights=w[L==t-p],minlength=m+1)
    return np.cumsum(N[::-1])[::-1][1:],U[1:]
def global_hist(t,P,mode,Eends):
    ed,beta,visit,z,F,R=P
    p=np.arange(t)if mode<2 else Eends[Eends<t]
    if mode%2:p=p[-1:]
    if not len(p):return None
    L=np.minimum(F(t,p),t-p);m=int(L.max());N=np.bincount(L,minlength=m+1);U=np.bincount(L[L==t-p],minlength=m+1)
    return np.cumsum(N[::-1])[::-1][1:]/len(p),U[1:]/len(p)
def strong_comp(G,pages,P,setup,B,E,deadline):
    # Stronger cue-only direct control and B/E offset key with its own arbitrary copy stop.
    table=[]
    for m in range(12):
        if time.perf_counter()>deadline:return None,table
        score=np.zeros((256,256))
        for pg,trig,H,O in setup:
            be=all_occ(pages[pg],B,True);ee=all_occ(pages[pg],E,True);pp=P[pg];N={}
            for t in trig:
                if m<4:S=global_hist(t,pp,m,ee)
                elif m<8:
                    z=G[pg][0][t];S=None if z is None else(z[0][m-4],z[1][m-4])
                else:S=offset_hist(t,be,len(B),len(E),pp,m-8)
                N[t]=extra_transfer(t,S,pp[:5],H,O[t])
            score+=score_grid(trig,H,O,N)
        h,g=np.unravel_index(np.argmax(score),score.shape);cp=control_pack(B if m>=8 else b'',E,m,int(g),int(h));raw=float(score[h,g]);table.append(dict(mode=m,raw_gain=raw,gate=int(g),stop=int(h),wire=len(cp),net=raw-len(cp)*8*math.log(2),cp_b64=base64.b64encode(cp).decode()))
    return max(table,key=lambda z:z['net']),table
def replay_relation(pages,P,setup,B,E,C,mode,gate):
    total=0.;tc=gate/256
    for pg,trig,H,O in setup:
        page=pages[pg];be=all_occ(page,B,True);cs=all_occ(page,C);p=P[pg];edges,beta,vi,z,F,R=p;n=len(edges);yes=set(trig);A=np.full(n+1,-math.inf);A[0]=0.
        for t,old in enumerate(edges):
            src=relation_src(mode,t,len(B),len(E),len(C),be,cs,p)if t in yes else None;g=tc if src is not None else 0.
            for j,u in old:
                if u:A[j]=np.logaddexp(A[j],A[t]+math.log(u)+math.log1p(-g))
            if g:
                for d,w in src[0].items():
                    if w:A[t+d]=np.logaddexp(A[t+d],A[t]+math.log(g*w)+beta[t+d]-beta[t]-(z[t+d]-z[t]))
        total+=A[-1]
    return float(total)
def legal_fit(RUN):
    raw,Blog,G,q,h,base=RUN;pages,P,Q,stats=legal_preflight(RUN);print(json.dumps(dict(kind='REL_PREFLIGHT',**stats)),flush=True)
    st=time.perf_counter();deadline=st+100.;best=None;completed=0;strong_done=0;comp_incomplete=0;fits=[];partial=None
    for pr,B,E,C,n,k,d,l,w in Q:
        if time.perf_counter()>deadline:break
        setup,ops=trigger_setup(pages,P,E);a=[]
        for m in range(9):
            if time.perf_counter()>deadline:break
            a.append(score_relation(pages,P,setup,B,E,C,m))
        if len(a)!=9:partial=dict(modes_done=len(a),wire=w);break
        completed+=1;rm=max(range(6),key=lambda i:a[i][0]);cm=max(range(6,9),key=lambda i:a[i][0]);rg,rt,diag=a[rm];cg,ct,diagc=a[cm];net=rg-w*8*math.log(2);cn=cg-w*8*math.log(2);criterion=net-max(0.,cn);ctrl=None;ctable=[]
        if criterion>0:
            ctrl,ctable=strong_comp(G,pages,P,setup,B,E,deadline)
            if ctrl is None:comp_incomplete+=1;criterion=-math.inf
            else:strong_done+=1;criterion=net-max(0.,cn,ctrl['net'])
        v=dict(B=B.hex(),E=E.hex(),C=C.hex(),lengths=[len(B),len(E),len(C)],wire=w,proposal_witness_count=n,proposal_shared_key=k,proposal_value_len=d,proposal_delay=l,mode=MOD[rm],gate=rt,raw_gain=rg,no_address_mode=MOD[cm],no_address_raw_gain=cg,no_address_gate=ct,net=net,criterion=criterion if math.isfinite(criterion) else None,source_diag=diag,control_diag=diagc,hit_ops=ops,all_capture_modes=dict(zip(MOD,a)),strong_control=ctrl,strong_table=ctable,cp_b64=base64.b64encode(relation_pack(B,E,C,rm,rt)).decode())
        fits.append(v);print(json.dumps(dict(kind='REL_PAIR',**v),sort_keys=True),flush=True)
        if best is None or criterion>best[0]:best=(criterion,B,E,C,rm,rt,rg,cm,ct,cg,setup,v)
    out=dict(preflight=stats,completed=completed,remaining=len(Q)-completed,strong_done=strong_done,strong_incomplete=comp_incomplete,partial=partial,fit_sec=time.perf_counter()-st,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if best:
        c,B,E,C,rm,rt,rg,cm,ct,cg,S,v=best;x=replay_relation(pages,P,S,B,E,C,rm,rt);y=replay_relation(pages,P,S,B,E,C,cm,ct);assert abs(x-rg)<1e-7 and abs(y-cg)<1e-7;out['best']=dict(**v,replay_address=x,replay_no_address=y)
    print(json.dumps(dict(kind='REL_FINAL',**out),sort_keys=True),flush=True);return out

def tiny_rel_checks():
    from fractions import Fraction as Q
    import random
    g=random.Random(2);num=0
    for raw in [b'ab:x!ab;zzab:y!ab;qq',b'aaaabaabbabaaa',b'abcdef',bytes(g.randrange(97,102)for _ in range(24))]:
        n=len(raw);F=LCE(raw);R=LCE(raw[::-1]);P=([None]*n,None,None,None,F,R)
        for i in range(n):
            for j in range(n):
                w=0
                while i+w<n and j+w<n and raw[i+w]==raw[j+w]:w+=1
                assert int(F(i,j))==w;num+=1
        anchors=sorted(set(raw))
        for mb,me,mc in itertools.product(anchors,repeat=3):
            B,E,C=map(lambda x:bytes([x]),(mb,me,mc));be=all_occ(raw,B,True);cs=all_occ(raw,C)
            for t in all_occ(raw,E,True):
                t=int(t)
                if t==n:continue
                for mode in range(9):
                    ww=defaultdict(Q);A=defaultdict(list);first=mode in (0,1,2,3,6,7);address=mode<6
                    for p in be[be<t]:
                        p=int(p);cc=[int(c)for c in cs if p<c and c+1<=t]
                        if not cc:continue
                        if first:cc=cc[:1]
                        if not address:ks=(1,)
                        else:ks=tuple(k for k in range(1,min(p-1,t-1)+1)if raw[p-1-k:p-1]==raw[t-1-k:t-1])
                        for k in ks:
                            for c in cc:A[k].append((p,c))
                    if not A:assert relation_src(mode,t,1,1,1,be,cs,P)is None;num+=1;continue
                    keys=sorted(A)
                    if mode in (1,3,5):keys=keys[-1:]
                    for k in keys:
                        V=A[k]
                        if mode in (2,3,7):V=[max(V,key=lambda pc:(pc[1],pc[0]))]
                        for p,c in V:ww[raw[p:c]]+=Q(1,len(keys)*len(V))
                    Z=defaultdict(Q)
                    for y,v in ww.items():
                        d=min(len(y),n-t)
                        if raw[t:t+d]==y[:d]:Z[d]+=v
                    actual,info=relation_src(mode,t,1,1,1,be,cs,P)
                    assert set(Z)==set(actual)and all(abs(float(v)-actual[k])<1e-10 for k,v in Z.items()),(mode,t,Z,actual)
                    num+=1
    return num

def frozen_legal():
    # Reproduce the frozen direct checkpoint and same TRAIN graph only, not a fresh held-out experiment.
    import urllib.request,re
    from pretrain_architecture_replenish_20261231 import count_base,base_trace,encode_base
    from pretrain_architecture_unsegmented_20261231 import graph,cp
    url='https://www.gutenberg.org/cache/epub/18637/pg18637.txt';d=urllib.request.urlopen(url,timeout=30).read();assert hashlib.sha256(d).hexdigest()=='042e0b1370d69d6b76cdd10ec705ae7a95cd4a9000b4998770628788a492f933'
    p=re.search(rb'(?m)^\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n',d);r=re.search(rb'(?m)^\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',d);assert p and r
    x=d[p.end():r.start()];a,b=x[:262144],x[262144:327680];assert hashlib.sha256(b).hexdigest()=='375602b2de6511b770f28949b182307859ab740a0401b5068e866c0ae71b7b18'
    T=count_base(a);B,g,stats=base_trace(b,T);base=encode_base(T,g);assert hashlib.sha256(base).hexdigest()=='b0339e689a2f0918b2eefb6de11149d5d361ae3dc02a7da91560a3f922dbd246'
    G=[graph(b[i:i+PAGE],B[i:i+PAGE])[0]for i in range(0,len(b),PAGE)];q,h=[230,20,2,2,2],232;assert hashlib.sha256(cp(q,h)).hexdigest()=='5b6f52c94030580ce89b2cc1f68267ec2edee128f94f06f92e91ae3b540d67a1'
    return b,B,G,q,h,base
if __name__=='__main__':
    print(json.dumps(dict(kind='TINY_CHECK',rational_source_and_LCE=tiny_rel_checks())),flush=True)
    legal_fit(frozen_legal())
