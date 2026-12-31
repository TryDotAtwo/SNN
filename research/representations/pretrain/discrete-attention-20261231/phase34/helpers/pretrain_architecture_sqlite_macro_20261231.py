"""Raw variable macro language: proposal by paired raw mismatch anti-unification;
proper unbounded variable sources and exact complete/censored macro path law.
FIT statistical implementation uses log-space float likelihood (not a certified sign).
"""
from collections import defaultdict,Counter
from math import log,exp,log1p
import numpy as np,math,time,hashlib,struct
LN2=math.log(2)
PAGE=1024  # prospective measured raw context resource, not a semantic delimiter
def var(n):
    a=[]
    while n>=128:a.append((n&127)|128);n>>=7
    return bytes(a+[n])
def wire(cue,P,tied=True,q=None,g=1,direct=False):
    o=bytearray(b'MDR1'if direct else b'MAC1')+bytes([int(tied)])+var(len(cue))+cue+var(len(P))
    for a in P:
        if isinstance(a,int):o+=b'\x00'+(var(a)if tied else b'')
        else:o+=b'\x01'+var(len(a))+a
    q=[256,0,0,0,0,0]if q is None else list(q)
    assert len(q)==6 and sum(q)==256 and 0<=g<=255
    return bytes(o)+bytes([g])+b''.join(var(int(x))for x in q[1:])
def lsum(x):
    return float(np.logaddexp.reduce(x))if len(x)else -math.inf

def propose(raw,B,doc=0):
    # Equal-length witness alignments only, unrestricted raw variables in
    # the resulting runtime program. Nearest previous equal mismatch pair
    # is a proposal heuristic, not complete MDL architecture search.
    a=np.frombuffer(raw,np.uint8);n=len(a);out={};counts=Counter()
    for d in range(1,n):
        same=a[:-d]==a[d:]
        runs=np.r_[0,1+np.flatnonzero(same[:-1]!=same[1:]),n-d]
        X=[(int(l),int(r),bool(same[l]))for l,r in zip(runs[:-1],runs[1:])]
        last={}
        for j,(l,r,eq)in enumerate(X):
            if eq:continue
            k=(raw[l:r],raw[l+d:r+d]);i=last.get(k);last[k]=j
            if i is None or i==0 or not X[i-1][2]:continue
            st=X[i][0];en=X[j+1][1]if j+1<len(X)and X[j+1][2]else r
            c=raw[X[i-1][0]:st]
            # two disjoint raw witness regions incl cue; retain actual
            # shared preceding run as causal cue, not target gate.
            if en-X[i-1][0]>d:continue
            P=[];ids={};seen=set();s0=s1=0.;z=0
            for p,q,e in X[i:j+1+int(j+1<len(X)and X[j+1][2])]:
                if e:
                    P.append(raw[p:q]);s0-=sum(B[p:q]);s1-=sum(B[p+d:q+d]);z+=q-p
                else:
                    v=(raw[p:q],raw[p+d:q+d])
                    k0=ids.setdefault(v,len(ids));P.append(k0)
                    if k0 in seen:
                        s0-=sum(B[p:q]);s1-=sum(B[p+d:q+d]);z+=q-p
                    else:
                        seen.add(k0);s0-=log((q-p)*(q-p+1));s1-=log((q-p)*(q-p+1))
            P=tuple(P)
            if not z or not any(isinstance(x,bytes)for x in P):continue
            key=(c,P);v=out.setdefault(key,{})
            v[(doc,st)]=max(s0,v.get((doc,st),-math.inf));v[(doc,st+d)]=max(s1,v.get((doc,st+d),-math.inf))
            counts['proposal_occurrences']+=1
    counts['distinct']=len(out)
    return out,counts

class Page:
    def __init__(self,raw,B):
        self.raw=raw;self.B=np.asarray(B,float);self.S=np.r_[0.,np.cumsum(self.B)];n=len(raw);self.n=n
        a=np.frombuffer(raw,np.uint8);D=np.zeros((n+1,n+1),np.uint16)
        for t in range(n-1,-1,-1):D[t,:n]=np.where(a[t]==a,D[t+1,1:]+1,0)
        self.NF=[];old=np.zeros(n+1,np.uint16)
        for t in range(n):
            # Modes: all-old start, uniform suffix-length count, longest
            # count, uniform suffix-length latest, longest latest.
            if not t:self.NF.append((None,[False]*5));continue
            L=np.minimum(D[t,:t].astype(int),t-np.arange(t));md=int(L.max())
            vals=[(L,np.ones(t)/t,L==t-np.arange(t))];avail=[True]
            k=np.zeros_like(old);k[1:]=np.where(a[t-1]==a,old[:-1]+1,0);old=k
            ends=np.flatnonzero(k[1:t])+1
            if len(ends):
                K=k[ends].astype(int);L=np.minimum(D[t,ends].astype(int),t-ends);m=int(K.max());md=max(md,int(L.max()));C=np.bincount(K,minlength=m+1);A=np.cumsum(C[::-1])[::-1]
                U=np.r_[0.,np.cumsum(1./A[1:])]/m
                w1=U[K];w2=(K==m).astype(float)/C[m]
                v=np.maximum.accumulate(K[::-1]);w3=np.diff(np.r_[0,v])[::-1]/m
                w4=np.zeros(len(K));w4[np.flatnonzero(K==m)[-1]]=1.
                for w in [w1,w2,w3,w4]:vals.append((L,w,L==t-ends));avail.append(True)
            else:
                vals+=[None]*4;avail += [False]*4
            N=np.zeros((5,md+1));F=N.copy()
            for i,v in enumerate(vals):
                if v is None:continue
                L,w,cap=v
                N[i]=np.cumsum(np.bincount(L,weights=w,minlength=md+1)[::-1])[::-1]
                F[i]=np.bincount(L[cap],weights=w[cap],minlength=md+1)
            self.NF.append(((N,F),avail))
        self.cache={}
    def source(self,p,d,kind):
        # Relative complete vs strict tail vs censored prefix atom.
        # Proper length prior survival 1/d, complete 1/[d(d+1)].
        key=(p,d,kind)
        if key in self.cache:return self.cache[key]
        assert 1<=d<=self.n-p
        fresh={'complete':1/(d*(d+1)),'strict':1/(d+1),'prefix':1/d}[kind]
        z=np.full(6,math.log(fresh));NF,A=self.NF[p]
        if NF is not None:
            N,F=NF
            for j,on in enumerate(A):
                if not on:continue
                v=0.
                if d<N.shape[1]:
                    u=max(0.,N[j,d]-F[j,d])
                    v={'complete':u/(d*(d+1))+F[j,d]/d,'strict':u/(d+1),'prefix':N[j,d]/d}[kind]
                z[j+1]=math.log(v)-(self.S[p+d]-self.S[p])if v>0 else -math.inf
        self.cache[key]=z
        return z
    def direct_rows(self):
        # Base byte (branch 0) + five exact old-copy modes. Unavailable old
        # mode falls back to base byte; no full fresh segments in global direct.
        R=[]
        for p,(NF,A)in enumerate(self.NF):
            dmax=min(self.n-p,NF[0].shape[1]-1)if NF else 0
            V=np.full((max(1,dmax),6),-math.inf);V[0,0]=0
            for j,on in enumerate(A):
                if not on:V[0,j+1]=0
            for d in range(1,dmax+1):
                q=self.source(p,d,'prefix'if p+d==self.n else 'complete')
                for j,on in enumerate(A):
                    if on:V[d-1,j+1]=q[j+1]
            R.append(V)
        return R

def paths(pg,t,P,tied=True,cap=None,deadline=None):
    # Exact finite observed compatible paths, integrating unbounded future
    # fresh source length tails. cap is resource protection, no truncated
    # likelihood may be accepted as true; caller declines incomplete candidate.
    raw=pg.raw;n=pg.n;A=set(x for x in P if isinstance(x,int));out=defaultdict(list);visits=0
    class Limit(Exception):pass
    def push(d,c,ls,repeats,complete):
        out[d].append((c,tuple(ls),repeats,complete and raw.find(raw[t:t+d],0,t)<0,complete))
    def go(i,p,H,c,ls,rep):
        nonlocal visits
        visits+=1
        if cap is not None and visits>cap or deadline is not None and time.perf_counter()>=deadline:raise Limit
        if i==len(P):push(p-t,c,ls,rep,True);return
        if p==n:push(n-t,c,ls,rep,False);return
        a=P[i]
        if isinstance(a,bytes)or tied and a in H:
            u=a if isinstance(a,bytes)else H[a]
            d=min(len(u),n-p)
            if raw[p:p+d]!=u[:d]:return
            c2=c-(pg.S[p+d]-pg.S[p]);r=rep+(d if not isinstance(a,bytes)else 0)
            if d<len(u):push(n-t,c2,ls,r,False)
            else:go(i+1,p+d,H,c2,ls,r)
            return
        # First variable draw; pick every possible complete length that
        # can be followed by the next fixed literal/repeated value. Exact
        # terminal partial next literal allowed; all future unseen mass1.
        rem=n-p;next_fixed=None
        if i+1<len(P):
            b=P[i+1];next_fixed=b if isinstance(b,bytes)else H.get(b)if tied else None
        if next_fixed:
            ends=[];q=raw.find(next_fixed,p+1)
            while q>=0:ends.append(q-p);q=raw.find(next_fixed,q+1)
            for d in range(max(1,rem-len(next_fixed)+1),rem+1):
                if raw[p+d:]==next_fixed[:rem-d]and d not in ends:ends.append(d)
        else:ends=range(1,rem+1)
        for d in ends:
            v=raw[p:p+d];K=H.copy()
            if tied:K[a]=v
            go(i+1,p+d,K,c,ls+[pg.source(p,d,'complete')],rep)
        # Observed page ends strictly inside this first draw.
        push(n-t,c,ls+[pg.source(p,rem,'strict')],rep,False)
    try:go(0,t,{},0.,[],0)
    except Limit:return None,visits
    return out,visits

def macro_rows(pg,cue,P,tied=True,cap=None,direct=False,deadline=None):
    R={};work=0
    # Only causal launches whose observed prefix ends in cue.
    p=pg.raw.find(cue)
    while p>=0:
        t=p+len(cue);p=pg.raw.find(cue,p+1)
        if t>=pg.n:continue
        if direct:
            v=defaultdict(list)
            for d in range(1,pg.n-t+1):
                if deadline is not None and time.perf_counter()>=deadline:return None,work
                s=pg.source(t,d,'prefix'if t+d==pg.n else 'complete')
                v[d].append((0.,(s,),0,pg.raw.find(pg.raw[t:t+d],0,t)<0,t+d<pg.n))
            w=len(v)
        else:v,w=paths(pg,t,P,tied,None if cap is None else cap-work,deadline)
        work+=w
        if v is None:return None,work
        R[t]=v
    return R,work
def qfit(C):
    # Exact discrete simplex M-step for real posterior counts (FP eval).
    C=np.asarray(C,float);q=np.zeros(len(C),int);active=np.flatnonzero(C>0)
    if not len(active):q[0]=256;return q
    q[active]=1
    for _ in range(256-len(active)):
        v=np.full(len(C),-math.inf);v[active]=C[active]*np.log1p(1/q[active]);q[int(np.argmax(v))]+=1
    return q
def logq(q):
    with np.errstate(divide='ignore'):return np.log(np.asarray(q)/256)
def fitg(s,f):
    # Positive reserve: gate ticket g<=255.
    if not s+f:return 0
    a=min(255,max(0,int(256*s/(s+f))));b=min(255,a+1)
    def L(t):return (s*log(t/256)if t else -math.inf if s else 0.)+f*log1p(-t/256)
    return a if L(a)>=L(b)else b
def direct_score(page,R,q,posterior=False):
    n=page.n;lq=logq(q);V=[np.logaddexp.reduce(v+lq[None,:],axis=1)for v in R];a=np.full(n+1,-math.inf);a[0]=0.
    for t,v in enumerate(V):
        ix=t+1+np.arange(len(v));a[ix]=np.logaddexp(a[ix],a[t]+v)
    z=float(a[-1])
    if not posterior:return z,V
    b=np.full(n+1,-math.inf);b[-1]=0.;s=np.zeros(len(q))
    for t in range(n-1,-1,-1):
        ix=t+1+np.arange(len(V[t]));b[t]=lsum(V[t]+b[ix]);s+=np.exp(a[t]+R[t]+lq[None,:]+b[ix,None]-z).sum(0)
    assert abs(b[0]-z)<1e-8
    return z,s,V
def fit_direct(pages,rows,deadline):
    q=np.full(6,256//6,int);q[:256%6]+=1
    best=(0.,np.array([256,0,0,0,0,0]));steps=0
    while time.perf_counter()<deadline:
        V=[direct_score(p,R,q,True)for p,R in zip(pages,rows)];z=sum(x[0]for x in V);steps+=1
        if z>best[0]:best=(z,q.copy())
        k=qfit(sum((x[1]for x in V),np.zeros(6)))
        if np.array_equal(k,q):break
        zz=sum(direct_score(p,R,k)[0]for p,R in zip(pages,rows))
        if zz>best[0]:best=(zz,k.copy())
        if zz<=z+1e-9:break
        q=k
    z,q=best
    return q,z,[direct_score(p,R,q)[1]for p,R in zip(pages,rows)],steps
def row_eval(v,lq):
    ds=sorted(v);lr=[];C=[];M=[]
    for d in ds:
        A=[];T=[];meta=[]
        for c,src,rep,nov,comp in v[d]:
            s=c;counts=np.zeros(6)
            for u in src:
                z=lsum(u+lq)
                s+=z
                if math.isfinite(z):counts+=np.exp(u+lq-z)
            A.append(s);T.append(counts);meta.append((rep,int(nov),int(comp),d))
        z=lsum(A);lr.append(z)
        if math.isfinite(z):
            p=np.exp(np.asarray(A)-z);C.append(p@np.asarray(T));M.append(p@np.asarray(meta))
        else:C.append(np.zeros(6));M.append(np.zeros(4))
    return np.asarray(ds,int),np.asarray(lr),np.asarray(C),np.asarray(M)
def score_macro(pg,B,R,q,g,posterior=False):
    n=pg.n;lq=logq(q);V={t:row_eval(v,lq)for t,v in R.items()}if g else {}
    lg=log(g/256)if g else -math.inf;lb=log1p(-g/256)if g else 0.
    a=np.full(n+1,-math.inf);a[0]=0.
    for t,v in enumerate(B):
        ix=t+1+np.arange(len(v));a[ix]=np.logaddexp(a[ix],a[t]+v+(lb if t in R else 0.))
        if t in V:
            d,r,C,M=V[t];a[t+d]=np.logaddexp(a[t+d],a[t]+lg+r)
    z=float(a[-1])
    if not posterior:return z
    s=f=0.;C=np.zeros(6);M=np.zeros(4);b=np.full(n+1,-math.inf);b[-1]=0.
    for t in range(n-1,-1,-1):
        v=B[t];ix=t+1+np.arange(len(v));b[t]=lsum(v+b[ix]+(lb if t in R else 0.))
        if t in R:f+=exp(a[t]+b[t]-z)
        if t in V:
            d,r,c,m=V[t];v=lg+r+b[t+d];b[t]=np.logaddexp(b[t],lsum(v));p=np.exp(a[t]+v-z)
            s+=float(p.sum());C+=p@c;M+=p@m
    assert abs(b[0]-z)<1e-8
    return z,s,f,C,M
def fit_macro(pages,B,R,base,deadline):
    q=np.full(6,256//6,int);q[:256%6]+=1;g=128
    best=(base,0,q.copy(),np.zeros(4),0.);steps=0
    while time.perf_counter()<deadline:
        V=[score_macro(p,b,r,q,g,True)for p,b,r in zip(pages,B,R)]
        z=sum(x[0]for x in V);s=sum(x[1]for x in V);f=sum(x[2]for x in V);C=sum((x[3]for x in V),np.zeros(6));M=sum((x[4]for x in V),np.zeros(4));steps+=1
        if z>best[0]:best=(z,g,q.copy(),M,s)
        h=fitg(s,f);k=qfit(C)
        if h==g and np.array_equal(k,q):break
        v=sum(score_macro(p,b,r,k,h)for p,b,r in zip(pages,B,R))
        if v<=z+1e-9:break
        q=k;g=h
    # Final candidate must have actual full replay; best from evaluated states.
    z,g,q,M,s=best
    return dict(relative_nats=z,increment=z-base,gate=int(g),source_tickets=q.tolist(),posterior_meta=M.tolist(),expected_launches=s,steps=steps)

def brute_paths(pg,t,P,tied):
    # Independent recursive observed-prefix path enumeration without
    # next-fixed-literal pruning, same actual source semantics.
    n=pg.n;raw=pg.raw;out=defaultdict(list)
    def go(i,p,H,c,U):
        if i==len(P)or p==n:out[p-t].append((c,U));return
        a=P[i]
        if isinstance(a,bytes)or tied and a in H:
            w=a if isinstance(a,bytes)else H[a];d=min(len(w),n-p)
            if raw[p:p+d]!=w[:d]:return
            c-=pg.S[p+d]-pg.S[p]
            if d<len(w):out[n-t].append((c,U))
            else:go(i+1,p+d,H,c,U)
        else:
            out[n-t].append((c,U+(pg.source(p,n-p,'strict'),)))
            for d in range(1,n-p+1):
                z=raw[p:p+d]
                go(i+1,p+d,{**H,a:z}if tied else H,c,U+(pg.source(p,d,'complete'),))
    go(0,t,{},0.,())
    return out
def selftest():
    import random,json
    R=random.Random(20261231);checks=0
    for k in range(14):
        raw=bytes(R.randrange(3)for _ in range(9));p=Page(raw,np.full(len(raw),-math.log(3.)))
        for t in range(0,len(raw)):
            for P in [(0,b'\0',0),(0,b'\1',1,b'\2',0),(b'\1',0,0,b'\0')]:
                for tied in [False,True]:
                    a,w=paths(p,t,P,tied);b=brute_paths(p,t,P,tied);q=np.asarray([40,50,10,80,40,36])/256
                    def mass(v):
                        return {d:lsum([c+sum(lsum(u+np.log(q))for u in U)for c,U,*_ in v[d]])for d in v}
                    x=mass(a);y=mass(b)
                    for d in set(x)|set(y):
                        u=x.get(d,-math.inf);v=y.get(d,-math.inf);assert u==v or abs(u-v)<1e-12,(raw,t,P,tied,d,u,v)
                        checks+=1
        # Direct source actual prior occurrence check (global old starts).
        for at in range(1,len(raw)):
            for d in range(1,len(raw)-at+1):
                E=[i for i in range(at)if i+d<=at and raw[i:i+d]==raw[at:at+d]]
                N=len(E);F=sum(i+d==at for i in E)
                for typ,v in [('complete',((N-F)/(d*(d+1))+F/d)/at),('strict',(N-F)/(d+1)/at),('prefix',N/d/at)]:
                    x=p.source(at,d,typ)[1];r=exp(x+p.S[at+d]-p.S[at])if math.isfinite(x)else 0.
                    assert abs(r-v)<1e-12;checks+=1
    b={}
    for n in [512,1024]:
        raw=bytes(R.randrange(8)for _ in range(n));B=np.full(n,-math.log(8.))
        st=time.perf_counter();d,c=propose(raw,B);pt=time.perf_counter()-st
        st=time.perf_counter();p=Page(raw,B);pr=time.perf_counter()-st
        st=time.perf_counter();R0=p.direct_rows();q=np.asarray([40,50,10,80,40,36]);score=direct_score(p,R0,q,True);dt=time.perf_counter()-st
        b[n]={'proposal_s':pt,'proposal':dict(c),'page_prepare_s':pr,'one_direct_score_s':dt,'relative':score[0]}
    return {'checks':checks,'cost':b}

def pages(raw):return [raw[i:i+PAGE]for i in range(0,len(raw),PAGE)]
def basetables(D):
    cur={b'':[(j,i)for j,d in enumerate(D)for i in range(len(d))]};T={};d=0
    while cur:
        more={}
        for w,P in cur.items():
            T[w]=Counter(D[j][i]for j,i in P);A=defaultdict(list)
            for j,i in P:
                if i>d:A[D[j][i-d-1]].append((j,i))
            for x,v in A.items():
                if d<2 or len(v)>=2:more[bytes([x])+w]=v
        cur=more;d+=1
    return T
def base_wire(T,g):
    import zlib
    W=sorted(T,key=lambda w:(len(w),w));ix={s:i for i,s in enumerate(W)};a=bytearray(b'WBX2')+bytes([g])+var(len(W))
    for w in W:
        if w:a.extend(var(ix[w[1:]])+bytes([w[0]]))
        c=T[w];a.extend(var(len(c)))
        for y,n in sorted(c.items()):a.extend(bytes([y])+var(n))
    return b'WBZ2'+zlib.compress(bytes(a),9)
def base_probs(D,T):
    F=[];A=[];S={w:(c,sum(c.values()),len(c))for w,c in T.items()}
    for p in D:
        H={};f=[];a=[]
        for i,y in enumerate(p):
            s=1/256.;alpha=1.;b=0.
            for d in range(i+1):
                k=p[i-d:i];v=S.get(k);u=H.get(k)
                if v:
                    cc,n,g=v;s=(cc.get(y,0)+g*s)/(n+g)
                if u:
                    cc,n=u;g=len(cc);z=g/(n+g);alpha*=z;b=(cc.get(y,0)+g*b)/(n+g)
                    cc[y]+=1;u[1]+=1
                else:H[k]=[Counter({y:1}),1]
                if v is None and u is None:break
            f.append(s);a.append(alpha*s+b)
        F.append(np.asarray(f));A.append(np.asarray(a))
    f=np.concatenate(F);a=np.concatenate(A);t=0
    def score(k):return float(np.log((1-k/256)*f+(k/256)*a).sum())
    lo=0;hi=255
    while lo<hi:
        m=(lo+hi)//2
        if score(m+1)>score(m):lo=m+1
        else:hi=m
    return [np.log((1-lo/256)*f+(lo/256)*a)for f,a in zip(F,A)],lo,score(lo)
def read_wire(cp):
    k=4;tied=bool(cp[k]);k+=1
    def get():
        nonlocal k
        x=0;s=0
        while True:
            v=cp[k];k+=1;x|=(v&127)<<s
            if v<128:return x
            s+=7
    n=get();cue=cp[k:k+n];k+=n;n=get();P=[];i=0
    for _ in range(n):
        flag=cp[k];k+=1
        if flag==0:
            P.append(get()if tied else i);i+=1
        elif flag==1:
            n=get();P.append(cp[k:k+n]);k+=n
        else:raise ValueError(flag)
    g=cp[k];k+=1;q=[get()for _ in range(5)];q=[256-sum(q)]+q
    assert k==len(cp) and min(q)>=0
    return cue,tuple(P),tied,q,g

COMMIT='bebe2d8be8acfd02592c4972f4ba32c3b4e4a33f'
FILES=[('base','src/test_init.c',8602,'400ab9a2bf20b77d00b96bbfc6bab37064b4fbe9'),('base','src/test_devsym.c',15390,'86b78f15a133a07879a3b7d5d6444b1cae36879f'),('fit','src/test_config.c',27627,'76904e5bf21afb9f97db2ba2f081fbaa350b226e')]
def load_source():
    import urllib.request,json
    b=[];f=[]
    for group,path,n,sha in FILES:
        url='https://raw.githubusercontent.com/sqlite/sqlite/'+COMMIT+'/'+path
        d=urllib.request.urlopen(url,timeout=30).read()
        assert len(d)==n and hashlib.sha1(f'blob {len(d)}\0'.encode()+d).hexdigest()==sha
        print(json.dumps(dict(kind='SOURCE',group=group,path=path,bytes=n,sha256=hashlib.sha256(d).hexdigest(),git_blob=sha)),flush=True)
        (b if group=='base'else f).extend(pages(d))
    return b,f
def run_fit(wall=300.):
    import json,resource,base64
    start=time.perf_counter();b,d=load_source();T=basetables(b);logB,t,base=base_probs(d,T);cp=base_wire(T,t)
    print(json.dumps(dict(kind='BASE',page_bytes=PAGE,base_pages=len(b),fit_pages=len(d),fit_bytes=sum(map(len,d)),cp_bytes=len(cp),cp_hash=hashlib.sha256(cp).hexdigest(),gate=t,nats=-base,wall=time.perf_counter()-start)),flush=True)
    PP=[Page(raw,L)for raw,L in zip(d,logB)];RR=[p.direct_rows()for p in PP]
    dt=time.perf_counter();q,z,B,steps=fit_direct(PP,RR,min(start+wall,dt+60.));db=time.perf_counter()-dt
    dcp=b'SDC1'+b''.join(var(int(x))for x in q[1:])if q[0]!=256 else b''
    print(json.dumps(dict(kind='DIRECT',q=q.tolist(),relative_nats=z,nats=-base-z,steps=steps,fit_sec=db,wire=len(dcp),cp_b64=base64.b64encode(dcp).decode(),wall=time.perf_counter()-start)),flush=True)
    # OFF explicit if direct code raises full price.
    if z<=8*LN2*len(dcp):q=np.array([256,0,0,0,0,0]);z=0.;B=[direct_score(p,r,q)[1]for p,r in zip(PP,RR)]
    allp={};C=Counter();pt=time.perf_counter()
    for j,p in enumerate(PP):
        D,c=propose(p.raw,p.B,j);C.update(c)
        for k,v in D.items():
            a=allp.setdefault(k,{})
            for ix,s in v.items():a[ix]=max(s,a.get(ix,-math.inf))
    ranked=sorted(allp,key=lambda k:(-(sum(allp[k].values())-8*LN2*len(wire(*k))),len(wire(*k)),k[0],tuple((0,x)if isinstance(x,int)else (1,x)for x in k[1])))
    print(json.dumps(dict(kind='PROPOSALS',raw_candidates=len(allp),proposal_counts=dict(C),best_heuristic=sum(allp[ranked[0]].values())-8*LN2*len(wire(*ranked[0]))if ranked else None,seconds=time.perf_counter()-pt,wall=time.perf_counter()-start)),flush=True)
    # Equal arm allowance derived from actual global-direct fit duration.
    # Charge complete parsing + fitting per arm. If a comparator fails to
    # finish, tied candidate is not eligible for a positive decision.
    n=0;complete=0;res=[];best=None;cap=start+wall
    for cue,P in ranked:
        remaining=cap-time.perf_counter()
        if remaining<=db:break
        allowance=min(db,remaining/3.0)
        arms=[];n+=1
        for mode in ['tied','untied','direct']:
            st=time.perf_counter();deadline=st+allowance;graphs=[];work=0
            for p in PP:
                r,w=macro_rows(p,cue,P,mode=='tied',direct=mode=='direct',deadline=deadline);work+=w
                if r is None:break
                graphs.append(r)
            if len(graphs)!=len(PP):
                arms.append(dict(mode=mode,state='UNKNOWN_PREP_BUDGET',work=work,seconds=time.perf_counter()-st));continue
            if time.perf_counter()>=deadline:
                arms.append(dict(mode=mode,state='UNKNOWN_FIT_BUDGET',work=work,seconds=time.perf_counter()-st));continue
            o=fit_macro(PP,B,graphs,z,deadline)
            cp1=wire(cue,()if mode=='direct'else P,mode=='tied',o['source_tickets'],o['gate'],mode=='direct')if o['gate']else b''
            if cp1:
                u,v,tied,qq,g=read_wire(cp1);assert u==cue and qq==o['source_tickets']and g==o['gate']
                if tied:assert v==P
                assert wire(u,v,tied,qq,g,mode=='direct')==cp1
            arm=dict(mode=mode,state='OK'if o['steps'] else 'UNKNOWN_FIT_BUDGET',**o,wire=len(cp1),net=o['increment']-8*LN2*len(cp1),cp_b64=base64.b64encode(cp1).decode(),work=work,launches=sum(map(len,graphs)),seconds=time.perf_counter()-st)
            arms.append(arm)
        if all(a['state']=='OK'for a in arms):
            complete+=1;gain=arms[0]['net']-max(0.,arms[1]['net'],arms[2]['net'])
            o=dict(kind='CANDIDATE',rank=n,pattern_ir_bytes=len(wire(cue,P)),cue_bytes=len(cue),atoms=len(P),num_variables=len(set(x for x in P if isinstance(x,int))),ref_slots=sum(isinstance(x,int)for x in P),proposal_nats=sum(allp[cue,P].values()),witnesses=len(allp[cue,P]),arms=arms,paid_relational_advantage=gain,wall=time.perf_counter()-start)
            if best is None or gain>best['paid_relational_advantage']:best=o
        else:o=dict(kind='CANDIDATE_UNKNOWN',rank=n,arms=arms,wall=time.perf_counter()-start)
        res.append(o);print(json.dumps(o),flush=True)
        if o['kind']=='CANDIDATE' and gain>0 and arms[0]['posterior_meta'][1]>=1. and arms[0]['posterior_meta'][0]>0.:
            print(json.dumps(dict(kind='STOP_PAID_SUPPORT',rank=n)),flush=True);break
    print(json.dumps(dict(kind='FINAL',candidates_attempted=n,completed_controls=complete,unseen_candidates=len(ranked)-n,best=best,wall=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':
    run_fit()
