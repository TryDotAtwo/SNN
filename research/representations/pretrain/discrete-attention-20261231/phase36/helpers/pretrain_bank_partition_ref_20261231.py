"""Exact APQ-style shared bank set function and actual partition codec."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from functools import lru_cache
from math import comb,prod
import struct
TAG=b'ABK1'
def canonical(groups,K):
    G=tuple(sorted(tuple(sorted(g))for g in groups))
    assert all(G) and sorted(q for g in G for q in g)==list(range(K))
    return G
def labels(groups,K):
    out=[None]*K
    for g in canonical(groups,K):
        for q in g:out[q]=g[0]
    return tuple(out)
def groups_of(mapping):
    S=defaultdict(list)
    for q,g in enumerate(mapping):S[g].append(q)
    return canonical(S.values(),len(mapping))
def defaults(cls):return (tuple(range(len(cls))),labels(groups_of(cls),len(cls)),(0,)*len(cls))
def width(K):return max(1,(K.bit_length()+7)//8)
def payload(groups,cls,mode):
    K=len(cls);D=defaults(cls)[mode];mapping=[None]*K
    for S in canonical(groups,K):
        C=Counter(D[q]for q in S);r=max(S,key=lambda q:(C[q],-q))
        for q in S:mapping[q]=r
    return tuple((q,r)for q,r in enumerate(mapping)if r!=D[q])
@lru_cache(None)
def completions(r,k):
    if not r:return 1
    return k*completions(r-1,k)+completions(r-1,k+1)
def bell(m):assert m>=1;return completions(m-1,1)
def local_rank(S,partition):
    tab={};rgs=[];where={q:j for j,g in enumerate(partition)for q in g}
    for q in S:
        g=where[q]
        if g not in tab:tab[g]=len(tab)
        rgs.append(tab[g])
    k=1;z=0;assert rgs[0]==0
    for i,x in enumerate(rgs[1:],1):
        assert 0<=x<=k;z+=x*completions(len(S)-i-1,k)
        if x==k:k+=1
    assert 0<=z<bell(len(S));return z
def local_unrank(S,z):
    S=tuple(S);m=len(S);assert 0<=z<bell(m);groups=[[S[0]]];k=1
    for i in range(1,m):
        r=m-i-1;b=completions(r,k)
        if z<k*b:j,z=divmod(z,b);groups[j].append(S[i])
        else:z-=k*b;groups.append([S[i]]);k+=1
    assert z==0;return tuple(tuple(g)for g in groups)
def subset_rank(idx):return sum(comb(i,j+1)for j,i in enumerate(idx))
def subset_unrank(C,k,z):
    assert 0<=k<=C and 0<=z<comb(C,k)
    out=[];h=C
    for j in range(k,0,-1):
        a=j-1;b=h-1
        while a<b:
            m=(a+b+1)//2
            if comb(m,j)<=z:a=m
            else:b=m-1
        out.append(a);z-=comb(a,j);h=a
    assert z==0;return tuple(reversed(out))
def local_fields(groups,cls,mode):
    assert mode in (3,4)
    K=len(cls);G=canonical(groups,K);P0=groups_of(cls);M=labels(P0,K)
    if any(len({M[q]for q in S})!=1 for S in G):return None
    by=defaultdict(list)
    for S in G:by[M[S[0]]].append(S)
    classes=tuple(S for S in P0 if len(S)>1);idx=[];ranks=[]
    for i,S in enumerate(classes):
        b=bell(len(S));r=local_rank(S,by[S[0]]);default=b-1 if mode==3 else 0
        if r==default:continue
        idx.append(i);ranks.append((r if mode==3 else r-1,(b-2).bit_length()))
    return len(idx),[(subset_rank(idx),(comb(len(classes),len(idx))-1).bit_length())]+ranks
def packfields(Fs):
    t=0;e=0
    for x,w in Fs:
        assert 0<=x<(1<<w);t|=x<<e;e+=w
    return t.to_bytes((e+7)//8,'little')
def decode_local(body,cls,mode,k):
    classes=tuple(S for S in groups_of(cls)if len(S)>1);C=len(classes);assert 0<=k<=C
    v=int.from_bytes(body,'little');p=0
    def take(w):
        nonlocal p
        z=(v>>p)&((1<<w)-1);p+=w;return z
    idx=set(subset_unrank(C,k,take((comb(C,k)-1).bit_length())))
    G=[S for S in groups_of(cls)if len(S)==1]
    for i,S in enumerate(classes):
        b=bell(len(S));r=b-1 if mode==3 else 0
        if i in idx:
            r=take((b-2).bit_length());assert r<b-1
            if mode==4:r+=1
        G.extend(local_unrank(S,r))
    assert len(body)==(p+7)//8 and v>>p==0
    return canonical(G,len(cls))
def encode(cp,groups,cls):
    K=len(cls);G=canonical(groups,K);w=width(K)
    if all(len(x)==1 for x in G):return cp
    C=[]
    for m in range(3):
        O=payload(G,cls,m);z=bytearray(TAG+struct.pack('<I',len(cp))+cp+bytes([m])+len(O).to_bytes(w,'little'))
        for q,r in O:z+=q.to_bytes(w,'little')+r.to_bytes(w,'little')
        C.append(bytes(z))
    for m in (3,4):
        a=local_fields(G,cls,m)
        if a is not None:
            k,Fs=a;C.append(TAG+struct.pack('<I',len(cp))+cp+bytes([m])+k.to_bytes(w,'little')+packfields(Fs))
    return min(C,key=lambda z:(len(z),z))
def decode(wire,cls):
    K=len(cls);w=width(K)
    if not wire.startswith(TAG):return wire,tuple((i,)for i in range(K))
    n,=struct.unpack_from('<I',wire,4);p=8+n;cp=wire[8:p];m=wire[p];p+=1;assert 0<=m<5
    e=int.from_bytes(wire[p:p+w],'little');p+=w
    if m>=3:return cp,decode_local(wire[p:],cls,m,e)
    assert len(wire)==p+e*2*w;D=list(defaults(cls)[m]);prev=-1
    for _ in range(e):
        q=int.from_bytes(wire[p:p+w],'little');r=int.from_bytes(wire[p+w:p+2*w],'little');p+=2*w
        assert prev<q<K and 0<=r<K;prev=q;D[q]=r
    G=groups_of(D);assert all(D[g[0]] in g for g in G);return cp,G
def memory(groups,K,J,counter_bytes=8,map_mode='dense'):
    G=canonical(groups,K);b=len(G)*((256+1)*counter_bytes+J)
    return b+(0 if map_mode=='none' else K*max(1,((len(G)-1).bit_length()+7)//8))
def project(f,D):
    K=len(f);S=sum(f);M=D-K+1
    t=[-(-(M*x/S).numerator//(M*x/S).denominator)for x in f]
    for _ in range(D-sum(t)):
        j=min(range(K),key=lambda j:(F(t[j])/f[j],j));t[j]+=1
    assert sum(t)==D and min(t)>0;return tuple(t)
def step(e,state,E,prior,D):
    doc,q,y,b,t,cg,ext=e;n,C,w=state;v=[];p=0
    for a,beta,provider in E:
        if provider:v.append(ext[p]);p+=1
        else:
            A=F(2)**a;G=0 if beta is None else F(2)**beta
            v.append((A*b+C[y]+G*cg)/(A+n+G*t))
    f=[w[j]*v[j]for j in range(len(E))];z=sum(f)/D;w=project(f,D);C[y]+=1
    return z,(n+1,C,w)
class Bank:
    def __init__(self,events,E,prior,D,K):
        assert sum(prior)==D and min(prior)>0 and len(prior)==len(E)
        self.events=tuple(events);self.E=E;self.prior=tuple(prior);self.D=D;self.K=K;self.post=[[]for _ in range(K)]
        for i,e in enumerate(events):self.post[e[1]].append(i)
        self.cache={};self.visits=0
    def score(self,S):
        S=tuple(sorted(S));assert S
        if S not in self.cache:
            I=sorted(i for q in S for i in self.post[q]);z=F(1);last=None;state=None
            for i in I:
                e=self.events[i]
                if e[0]!=last:state=(0,Counter(),self.prior);last=e[0]
                p,state=step(e,state,self.E,self.prior,self.D);z*=p;self.visits+=1
            self.cache[S]=z
        return self.cache[S]
    def likelihood(self,G):return prod(self.score(S)for S in canonical(G,self.K))
    def replay(self,G):
        lab=labels(G,self.K);S={};last=None;z=F(1)
        for e in self.events:
            if e[0]!=last:S={};last=e[0]
            s=lab[e[1]];p,t=step(e,S.get(s,(0,Counter(),self.prior)),self.E,self.prior,self.D);z*=p;S[s]=t
        return z
    def delta(self,old,new):
        A=set(canonical(old,self.K));B=set(canonical(new,self.K))
        return prod(self.score(S)for S in B-A)/prod(self.score(S)for S in A-B)
def optimum(bank,cls,cp=b'APQ1dummy',max_banks=None,allowed=None,every_count=False):
    K=bank.K;w=width(K);full=(1<<K)-1;ds=defaults(cls)
    masks=set(range(1,full+1)) if allowed is None else {sum(1<<q for q in S)for S in allowed}
    I=tuple((q,)for q in range(K));best=None;by_count={}
    def use(G):
        nonlocal best
        n=len(encode(cp,G,cls))-len(cp);obj=bank.likelihood(G)/2**(8*n)
        if best is None or obj>best[0]:best=obj,G,n
        k=len(G)
        if k not in by_count or obj>by_count[k][0]:by_count[k]=obj,G,n
    if (max_banks is None or K<=max_banks)and all((1<<q)in masks for q in range(K)):use(I)
    for D in ds:
        @lru_cache(None)
        def block(m):
            S=tuple(i for i in range(K)if m>>i&1);C=Counter(D[i]for i in S);fee=2*w*(len(S)-max(C[r]for r in S))
            return S,bank.score(S)/2**(8*fee)
        @lru_cache(None)
        def dp(rem,k):
            if not rem:return (F(1),())if k==0 else None
            if k<=0 or k>rem.bit_count():return None
            first=rem&-rem;s=rem;best0=None
            while s:
                if s&first and s in masks:
                    child=dp(rem^s,k-1)
                    if child:
                        S,z=block(s);v=(z*child[0],(S,)+child[1])
                        if best0 is None or v[0]>best0[0]:best0=v
                s=(s-1)&rem
            return best0
        for k in range(1,min(K,K if max_banks is None else max_banks)+1):
            v=dp(full,k)
            if v:use(v[1])
    # Local Bell codec: exact subset count/residue DP, optional hard bank cap.
    classes=groups_of(cls)
    for mode in (3,4):
        menu=[]
        for S in classes:
            rem=sum(1<<i for i in S);m=len(S);lw=(bell(m)-2).bit_length()if m>1 else 0
            @lru_cache(None)
            def loc(r,k):
                if not r:return (F(1),())if k==0 else None
                if k<=0 or k>r.bit_count():return None
                first=r&-r;b=r;top=None
                while b:
                    if b&first and b in masks:
                        u=loc(r^b,k-1)
                        if u:
                            g=tuple(i for i in S if b>>i&1);v=bank.score(g)*u[0]
                            if top is None or v>top[0]:top=(v,(g,)+u[1])
                    b=(b-1)&r
                return top
            choices=[]
            for k in range(1,m+1):
                z=loc(rem,k)
                if z:
                    changed=int(k!=(m if mode==3 else 1));n=lw*changed;choices.append((k,changed,n,z[0]/2**n,z[1]))
            menu.append(choices)
        H={(0,0,0):(F(1),())}
        for options in menu:
            Z={}
            for (banks,changed,r),(v,g)in H.items():
                for b,c,n,w,p in options:
                    if max_banks is not None and banks+b>max_banks:continue
                    key=(banks+b,changed+c,(r+n)%8);x=v*w
                    if key not in Z or x>Z[key][0]:Z[key]=(x,g+p)
            H=Z
        for (b,c,r),(v,g)in H.items():use(g)
    return by_count if every_count else best

def hard_memory_frontier(bank,cls,cp=b'APQ1dummy',counter_bytes=8,allowed=None):
    """Exact resource frontier for declared dense bank ABI and dense mapping,
    plus map-free identity/global/immutable class addresses. Other physical
    layouts may give different tradeoffs. Fitted probabilities unchanged."""
    K=bank.K;J=len(bank.E)
    B=optimum(bank,cls,cp,allowed=allowed,every_count=True)
    sp={canonical(((q,)for q in range(K)),K),groups_of(cls),(tuple(range(K)),)}
    A=None if allowed is None else {tuple(sorted(S))for S in allowed}
    candidates=list(B.values())
    for g in sp:
        if A is not None and not all(S in A for S in g):continue
        n=len(encode(cp,g,cls))-len(cp);candidates.append((bank.likelihood(g)/2**(8*n),g,n))
    C=[]
    for v,g,n in candidates:
        g=canonical(g,K);m=memory(g,K,J,counter_bytes,'none' if g in sp else 'dense')
        C.append((m,v,g,n))
    C.sort(key=lambda z:(z[0],-z[1],z[2]))
    ans=[];top=F(-1)
    for x in C:
        if x[1]>top:ans.append(x);top=x[1]
    return tuple(ans)
