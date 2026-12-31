"""Validity-native positive dyadic class code. No number-category probability prior.
Generic deterministic regular class language, causal raw-input features and suffix memory.
Fit searches a declared finite row menu with exact paid replay; not a global architecture optimizer.
"""
from collections import defaultdict, deque, Counter
from fractions import Fraction as F
from itertools import product
from heapq import heappush,heappop,heapify
from math import ceil
STOP=256

def uv(n):
    assert n>=0
    a=bytearray()
    while n>=128:a.append((n&127)|128);n>>=7
    a.append(n);return bytes(a)
def field(s):return uv(len(s))+s
class R:
    def __init__(self,b):self.b=b;self.i=0
    def take(self,n):
        assert n>=0 and self.i+n<=len(self.b)
        v=self.b[self.i:self.i+n];self.i+=n;return v
    def u(self):
        n=0;k=0
        while True:
            x=self.take(1)[0];n|=(x&127)<<k
            if x<128:return n
            k+=7
    def field(self):return self.take(self.u())

class DFA:
    """Partial deterministic positive-support automaton; all states must be productive."""
    def __init__(self,rows,accept,start=0):
        self.rows=tuple(dict(r) for r in rows);self.accept=frozenset(accept);self.start=start
        S=len(rows);assert 0<=start<S and self.accept and all(0<=i<S for i in self.accept)
        assert all(0<=x<256 and 0<=j<S for r in self.rows for x,j in r.items())
        seen=set(self.accept)
        while True:
            new=seen|{i for i,r in enumerate(self.rows)if any(j in seen for j in r.values())}
            if new==seen:break
            seen=new
        assert len(seen)==S
    def labels(self,i):return tuple(sorted(self.rows[i]))+((STOP,)if i in self.accept else ())
    def walk(self,s):
        i=self.start
        for x in s:
            if x not in self.rows[i]:return None
            i=self.rows[i][x]
        return i
    def valid(self,s):return self.walk(s) in self.accept
    def wire(self):
        b=bytearray(uv(len(self.rows))+uv(self.start))
        for i,r in enumerate(self.rows):
            b+=bytes([i in self.accept])+uv(len(r))
            for x,j in sorted(r.items()):b+=bytes([x])+uv(j)
        return bytes(b)
    @classmethod
    def read(cls,r):
        S=r.u();start=r.u();A=set();T=[]
        for i in range(S):
            a=r.take(1)[0];assert a in (0,1)
            if a:A.add(i)
            n=r.u();D={}
            for _ in range(n):
                x=r.take(1)[0];j=r.u();assert x not in D;D[x]=j
            T.append(D)
        return cls(T,A,start)

def decimal():
    # Only syntax, no prescribed probabilities. '?' is explicit invalid class.
    ds=range(48,58);nz=range(49,58)
    part={x:(6 if x==48 else 7) for x in ds}
    return DFA([{45:1,48:2,63:8,**{x:4 for x in nz}},
                {48:3,**{x:4 for x in nz}}, {46:5},{46:5},
                {46:5,**{x:4 for x in ds}},part,part,part,{}],{2,4,7,8})

def score(c,k):
    z=F(1);D=sum(k)
    for a,t in zip(c,k):
        if a:z*=F(t,D)**a
    return z

def tickets(c,b):
    """Exact finite positive integer row optimum for D=2**b. Heap of diminishing gains.
    Complexity O((D-m)log m) exact Fraction comparisons, not a large-b solver."""
    c=tuple(c);m=len(c);D=1<<b;assert 0<m<=D and min(c)>=0
    k=[1]*m
    def item(i):return (-F(k[i]+1,k[i])**c[i],k[i],i)
    h=[item(i)for i in range(m)];heapify(h)
    for _ in range(D-m):
        _,_,i=heappop(h);k[i]+=1;heappush(h,item(i))
    return tuple(k)

def rowwire(b,k):
    # First m-1 tickets tightly b-bit packed, final implied by total.
    m=len(k);D=1<<b;assert b>=0 and min(k)>0 and sum(k)==D
    assert m<=D and (m==1 or max(k)<D)
    z=sum(t<<(b*i)for i,t in enumerate(k[:-1]))
    return uv(b)+z.to_bytes((b*(m-1)+7)//8,'little')
def rowread(r,m):
    b=r.u();n=(b*(m-1)+7)//8;z=int.from_bytes(r.take(n),'little')
    assert z>>(b*(m-1))==0
    k=[(z>>(b*i))&((1<<b)-1)for i in range(m-1)];k.append((1<<b)-sum(k))
    assert min(k)>0;return b,tuple(k)
def fitrow(c,bit_cap):
    # Row length price, exact finite solver; no inferred b-dependent precision guarantee.
    C=tuple(c);lo=(len(C)-1).bit_length();assert bit_cap>=lo
    best=None
    for b in range(lo,bit_cap+1):
        k=tickets(C,b);w=rowwire(b,k);z=score(C,k)/(1<<(8*len(w)))
        v=(b,k)
        if best is None or z>best[0] or (z==best[0]and w<best[1]):best=z,w,v
    return best[2]

def priority(key):
    d,s,f=key
    return len(s),len(f),f,s

class Code:
    """Key (DFA state, suffix, literal raw question feature); feature activation from input only.
    Default row (d,b'',b'') compulsory. Row priority deterministic."""
    def __init__(self,D,rows):
        self.D=D;self.rows=dict(rows)
        assert all((i,b'',b'')in self.rows for i in range(len(D.rows)))
        self.by=defaultdict(list)
        for k,(b,t) in self.rows.items():
            d,s,f=k;assert 0<=d<len(D.rows) and len(t)==len(D.labels(d))
            rowwire(b,t);self.by[d].append(k)
        for v in self.by.values():v.sort(key=priority,reverse=True)
        self.maxk=max(len(k[1])for k in self.rows)
    def key(self,d,h,q):
        return next(k for k in self.by[d]if h.endswith(k[1])and k[2]in q)
    def row(self,d,h,q):
        k=self.key(d,h,q);b,t=self.rows[k];return dict(zip(self.D.labels(d),(F(a,1<<b)for a in t)))
    def factors(self,q,s):
        i=self.D.start;h=b'';v=[]
        for x in (*s,STOP):
            r=self.row(i,h,q)
            if x not in r:return []
            v.append(r[x])
            if x!=STOP:i=self.D.rows[i][x];h=(h+bytes([x]))[-self.maxk:]if self.maxk else b''
        return v
    def p(self,q,s):
        fac=self.factors(q,s)
        if not fac:return F(0)
        p=F(1)
        for x in fac:p*=x
        return p
    def wire(self):
        b=bytearray(b'VDC1'+field(self.D.wire())+uv(len(self.rows)))
        for (d,s,f),(k,t) in sorted(self.rows.items()):b+=uv(d)+field(s)+field(f)+rowwire(k,t)
        return bytes(b)
    @classmethod
    def load(cls,b):
        r=R(b);assert r.take(4)==b'VDC1';v=R(r.field());D=DFA.read(v);assert v.i==len(v.b)
        T={}
        for _ in range(r.u()):
            d=r.u();s=r.field();f=r.field();k=(d,s,f);assert k not in T and d<len(D.rows)
            T[k]=rowread(r,len(D.labels(d)))
        assert r.i==len(b);M=cls(D,T);assert M.wire()==b;return M
    def events(self,examples):
        for q,s in examples:
            assert self.D.valid(s);d=self.D.start;h=b''
            for x in (*s,STOP):
                yield q,d,h,x
                if x!=STOP:d=self.D.rows[d][x];h+=bytes([x])
    def product(self,examples):
        P=F(1)
        for q,s in examples:P*=self.p(q,s)
        return P
    def compiled(self,q):
        # Longest suffix of emitted history which is prefix of an *active selected* key.
        K={b''}
        for d,s,f in self.rows:
            if f in q:K.update(s[:i]for i in range(1,len(s)+1))
        return compile_states(self.D,K,lambda d,h:self.row(d,h,q))
    def mode(self,q):
        E,P=self.compiled(q)
        # Exact maximum product via reverse Dijkstra. Every optimal path is simple:
        # a cycle with product 1 would be a nonproductive absorbing control loop.
        rev=[[]for _ in E];v=[F(0)]*len(E);heap=[]
        for i,(T,p) in enumerate(zip(E,P)):
            v[i]=p.get(STOP,F(0))
            if v[i]:heappush(heap,(-v[i],i))
            for x,j in T.items():rev[j].append((i,p[x]))
        while heap:
            z,j=heappop(heap);z=-z
            if z!=v[j]:continue
            for i,a in rev[j]:
                t=z*a
                if t>v[i]:v[i]=t;heappush(heap,(-t,i))
        assert v[0]>0
        i=0;out=bytearray()
        while P[i].get(STOP,F(0))!=v[i]:
            x,j=min((x,j)for x,j in E[i].items()if P[i][x]*v[j]==v[i])
            out.append(x);i=j
            assert len(out)<len(E)
        s=bytes(out);assert self.p(q,s)==v[0];return s,v[0]

def compile_states(D,K,row=None):
    """Reachable DFA×suffix prefix-memory. K prefix-closed, includes empty."""
    K=set(K);assert b''in K and all(s[:-1]in K for s in K if s)
    def nxt(h,x):
        h=h+bytes([x])
        while h not in K:h=h[1:]
        return h
    A=[(D.start,b'')];idx={A[0]:0};E=[];P=[]
    for d,h in A:
        T={}
        for x,j in sorted(D.rows[d].items()):
            t=(j,nxt(h,x))
            if t not in idx:idx[t]=len(A);A.append(t)
            T[x]=idx[t]
        E.append(T)
        if row:P.append(row(d,h))
    return tuple(E),tuple(P)

def fit(D,examples,bit_cap,order,qfeatures,wire_cap=None):
    """Exact accepted local row births/replacements, finite caller-provided raw Q substring menu.
    No hidden fitting labels; examples are observed class code bytes under declared task."""
    examples=tuple(examples);base=Code(D,{(d,b'',b''):(0,(1,))if len(D.labels(d))==1 else ((len(D.labels(d))-1).bit_length(),tickets([0]*len(D.labels(d)),(len(D.labels(d))-1).bit_length()))for d in range(len(D.rows))})
    E=list(base.events(examples));C={d:Counter()for d in range(len(D.rows))}
    for q,d,h,x in E:C[d][x]+=1
    M=Code(D,{(d,b'',b''):fitrow([C[d][x]for x in D.labels(d)],bit_cap)for d in C})
    def valued(A):
        w=A.wire();return A.product(examples)/(1<<(8*len(w)))
    if wire_cap is not None and len(M.wire())>wire_cap:raise ValueError('mandatory grammar/base exceeds cap')
    menu=set()
    qfeatures=tuple(set(qfeatures)-{b''})
    for q,d,h,x in E:
        for n in range(min(order,len(h))+1):
            s=h[-n:]if n else b''
            menu.update((d,s,f)for f in (b'',*qfeatures)if f in q and(s or f))
    best=valued(M);accepted=[]
    # Fixed offered birth order; later edits have exact replay but no global optimum claim.
    for k in sorted(menu,key=lambda k:(len(k[1])+len(k[2]),k)):
        d,s,f=k;C=Counter()
        for q,i,h,x in E:
            if i==d and h.endswith(s)and f in q and priority(k)>=priority(M.key(i,h,q)):C[x]+=1
        if not C:continue
        row=fitrow([C[x]for x in D.labels(d)],bit_cap);N=Code(D,{**M.rows,k:row})
        if wire_cap is not None and len(N.wire())>wire_cap:continue
        z=valued(N)
        if z>best:accepted.append((len(N.wire()),z/best));M=N;best=z
    return M,accepted

def selftest():
    import random,re
    rng=random.Random(415);checks=0
    for b in range(1,5):
        D=1<<b
        for m in range(1,min(4,D)+1):
            def compositions(n,k):
                if k==1:yield (n,);return
                for v in range(1,n-k+2):
                    for C in compositions(n-v,k-1):yield(v,*C)
            for _ in range(8):
                c=[rng.randrange(8)for i in range(m)]
                k=tickets(c,b);assert score(c,k)==max(score(c,t)for t in compositions(D,m))
                assert rowread(R(rowwire(b,k)),m)==(b,k);checks+=1
    G=decimal();pat=re.compile(rb'(?:\?|0|-?(?:[1-9][0-9]*(?:\.[0-9]*[1-9])?|0\.[0-9]*[1-9]))\Z')
    for n in range(5):
        for v in product(b'0-1.9?',repeat=n):
            s=bytes(v);assert G.valid(s)==bool(pat.fullmatch(s));checks+=1
    # Deliberately arbitrary regular language, not number-specific fit.
    G=DFA([{97:1,98:2},{97:1,98:2},{97:1,98:2}],{1,2})
    X=[(b'foo',b'aaaa')]*280+[(b'bar',b'bb')]*240+[(b'foo',b'ab')]*20
    M,A=fit(G,X,4,2,[b'foo',b'bar']);N=Code.load(M.wire());assert A and M.product(X)==N.product(X)
    for q in (b'foo',b'bar',b'other'):
        E,P=N.compiled(q);assert all(sum(p.values(),F(0))==1 for p in P)
        for n in range(1,8):
            for z in product(b'ab',repeat=n):
                s=bytes(z);i=0;p=F(1)
                for x in s:p*=P[i][x];i=E[i][x]
                assert p*P[i][STOP]==N.p(q,s);checks+=1
        w,p=N.mode(q);assert p>=max(N.p(q,bytes(z))for n in range(1,len(E)+1)for z in product(b'ab',repeat=n))
        assert p==N.p(q,w)
    return dict(checks=checks,accepted=len(A),wire=len(M.wire()))
if __name__=='__main__':print(selftest())
