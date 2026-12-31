"""Learn finite-state native transducers from raw paired byte strings.
No known arithmetic operations used for data, alignment, state or emission fit.
Input-driven deterministic state, normalized stochastic output/EOS.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from math import gcd,log
import math,hashlib,json,re,time,struct
import pretrain_tied_categorical_subset_20261231 as Exact

LEX=re.compile(rb'[0-9]+(?:\.[0-9]+)?')
PAD=256;EOS=256
# Lexical alphabet, NOT arithmetic semantics. Output strings over these
# bytes (even noncanonical), EOS proper. Marker chosen outside alphabet.
ABC=tuple(b'0123456789.')+(PAD,);AI={a:i for i,a in enumerate(ABC)}
N=len(ABC);PAIR_WIDTH=max(1,((N*N-1).bit_length()+7)//8)
WORD=8*struct.calcsize('P');PREC=(WORD//2,WORD)

def uv(n):
    assert n>=0;out=bytearray()
    while n>=128:out.append((n&127)|128);n>>=7
    out.append(n);return bytes(out)
def field(x):return uv(len(x))+x
class Reader:
    def __init__(self,w):self.w=w;self.i=0
    def take(self,n):
        v=self.w[self.i:self.i+n];assert len(v)==n;self.i+=n;return v
    def u(self):
        n=s=0
        while True:
            a=self.take(1)[0];n|=(a&127)<<s
            if a<128:return n
            s+=7
    def f(self):return self.take(self.u())

@dataclass(frozen=True)
class Event:
    doc:int;pos:int;a:bytes;b:bytes;c:object;next_byte:object

def events(D,op,bound,left):
    """All causal triggers from observed prefix; output regex only label.
    Longer raw gap / terminal / nonnumeric start still activated and scored.
    """
    assert op and bound and bound[:1]!=b'.'
    out=[]
    for di,d in enumerate(D):
        R=list(LEX.finditer(d))
        for i in range(len(R)-1):
            a,b=R[i:i+2]
            if d[a.end():b.start()]!=op:continue
            prev=d[R[i-1].end() if i else 0:a.start()]
            if not prev.endswith(left) or not d.startswith(bound,b.end()):continue
            p=b.end()+len(bound);c=LEX.match(d,p)
            out.append(Event(di,p,a.group(),b.group(),None if c is None else c.group(),
                             None if c is None or c.end()==len(d) else d[c.end()]))
    return out

def views(a,b,o):
    # Independently choose raw direction per input and output; optional
    # left PAD alignment of each oriented input. All candidate bits explicit.
    x=a[::-1] if o&1 else a;y=b[::-1] if o&2 else b
    n=max(len(x),len(y))
    A=((PAD,)*(n-len(x))+tuple(x)) if o&8 else (tuple(x)+(PAD,)*(n-len(x)))
    B=((PAD,)*(n-len(y))+tuple(y)) if o&16 else (tuple(y)+(PAD,)*(n-len(y)))
    return tuple(AI[i]*N+AI[j] for i,j in zip(A,B))
PP=AI[PAD]*N+AI[PAD]
def pairs(a,b,c,o):
    U=views(a,b,o);z=c[::-1] if o&4 else c
    return tuple((U[i] if i<len(U) else PP,AI[y]) for i,y in enumerate(tuple(z)+(EOS,)))

def qcounts(E):
    C=Counter()
    for e in E:
        if e.c is None:continue
        C.update(AI[y] for y in e.c);C[AI[EOS]]+=1
    return tuple(C[i] for i in range(N))
def qprob(Q):
    Z=2*sum(Q)+N
    return tuple(F(2*c+1,Z) for c in Q)
def ledger(probs,C):
    factors=Counter();e=0
    for y,m in C.items():
        p=probs[y];assert p>0
        a,k=Exact.twos(p.numerator);b,l=Exact.twos(p.denominator);e+=m*(k-l)
        if a>1:factors[a]+=m
        if b>1:factors[b]-=m
    return Exact.Ledger(tuple(sorted((a,m) for a,m in factors.items() if m)),e)
def sumledger(items):
    H=Counter();e=0
    for L,s in items:
        e+=s*L.exponent
        for a,m in L.factors:H[a]+=s*m
    return Exact.Ledger(tuple(sorted((a,m) for a,m in H.items() if m)),e)

@dataclass(frozen=True)
class Choice:
    payload:bytes
    p:tuple

def unpack_choice(r,q):
    tag=r.take(1)[0]
    if tag==0:return Choice(b'\0',q)
    if tag==1:
        y,j=r.take(2);assert y<N and 1<=j<=255
        p=tuple((256-j)*v/256+(F(j,256) if i==y else 0) for i,v in enumerate(q))
        return Choice(bytes([1,y,j]),p)
    assert tag==2;k=r.u();C={};w=bytearray([2]);w+=uv(k)
    for _ in range(k):
        y=r.take(1)[0];n=r.u();assert y<N and n>0 and y not in C;C[y]=n;w+=bytes([y])+uv(n)
    z=len(C);s=sum(C.values());assert z>0
    return Choice(bytes(w),tuple((C.get(i,0)+z*v)/(s+z) for i,v in enumerate(q)))

class Emissions:
    def __init__(self,Q):self.Q=Q;self.q=qprob(Q);self.cache={};self.choices=0
    def row(self,C,implicit=False):
        k=tuple(sorted(C.items()));key=(k,implicit)
        if key in self.cache:return self.cache[key]
        n=sum(C.values());z=len(C);q=self.q
        candidates=[Choice(b'\0',q)]
        # Exact discrete mode vs backoff gate optimum: continuous p_hit
        # maximization clipped to finite grid, neighboring legal grid points.
        for y,h in C.items():
            g=(F(h,n)-q[y])/(1-q[y])
            if g<=0:continue
            t=g*256;j=t.numerator//t.denominator
            for a in set((max(1,min(255,j)),max(1,min(255,j+1)))):
                p=tuple((256-a)*v/256+(F(a,256) if i==y else 0) for i,v in enumerate(q))
                candidates.append(Choice(bytes([1,y,a]),p))
        w=b'\x02'+uv(z)+b''.join(bytes([y])+uv(c) for y,c in k)
        candidates.append(Choice(w,tuple((C.get(i,0)+z*v)/(n+z) for i,v in enumerate(q))))
        price=lambda a: (0 if a.payload==b'\0' else PAIR_WIDTH+len(a.payload)) if implicit else len(a.payload)
        best=candidates[0];L=ledger(best.p,C)
        for a in candidates[1:]:
            A=ledger(a.p,C)
            e=Exact.compare_ledgers(A,8*price(a),L,8*price(best),PREC)
            if e['sign']>0 or e['sign']==0 and a.payload<best.payload:best,L=a,A
        ll=sum(m*(log(best.p[y].numerator)-log(best.p[y].denominator)) for y,m in C.items())
        z=(best,L,ll,len(best.payload));self.cache[key]=z;self.choices+=len(candidates);return z

def swidth(n):return max(1,((n-1).bit_length()+7)//8)
@dataclass
class Model:
    o:int
    kind:str  # U stateless, P position, M learned explicit state
    Q:tuple
    rows:list # state->u:(dest,Choice)
    def __post_init__(self):self.q=qprob(self.Q)
    def next(self,s,u):
        if self.kind=='U':return 0
        if self.kind=='P':return min(s+1,len(self.rows)-1)
        return self.rows[s].get(u,(0,None))[0]
    def p(self,s,u):
        x=self.rows[s].get(u);return self.q if x is None else x[1].p
    def pack(self):
        out=bytearray(b'NFT1'+self.kind.encode()+bytes([self.o]));out+=b''.join(uv(c) for c in self.Q);out+=uv(len(self.rows))
        w=swidth(len(self.rows))
        for S in self.rows:
            out+=uv(len(S))
            for u,(d,P) in sorted(S.items()):
                out+=u.to_bytes(PAIR_WIDTH,'little')
                if self.kind=='M':out+=d.to_bytes(w,'little')
                out+=P.payload
        return bytes(out)
    @classmethod
    def unpack(cls,w):
        r=Reader(w);assert r.take(4)==b'NFT1';k=r.take(1).decode();o=r.take(1)[0];assert k in 'UPM'
        Q=tuple(r.u() for _ in range(N));q=qprob(Q);n=r.u();assert n>0;rows=[]
        for s in range(n):
            d={}
            for _ in range(r.u()):
                u=int.from_bytes(r.take(PAIR_WIDTH),'little');assert u<N*N and u not in d
                t=int.from_bytes(r.take(swidth(n)),'little') if k=='M' else 0
                assert t<n;d[u]=(t,unpack_choice(r,q))
            rows.append(d)
        assert r.i==len(w);return cls(o,k,Q,rows)
    def likelihood(self,a,b,c):
        s=0;z=F(1)
        for u,y in pairs(a,b,c,self.o):z*=self.p(s,u)[y];s=self.next(s,u)
        return z
    def emission_cycle(self,a,b):
        U=views(a,b,self.o);s=0;t=0;E=[];seen={}
        while True:
            if t>=len(U):
                if s in seen:return E,seen[s],t-seen[s]
                seen[s]=t;u=PP
            else:u=U[t]
            E.append(self.p(s,u));s=self.next(s,u);t+=1
    def prefix(self,a,b,r):
        """Exact probability raw output begins r (unknown output length)."""
        if any(y not in AI or y==PAD for y in r):return F(0)
        E,mu,lam=self.emission_cycle(a,b)
        at=lambda t:E[t] if t<len(E) else E[mu+(t-mu)%lam]
        if not self.o&4:
            z=F(1)
            for t,y in enumerate(r):z*=at(t)[AI[y]]
            return z
        # Reverse output: raw prefix iff oriented string ends reverse(r).
        z=tuple(AI[y] for y in r[::-1]);S=F(1);terms=[]
        for t in range(mu+lam):
            f=at(t+len(z))[AI[EOS]]
            for j,y in enumerate(z):f*=at(t+j)[y]
            terms.append(S*f);S*=1-at(t)[AI[EOS]]
        rho=F(1)
        for t in range(mu,mu+lam):rho*=1-at(t)[AI[EOS]]
        assert rho<1
        return sum(terms[:mu],F(0))+sum(terms[mu:],F(0))/(1-rho)

def stats_model(M,E):
    C=defaultdict(Counter)
    for e in E:
        if e.c is None:continue
        s=0
        for u,y in pairs(e.a,e.b,e.c,M.o):C[s,u][y]+=1;s=M.next(s,u)
    led=[];ll=0.;n=0
    for (s,u),c in C.items():
        p=M.p(s,u);led.append((ledger(p,c),1));n+=sum(c.values());ll+=sum(m*(log(p[y].numerator)-log(p[y].denominator)) for y,m in c.items())
    return ll,sumledger(led),n

def simple(E,o,Em,kind):
    assert kind in 'UP';C=defaultdict(Counter);last=0
    for e in E:
        if e.c is None:continue
        for i,(u,y) in enumerate(pairs(e.a,e.b,e.c,o)):
            s=0 if kind=='U' else i;last=max(last,s);C[s,u][y]+=1
    rows=[{} for _ in range(last+1)]
    ll=0.;L=[]
    for (s,u),c in C.items():
        a,l,v,_=Em.row(c,True);ll+=v;L.append((l,1))
        if a.payload!=b'\0':rows[s][u]=(0,a) # implicit state progression, default row omit
    M=Model(o,kind,Em.Q,rows)
    return M,ll,sumledger(L)

# Prefix trie state-merge learner. All observed trajectories retained.
def trie(E,o):
    S=[{}]
    for e in E:
        if e.c is None:continue
        s=0
        for u,y in pairs(e.a,e.b,e.c,o):
            c,d=S[s].get(u,(Counter(),None));c[y]+=1
            if y!=AI[EOS] and d is None:d=len(S);S.append({})
            S[s][u]=(c,d)
            if y!=AI[EOS]:s=d
    return S

class Merge:
    def __init__(self,S,Em,o):
        self.S={i:d for i,d in enumerate(S)};self.parent=list(range(len(S)));self.Em=Em;self.o=o
        self.ss={i:self.state_stats(d) for i,d in self.S.items()}
        self.rowcount=sum(len(d) for d in self.S.values());self.basebytes=sum(x[1] for x in self.ss.values())
        self.ll=sum(x[0] for x in self.ss.values());self.merges=0;self.proposals=0;self.exact_checks=0
        self.initial=len(S);self.complete=False
    def find(self,i):
        if i is None:return None
        while self.parent[i]!=i:i=self.parent[i]
        return i
    def state_stats(self,R):
        ll=0.;b=len(uv(len(R)));ls=[]
        for u,(c,d) in R.items():
            a,L,z,k=self.Em.row(c);ll+=z;b+=PAIR_WIDTH+k;ls.append((L,1))
        return ll,b,sumledger(ls)
    def model_bytes(self,n,b,r):
        return 6+sum(len(uv(x)) for x in self.Em.Q)+len(uv(n))+b+swidth(n)*r
    def proposal(self,A,B):
        self.proposals+=1;P={};rows={};touched=set();stack=[(A,B)]
        def find(i):
            i=self.find(i)
            while i in P:i=P[i]
            return i
        def get(i):return rows[i] if i in rows else self.S[i]
        while stack:
            a,b=map(find,stack.pop())
            if a==b:continue
            if b<a:a,b=b,a
            R=dict(get(a));T=get(b);touched.update((a,b));P[b]=a
            for u,(c,d) in T.items():
                if u not in R:R[u]=(c,d);continue
                x,y=R[u]
                if y is not None and d is not None:stack.append((y,d))
                R[u]=(x+c,y if y is not None else d)
            rows[a]=R;rows.pop(b,None)
        if not touched:return None
        reps=set(find(i) for i in touched);new={i:get(i) for i in reps};ss={i:self.state_stats(d) for i,d in new.items()}
        ll=sum(x[0] for x in ss.values())-sum(self.ss[i][0] for i in touched)
        b=self.basebytes+sum(x[1] for x in ss.values())-sum(self.ss[i][1] for i in touched)
        r=self.rowcount+sum(len(d) for d in new.values())-sum(len(self.S[i]) for i in touched)
        n=len(self.S)+len(reps)-len(touched)
        delta=self.model_bytes(n,b,r)-self.model_bytes(len(self.S),self.basebytes,self.rowcount)
        L=sumledger([(x[2],1) for x in ss.values()]+[(self.ss[i][2],-1) for i in touched])
        return dict(new=new,ss=ss,map={i:find(i) for i in touched},touched=touched,ll=ll,b=b,r=r,n=n,cost=delta,L=L,net=ll-8*delta*log(2))
    def apply(self,p):
        for i in p['touched']:self.S.pop(i);self.ss.pop(i);self.parent[i]=p['map'][i]
        self.S.update(p['new']);self.ss.update(p['ss']);self.basebytes=p['b'];self.rowcount=p['r'];self.ll+=p['ll'];self.merges+=1
    def fit(self,deadline=None):
        red={0}
        while True:
            if deadline is not None and time.perf_counter()>=deadline:break
            red={self.find(x) for x in red};blue=set()
            for x in red:
                for c,d in self.S[x].values():
                    d=self.find(d)
                    if d is not None and d not in red:blue.add(d)
            if not blue:self.complete=True;break
            # Most observed frontier state, lex insertion id tie.
            b=min(blue,key=lambda i:(-sum(sum(c.values()) for c,d in self.S[i].values()),i))
            # Exact best among admissible red-blue proposals, not global
            # all partitions. Compare wire-priced ratio ledgers, no rounding.
            best=None
            for a in sorted(red):
                if deadline is not None and time.perf_counter()>=deadline:break
                p=self.proposal(a,b)
                if p is None:continue
                self.exact_checks+=1
                z=Exact.certificate(p['L'],8*p['cost'],PREC)
                if z['sign']<=0:continue
                if best is None or Exact.compare_ledgers(p['L'],8*p['cost'],best['L'],8*best['cost'],PREC)['sign']>0:best=p
            if best is not None:self.apply(best)
            elif deadline is None or time.perf_counter()<deadline:red.add(b)
        return self.finish()
    def finish(self):
        ids=sorted(self.S);assert ids[0]==0;M={x:i for i,x in enumerate(ids)};rows=[]
        for s in ids:
            d={}
            for u,(c,t) in self.S[s].items():
                a,*_=self.Em.row(c);d[u]=(0 if t is None else M[self.find(t)],a)
            rows.append(d)
        O=Model(self.o,'M',self.Em.Q,rows)
        assert len(O.pack())==self.model_bytes(len(self.S),self.basebytes,self.rowcount)
        return O

def screen(E,Em,orientations=range(32)):
    best=None;rows=[]
    for o in orientations:
        for k in 'UP':
            t=time.perf_counter();M,ll,L=simple(E,o,Em,k);w=len(M.pack())
            rows.append(dict(orientation=o,kind=k,states=len(M.rows),wire=w,ll=ll,net=ll-8*w*log(2),seconds=time.perf_counter()-t))
            if best is None or Exact.compare_ledgers(L,8*w,best[2],8*len(best[0].pack()),PREC)['sign']>0:best=M,ll,L
    return best,rows

def split(e):
    # Established team 1/5 diagnostic split, disjoint exact input pair.
    return int.from_bytes(hashlib.sha256(b'NFT1\0'+field(e.a)+field(e.b)).digest(),'big')%5!=0

def read_docs(path):
    D=[];h=hashlib.sha256()
    for line in open(path,'rb'):
        j=json.loads(line);a=j['question'].encode();b=j['answer'].encode()
        for x in (a,b):h.update(len(x).to_bytes(8,'little'));h.update(x)
        D.append(a+b'\n'+b)
    return D,h.hexdigest()

def forward_greedy(M,a,b):
    # Exact conditional mode trajectory (not global most likely raw string).
    # Expose cap only from supplied caller; no forced length in probability law.
    pass


def minimize(M):
    if M.kind!='M':return M
    n=len(M.rows);U=range(N*N)
    # Full finite input alphabet incl PAD/unknown. Same probability+future
    # state equivalence, not merely empirical output matches.
    labels=[tuple(M.p(s,u) for u in U) for s in range(n)]
    def classes(keys):
        d={};return tuple(d.setdefault(k,len(d)) for k in keys)
    g=classes(labels)
    while True:
        h=classes((labels[s],tuple(g[M.next(s,u)] for u in U)) for s in range(n))
        if h==g:break
        g=h
    reps={}
    for s,k in enumerate(g):reps.setdefault(k,s)
    rows=[]
    for k,s in sorted(reps.items()):
        r={}
        for u in U:
            p=M.p(s,u);d=g[M.next(s,u)]
            if d==0 and p==M.q:continue
            a=M.rows[s].get(u,(0,Choice(b'\0',M.q)))[1]
            r[u]=(d,a)
        rows.append(r)
    if len(rows)==1:return Model(M.o,'U',M.Q,[{u:(0,a) for u,(d,a) in rows[0].items() if a.p!=M.q}])
    return Model(M.o,'M',M.Q,rows)

class TupleModel:
    """Strong memorization/copy exact-pair residual, unseen pair base law."""
    def __init__(self,base,entries):self.base=base;self.entries=entries;self.o=base.o
    def local(self,a,b):
        return self.entries.get((a,b))
    def likelihood(self,a,b,c):
        q=self.base.likelihood(a,b,c);R=self.local(a,b)
        if R is None:return q
        g,D,_=R;return (1-g)*q+g*D.get(c,0)
    def prefix(self,a,b,r):
        q=self.base.prefix(a,b,r);R=self.local(a,b)
        if R is None:return q
        g,D,_=R;return (1-g)*q+g*sum(p for c,p in D.items() if c.startswith(r))
    def pack(self):
        w=bytearray(b'NTL1'+field(self.base.pack())+uv(len(self.entries)))
        for (a,b),(g,D,p) in sorted(self.entries.items()):w+=field(a)+field(b)+p
        return bytes(w)
    @classmethod
    def unpack(cls,w):
        r=Reader(w);assert r.take(4)==b'NTL1';B=Model.unpack(r.f());E={}
        for _ in range(r.u()):
            a,b=r.f(),r.f();tag=r.take(1)[0]
            if tag==1:
                c=r.f();j=r.take(1)[0];assert 1<=j<=255
                E[a,b]=(F(j,256),{c:F(1)},b'\x01'+field(c)+bytes([j]))
            else:
                assert tag==2;k=r.u();C={}
                for j in range(k):
                    c=r.f();v=r.u();assert c not in C and v>0;C[c]=v
                n=sum(C.values());assert n>0
                p=b'\x02'+uv(k)+b''.join(field(c)+uv(v) for c,v in sorted(C.items()))
                E[a,b]=(F(n,n+k),{c:F(v,n) for c,v in C.items()},p)
        assert r.i==len(w);return cls(B,E)

def string_ledger(Q,C):
    H=Counter();e=0
    for c,m in C.items():
        p=Q[c];assert p>0
        a,k=Exact.twos(p.numerator);b,l=Exact.twos(p.denominator);e+=m*(k-l)
        if a>1:H[a]+=m
        if b>1:H[b]-=m
    return Exact.Ledger(tuple(sorted((a,m) for a,m in H.items() if m)),e)

def fit_tuple(base,E):
    R=defaultdict(Counter)
    for e in E:
        if e.c is not None:R[e.a,e.b][e.c]+=1
    out={}
    for (a,b),C in R.items():
        n=sum(C.values());q={c:base.likelihood(a,b,c) for c in C};L=string_ledger(q,C);best=None;bp=0
        candidates=[]
        for c,h in C.items():
            g=(F(h,n)-q[c])/(1-q[c])
            if g<=0:continue
            t=g*256;j=t.numerator//t.denominator
            for x in set((max(1,min(255,j)),max(1,min(255,j+1)))):
                candidates.append((F(x,256),{c:F(1)},b'\x01'+field(c)+bytes([x])))
        k=len(C);w=b'\x02'+uv(k)+b''.join(field(c)+uv(v) for c,v in sorted(C.items()))
        candidates.append((F(n,n+k),{c:F(v,n) for c,v in C.items()},w))
        for g,D,p in candidates:
            P={c:(1-g)*q[c]+g*D.get(c,0) for c in C};A=string_ledger(P,C);cost=8*(len(field(a))+len(field(b))+len(p))
            if Exact.compare_ledgers(A,cost,L,bp,PREC)['sign']>0:best=g,D,p;L=A;bp=cost
        if best is not None:out[a,b]=best
    return TupleModel(base,out)

def stats_strings(M,E):
    C=Counter((e.a,e.b,e.c) for e in E if e.c is not None);ll=0.;L=[];n=0
    for (a,b,c),v in C.items():
        p=M.likelihood(a,b,c);ll+=v*(log(p.numerator)-log(p.denominator));n+=v
        L.append((string_ledger({c:p},{c:v}),1))
    return ll,sumledger(L),n
