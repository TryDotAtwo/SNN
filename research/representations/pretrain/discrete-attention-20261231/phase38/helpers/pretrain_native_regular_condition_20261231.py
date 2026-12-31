"""Exact whole-law regular conditioning for finite stochastic native
byte/chunk/epsilon emitters, optional raw byte length bounds. Proper
Doob transform of accepted stopped path law, no local-mask substitution.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict,deque,Counter
from time import perf_counter
import pretrain_native_lexical_resolvent_20261231 as R
import pretrain_native_fresh_lexical_20261231 as L

class Impossible(Exception):pass

def frac(x):
    if isinstance(x,F):return x
    if type(x) is int:return F(x)
    raise ValueError('exact rational needed')
def bits(x):return abs(x.numerator).bit_length()+x.denominator.bit_length()
def aggregate(rows):
    out=[]
    for row in rows:
        D=defaultdict(F)
        for w,j,p in row:
            if p:D[j]+=p
        out.append(dict(D))
    return tuple(out)
def canonical(row):
    D=defaultdict(F)
    for w,j,p in row:
        if not isinstance(w,bytes):raise ValueError('raw chunk')
        p=frac(p)
        if p<0:raise ValueError('negative weight')
        if p:D[w,j]+=p
    return tuple((w,j,p) for (w,j),p in sorted(D.items()) if p)
@dataclass(frozen=True)
class Graph:
    alpha:tuple
    stop:tuple
    rows:tuple
    types:tuple=()
    def __post_init__(self):
        a=tuple(frac(x) for x in self.alpha);f=tuple(frac(x) for x in self.stop);E=tuple(canonical(row) for row in self.rows);n=len(a)
        typ=self.types or (None,)*n
        if len(f)!=n or len(E)!=n or len(typ)!=n or any(x<0 for x in a+f) or sum(a,F(0))>1:raise ValueError('subprob graph shape')
        for v,row in zip(f,E):
            if any(type(j) is not int or not 0<=j<n for w,j,p in row) or sum((p for w,j,p in row),v)>1:raise ValueError('subprob row')
        object.__setattr__(self,'alpha',a);object.__setattr__(self,'stop',f);object.__setattr__(self,'rows',E);object.__setattr__(self,'types',tuple(typ))
        object.__setattr__(self,'T',aggregate(E));object.__setattr__(self,'n',n)
    def stats(self):
        return dict(states=self.n,edges=sum(map(len,self.rows)),unlabeled_arcs=sum(map(len,self.T)),
                    label_bytes=sum(len(w) for row in self.rows for w,j,p in row),
                    rational_records=len(self.alpha)+len(self.stop)+sum(map(len,self.rows)),
                    rational_bits=sum(bits(x) for x in self.alpha+self.stop)+sum(bits(p) for row in self.rows for w,j,p in row))
    def reject(self,i):return 1-self.stop[i]-sum((p for w,j,p in self.rows[i]),F(0))

class Source(Graph):
    """Proper finite normalized source. Positive reachability and ability to
    reach a positive STOP from every reachable state prove a.s. finite path."""
    def __post_init__(self):
        super().__post_init__()
        if sum(self.alpha,F(0))!=1 or any(self.reject(i) for i in range(self.n)):raise ValueError('row not normalized')
        reach=R.reachable(self.T,self.alpha);good=R.productive(self.T,self.stop)
        if not reach<=good:raise ValueError('nonproper original generator')

@dataclass(frozen=True)
class DFA:
    table:tuple
    start:int
    accept:frozenset
    def __post_init__(self):
        object.__setattr__(self,'table',tuple(tuple(r) for r in self.table));object.__setattr__(self,'accept',frozenset(self.accept))
        n=len(self.table)
        if not 0<=self.start<n or any(len(r)!=256 or any(type(j) is not int or not 0<=j<n for j in r) for r in self.table) or any(not 0<=j<n for j in self.accept):raise ValueError('DFA')
        D=tuple({j:F(1) for j in r} for r in self.table)
        object.__setattr__(self,'live',frozenset(R.productive(D,[int(i in self.accept) for i in range(n)])))
    @classmethod
    def make(cls,n,start,accept,step):
        return cls(tuple(tuple(step(i,b) for b in range(256)) for i in range(n)),start,frozenset(accept))
    def advance(self,s,w):
        for b in w:s=self.table[s][b]
        return s
    def match(self,w):return self.advance(self.start,w) in self.accept
    def reverse(self,max_states=None):
        """Subset determinization of reversed DFA, exact language reversal."""
        Q=[self.accept];idx={self.accept:0};rows=[];acc=set();i=0
        while i<len(Q):
            S=Q[i]
            if self.start in S:acc.add(i)
            row=[]
            for b in range(256):
                z=frozenset(q for q,r in enumerate(self.table) if r[b] in S)
                if z not in idx:
                    if max_states is not None and len(Q)>=max_states:raise L.Limit('reverse DFA cap')
                    idx[z]=len(Q);Q.append(z)
                row.append(idx[z])
            rows.append(tuple(row));i+=1
        return DFA(tuple(rows),0,frozenset(acc))

def decimals():
    """Declared ASCII decimal syntax [0-9]+(dot[0-9]+)?; no semantic
    arithmetic, no canonical value or answer constraint."""
    # 0 empty,1 integer digits,2 dot seen no fractional digit,
    # 3 fractional digits,4 dead.
    def step(i,b):
        digit=48<=b<=57
        if i==0:return 1 if digit else 4
        if i==1:return 1 if digit else 2 if b==46 else 4
        if i==2:return 3 if digit else 4
        if i==3:return 3 if digit else 4
        return 4
    return DFA.make(5,0,(1,3),step)

def trim(G):
    good=R.productive(G.T,G.stop);Q=tuple(sorted(R.reachable(G.T,G.alpha,good)));ix={i:j for j,i in enumerate(Q)}
    return Graph(tuple(G.alpha[i] for i in Q),tuple(G.stop[i] for i in Q),
                 tuple(tuple((w,ix[j],p) for w,j,p in G.rows[i] if j in ix) for i in Q),tuple(G.types[i] for i in Q)),Q

def product(source,dfa,min_bytes=0,max_bytes=None,type_fn=None,max_states=None,max_edges=None):
    """Forward product only, chunk effect and causal raw byte length. STOP
    is allowed in original only; external horizon is conditioning, not
    force-stop. type_fn(s,dfa_state,length) optional immutable observable."""
    if type(min_bytes) is not int or min_bytes<0 or max_bytes is not None and (type(max_bytes) is not int or max_bytes<min_bytes):raise ValueError('length contract')
    Q=[];index={};alpha=[];rows=[];stop=[];types=[];E=0;t=perf_counter()
    def intern(k):
        if k not in index:
            if max_states is not None and len(Q)>=max_states:raise L.Limit('product state cap')
            index[k]=len(Q);Q.append(k);alpha.append(F(0))
        return index[k]
    if dfa.start in dfa.live:
        for s,p in enumerate(source.alpha):
            if p:alpha[intern((s,dfa.start,0))]+=p
    i=0
    while i<len(Q):
        s,q,l=Q[i];row=[]
        stop.append(source.stop[s] if q in dfa.accept and l>=min_bytes else F(0))
        types.append(type_fn(s,q,l) if type_fn is not None else None)
        for w,d,p in source.rows[s]:
            z=l+len(w)
            if max_bytes is not None and z>max_bytes:continue
            if max_bytes is None:z=min(z,min_bytes)
            q1=dfa.advance(q,w)
            if q1 not in dfa.live:continue
            j=intern((d,q1,z));row.append((w,j,p));E+=1
            if max_edges is not None and E>max_edges:raise L.Limit('product edge cap')
        rows.append(tuple(row));i+=1
    G=Graph(tuple(alpha),tuple(stop),tuple(rows),tuple(types));H,I=trim(G)
    return H,dict(product=G.stats(),trimmed=H.stats(),seconds=perf_counter()-t,retained_source_product_states=tuple(Q[i] for i in I))

def quotient(G):
    """Exact typed marked stochastic bisimulation. Same stop and total
    weight per (whole emitted chunk, target class). Sufficient raw-series
    equivalence; not all minimal signed linear realizations."""
    t=perf_counter();n=G.n;ids={};P=[]
    for typ,s in zip(G.types,G.stop):
        k=typ,s;ids.setdefault(k,len(ids));P.append(ids[k])
    rounds=0;checks=0
    while n:
        ids={};Q=[]
        for i,row in enumerate(G.rows):
            D=defaultdict(F)
            for w,j,p in row:D[w,P[j]]+=p;checks+=1
            k=P[i],tuple(sorted((w,c,p) for (w,c),p in D.items() if p))
            ids.setdefault(k,len(ids));Q.append(ids[k])
        rounds+=1
        if len(set(Q))==len(set(P)):P=Q;break
        P=Q
    k=len(set(P));members=[[] for _ in range(k)]
    for i,g in enumerate(P):members[g].append(i)
    A=[];F0=[];E=[];T=[]
    for V in members:
        i=V[0];A.append(sum((G.alpha[j] for j in V),F(0)));F0.append(G.stop[i]);T.append(G.types[i])
        E.append(canonical((w,P[j],p) for w,j,p in G.rows[i]))
    H=Graph(tuple(A),tuple(F0),tuple(E),tuple(T))
    return H,dict(before=G.stats(),after=H.stats(),rounds=rounds,marked_checks=checks,seconds=perf_counter()-t,partition=tuple(P))

class Direct:
    """Exact finite accepted potential and proper conditional path source.
    Product graph must already trimmed to positive reachable productivity.
    """
    def __init__(self,G,max_scc=None,max_factor_records=None):
        t=perf_counter();self.G=G
        if not G.n:raise Impossible('zero accepted mass')
        cost=R.shape_cost(G.T)
        if max_factor_records is not None and cost['records']>max_factor_records:raise L.Limit('factor records cap')
        self.F=R.Factors(G.T,max_scc);self.h=self.F.suffix(G.stop)
        if any(not 0<x<=1 for x in self.h):raise ArithmeticError('productive potential')
        self.Z=sum((a*h for a,h in zip(G.alpha,self.h)),F(0))
        if not self.Z:raise Impossible('zero accepted mass')
        alpha=tuple(a*h/self.Z for a,h in zip(G.alpha,self.h));stop=tuple(f/h for f,h in zip(G.stop,self.h))
        rows=tuple(tuple((w,j,p*self.h[j]/self.h[i]) for w,j,p in row) for i,row in enumerate(G.rows))
        self.source=Source(alpha,stop,rows,G.types);self.seconds=perf_counter()-t;self.factor_cost=cost;self.build_factor_stats=self.F.stats()
    def expected(self):
        """Exact decision counts (one initial draw and one per visited
        state), early-rejection graph, both accepted and failed attempts.
        Expected bytes as separate resource. No assumed equal hardware cost."""
        v=self.F.visits(self.G.alpha);Z=self.Z;h=self.h
        attempt=1+sum(v,F(0));cond=1+sum((x*y for x,y in zip(v,h)),F(0))/Z
        raw_bytes=sum((v[i]*p*len(w) for i,row in enumerate(self.G.rows) for w,j,p in row),F(0))
        accepted_bytes=sum((v[i]*p*len(w)*h[j] for i,row in enumerate(self.G.rows) for w,j,p in row),F(0))/Z
        return dict(Z=Z,expected_attempts=1/Z,attempt_decisions=attempt,direct_decisions=cond,rejection_decisions=attempt/Z,
                    rejection_extra_decisions=attempt/Z-cond,direct_bytes=accepted_bytes,rejection_emitted_bytes=raw_bytes/Z)
    def report(self):
        e=sum(map(len,self.G.rows));n=self.G.n
        return dict(seconds=self.seconds,graph=self.G.stats(),conditioned=self.source.stats(),build_factors=self.build_factor_stats,factors_including_diagnostics=self.F.stats(),
                    # This counts scalar rational ops outside solver with a
                    # conservative direct transform/gauge bound, not wall.
                    transform_ops_upper=4*n+2*e+2*n,transform_and_factors_records=self.factor_cost['records']+self.source.stats()['rational_records'],
                    potential_bits=sum(bits(x) for x in self.h)+bits(self.Z))

def reverse_source(source,max_scc=None,max_factor_records=None):
    """Proper reverse law via expected visits (time reversal of terminated
    paths). Labels reverse bytes too; never renormalize reversed rows
    by local outgoing weight alone."""
    Q=tuple(sorted(R.reachable(source.T,source.alpha)));ix={v:i for i,v in enumerate(Q)}
    T=R.inscope(source.T,Q)
    if max_factor_records is not None and R.shape_cost(T)['records']>max_factor_records:raise L.Limit('reverse factor records cap')
    F0=R.Factors(T,max_scc);v=F0.visits(tuple(source.alpha[i] for i in Q))
    if any(x<=0 for x in v):raise AssertionError('reachable visit')
    E=[[] for _ in Q]
    for i,s in enumerate(Q):
        for w,t,p in source.rows[s]:
            j=ix[t];E[j].append((w[::-1],i,v[i]*p/v[j]))
    a=tuple(x*source.stop[i] for i,x in zip(Q,v));f=tuple(source.alpha[i]/x for i,x in zip(Q,v))
    return Source(a,f,tuple(tuple(row) for row in E),tuple(source.types[i] for i in Q)),F0.stats()

def local_viability(G):
    """Strong local viability mask on trimmed graph, not whole-law
    conditional except the equal-future-potential criterion."""
    a=sum(G.alpha,F(0))
    if not a:raise Impossible('zero viable initial')
    A=tuple(x/a for x in G.alpha);f=[];E=[]
    for i,row in enumerate(G.rows):
        z=G.stop[i]+sum((p for w,j,p in row),F(0))
        if not z:raise ArithmeticError('unproductive row')
        f.append(G.stop[i]/z);E.append(tuple((w,j,p/z) for w,j,p in row))
    return Source(A,tuple(f),tuple(E),G.types)

class Cursor:
    """Exact raw-byte prefix law of a proper chunk/epsilon emitter.
    Boundary belief uses reusable epsilon resolvent; pending deterministic
    suffix's descriptor (remaining raw bytes,dst) merged exactly.
    """
    STOP=256
    def __init__(self,S,max_scc=None,max_factor_records=None):
        Q=tuple(sorted(R.reachable(S.T,S.alpha)))
        if len(Q)!=S.n:
            ix={i:j for j,i in enumerate(Q)}
            S=Source(tuple(S.alpha[i] for i in Q),tuple(S.stop[i] for i in Q),
                     tuple(tuple((w,ix[j],p) for w,j,p in S.rows[i]) for i in Q),tuple(S.types[i] for i in Q))
        self.S=S
        E=tuple({j:p for j,p in R0.items()} for R0 in aggregate(tuple(tuple((w,j,p) for w,j,p in row if not w) for row in S.rows)))
        if any(E) and max_factor_records is not None and R.shape_cost(E)['records']>max_factor_records:raise L.Limit('epsilon factor records cap')
        self.eps=R.Factors(E,max_scc) if any(E) else None
        self.belief={(b'',i):p for i,p in enumerate(S.alpha) if p};self.cache=None;self.prefix=b'';self.mass=F(1)
        self.peak_pending=0;self.peak_belief=len(self.belief);self.steps=0
    def law(self):
        if self.cache is not None:return self.cache[0]
        A=[F(0)]*self.S.n;D=defaultdict(lambda:defaultdict(F));stop=F(0)
        for (w,i),p in self.belief.items():
            if w:D[w[0]][w[1:],i]+=p
            else:A[i]+=p
        v=self.eps.visits(A) if self.eps is not None else A
        for i,x in enumerate(v):
            if not x:continue
            stop+=x*self.S.stop[i]
            for w,j,p in self.S.rows[i]:
                if w:D[w[0]][w[1:],j]+=x*p
        law={b:sum(V.values(),F(0)) for b,V in D.items()};law[self.STOP]=stop
        if any(p<0 for p in law.values()) or sum(law.values(),F(0))!=1:raise AssertionError('raw next law')
        self.cache=law,D
        return law
    def feed(self,b):
        q=self.law().get(b,F(0))
        if b==self.STOP or not q:raise ValueError('impossible or STOP input')
        self.belief={k:p/q for k,p in self.cache[1][b].items() if p};self.cache=None
        self.prefix+=bytes([b]);self.mass*=q;self.steps+=1
        self.peak_belief=max(self.peak_belief,len(self.belief));self.peak_pending=max(self.peak_pending,sum(bool(w) for w,i in self.belief))
        return q
    def exact_stop_mass(self):return self.mass*self.law()[self.STOP]
    def exact_prefix_mass(self):return self.mass
