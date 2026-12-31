"""Projective causal likelihood factors without eager global prefix
ADDs. Exact on positive prior care for score; off-care arbitrary
bounded factor is never exposed as conditional predictive law."""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import perf_counter
from latent_projective_graph import Component,normalized_group,Graph,Effect,table_wire
from latent_symbolic_factor import Table
from latent_symbolic_filter import scalar,rename,groups,contract
from latent_capture_factor import Work,cap,STOP,uv,Refused
from latent_projective_filter import bundle
def roots(A,R):
    C=Counter(R)
    if any(type(i)!=int or not 0<=i<len(A.N)or type(n)!=int or n<1 for i,n in C.items()):raise ValueError("positive root multiplicity")
    C.pop(A.one,None)
    if A.zero in C:return None
    return tuple(sorted(C.items()))
def merge_roots(A,*R):
    C=Counter()
    for q in R:C.update(dict(q))
    return roots(A,C)
def one_root(A,i):return ()if i==A.one else None if i==A.zero else((i,1),)
def common(R):
    if not R:return ()
    C=Counter(dict(R[0]))
    for q in R[1:]:C&=Counter(dict(q))
    return tuple(sorted(C.items()))
def subtract(R,C):
    q=Counter(dict(R));q.subtract(dict(C))
    if any(v<0 for v in q.values()):raise RuntimeError("common scalar not divisor")
    return tuple(sorted((i,n)for i,n in q.items()if n))
def mass(A,R):
    z=A.one
    for i,n in R:
        v=A.one;a=i
        while n:
            if n&1:v=A.mul(v,a)
            n>>=1
            if n:a=A.mul(a,a)
        z=A.mul(z,v)
    return z
class Ledger:
    def __init__(self,max_ratio_pairs=None,max_scalar_records=None,max_terms=None,max_partial_nodes=None,max_scope_pairs=None,minimize_scope=True):
        self.rcap=cap(max_ratio_pairs);self.scap=cap(max_scalar_records);self.tcap=cap(max_terms);self.partial_cap=cap(max_partial_nodes);self.scope_cap=cap(max_scope_pairs);self.minimize_scope=bool(minimize_scope)
        self.ratio_pairs=self.ratio_hits=self.offcare_clipped=self.offcare_zero=self.canceled_records=self.canceled_occurrences=self.stripped_records=self.stripped_occurrences=self.full_materializations=self.local_products=self.local_sums=self.cache_reuses=self.norm_builds=self.norm_reuses=self.arm_visits=self.bundled=self.coalesced=self.peak_terms=self.peak_scalar_records=self.partial_nodes=self.peak_partial_nodes=self.scope_pairs=self.scope_removed=self.scope_blocked=self.scope_refused=self.direct_successors=self.projected_successors=self.stop_query_paths=0;self.R={};self.last_ratio=None;self.arena=None
    def bind(self,A):
        if self.arena is not None and self.arena is not A:raise ValueError('ratio cache arena identity')
        self.arena=A
    def scalar(self,S):
        if self.scap is not None and len(S)>self.scap:raise Refused("scalar monomial record cap")
        self.peak_scalar_records=max(self.peak_scalar_records,len(S))
    def term_count(self,n):
        if self.tcap is not None and n>self.tcap:raise Refused("latent term cap")
        self.peak_terms=max(self.peak_terms,n)
    def ratio(self,A,J,Z,allowed=None):
        from lazy_projective_care import Partial
        self.bind(A);K=J,Z,allowed
        if K in self.R:self.ratio_hits+=1;r,meta=self.R[K]
        else:
            P=Partial(A,self);p=P.collect(J,Z,allowed);r,meta=P.solve(p,self.minimize_scope);self.R[K]=(r,meta)
            self.scope_removed+=len(meta['removed']);self.scope_blocked+=len(meta['blocked']);self.scope_refused+=int(meta['reason']is not None)
        self.last_ratio=meta;return r
    def report(self):
        D={k:v for k,v in vars(self).items()if type(v)==int};S={a for j,z,a in self.R if a is not None}
        D.update(ratio_domain_snapshots=len(S),ratio_domain_snapshot_payload_bytes=sum(len(uv(len(a)))+sum(len(uv(len(v)))+sum(len(uv(i))for i in v)for v in a)for a in S));return D
def factor_ratio(A,D,J,L,allowed=None):
    """D and J are disjoint positive sums of scalar-root monomials
    (root,multiplicity). No eager common product. J=C J', D=C D'."""
    D=tuple(v for v in D if v is not None);J=tuple(v for v in J if v is not None)
    if not J:return A.zero,dict(common_records=0,common_occurrences=0,den_terms=len(D),num_terms=0)
    if not D:raise ValueError("selected path without prior term")
    C=common(D+J);L.canceled_records+=len(C);L.canceled_occurrences+=sum(n for i,n in C)
    def S(V):
        L.local_products+=len(V);L.local_sums+=max(0,len(V)-1)
        return A.sum(mass(A,subtract(v,C))for v in V)
    z,j=S(D),S(J);r=L.ratio(A,j,z,allowed)
    return r,dict(common_records=len(C),common_occurrences=sum(n for i,n in C),den_terms=len(D),num_terms=len(J),local_z=z,local_j=j,scope=L.last_ratio)
class LazyGraph:
    def __init__(self,A,live,S,C,L):
        self.A=A;self.live=dict(live);self.S=tuple(S);self.C=tuple(C);self.L=L
        self.scope=tuple(sorted(set().union(*(set(c.scope)for c in self.C))))
        if not set(self.live.values())<=set(self.scope):raise ValueError("live graph scope")
        L.scalar(S);self._W=self._Z=None
    @classmethod
    def from_eager(cls,R,L):
        S=one_root(R.A,R.W)
        if S is None:raise ValueError("absent initial term")
        return cls(R.A,R.live,S,R.C,L)
    @classmethod
    def create(cls,A,live,Fs,S,W,L,old=None,norm_cache=None):
        G,Q=groups(Fs);V=Counter(dict(S));C=[];cache={}if old is None else{c.factors:c.norm for c in old.C}
        if norm_cache is not None:cache.update(norm_cache)
        for f in Q:
            p=f.total(A)
            if p==A.zero:return None
            if p!=A.one:V[p]+=1
        L0=set(live.values())
        for s,F0 in G:
            F0=normalized_group(F0);p=cache.get(F0)
            if p is None:p=contract(A,F0,(),W).total(A);L.norm_builds+=1
            else:L.norm_reuses+=1
            if p==A.zero:return None
            if L0&set(s):C.append(Component(F0,p))
            elif p!=A.one:V[p]+=1
        S=roots(A,V)
        if S is None:return None
        R=cls(A,live,S,C,L);D={v:i+1 for i,v in enumerate(R.scope)}
        if all(v==x for v,x in D.items()):return R
        return cls(A,{k:D[v]for k,v in live.items()},S,tuple(Component(tuple(rename(A,f,D)for f in c.factors),c.norm)for c in C),L)
    def factors(self):return tuple(f for c in self.C for f in c.factors)
    def product(self):
        A=self.A;C=Counter(dict(self.S));C.update(c.norm for c in self.C if c.norm!=A.one);S=roots(A,C)
        if S is not None:self.L.scalar(S)
        return S
    @property
    def W(self):
        if self._W is None:self._W=mass(self.A,self.S);self.L.full_materializations+=1
        return self._W
    @property
    def Z(self):
        if self._Z is None:self._Z=mass(self.A,self.product());self.L.full_materializations+=1
        return self._Z
    def eager(self):return Graph(self.A,self.live,self.W,self.C)
    def event_marginal(self,names,W):return self.eager().event_marginal(names,W)
    def aux(self):return tuple(v for v in self.scope if v not in set(self.live.values()))
    def with_scalar(self,S):return LazyGraph(self.A,self.live,S,self.C,self.L)
    def roots(self):return (*(i for i,n in self.S),*(c.norm for c in self.C),*(p for f in self.factors()for x,p in f.rows))
def query_factors(R,e,W,C,D,L,prepared=None):
    A=R.A;f,reads,live=e.transform(R)if prepared is None else prepared;k=tuple(sorted(reads))
    if k in C:S,q,Fs=C[k];L.cache_reuses+=1
    else:
        S=Counter(dict(R.S));Q=[];Fs=[]
        for c in R.C:
            s=reads&set(c.scope)
            if s:Q.append(contract(A,c.factors,s,W));Fs.extend(c.factors)
            elif c.norm!=A.one:S[c.norm]+=1
        q=contract(A,Q,reads,W);S=roots(A,S);C[k]=(S,q,Fs)
    n=contract(A,(q,f),(),W).total(A)
    if f.scope:D[normalized_group(tuple(Fs)+(f,))]=n
    if S is None or n==A.zero:return None,f,live
    v=merge_roots(A,S,one_root(A,n));L.scalar(v);return v,f,live
@dataclass(frozen=True)
class Term:
    ctrl:object
    graph:LazyGraph
def combine(A,V,L):
    D={};C=Counter()
    for v in V:
        R=v.graph;k=v.ctrl,tuple(sorted(R.live.items())),R.C,R.S
        D[k]=v;C[k]+=1
    out=[]
    for k,v in D.items():
        R=v.graph
        if C[k]>1:
            p=A.const(C[k]);R=R.with_scalar(merge_roots(A,R.S,one_root(A,p)))
        out.append(Term(v.ctrl,R))
    L.coalesced+=len(V)-len(out);return tuple(out)
class Filter:
    """Score compiler, not a predictive generator on zero-care models.
    Initial exact prior normalized. Provider must produce proper
    disjoint local arms of same observed history. strip=True only for
    a known projective-invariant provider; otherwise exact absolute
    lazy mass available on demand (identically-zero incompatible
    products may remain as conservative overinclusive terms).
    """
    def __init__(self,A,ctrl,R,provider,*,strip=False,projective=False,work=None,ledger=None,trace=False,care=True,max_support_edges=None):
        if R.A is not A or R.Z!=A.one:raise ValueError("normalized prior")
        if strip and not projective:raise ValueError("strip needs projective provider contract")
        self.A=A;self.L=Ledger()if ledger is None else ledger;self.L.bind(A);self.W=Work()if work is None else work
        self.T=(Term(ctrl,LazyGraph.from_eager(R,self.L)),);self.L.term_count(1)
        self.provider=provider;self.strip=strip;self.h=b'';self.done=False;self.E=Counter();self.steps=[];self.trace=bool(trace);self.last_step=None;self.observations=0
        from lazy_projective_support import Care
        self.care=Care(A,max_support_edges)if care else None
    def observe(self,y):
        if self.done or type(y)!=int or not 0<=y<=STOP:raise ValueError("selected byte")
        A=self.A;L=self.L;D=tuple(t.graph.product()for t in self.T);J=[];V=[]
        if not self.T or self.care is not None and self.care.dead:r=A.one;meta=dict(absent_prior=True)
        else:
            for t in self.T:
                C={};Q={};arms=tuple(self.provider(self.h,t.ctrl,t.graph,y));L.arm_visits+=len(arms);v=bundle(A,arms);L.bundled+=len(arms)-len(v)
                prepared=[]
                for e in v:
                    if e.y!=y:raise ValueError("selected effect")
                    f,reads,live=e.transform(t.graph);prepared.append((e,f,reads,live))
                counts=Counter(tuple(sorted(reads))for e,f,reads,live in prepared)
                for e,f,reads,live in prepared:
                    # A selected successor already has exact local
                    # normalizers and scalar product for its numerator.
                    # Query projection only when STOP (no successor)
                    # or a real nonempty read set is shared by arms.
                    project=y==STOP or bool(reads)and counts[tuple(sorted(reads))]>1
                    if project:
                        p,_,_=query_factors(t.graph,e,self.W,C,Q,L,(f,reads,live))
                        if y==STOP:L.stop_query_paths+=1
                        else:L.projected_successors+=1
                        if p is None:continue
                        if y==STOP:J.append(p);continue
                    else:L.direct_successors+=1
                    R=LazyGraph.create(A,live,t.graph.factors()+(f,),t.graph.S,self.W,L,old=t.graph,norm_cache=Q if project else None)
                    if R is None:continue
                    p=R.product()
                    if p is None:continue
                    J.append(p);L.term_count(len(V)+1);V.append(Term(e.dst,R))
            r,meta=factor_ratio(A,D,J,L,None if self.care is None else self.care.allowed)
        Q=combine(A,V,L)
        if self.strip and Q:
            c=common(tuple(v.graph.S for v in Q));L.stripped_records+=len(c);L.stripped_occurrences+=sum(n for i,n in c)
            if c:Q=tuple(Term(v.ctrl,v.graph.with_scalar(subtract(v.graph.S,c)))for v in Q)
        # Transactional semantic commit. Sunk ADD/normalizer/probe work
        # retained in arena/ledger after any refusal.
        self.T=Q;self.E[r]+=1;self.last_step=(r,meta)
        if self.care is not None:self.care.add(r)
        if self.trace:self.steps.append((r,meta))
        self.observations+=1;self.done=y==STOP;self.h+=b''if self.done else bytes((y,))
        return r
    def event_roots(self):return tuple(sorted(self.E.items()))
    def full_mass(self):
        # General exact fallback to whole observed raw prefix likelihood
        # including STOP if supplied, not the stripped state mass.
        self.L.full_materializations+=1
        return mass(self.A,self.event_roots())
    def state_mass(self):
        # This is a scaled state if strip; not original tape mass.
        self.L.full_materializations+=1
        return self.A.sum(t.graph.Z for t in self.T)
    def wire(self,ctrl_encoder=uv):
        """Actual shared state+likelihood-roots encoding for pricing.
        External provider/CP and caller control semantics separate."""
        A=self.A;R=list(self.E)
        R.extend(i for t in self.T for i in t.graph.roots());b,at,N=A.arena_wire(R)
        w=bytearray(b'LPS1'+bytes([int(self.strip),int(self.done)])+uv(len(self.h))+self.h+b+uv(len(self.E)))
        for i,n in sorted(self.E.items()):w+=uv(at[i])+uv(n)
        w+=uv(len(self.T))
        for t in self.T:
            R0=t.graph;c=ctrl_encoder(t.ctrl);w+=uv(len(c))+c+uv(len(R0.S))+b''.join(uv(at[i])+uv(n)for i,n in R0.S)+uv(len(R0.live))
            for v,p in sorted(R0.live.items()):w+=uv(v)+uv(p)
            w+=uv(len(R0.C))
            for c in R0.C:
                w+=uv(at[c.norm])+uv(len(c.factors))
                for f in c.factors:w+=table_wire(f,at)
        return bytes(w)
    def report(self):
        return dict(raw_bytes=len(self.h),observations=self.observations,terms=len(self.T),likelihood_roots=len(self.E),wire_bytes=len(self.wire()),trace_records=len(self.steps),ratio_cache_entries=len(self.L.R),
                   arena=self.A.report(),ledger=self.L.report(),factor_work=self.W.report(),prior_support=None if self.care is None else self.care.report())

def load_state(w,provider,*,projective=False,work=None,ledger=None,ctrl_decoder=None,max_nodes=None,max_apply=None,care=True,max_support_edges=None):
    """Trusted LPS1 representation restore; not a proof of relation
    to an arbitrary original model/history. Provider ABI external."""
    from latent_symbolic_factor import Decode
    from latent_projective_graph import read_arena,read_table
    if w[:4]!=b'LPS1':raise ValueError("lazy projective state wire")
    D=Decode(w,4);s,d=D.byte(),D.byte()
    if s not in(0,1)or d not in(0,1)or s and not projective:raise ValueError("state/projective provider")
    h=D.field();A,N=read_arena(D,max_nodes,max_apply);E=Counter();q=-1
    for _ in range(D.count()):
        i,n=D.u(),D.u()
        if not q<i<N or not n or any(not 0<=A.N[j][1]<=1 for j in A.reachable((i,))if A.head(j)==A.n):raise ValueError("likelihood root bank")
        E[i]=n;q=i
    if sum(E.values())!=len(h)+d:raise ValueError("observed factor count")
    W=Work()if work is None else work;L=Ledger()if ledger is None else ledger;L.bind(A);T=[]
    for _ in range(D.count()):
        c=D.field()
        if ctrl_decoder is None:
            Q=Decode(c);ctrl=Q.u()
            if Q.i!=len(c):raise ValueError("control code")
        else:ctrl=ctrl_decoder(c)
        S=tuple((D.u(),D.u())for _ in range(D.count()))
        if any(i>=N for i,n in S)or roots(A,Counter(dict(S)))!=S:raise ValueError("scalar monomial code")
        live={}
        for _ in range(D.count()):
            a,b=D.u(),D.u()
            if a in live:raise ValueError("live name")
            live[a]=b
        C=[];seen=set()
        for _ in range(D.count()):
            p=D.u();Fs=tuple(read_table(D,N)for _ in range(D.count()));g,q=groups(Fs)
            if len(g)!=1 or q or not 0<=p<N or p==A.zero or contract(A,Fs,(),W).total(A)!=p:raise ValueError("component norm certificate")
            a=set(g[0][0])
            if a&seen or not a&set(live.values()):raise ValueError("live connected component")
            seen|=a;C.append(Component(Fs,p))
        R=LazyGraph(A,live,S,C,L)
        if R.scope!=tuple(range(1,1+len(R.scope))):raise ValueError("canonical physical IDs")
        T.append(Term(ctrl,R));L.term_count(len(T))
    if D.i!=len(w)or d and T:raise ValueError("state framing")
    R=object.__new__(Filter);R.A=A;R.W=W;R.L=L;R.T=tuple(T);R.provider=provider;R.strip=bool(s);R.h=h;R.done=bool(d);R.E=E;R.steps=[];R.trace=False;R.last_step=None;R.observations=len(h)+d
    from lazy_projective_support import Care
    R.care=Care(A,max_support_edges)if care else None
    if R.care is not None:
        for r in E:R.care.add(r)
    # Canonical repack for default control codec; custom codec caller
    # owns its reversible control representation.
    if ctrl_decoder is None and R.wire()!=w:raise ValueError("canonical lazy state")
    return R
