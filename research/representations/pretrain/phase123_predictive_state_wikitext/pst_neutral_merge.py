"""Exact neutral PST1 state quotient proposals and structural conflicts.

Population route: equal physical proper Row + common successor block
under EVERY actual map, reachable invariant subset, Moore refinement.
Min-old-ID canonical renumber & map dedup preserve full law and do
not increase actual PST1 code (all map codec modes restrict/quotient).

FIT route: only actual visited source (state, operation) transitions need
congruence; merge requests propagate forced successor equalities. Proper
row compatibility is exact affine normalized mixture α p+β_y=q on
actual old event probabilities, α>0, β>=0, α+Σβ=1. Infeasibility is
monotone under further state merges. Valid row/map completions priced
by actual CP; free α and joint missing-map code minimization remain
proposal scope, never falsely excluded. Source-only neutral equality
does NOT imply future equivalence.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter,deque
from fractions import Fraction as F
from math import lcm
from predictive_state_operations import Model,Row,map_wire,Refused
from reward_transducer_search import uv,blob

class Conflict(ValueError):pass

def labels(values):
    D={};return tuple(D.setdefault(x,len(D))for x in values)

def population(M,work,prune_unreachable=True):
    """Sufficient exact all-history quotient in current actual PST law.
    Uses all maps as offered operation alphabet (possibly more than
    reachable public keys), not claim minimal over actual raw language."""
    S={0};Q=[0]
    if prune_unreachable:
        while Q:
            s=Q.pop()
            for f in M.ops:
                work.charge(1,kind='pst_population_reachability');t=f[s]
                if t not in S:S.add(t);Q.append(t)
    else:S=set(range(M.K))
    S=tuple(sorted(S));idx={s:i for i,s in enumerate(S)}
    P=labels(M.rows[s]for s in S)
    while True:
        work.charge(len(S)*(len(M.ops)+1),kind='pst_population_partition_refine')
        X=labels((P[i],tuple(P[idx[f[s]]]for f in M.ops))for i,s in enumerate(S))
        if X==P:break
        P=X
    K=max(P)+1;rep=[None]*K
    for s,g in zip(S,P):
        if rep[g] is None:rep[g]=s
    O=[];R=[]
    for f in M.ops:
        x=tuple(P[idx[f[s]]]for s in rep)
        r=O.index(x)if x in O else len(O)
        if r==len(O):O.append(x)
        R.append(r)
    N=Model(M.base,tuple(M.rows[s]for s in rep),tuple(O),R[M.default],((g,R[r])for g,r in M.dispatch.items()),M.mode)
    a,b=M.wire(work),N.wire(work)
    if len(b)>len(a):raise AssertionError('actual invariant restriction/quotient should not increase PST code')
    return N,dict(old_states=M.K,reachable=len(S),new_states=N.K,old_bytes=len(a),new_bytes=len(b),state_map=tuple(P[idx[s]]if s in idx else None for s in range(M.K)),scope='all-history sufficient map alphabet congruence')

@dataclass(frozen=True)
class Signature:
    # one (byte, exact public p, old q) per observed byte and any
    # slope forced by ≥2 distinct p samples for same byte
    refs:tuple=()
    fixed:F|None=None
    def interval(self):
        """Exact feasible α interval (0,1], lower/upper closed except0."""
        a=F(0);b=F(1);r=self.fixed
        P=Q=F(0)
        for y,p,q in self.refs:
            if not 0<p<=1 or not 0<q<=1:raise Conflict('actual positive event probability')
            b=min(b,q/p);P+=p;Q+=q
        A=1-Q;B=1-P
        if len(self.refs)==256:
            # No unobserved byte to receive residual mass.
            if B:
                x=A/B
                if r is not None and r!=x:raise Conflict('full simplex slope')
                r=x
            elif A:raise Conflict('full simplex normalization')
        elif B>0:b=min(b,A/B)
        elif B<0:a=max(a,A/B)
        elif A<0:raise Conflict('negative residual simplex mass')
        if r is not None:a=max(a,r);b=min(b,r)
        if a>b or b<=0:raise Conflict('no common positive reserve row')
        return max(F(0),a),b
    def _fixed(self,r):
        if r is None:return self.fixed
        if self.fixed is not None and self.fixed!=r:raise Conflict('different forced mixture slopes')
        return r
    def merge(self,other):
        D={y:(p,q)for y,p,q in self.refs};r=self._fixed(other.fixed)
        for y,p,q in other.refs:
            if y not in D:D[y]=(p,q);continue
            a,b=D[y]
            if a==p:
                if b!=q:raise Conflict('same base atom different old q')
            else:
                x=(q-b)/(p-a)
                if r is not None and r!=x:raise Conflict('different slope constraints')
                r=x
        S=Signature(tuple((y,p,q)for y,(p,q)in sorted(D.items())),r)
        S.interval();return S
    @classmethod
    def from_rows(cls,observations):
        """Linear scan exact sufficient signature; multiplicity irrelevant
        for requiring each actual event probability identical."""
        D={};r=None
        for y,p,q in observations:
            p,q=F(p),F(q)
            if y not in D:D[y]=(p,q);continue
            a,b=D[y]
            if a==p:
                if b!=q:raise Conflict('same base probability conflict')
            else:
                x=(q-b)/(p-a)
                if r is not None and r!=x:raise Conflict('inconsistent common slope')
                r=x
        S=cls(tuple((y,p,q)for y,(p,q)in sorted(D.items())),r);S.interval();return S
    def feasible(self,r):
        r=F(r)
        a,b=self.interval();return 0<r and a<=r<=b
    def row(self,r):
        r=F(r)
        if not self.feasible(r):raise Conflict('outside exact reserve interval')
        X={y:q-r*p for y,p,q in self.refs};z=1-r-sum(X.values(),F(0))
        if z<0 or len(X)==256 and z:raise Conflict('actual residual mass')
        if z:X[min(set(range(256))-set(X))]=z
        D=lcm(r.denominator,*(v.denominator for v in X.values()));a=int(D*r)
        R=Row(a,tuple((y,int(D*v))for y,v in sorted(X.items())if v))
        if any(R.prob(p,y)!=q for y,p,q in self.refs):raise AssertionError('exact proper row reconstruction')
        return R

def simple(lo,hi):
    """One exact source-derived rational in positive interval; proposal,
    not physical fee minimizer."""
    if lo==hi:return hi
    if not lo:
        x=1/hi;return F(1,(x.numerator+x.denominator-1)//x.denominator)
    # Closed interval continued fraction.
    A=[];a,b=lo,hi
    while True:
        x=a.numerator//a.denominator;y=b.numerator//b.denominator
        if x!=y:z=F((a.numerator+a.denominator-1)//a.denominator);break
        if a==x:z=a;break
        A.append(x);a,b=1/(b-x),1/(a-x)
    for x in reversed(A):z=x+1/z
    if not lo<=z<=hi or z<=0:raise AssertionError('actual feasible rational')
    return z

def row_offers(S,old):
    """Actual priced feasible rows. Fixed α: one unseen-coordinate
    residual allocation is code-dominating (sum tickets, remove fields).
    Free α: explicitly offered old slopes/endpoints/continued fraction,
    not claim global minimum over all physical row encodings."""
    old=tuple(dict.fromkeys(old));lo,hi=S.interval()
    A=set((hi,simple(lo,hi)))
    if lo>0:A.add(lo)
    for r in old:A.add(F(r.base,r.total))
    R={S.row(a)for a in A if S.feasible(a)}
    # Same effective probability equation on observed refs; if S.fixed
    # exists, old row slope must agree to preserve every actual p.
    for r in old:
        alpha=F(r.base,r.total)
        if S.feasible(alpha)and all(r.prob(p,y)==q for y,p,q in S.refs):R.add(r)
    return tuple(sorted(R,key=lambda r:(len(r.wire()),r.wire())))

@dataclass(frozen=True)
class Closure:
    labels:tuple
    signatures:tuple
    members:tuple
    partial:tuple # per old map tuple new target or None per new state

class Fit:
    """Actual source trace sufficient constraints. If caller supplies
    trace or H, must be internally derived on SAME immutable Tape+old
    CP. Shape alone isn't source identity.
    """
    def __init__(self,tape,M,work,trace=None,groups=None,external_records=0):
        if tape.base!=M.base:raise ValueError('same frozen base')
        self.tape=tape;self.M=M;self.W=work;self.ext=external_records+tape.N+len(tape.P);start=work.n
        if groups is None:
            Q=tape.trace(M,work)if trace is None else trace
            if len(Q)!=len(tape.docs)or any(len(S)!=len(D)or any(not 0<=x<M.K for x in S)for S,D in zip(Q,tape.docs)):raise ValueError('actual incumbent trace extent')
            H=[Counter()for r in M.rows];g=0
            for D,S in zip(tape.docs,Q):
                for k,s in zip(D,S):
                    work.charge(1,self.ext+tape.N+g+M.K,'pst_merge_group')
                    if k not in H[s]:g+=1
                    H[s][k]+=1
        else:
            H=tuple(groups)
            if len(H)!=M.K or sum(sum(A.values())for A in H)!=tape.N or any(k not in tape.P or type(n)is not int or n<=0 for A in H for k,n in A.items()):raise ValueError('actual old exposure groups')
            g=sum(map(len,H))
        self.rows=[];self.out=[]
        for s,A in enumerate(H):
            out={};obs=[]
            for l,c in A:
                work.charge(1,self.ext+g+len(obs)+sum(map(len,self.out)),'pst_merge_actual_constraints')
                r=M.dispatch.get(M.owner(M.key(l,c)),M.default);out[r]=M.ops[r][s]
                p=tape.P[l,c];obs.append((c,p,M.rows[s].prob(p,c)))
            self.rows.append(Signature.from_rows(obs));self.out.append(out)
        self.rows=tuple(self.rows);self.out=tuple(self.out);self.records=sum(len(S.refs)+1 for S in self.rows)+sum(len(A)+1 for A in self.out)
        self.prep_work=work.n-start;work.charge(0,self.ext+self.records,'pst_merge_sufficient_stats')
    def close(self,pairs):
        """Least forced partial transition congruence containing arbitrary
        requested merge pairs. Exact row feasibility failure monotone.
        No all-partition optimum claim."""
        K=self.M.K;P=list(range(K));size=[1]*K;D=[dict(A)for A in self.out];S=list(self.rows);Q=deque(pairs)
        def root(i):
            while P[i]!=i:P[i]=P[P[i]];i=P[i]
            return i
        while Q:
            a,b=Q.popleft()
            if not 0<=a<K or not 0<=b<K:raise ValueError('actual state IDs')
            a,b=root(a),root(b)
            if a==b:continue
            if size[a]<size[b]:a,b=b,a
            self.W.charge(len(S[a].refs)+len(S[b].refs)+len(D[b])+1,self.ext+self.records+K+len(Q),'pst_merge_closure')
            # Exact infeasibility can never be repaired by adding
            # further source observations (larger merged partition).
            x=S[a].merge(S[b]);P[b]=a;size[a]+=size[b];S[a]=x
            for r,t in D[b].items():
                if r in D[a]:Q.append((D[a][r],t))
                else:D[a][r]=t
            D[b].clear()
        R=labels(root(i)for i in range(K));k=max(R)+1;members=[[]for _ in range(k)]
        for s,g in enumerate(R):members[g].append(s)
        reps=[root(A[0])for A in members];part=[]
        for r in range(len(self.M.ops)):
            part.append(tuple(R[D[s][r]]if r in D[s]else None for s in reps))
        return Closure(R,tuple(S[s]for s in reps),tuple(tuple(A)for A in members),tuple(part))
    def realize(self,C,cp_cap=None):
        """Actual one legal source-neutral physical quotient. Local map
        completion compares dense, identity, constant and actual prior
        composition/reuse; row offers actual code. Future dictionary
        coupling/free α minima remain unresolved, no optimality claim."""
        M=self.M;K=len(C.members);rows=[]
        for A,S in zip(C.members,C.signatures):
            R=row_offers(S,(M.rows[s]for s in A));self.W.charge(len(R),kind='pst_merge_actual_row_offers');rows.append(R[0])
        O=[];R=[]
        for i,P in enumerate(C.partial):
            # Actual finite canonical completion candidates.
            def valid(f):return all(t is None or f[s]==t for s,t in enumerate(P))
            F0={tuple(0 if t is None else t for t in P),tuple(s if t is None else t for s,t in enumerate(P))}
            T={t for t in P if t is not None}
            if len(T)<=1:F0.add((next(iter(T),0),)*K)
            F0.update(f for f in O if valid(f))
            for a in O:
                for b in O:
                    self.W.charge(K,kind='pst_merge_completion_composition');f=tuple(b[a[s]]for s in range(K))
                    if valid(f):F0.add(f)
            uses=int(M.default==i)+sum(r==i for r in M.dispatch.values())
            def cost(f):
                if f in O:r=O.index(f);add=0
                else:r=len(O);add=len(blob(map_wire(f,O,self.W)))+len(uv(r+1))-len(uv(r))
                return add+uses*len(uv(r)),f
            f=min(F0,key=cost);r=O.index(f)if f in O else len(O)
            if r==len(O):O.append(f)
            R.append(r)
        N=Model(M.base,tuple(rows),tuple(O),R[M.default],((g,R[r])for g,r in M.dispatch.items()),M.mode)
        w=N.wire(self.W)
        if cp_cap is not None and len(w)>cp_cap:return None
        return N
    def offers(self,cp_cap=None):
        """Finite pair-seed closures (multi-state forced merges), source
        candidate set only. Any infeasible seed safely excluded; feasible
        physical offers may not be globally cheapest. Arbitrary joint
        merge seeds via close(pairs), no claim all partitions searched."""
        seen=set();self.stats=Counter();K=self.M.K
        for a in range(K):
            for b in range(a):
                self.W.charge(1,self.ext+self.records+len(seen)*K,'pst_merge_seed');self.stats['seeds']+=1
                try:C=self.close(((a,b),))
                except Conflict:self.stats['exact_infeasible']+=1;continue
                if C.labels in seen:self.stats['duplicate_closed_partition']+=1;continue
                seen.add(C.labels);N=self.realize(C,cp_cap)
                if N is None:self.stats['offered_code_cap_refusal']+=1;continue
                self.stats['feasible_offers']+=1;yield N,C
