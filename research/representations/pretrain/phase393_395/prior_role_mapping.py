"""Prior-completed-field conditional role-map admission, no raw loader.

Each actual source field yields an immutable batch of typed relation records.
Context input is owner actual prior-field value or declared after-field
side-information proposal; never use a current parse as a causal oracle.
Every record reads the SAME prior completed-field state, then all commit.

Proper local donor row = (old raw capture law + actual prior counts)/(N+1).
One old ticket is explicit physical reserve, NOT an inferred prior.
Same group role-only count and distinct-donor controls, plus actual owner
context-independent experts. One shared free outer simplex, not rare-context
rates. Actual full raw field likelihood must sum all latent paths and match
same-context-independent controls; this conditional pair chart is proposal
only even when its context was genuinely prior.

All deterministic maps factoring actual input feature cells: mandatory prior
same-cell records, optional other cells. Fractional hit/count optimum grants
independent per-event class membership (safe all-class proxy upper only).
Prior target hit postings avoid full cell Cartesian enumeration.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from math import floor,ceil,log
from time import monotonic
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from first_cut_binding_native import SharedLimits
from first_cut_training import box,primitive
from predictive_state_operations import ticks

ONE=(F(1),F(1))
@dataclass(frozen=True)
class Record:
    role:object # actual physical typed output role/group
    cell:object # actual pure structural input feature, analysis-only
    value:bytes
    old:tuple # actual directed old capture target mass
    count:int=1
    def __post_init__(self):
        if type(self.value)is not bytes or type(self.count)is not int or self.count<=0:raise ValueError("actual completed-field observed relation")
        hash(self.role);hash(self.cell);B=box(self.old)
        if not 0<B[0]<=B[1]<=1:raise ValueError("actual positive old capture target")
        object.__setattr__(self,"old",B)

@dataclass(frozen=True)
class Map:
    key:object
    classify:object # pure actual paid feature program on (role,cell)
    cp:bytes
    def __post_init__(self):
        if not callable(self.classify)or type(self.cp)is not bytes:raise ValueError("actual paid structural class map")
        hash(self.key)

@dataclass(frozen=True)
class Point:
    weights:tuple
    raw:tuple
    gradient:tuple
    upper:int
    tickets:tuple=()

class Tape:
    """Actual directed ratio boxes grouped by equality. Fixed-grid
    gradient aggregation avoids giant cross-event denominators."""
    def __init__(self,L,bits,width,limbs=None):
        if type(bits)is not int or bits<0 or type(width)is not int or width<2:raise ValueError("actual source ratio grid/width")
        self.L=L;self.Q=SharedLimits(L,limbs);self.bits=bits;self.S=1<<bits;self.width=width;self.H=Arena(L);self.rows={};self.n=0;self.valid=True;self.sealed=False;self.Q.check(self.S)
    def close(self):self.valid=False;self.rows.clear();self.H.close()
    def add(self,row,count):
        if not self.valid or self.sealed or type(count)is not int or count<=0:raise ValueError("actual open source ratio tape")
        R=tuple(box(x)for x in row)
        if len(R)!=self.width or R[0]!=ONE:raise ValueError("actual same positive old reserve row")
        try:
            self.L.charge(len(R))
            if R not in self.rows:self.H.add(2+2*len(R));self.rows[R]=0
            for a,b in R:self.Q.check(a);self.Q.check(b)
            self.rows[R]+=count;self.n+=count
        except BaseException:self.close();raise
    def seal(self):self.sealed=True;return self
    def point(self,w,tickets=()):
        if not self.valid or not self.sealed:raise ValueError("complete actual source ratio tape")
        q=tuple(map(F,w));L=self.Q;S=self.S
        if len(q)!=self.width or min(q)<0 or not q[0]or sum(q)!=1:raise ValueError("actual proper old positive simplex")
        a=b=0;G=[[0,0]for _ in q]
        for R,n in self.rows.items():
            z=L.dot(tuple(x[0]for x in R),q);v=L.dot(tuple(x[1]for x in R),q)
            a+=n*ticks(z,self.bits)[0];b+=n*ticks(v,self.bits)[1]
            for j,(x,y)in enumerate(R):
                G[j][0]+=floor(L.mul(L.div(x,v),n*S));G[j][1]+=ceil(L.mul(L.div(y,z),n*S))
        # True log gradient, Euler q dot grad=N. 3/2>1/ln2.
        gap=max(0,max(x[1]for x in G)-self.n*S);U=b+ceil(F(3*gap,2))
        return Point(q,(a,b),tuple(tuple(x)for x in G),U,tuple(tickets))
    def old(self):return self.point((F(1),)+(F(0),)*(self.width-1))
    def fit(self,work_budget,reference=None):
        """Numeric EM proposal only; exact directed tangent authority.
        No arbitrary convergence tolerance: one physical byte of gap or
        admitted resource. Round positive reserve and proposal tickets,
        D>3 N K/16 protects <8 bits relative to exact numeric point."""
        if type(work_budget)is not int or work_budget<0:raise ValueError("actual proposal work offer")
        old=self.old()if reference is None else reference
        if old.upper<=8*self.S:return old
        try:import numpy as np
        except ImportError:return old
        K=self.width;N=len(self.rows);W=N*K
        if not N or work_budget<W:return old
        H=Arena(self.L)
        try:
            H.add(4*W+N+8*K);self.L.charge(W);left=work_budget-W;B=np.empty((N,K),np.float64);M=np.empty(N,np.float64)
            for i,(r,n)in enumerate(self.rows.items()):
                z=max(x[1]for x in r);B[i]=[float((a+b)/(2*z))for a,b in r];M[i]=float(n)
            q=np.full(K,1/K);best=None;cost=3*W+4*K
            while left>=cost and self.L.used+cost<=self.L.work and (self.L.deadline is None or monotonic()<self.L.deadline):
                self.L.charge(cost);left-=cost;z=B@q
                if np.any(z<=0)or not np.all(np.isfinite(z)):break
                G=B.T@(M/z);s=float(M@np.log(z))
                if best is None or s>best[0]:best=(s,q.copy())
                if float(G.max()-self.n)<=8*log(2):break
                v=q*G;v/=v.sum()
                if np.array_equal(q,v):break
                q=v
            if best is None:return old
            q=tuple(F.from_float(float(x))for x in best[1]);s=sum(q);q=tuple(x/s for x in q);D=1+floor(F(3*self.n*K,16));T=primitive(tuple(max(1,ceil(x*D))if j==0 else ceil(x*D)for j,x in enumerate(q)));t=sum(T)
            p=self.point(tuple(F(x,t)for x in T),T);q=max((old,p),key=lambda x:x.raw[0]);return Point(q.weights,q.raw,q.gradient,min(old.upper,p.upper),q.tickets)
        except (Refused,MemoryError):return old
        finally:H.close()

def relative(B,n,h):
    if type(n)is not int or type(h)is not int or not 0<=h<=n:raise ValueError("actual prior positive occurrence counts")
    return (1+h/B[1])/(n+1),(1+h/B[0])/(n+1)

class Counts:
    def __init__(self):self.n=0;self.V={}
    def hit(self,y):return self.V.get(y,0)
    def add(self,y,n,H):
        if y not in self.V:H.add(2+len(y));self.V[y]=0
        self.V[y]+=n;self.n+=n

class State:
    def __init__(self,L,Maps):
        self.H=Arena(L);self.direct={};self.cells={};self.hit={};self.maps=[{}for _ in Maps];self.L=L
    def close(self):self.direct.clear();self.cells.clear();self.hit.clear();self.maps=[];self.H.close()
    def row(self,D,k):
        r=D.get(k)
        if r is None:self.H.add(4);r=Counts();D[k]=r
        return r

class Catalog:
    def __init__(self,maps,L,bits,expected_fields,source_token,*,direct_experts=(),limbs=None,owner_certified=False):
        M=tuple(maps);E=tuple(direct_experts)
        if owner_certified is not True or source_token is None or type(expected_fields)is not int or expected_fields<0 or len({m.key for m in M})!=len(M)or any(not isinstance(m,Map)for m in M)or any(not callable(f)for f in E):raise ValueError("actual complete source conditional proxy scope")
        self.M=M;self.E=E;self.L=L;self.bits=bits;self.S=1<<bits;self.expected=expected_fields;self.token=source_token;self.state=State(L,M);self.direct=Tape(L,bits,3+len(E),limbs);self.all=Tape(L,bits,4+len(E),limbs);self.tapes=[Tape(L,bits,4+len(E),limbs)for m in M];self.valid=True;self.sealed=False;self.fields=self.occurrences=self.known=self.same_cell=self.context_active=0
    def close(self):
        self.valid=False;self.state.close();self.direct.close();self.all.close()
        for t in self.tapes:t.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def _upper(self,r):
        # At actual smallest B, relative hit fraction is largest. Start
        # with mandatory equal-cell records AND one old reserve ticket.
        S=self.state;C=S.cells.get((r.role,r.cell));n=1+(0 if C is None else C.n);h=r.old[0]+(0 if C is None else C.hit(r.value))
        D=S.hit.get((r.role,r.value),{});V=[];H=Arena(self.L)
        try:
            H.add(4*len(D))
            for x,b in D.items():
                self.L.charge()
                if x==r.cell:continue
                a=S.cells[r.role,x].n;V.append((F(b,a),a,b))
            for z,a,b in sorted(V,reverse=True):
                self.L.charge()
                if b*n<=h*a:break
                n+=a;h+=b
            v=h/(n*r.old[0]);return v,v
        finally:H.close() # positive upper-envelope coefficient, NOT realized lower
    def field(self,records,reset=False,*,owner_certified=False):
        """Actual immutable completed field; all records read before
        any actual commit. Current x side information may be proposal
        but never a generator raw-score certificate."""
        if owner_certified is not True or not self.valid or self.sealed or self.fields>=self.expected or type(records)is not tuple or type(reset)is not bool or any(not isinstance(r,Record)for r in records):raise ValueError("actual completed-field proxy batch")
        S=self.state;H=Arena(self.L);Q=[]
        try:
            for r in records:
                self.L.charge();D=S.direct.get(r.role);N=0 if D is None else D.n;h=0 if D is None else D.hit(r.value);K=0 if D is None else len(D.V)
                self.occurrences+=r.count;self.known+=r.count*bool(h);self.same_cell+=r.count*((r.role,r.cell)in S.cells)
                R=(ONE,relative(r.old,N,h),relative(r.old,K,int(bool(h))),*(box(f(r,D))for f in self.E));self.direct.add(R,r.count)
                self.all.add((*R,self._upper(r)),r.count)
                X=[];H.add(1+len(self.M))
                for j,m in enumerate(self.M):
                    self.L.charge();z=m.classify(r.role,r.cell);hash(z);k=r.role,z;C=S.maps[j].get(k)
                    v=ONE if C is None else relative(r.old,C.n,C.hit(r.value));self.context_active+=r.count*(C is not None and bool(C.n))
                    self.tapes[j].add((*R,v),r.count);X.append(k)
                Q.append((r,tuple(X)))
            if reset:
                S.close();self.state=State(self.L,self.M)
            else:
                for r,X in Q:
                    self.L.charge(3+len(X));S.row(S.direct,r.role).add(r.value,r.count,S.H);S.row(S.cells,(r.role,r.cell)).add(r.value,r.count,S.H)
                    k=r.role,r.value;D=S.hit.get(k)
                    if D is None:S.H.add(3+len(r.value));D={};S.hit[k]=D
                    if r.cell not in D:S.H.add(2);D[r.cell]=0
                    D[r.cell]+=r.count
                    for j,k in enumerate(X):S.row(S.maps[j],k).add(r.value,r.count,S.H)
            self.fields+=1
        except BaseException:self.close();raise
        finally:H.close()
    def seal(self):
        if not self.valid or self.fields!=self.expected:raise ValueError("actual complete conditional source proxy")
        self.direct.seal();self.all.seal()
        for t in self.tapes:t.seal()
        self.sealed=True;return self
    def decide(self,work_budget,*,fee_floor=0,actual_map_fees=None):
        """All-rate and finite proposals on CONDITIONAL PAIR chart.
        Full raw field score must be independently acquired, including
        actual parser/latent input path probabilities and physical CP.
        Map fees (bits) owner actual complete incremental price."""
        if not self.valid or not self.sealed or type(work_budget)is not int or work_budget<0 or type(fee_floor)is not int or fee_floor<0:raise ValueError("actual complete proxy decision")
        D=self.direct.old();U=self.all.old();V=[]
        rows=[]
        for m,T in zip(self.M,self.tapes):
            fee=None if actual_map_fees is None else actual_map_fees[m.key]
            if fee is not None and(type(fee)is not int or fee<0):raise ValueError("actual incremental structural bits")
            rows.append([m,T,T.old(),fee])
        start=self.L.used
        def remaining():return max(0,work_budget-(self.L.used-start))
        # Only spend optional numeric work while a complete safe bound
        # could still change the source-proxy decision. Direct first
        # establishes strongest declared control, not equal arbitrary
        # per-candidate allocation.
        if U.upper-D.raw[0]>fee_floor*self.S and remaining():
            D=self.direct.fit(remaining(),reference=D)
        if U.upper-D.raw[0]>fee_floor*self.S and remaining():
            U=self.all.fit(remaining(),reference=U)
        best=0
        for row in sorted(rows,key=lambda r:-(r[2].upper-(0 if r[3]is None else r[3])*self.S)):
            m,T,P,fee=row;z=0 if fee is None else fee*self.S
            if U.upper-D.raw[0]>fee_floor*self.S and P.upper-D.raw[0]-z>best and remaining():P=T.fit(remaining(),reference=P)
            lo=P.raw[0]-D.upper-z;hi=P.upper-D.raw[0]-z
            if fee is not None:best=max(best,lo)
            V.append(dict(key=m.key,point=P,proxy_raw_vs_direct=(P.raw[0]-D.upper,P.upper-D.raw[0]),proxy_paid_vs_direct_lower=None if fee is None else lo,proxy_paid_upper=None if fee is None else hi,fee=fee))
        return dict(scope="post-field conditional pair proxy only",direct=D,all_class_upper=U.upper,all_class_paid_upper=U.upper-D.raw[0]-fee_floor*self.S,candidates=tuple(V),fields=self.fields,occurrences=self.occurrences,prior_seen=self.known,same_cell_seen=self.same_cell,context_active=self.context_active)

