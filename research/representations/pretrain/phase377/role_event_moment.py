"""Exact multi-owner role occurrence moment contraction.

For k actual labeled holes, each independently drawn prior event
provides ALL joint occurrence moments of its actual path, not product
of its marginal moments. Square-free label or grouped divided-power
convolution sums every assignment of holes to owner events without
enumerating donor tuples. Same physical occurrence reuse (ordinary),
distinct selections, ordered distinct within-owner selections are
DIFFERENT declared witness laws. Required alias equality must first
merge the aliased hole features to one same-occurrence feature.

Actual weighted acyclic donor paths may mark literal-born or atom
descriptor arcs. Features are actual role/value/ticket factors;
arbitrary true cross-hole constraints require separate joint factor/
separable expansion, not fictitious independence. Independent owner
components ONLY under actual conditional prior/observer certificate;
persistent correlated event variables must be one joint component.

Positive exact/direct interval arithmetic. No raw source run or
generic polynomial-size guarantee: actual demand support/resource
caps decide grouped or direct route. This module returns count moments,
not a normalized raw output law; renderer/validity denominator owner.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

@dataclass(frozen=True)
class Demand:
    features:tuple
    multiplicities:tuple
    mode:str="ordinary"
    frontier:tuple=() # empty=full box; else actual maximal demanded monomials
    def __post_init__(self):
        if type(self.features)is not tuple or type(self.multiplicities)is not tuple or len(self.features)!=len(self.multiplicities)or self.mode not in("ordinary","distinct","ordered")or any(type(n)is not int or n<1 for n in self.multiplicities):raise ValueError("actual typed role-hole demand")
        if self.mode=="ordered"and any(n!=1 for n in self.multiplicities):raise ValueError("each ordered physical hole has its own label")
        if type(self.frontier)is not tuple or any(type(k)is not tuple or len(k)!=len(self.features)or any(type(x)is not int or not 0<=x<=n for x,n in zip(k,self.multiplicities))for k in self.frontier):raise ValueError("actual monomial demand frontier")
    @classmethod
    def labels(cls,labels,*,mode="ordinary",symmetric=False):
        X=tuple(labels)
        if not symmetric or mode=="ordered":return cls(X,(1,)*len(X),mode)
        # Only actual identical feature descriptors and symmetric
        # same-event feature contract may share divided-power axes.
        I={};V=[];N=[]
        for x in X:
            j=I.get(x)
            if j is None:j=len(V);I[x]=j;V.append(x);N.append(0)
            N[j]+=1
        return cls(tuple(V),tuple(N),mode)
    @property
    def zero(self):return (0,)*len(self.features)
    @property
    def full(self):return self.multiplicities
    def allowed(self,k):return not self.frontier or any(all(x<=y for x,y in zip(k,q))for q in self.frontier)
    def increment(self,k,i):
        if not self.frontier:return self.multiplicities[i]-k[i]
        return max((q[i]-k[i]for q in self.frontier if all(x<=y for x,y in zip(k,q))),default=-1)
    def check(self,k):
        if type(k)is not tuple or len(k)!=len(self.features)or any(type(x)is not int or not 0<=x<=n for x,n in zip(k,self.multiplicities)):raise ValueError("actual truncated labeled moment exponent")
        if not self.allowed(k):raise ValueError("moment outside actual compiled downward demand")
        return k

@dataclass(frozen=True)
class Feature:
    """Standard actual role signature and optional raw identity value.
    value=None means all raw values of that role. Extra relation/effect
    grouping uses owner-certified feature callback instead."""
    signature:tuple
    value:object=None
    ticket:F=F(1)
    def __post_init__(self):
        if type(self.signature)is not tuple or len(self.signature)!=2 or type(self.signature[0])is not int or type(self.signature[1])is not tuple or not self.signature[1]or self.value is not None and type(self.value)is not bytes or type(self.ticket)is not int and not isinstance(self.ticket,F)or self.ticket<=0:raise ValueError("actual typed role/identity feature")
        object.__setattr__(self,"ticket",F(self.ticket))
    def at(self,donor,edge):
        return self.ticket if edge.sig==self.signature and (self.value is None or donor.segment(edge)==self.value)else F(0)

def feature_value(donor,edge,feature):
    if not isinstance(feature,Feature):raise ValueError("actual role feature adapter")
    return feature.at(donor,edge)

def _box(A,x):
    if type(x)is int or isinstance(x,F):
        if x<0:raise ValueError("actual nonnegative witness feature")
        return A.number(x)
    if type(x)is not tuple or len(x)!=2 or not 0<=x[0]<=x[1]:raise ValueError("actual positive directed witness feature")
    return A.bound(*x)

class _Map:
    def __init__(self,A,Q):
        self.A=A;self.Q=Q;self.H=Arena(A.L);self.rows={};self.valid=True;self.unit=3+len(Q.features)
    def add(self,k,v):
        self.A.L.charge(1+len(k)*(1+len(self.Q.frontier)))
        if not v[1]or not self.Q.allowed(k):return
        if k not in self.rows:self.H.add(self.unit);self.rows[k]=v
        else:self.rows[k]=self.A.add(self.rows[k],v)
    def close(self):
        if not self.valid:return
        self.valid=False;self.rows.clear();self.H.close()

def _inc(k,i,j=1):return k[:i]+(k[i]+j,)+k[i+1:]

def _scaled(A,Q,old,mass):
    R=_Map(A,Q)
    try:
        for k,p in old.rows.items():R.add(k,A.mul(p,mass))
        return R
    except BaseException:R.close();raise

def _edge(A,Q,old,mass,weights):
    """Multiply one actual path edge factor; coefficients are divided
    by per-group factorials. Distinct/ordered permits at most one
    selected label at this actual physical edge."""
    R=_scaled(A,Q,old,mass)
    if Q.mode!="ordinary":
        try:
            for k,p in old.rows.items():
                z=A.mul(p,mass)
                last=max((i for i,x in enumerate(k)if x),default=-1)if Q.mode=="ordered"else -1
                for i,w in enumerate(weights):
                    if i>last and w[1]and k[i]<Q.multiplicities[i]:R.add(_inc(k,i),A.mul(z,w))
            return R
        except BaseException:R.close();raise
    try:
        for i,w in enumerate(weights):
            if not w[1]:continue
            # exp(w x_i) truncated, positive powers/factorials via
            # actual arithmetic; no huge factorial allocation.
            V=_Map(A,Q);H=Arena(A.L)
            try:
                H.add(Q.multiplicities[i]+1);P=[A.one]
                for j in range(1,Q.multiplicities[i]+1):
                    A.L.charge();P.append(A.div(A.mul(P[-1],w),A.number(j)))
                for k,p in R.rows.items():
                    A.L.charge(len(k)*len(Q.frontier))
                    for j in range(Q.increment(k,i)+1):V.add(_inc(k,i,j),A.mul(p,P[j]))
            except BaseException:V.close();raise
            finally:H.close()
            R.close();R=V
        return R
    except BaseException:R.close();raise

def _merge(A,Q,X,Y):
    """Truncated positive convolution. Grouped coefficient times
    factorial restores actual labeled multiplicity after convolution."""
    R=_Map(A,Q);N=Q.multiplicities
    try:
        for k,p in X.rows.items():
            for j,q in Y.rows.items():
                A.L.charge(1+len(N));v=tuple(a+b for a,b in zip(k,j))
                if all(x<=m for x,m in zip(v,N)):R.add(v,A.mul(p,q))
        return R
    except BaseException:R.close();raise

def _moment(A,Q,M,k):
    q=M.rows.get(Q.check(k),A.zero)
    if q[1]:
        for n in k:
            for j in range(2,n+1):A.L.charge();q=A.mul(q,A.number(j))
    return q

class Factor:
    """All complete truncated moments for one actual independent
    component. Owner set may contain many correlated event births;
    component factor must then have their JOINT moments."""
    def __init__(self,A,Q,M,owners,source_token,*,owner_certified=False):
        U=frozenset(owners)
        if owner_certified is not True or not U or source_token is None or M.A is not A or M.Q!=Q or not M.valid or M.rows.get(Q.zero)!=A.one:raise ValueError("actual complete normalized event moment component")
        self.A=A;self.Q=Q;self.M=M;self.owners=U;self.source_token=source_token;self.valid=True
    @classmethod
    def from_moments(cls,A,Q,rows,owners,source_token,*,owner_certified=False):
        """Complete actual JOINT labeled moments; absent coeffs certified
        zero. Convert to divided power by actual factorials."""
        if owner_certified is not True:raise ValueError("actual complete joint owner moment certificate")
        M=_Map(A,Q);seen=set();H=Arena(A.L)
        try:
            for k,v in rows:
                Q.check(k)
                if k in seen:raise ValueError("actual unique joint moment exponent")
                H.add(1+len(k));seen.add(k);q=_box(A,v)
                for n in k:
                    for j in range(2,n+1):A.L.charge();q=A.div(q,A.number(j))
                M.add(k,q)
            z=M.rows.get(Q.zero,A.zero)
            if not z[0]<=1<=z[1]:raise ArithmeticError("actual component normalized mass")
            M.rows[Q.zero]=A.one
            return cls(A,Q,M,owners,source_token,owner_certified=True)
        except BaseException:M.close();raise
        finally:H.close()
    def _check(self):
        if not self.valid or not self.M.valid:raise ValueError("actual live event moment factor")
    def close(self):self.valid=False;self.M.close()
    def __enter__(self):self._check();return self
    def __exit__(self,*_):self.close()
    def moment(self,k=None):self._check();return _moment(self.A,self.Q,self.M,self.Q.full if k is None else k)
    def coefficient(self,k):self._check();return self.M.rows.get(self.Q.check(k),self.A.zero)
    def receipt(self):self._check();return dict(terms=len(self.M.rows),named=self.M.H.n,owners=len(self.owners),mode=self.Q.mode)

def path_factor(donor,Q,A,source_token,*,owner=None,value=feature_value,normalized=True,owner_certified=False):
    """One actual finite acyclic donor draw. The actual path transition
    can have selected literal/atom raw intervals; feature callback uses
    existing physical arc, never an invented path. If normalized=False,
    normalize relative positive path weights ONCE at complete donor root.
    """
    if owner_certified is not True or source_token is None or not getattr(donor,"valid",False)or donor.A is not A or not isinstance(Q,Demand)or type(normalized)is not bool:raise ValueError("actual complete donor path/role feature owner")
    U=tuple(donor.rows);n=len(U);L=A.L;H=Arena(L);R=None;P=[]
    if type(donor.start)is not int or not 0<=donor.start<n:raise ValueError("actual donor start state")
    try:
        H.add(n+len(Q.features));P=[None]*n;P[donor.start]=_Map(A,Q);P[donor.start].add(Q.zero,A.one);R=_Map(A,Q)
        for i,S in enumerate(U):
            T=P[i]
            if T is None:continue
            try:
                if not S:
                    for k,p in T.rows.items():R.add(k,p)
                else:
                    for e in S:
                        L.charge(1+len(Q.features))
                        if type(e.dest)is not int or not i<e.dest<n:raise ValueError("actual donor acyclic path edge")
                        w=tuple(_box(A,value(donor,e,f))for f in Q.features)
                        V=_edge(A,Q,T,e.mass,w)
                        try:
                            if P[e.dest]is None:P[e.dest]=_Map(A,Q)
                            for k,p in V.rows.items():P[e.dest].add(k,p)
                        finally:V.close()
            finally:T.close();P[i]=None
        z=R.rows.get(Q.zero,A.zero)
        if normalized:
            if not z[0]<=1<=z[1]:raise ArithmeticError("actual normalized donor path mass")
        else:
            if not z[0]:raise Refused("actual positive donor path normalizer unresolved")
            for k,p in R.rows.items():R.rows[k]=A.div(p,z)
        R.rows[Q.zero]=A.one
        F0=Factor(A,Q,R,(donor.token if owner is None else owner,),source_token,owner_certified=True);R=None;return F0
    finally:
        for T in P:
            if T is not None:T.close()
        if R is not None:R.close()
        H.close()

class MomentPool:
    """Independent owner component product for actual multi-donor
    variable-arity witness demand. Each new component added once.
    Exact same-event correlation lives inside its Factor. Shared owner
    overlap forbidden; no false independence under posterior coupling."""
    def __init__(self,A,Q,source_token,*,owner_certified=False):
        if owner_certified is not True or source_token is None or not isinstance(Q,Demand):raise ValueError("actual independent prior component contract")
        self.A=A;self.Q=Q;self.source_token=source_token;self.H=Arena(A.L);self.owners=set();self.valid=False;self.M=_Map(A,Q)
        try:self.M.add(Q.zero,A.one);self.valid=True
        except BaseException:self.close();raise
    def _check(self):
        if not self.valid:raise ValueError("actual live independent moment pool")
    def close(self):
        self.valid=False;self.M.close();self.owners.clear();self.H.close()
    def __enter__(self):self._check();return self
    def __exit__(self,*_):self.close()
    def add(self,F0,*,owner_ticket=1):
        self._check();F0._check()
        if F0.A is not self.A or F0.Q!=self.Q or F0.source_token!=self.source_token or self.owners&F0.owners:raise ValueError("actual distinct independent event draw components")
        A=self.A;w=_box(A,owner_ticket);M=F0.M;T=None
        # Optional ticket applied once per participating owner component,
        # not per selected hole; default1. Nonempty choices only.
        try:
            if w!=A.one:
                T=_Map(A,self.Q)
                for k,p in M.rows.items():T.add(k,p if k==self.Q.zero else A.mul(w,p))
                M=T
            S=_merge(A,self.Q,self.M,M)
            try:
                self.H.add(len(F0.owners));self.owners.update(F0.owners)
            except BaseException:S.close();self.close();raise
            old=self.M;self.M=S;old.close()
        finally:
            if T is not None:T.close()
    def moment(self,k=None):
        self._check();return _moment(self.A,self.Q,self.M,self.Q.full if k is None else k)
    def coefficient(self,k):self._check();return self.M.rows.get(self.Q.check(k),self.A.zero)
    def receipt(self):
        self._check();return dict(terms=len(self.M.rows),owners=len(self.owners),named=self.H.n+self.M.H.n,mode=self.Q.mode,scope="complete positive independent component moment convolution")

class JointArc:
    """Exact conjunction of ACTUAL physical arc occurrences in one
    normalized conditional prior donor draw. Repeated identical IDs
    idempotent. Globally unrelated arc IDs never combined here."""
    def __init__(self,d,A,*,owner_certified=False):
        if owner_certified is not True or not getattr(d,"valid",False)or d.A is not A:raise ValueError("actual single donor path owner")
        self.d=d;self.A=A;self.L=A.L;self.H=Arena(A.L);self.valid=False;self.index={};self.cache={};self.F=[]
        try:
            n=len(d.rows);self.H.add(n);self.F=[A.zero]*n;self.F[d.start]=A.one
            for i,U in enumerate(d.rows):
                for e in U:
                    self.L.charge()
                    if type(e.ident)is not int or e.ident<0 or e.ident in self.index or not i<e.dest<n:raise ValueError("actual unique acyclic donor arc")
                    self.H.add(3);self.index[e.ident]=(i,e)
                    self.F[e.dest]=A.add(self.F[e.dest],A.mul(self.F[i],e.mass))
            z=A.sum(self.F[i]for i,U in enumerate(d.rows)if not U)
            if not z[0]<=1<=z[1]:raise ArithmeticError("actual normalized prior donor")
            self.valid=True
        except BaseException:self.close();raise
    def _check(self):
        if not self.valid or not self.d.valid:raise ValueError("actual live donor joint path oracle")
    def close(self):self.valid=False;self.index.clear();self.cache.clear();self.F.clear();self.H.close()
    def __enter__(self):self._check();return self
    def __exit__(self,*_):self.close()
    def _gap(self,u,v):
        A=self.A;L=self.L
        if u==v:return A.one
        if u>v:return A.zero
        k=u,v
        if k in self.cache:return self.cache[k]
        H=Arena(L)
        try:
            H.add(v-u+1);P=[A.zero]*(v-u+1);P[0]=A.one
            for i in range(u,v):
                if not P[i-u][1]:continue
                for e in self.d.rows[i]:
                    L.charge()
                    if e.dest<=v:P[e.dest-u]=A.add(P[e.dest-u],A.mul(P[i-u],e.mass))
            z=P[-1]
        finally:H.close()
        # Optional exact memo, never equality of unrelated directed
        # paths. Drop optional cache on admission refusal, not law.
        try:self.H.add(3)
        except Refused:return z
        try:self.cache[k]=z
        except MemoryError:self.H.drop(3)
        return z
    def joint(self,required):
        self._check();A=self.A;L=self.L;H=Arena(L)
        try:
            K=frozenset(required);H.add(len(K)*2+1)
            if not K:return A.one
            if any(type(i)is not int or i not in self.index for i in K):raise ValueError("actual same-donor physical arc requirement")
            U=sorted((self.index[k]for k in K),key=lambda z:(z[0],z[1].ident));L.charge(len(U)*max(1,len(U).bit_length()))
            i,e=U[0];z=A.mul(self.F[i],e.mass);j=e.dest
            for i,e in U[1:]:
                if j>i:return A.zero
                z=A.mul(z,A.mul(self._gap(j,i),e.mass));j=e.dest
                if not z[1]:return A.zero
            # Complete normalized conditional donor graph has total
            # one on every reached suffix by actual owner certificate.
            return z
        finally:H.close()

def _group_feature(d,e,f):
    if isinstance(f,Feature):return f.at(d,e)
    sig,values=f
    return F(int(e.sig==sig and (values is None or d.segment(e)in values)))

def _group_demand(features,degrees,mode,L=None):
    X=tuple(features);N=tuple(degrees)
    if len(X)!=len(N)or any(type(n)is not int or n<0 for n in N):raise ValueError("actual complete grouped identity demand")
    if L is not None and (sum(N)if mode=="ordered"else len(X))>max(0,L.cells-L.live):raise Refused("actual grouped demand label extent")
    V=[];D=[];I={}
    for f,n in zip(X,N):
        if not n:continue
        if not isinstance(f,Feature):
            if type(f)is not tuple or len(f)!=2:raise ValueError("actual (typed role,allowed prior raw values) group")
            q,v=f
            if type(q)is not tuple or len(q)!=2 or type(q[0])is not int or type(q[1])is not tuple or not q[1]:raise ValueError("actual typed role signature")
            if v is not None:
                v=frozenset(v)
                if any(type(w)is not bytes for w in v):raise ValueError("actual allowed raw identity values")
            f=q,v
        if mode=="ordered":
            for _ in range(n):V.append(f);D.append(1)
        else:
            j=I.get(f)
            if j is None:j=len(V);I[f]=j;V.append(f);D.append(0)
            D[j]+=n
    return Demand(tuple(V),tuple(D),mode)

def _demand_cells(Q):
    return 3+sum(2+(0 if isinstance(f,Feature)or f[1]is None else len(f[1]))for f in Q.features)+sum(1+len(k)for k in Q.frontier)

class MomentBank:
    """Causal actual independent donor draw registry; compiled demand
    pools lazily extend only newly admitted donors. Exact joint arc
    oracle optional. Caches owner-bound and never target-derived state:
    target-specific feature filters are scoring queries only.
    """
    def __init__(self,donors,A,source_token,*,value=_group_feature,owner_certified=False):
        if owner_certified is not True or source_token is None:raise ValueError("actual independent causal donor owner")
        self.A=A;self.L=A.L;self.token=source_token;self.value=value;self.H=Arena(A.L);self.donors=[];self.ids={};self.cache={};self.joints={};self.valid=True
        try:
            for d in donors:self.add(d)
        except BaseException:self.close();raise
    def _check(self):
        if not self.valid:raise ValueError("actual live donor moment bank")
    def add(self,d):
        self._check()
        if not getattr(d,"valid",False)or d.A is not self.A or d.token in self.ids:raise ValueError("actual unique independent prior donor")
        self.H.add(2)
        try:self.ids[d.token]=len(self.donors);self.donors.append(d)
        except BaseException:self.close();raise
    def close(self):
        self.valid=False
        for P,n in self.cache.values():P.close()
        for J in self.joints.values():J.close()
        self.cache.clear();self.joints.clear();self.donors.clear();self.ids.clear();self.H.close()
    def __enter__(self):self._check();return self
    def __exit__(self,*_):self.close()
    def _extend(self,P,n):
        for i in range(n,len(self.donors)):
            self.L.charge();d=self.donors[i]
            with path_factor(d,P.Q,self.A,self.token,value=self.value,owner_certified=True)as F0:P.add(F0)
        return P
    def compile(self,features,degrees,*,mode="ordinary"):
        """Returned complete caller-owned pool, no retained cache."""
        self._check();Q=_group_demand(features,degrees,mode,self.L);P=MomentPool(self.A,Q,self.token,owner_certified=True)
        try:return self._extend(P,0)
        except BaseException:P.close();raise
    def compile_batch(self,features,exponents,*,mode="ordinary"):
        """Actual common unique feature axes and requested exponent rows.
        Exact monotone downset pruning, not independent per-axis product.
        Caller owns returned pool; use .moment(k) for requested k.
        """
        self._check();X=tuple(features);K=tuple(tuple(k)for k in exponents)
        if not K or any(len(k)!=len(X)or any(type(x)is not int or x<0 for x in k)for k in K):raise ValueError("actual requested nonnegative monomials")
        N=tuple(max(k[i]for k in K)for i in range(len(X)))
        if any(n<1 for n in N):raise ValueError("remove unused actual feature axes before batch")
        Q0=_group_demand(X,N,mode,self.L)
        if len(Q0.features)!=len(X)or Q0.multiplicities!=N:raise ValueError("batch requires already distinct/grouped actual feature axes")
        if N in K:Q=Q0
        else:
            H=Arena(self.L)
            try:
                H.add(sum(len(k)+1 for k in K));V=[]
                for k in dict.fromkeys(K):
                    self.L.charge(len(k)*len(V))
                    if any(all(x<=y for x,y in zip(k,q))for q in V):continue
                    V=[q for q in V if not all(x<=y for x,y in zip(q,k))];V.append(k)
                Q=Demand(Q0.features,N,mode,tuple(sorted(V)))
            finally:H.close()
        P=MomentPool(self.A,Q,self.token,owner_certified=True)
        try:return self._extend(P,0)
        except BaseException:P.close();raise
    def moment(self,features,degrees,*,ordinary=True,mode=None,keep=False):
        self._check();mode=("ordinary"if ordinary else "distinct")if mode is None else mode
        Q=_group_demand(features,degrees,mode,self.L)
        if not keep:
            P=MomentPool(self.A,Q,self.token,owner_certified=True)
            try:return self._extend(P,0).moment()
            finally:P.close()
        found=self.cache.get(Q)
        if found is None:P=MomentPool(self.A,Q,self.token,owner_certified=True);n=0
        else:P,n=found
        held=self.H.n
        try:
            self._extend(P,n);z=P.moment()
            if found is None:self.H.add(_demand_cells(Q))
            self.cache[Q]=(P,len(self.donors));return z
        except BaseException:
            self.cache.pop(Q,None)
            if found is not None:self.H.drop(_demand_cells(Q))
            elif self.H.n>held:self.H.drop(self.H.n-held)
            P.close();raise
    def joint(self,owner,required,*,keep=True):
        self._check()
        if owner not in self.ids:raise ValueError("actual prior donor occurrence owner")
        d=self.donors[self.ids[owner]];J=self.joints.get(owner)
        if J is not None:return J.joint(required)
        J=JointArc(d,self.A,owner_certified=True)
        if not keep:
            try:return J.joint(required)
            finally:J.close()
        held=self.H.n
        try:self.H.add(2);self.joints[owner]=J
        except BaseException:
            self.joints.pop(owner,None)
            if self.H.n>held:self.H.drop(self.H.n-held)
            J.close();raise
        return J.joint(required)
    def shed(self):
        """Drop optional complete demand/joint plans; retain actual
        prior donor roots. Caller may recompute same exact law."""
        self._check()
        for Q,(P,n)in self.cache.items():P.close();self.H.drop(_demand_cells(Q))
        for J in self.joints.values():J.close();self.H.drop(2)
        self.cache.clear();self.joints.clear()
    def receipt(self):
        self._check();return dict(donors=len(self.donors),cached_demands=len(self.cache),joint_oracles=len(self.joints),named=self.H.n+sum(P.M.H.n+P.H.n for P,n in self.cache.values())+sum(J.H.n for J in self.joints.values()))

