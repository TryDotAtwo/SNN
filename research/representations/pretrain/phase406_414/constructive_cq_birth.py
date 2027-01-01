"""Constructive anonymous CQ birth from actual rooted graph contrasts.

Uses owner exact directed hom oracle; never duplicates CSP/classifier.
Any finite positive equality CQ true in A but false B exists iff the
canonical active-domain rooted structure fails hom A->B (under the
declared primitive schema/selected anchors). Minimize actual constraints
by binary deletion, not path-length sweep. If deleting a block permits
hom, recurse into halves; a singleton once necessary stays necessary
under further deletions. At most 2m-1 deletion tests, inclusion-minimum
irreducible core only, not minimum size/code. Last proven nonhom
witness survives optional minimization refusal.

Individual selected actual anchor ports encoded as temporary unary
constant slots ONLY for the solver. Unselected anchors are ignored in
B (no full availability parity leak). Physical query uses actual
route/port bindings and anonymous typed variables; no raw names/IDs.
Drop isolated unused vertices. Colored primitive alias constraints
require actual codec support; default pure positive equality.
"""
from dataclasses import dataclass
from collections import defaultdict
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from anchored_support_orbits import Structure,hom,alias

@dataclass(frozen=True)
class Atom:
    route:int
    args:tuple
    alias:object=None # exact primitive tuple alias color iff owner supports
@dataclass(frozen=True)
class Pattern:
    ports:tuple # actual provider schema, not new synthetic relations
    types:tuple
    bindings:tuple # (actual route,port,anonymous variable ID)
    atoms:tuple
    colored:bool=False
    def __post_init__(self):
        if type(self.ports)is not tuple or type(self.types)is not tuple or type(self.bindings)is not tuple or type(self.atoms)is not tuple or type(self.colored)is not bool:raise ValueError("actual anonymous typed CQ")
        if any(type(a)is not Atom or not 0<=a.route<len(self.ports)or any(not 0<=v<len(self.types)for v in a.args)or tuple(self.types[v]for v in a.args)!=self.ports[a.route]or (a.alias!=alias(a.args)if self.colored else a.alias is not None)for a in self.atoms):raise ValueError("actual ordered typed primitive CQ atom")
        if any(not 0<=r<len(self.ports)or not 0<=p<len(self.ports[r])or not 0<=v<len(self.types)or self.types[v]!=self.ports[r][p]for r,p,v in self.bindings)or len({(r,p)for r,p,v in self.bindings})!=len(self.bindings):raise ValueError("actual prior anchor variable binding")
    @property
    def constraints(self):return len(self.atoms)+len(self.bindings)
    def structures(self,B):
        if not isinstance(B,Structure)or B.ports!=self.ports or B.colored!=self.colored:raise ValueError("actual same typed primitive source schema")
        P=list(self.ports);R=[[]for _ in P];A=[None]*len(P);D=[None]*len(P);T=list(B.relations)
        for a in self.atoms:R[a.route].append(a.args)
        for r,p,v in self.bindings:
            q=B.anchors[r]
            if q is None:return None
            # Solver-only unary anchor slot; original actual anchors
            # all None. Target unselected anchors cannot cause no-hom.
            P.append((self.types[v],));R.append([]);T.append(());A.append((v,));D.append((q[p],))
        P=tuple(P);X=Structure(P,self.types,tuple(tuple(U)for U in R),tuple(A),self.colored);Y=Structure(P,B.types,tuple(T),tuple(D),self.colored)
        return X,Y
    def value(self,B,L,*,oracle=hom,missing=None):
        """Actual CQ truth on same prior context. Missing required
        anchor remains explicit; caller's physical observer fallback."""
        Q=self.structures(B)
        if Q is None:return missing
        H=Arena(L)
        try:H.add(Q[0].cells+Q[1].cells);return bool(oracle(*Q,L))
        finally:H.close()

@dataclass(frozen=True)
class Witness:
    pattern:object
    status:str # witness/maps/refused/direct/unrepresentable
    complete:bool # all individual deletions certified, not global CP optimality
    tests:int
    initial:int
    remaining:int
    price:object=None

def co_present(A,B):
    if A.ports!=B.ports or A.colored!=B.colored:raise ValueError("actual same prior primitive schema")
    return tuple((r,p)for r,(a,b)in enumerate(zip(A.anchors,B.anchors))if a is not None and b is not None for p in range(len(a)))

def canonical(A,atoms,bindings):
    """Actual original vertex IDs only TEMPORARY. Alpha-renaming first
    selected anchor use, then ordered actual atom use. No raw namespace
    value serialized in the query. Isolated nonanchor vars removed."""
    I={};T=[]
    def v(x):
        if x not in I:I[x]=len(T);T.append(A.types[x])
        return I[x]
    B=tuple((r,p,v(A.anchors[r][p]))for r,p in sorted(bindings));R=[]
    for r,X in sorted(atoms):
        Y=tuple(v(x)for x in X);R.append(Atom(r,Y,alias(Y)if A.colored else None))
    return Pattern(A.ports,tuple(T),B,tuple(R),A.colored)

def construct(A,B,L,*,bindings=None,price=None,oracle=hom,owner_certified=False):
    """Directed source CQ proposal: true on actual A, false B, with
    exact same selected actual anchor availability. A/B both causal
    pretarget contexts; contrast selection may use raw future loss but
    primitive graph/query itself never sees it.

    price(pattern) optional actual physical code bytes/bits, None only
    if structurally unavailable. It orders binary deletion halves,
    never certifies global cost dominance. If final price unavailable,
    keep mathematical witness marked unrepresentable.
    """
    if owner_certified is not True or not isinstance(A,Structure)or not isinstance(B,Structure)or A.ports!=B.ports or A.colored!=B.colored or not callable(oracle)or price is not None and not callable(price):raise ValueError("actual complete same typed prior graphs and exact oracle")
    F=co_present(A,B);R=F if bindings is None else tuple(sorted(set(bindings)))
    if not set(R)<=set(F):raise ValueError("actual selected co-present anchor ports only")
    E=tuple((r,X)for r,U in enumerate(A.relations)for X in U)
    # Constraints tagged 0 actual atom,1 actual anchor port. They are
    # independent deletable positive requirements.
    C=tuple((0,x)for x in E)+tuple((1,x)for x in R);n=len(C);S=set(range(n));tests=0;H=Arena(L)
    memo={};complete=True;last=None
    def pat(U):
        X=tuple(C[i][1]for i in sorted(U)if C[i][0]==0);Y=tuple(C[i][1]for i in sorted(U)if C[i][0]==1)
        return canonical(A,X,Y)
    def fee(P):
        if price is None:return P.constraints
        z=price(P)
        if z is not None and(type(z)is not int or z<0):raise ValueError("actual nonnegative physical query price")
        return z
    def ask(U):
        nonlocal tests
        P=pat(U);K=P.bindings
        # Solver B structure shares primitive relations; cache by exact
        # selected actual anchor PORT list (not variable numbers).
        key=tuple((r,p)for r,p,v in K);Q=P.structures(B)
        if Q is None:raise AssertionError("actual co-present source contrast")
        X,Y=Q;Y0=memo.get(key)
        if Y0 is None:
            H.add(Y.cells);memo[key]=Y
        else:Y=Y0
        T=Arena(L)
        try:T.add(X.cells);tests+=1;return bool(oracle(X,Y,L))
        finally:T.close()
    def reduce(U):
        nonlocal S,last
        U=tuple(i for i in U if i in S)
        if not U:return
        T=S-set(U)
        if not ask(T):
            S=T;last=pat(S);return
        if len(U)==1:return # monotone necessary in every later subset
        q=len(U)//2;X=U[:q];Y=U[q:]
        if price is not None:
            a=fee(pat(S-set(X)));b=fee(pat(S-set(Y)))
            if b is not None and(a is None or b<a):X,Y=Y,X
        reduce(X);reduce(Y)
    try:
        H.add(4*n+A.cells+B.cells);L.charge()
        try:z=ask(S)
        except Refused:return Witness(None,"refused",False,tests,n,n,None)
        if z:return Witness(None,"maps",True,tests,n,n,None)
        last=pat(S)
        try:reduce(tuple(range(n)))
        except (Refused,RecursionError,MemoryError):complete=False
        if last is None:raise AssertionError("actual last certified nonhom witness")
        # Zero-atom distinction is anchor equality/availability/domain,
        # not compositional relation inference.
        f=fee(last)
        status="direct"if not last.atoms else"unrepresentable"if f is None else"witness"
        return Witness(last,status,complete,tests,n,last.constraints,f)
    finally:memo.clear();H.close()

