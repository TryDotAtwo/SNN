"""One-insertion counterfactual source exposure for joint op learning.

Fix actual anchor LCP full correlated Trace and activation Direction a.
S_a(root) is positive mass of exactly one actual selected use replaced
by q_a, all other uses old. No invented prior for where insertion
occurs, and S_a is NOT a normalized model law.

Shadow objective sum_r multiplicity*S_a(r)/Z_anchor(r).
Forward base/one-insertion message pair (X,S). Reverse cotangents
G_S and G_X respectively capture no insertion outside / exactly one
outside this message. For each physical row b, expose its impact on
S_a with a inside another actual child or outside current node.
No same-occurrence double insertion. All ordinary input paths
correlated; one-break derivative supports missing edges.

Source-unused row certificate uses complete anchor exposure T_hi=0
(strict positive old reserve + proper operations => every reachable
actual row has positive continuation mass). Editing any collection
of such rows leaves exact anchor source law unchanged by no first
divergence; NOT all-history neutrality. Learn these rows against
counterfactual newly reachable actual uses, then activate eps_a and
verify full joint decoded paid likelihood. New row edit may be
deterministic endpoint; actual stochastic advantage is separate
interior activation and strongest deterministic/public control.
No raw IO or actual model fitting.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from latent_rule_provenance import Arena
from joint_latent_parse import Refused,Arithmetic
from latent_stack_language import effect,matrix_compose
import latent_stack_effect_circuit as FX
from lsp_support_birth import Direction,Edit,ChangedOp,plus_terms,cache_check,flat,unflat
from lsp_row_exposure import Adj,Evidence,paths,terminal,effect_exposure,effect_reverse,compose_reverse

@dataclass(frozen=True)
class Pair:
    base:object
    new:object

def setarg(X,i,v):return X[:i]+(v,)+X[i+1:]

def one_new(M,D,node,C,A,H):
    if not node.deps&D.mask:return None
    V=tuple(q.base for q in C);k=node.kind
    def terms():
        for i,q in enumerate(C):
            if q.new is None:continue
            X=setarg(V,i,q.new)
            if k==2:yield lambda R,X=X:matrix_compose(X[0],X[1],A,R)
            elif k==3:yield lambda R,X=X:effect(M,M.ops[node.args[0]],X,A,R)
            else:raise AssertionError("actual marked effect ancestor")
        if k==3 and node.args[0]in D.by:
            o=ChangedOp(D,node.args[0],"new");yield lambda R:effect(M,o,V,A,R)
    return plus_terms(node.shape,terms(),A,H)

class PairBase:
    """Complete marked message cache or exact bounded subgraph
    recomputation. Existing numeric anchor cache may be borrowed."""
    def __init__(self,T,M,D,A,cache=None,route="auto"):
        if route not in("auto","cache","recompute"):raise ValueError("actual shadow pair resource route")
        D.check(M);T.check(M);cache_check(cache,T,M,A);self.T=T;self.M=M;self.D=D;self.A=A;self.C=cache;self.H=Arena(A.L);self.P=None;self.visits=0
        L=A.L;n=T.quote()["dense"]*(1 if cache is not None else 2)
        if route=="cache"or route=="auto"and n<=L.cells-L.live:
            try:self.P=self.compute(tuple(range(len(T.nodes))),self.H)
            except (Refused,MemoryError):
                self.H.close();self.P=None
                if route=="cache":raise
    def close(self):self.P=None;self.H.close();self.C=None
    def size(self,q):return 2+(0 if self.C is not None else FX.cells(q.base))+(0 if q.new is None else FX.cells(q.new))
    def compute(self,ids,holder):
        A=self.A;L=A.L;H=Arena(L);B={};V={};U=Counter();J=set(ids);Q=list(J);root=set(J)
        try:
            H.add(2*len(J))
            for i in root:U[i]+=1
            while Q:
                i=Q.pop();L.charge()
                for j in self.T.nodes[i].children:
                    if j not in U:H.add(2)
                    U[j]+=1
                    if j not in J:H.add(2);J.add(j);Q.append(j)
            H.add(len(J))
            for i in sorted(J):
                R=Arena(L)
                try:
                    n=self.T.nodes[i];X=self.C.D[i]if self.C is not None else FX.value(self.T,self.M,i,V,A,R)
                    S=one_new(self.M,self.D,n,tuple(B[j]for j in n.children),A,R);q=Pair(X,S);self.visits+=1
                    if U[i]:H.add(self.size(q));B[i]=q;V[i]=X
                    for j in n.children:
                        U[j]-=1
                        if not U[j]:H.drop(self.size(B.pop(j)));del V[j]
                finally:R.close()
            Q={i:B[i]for i in root};holder.add(sum(self.size(q)for q in Q.values()));return Q
        finally:H.close()
    def get(self,ids,holder):
        if self.P is not None:return {i:self.P[i]for i in set(ids)}
        return self.compute(ids,holder)

def _break(E,M,o,row,links,G,k,H):
    """Actual one-break path derivative for arbitrary owner row
    evaluator (ordinary K or fixed activation q marker)."""
    A=E.A;L=A.L;n=M.types[o.inputs[k+1]].dim
    for x,g in G.rows.items():
        for P,p in paths(links[:k],x,A):
            a=P[-1]
            for b in range(n):
                L.charge()
                for Q,q in paths(links[k+1:],b,A):
                    E.break_visits+=1;L.charge();z=terminal(g,row(P+Q),A)
                    if z[1]:H.add(a,b,A.mul(A.mul(p,q),z))

def covered(E,key):
    i,kind,j=key;o=E.M.ops[i]
    if i not in E.offered_ops:return False
    if kind=="input":return E.scope in("input","both")or E.scope=="auto"and o.default is None
    if kind=="physical":return o.default is not None and E.scope in("physical","both","auto")
    return False

def unused(E,key):
    """Complete actual source reachability zero, not unknown absence."""
    E.check(E.M)
    if not covered(E,key):raise Refused("actual anchor row not covered by complete exposure")
    q=E.rows.get(key)
    return q is None or q[0][1]==0

def overlaps(D,e):
    if e.op not in D.by:return False
    P,Q=D.by[e.op];D0=D.explicit[e.op]
    if e.kind=="input":return e.row in Q or (e.row if e.row in D0 else -1)in P
    return e.row in P or any((j if j in D0 else -1)==e.row for j in Q)

def neutral_certificate(E,D):
    """All selected row domains source-unused in the ACTUAL anchor.
    Sufficient for arbitrary simultaneous proper replacement on them
    by no-first-divergence. User source only; no all-history claim."""
    D.check(E.M);E.check(E.M);R=[]
    for e in D.edits:
        k=e.op,e.kind,e.row
        if not unused(E,k):raise ValueError("actual selected downstream row is source-reachable in anchor")
        R.append(k)
    return tuple(R)

class Shadow(Evidence):
    def __init__(self,M,T,A,scope,D):
        super().__init__(M,T,A,scope);self.activation=D;self.shadow=A.zero
    def newly_reached(self,anchor,*,absent_only=False):
        """Only certified actual first-insertion visited rows with
        zero anchor use and covered physical scope. Their downstream
        edits may be full deterministic replacements; not activation
        stochastic likelihood gain until finite full source replay."""
        self.check(self.M);anchor.check(self.M)
        if anchor.trace is not self.trace:raise ValueError("actual same immutable correlation/observed source trace")
        for e,z,absent in self.offers(self.M,absent_only=absent_only):
            k=e.op,e.kind,e.row
            if overlaps(self.activation,e)or not covered(anchor,k)or not unused(anchor,k)or self.rows[k][0][0]<=0:continue
            yield e,z,absent

def expose_shadow(T,M,D,A,*,ops=None,scope="auto",cache=None,route="auto",owner_certified=False,support_only=False):
    if owner_certified is not True or not isinstance(A,Arithmetic)or type(support_only)is not bool or support_only!=bool(getattr(A,"support_only",False))or M.mode or scope not in("auto","physical","input","both"):raise ValueError("actual complete numeric counterfactual source exposure")
    K=tuple(range(len(M.ops)))if ops is None else tuple(ops)
    if not K or len(set(K))!=len(K)or any(type(i)is not int or not 0<=i<len(M.ops)for i in K):raise ValueError("actual offered downstream physical operations")
    if scope=="physical"and any(M.ops[i].default is None for i in K):raise ValueError("actual coordinate op needs input selector")
    D.check(M);T.check(M);K=frozenset(K);mask=sum(1<<(1+len(M.types)+i)for i in K);L=A.L;B=PairBase(T,M,D,A,cache,route);E=None;H=Arena(L);GX={};GS={}
    def adj(Q,i):
        p=Q.get(i)
        if p is None:p=Adj(T.nodes[i].shape,A);Q[i]=p;H.add(1)
        return p
    def live(q):return q is not None and bool(q.rows)
    def pop(Q,i):
        p=Q.pop(i,None)
        if p is not None:H.drop(1)
        return p
    try:
        E=Shadow(M,T,A,scope,D);E.offered_ops=K;J=set(T.roots);Q=list(J);H.add(2*len(J))
        while Q:
            i=Q.pop();L.charge()
            for j in T.nodes[i].children:
                if j not in J:H.add(2);J.add(j);Q.append(j)
        H.add(len(J))
        for i,c in T.roots.items():
            if not T.nodes[i].deps&D.mask:continue
            R=Arena(L)
            try:
                X=B.get((i,),R)[i];z=A.sum(p for j,p in X.base[0])
                if z[0]<=0:raise Refused("actual positive anchor segment")
                q=A.div(A.number(c),z)
                if X.new is not None:E.shadow=A.add(E.shadow,A.mul(q,A.sum(p for j,p in X.new[0])))
                if T.nodes[i].deps&mask:
                    g=adj(GS,i)
                    for j in range(T.nodes[i].shape[1]):g.add(0,j,q)
            finally:R.close()
        for i in sorted(J,reverse=True):
            gx=pop(GX,i);gs=pop(GS,i)
            if gx is None and gs is None:continue
            R=Arena(L)
            try:
                if not live(gx)and not live(gs):continue
                node=T.nodes[i];C=node.children;Q=B.get(C,R);P=tuple(Q[j]for j in C);V=tuple(q.base for q in P)
                if node.kind==2:
                    u,v=C;a=bool(T.nodes[u].deps&mask);b=bool(T.nodes[v].deps&mask)
                    if live(gx):compose_reverse(gx,V[0],V[1],adj(GX,u)if a else None,adj(GX,v)if b else None,A)
                    if live(gs):
                        compose_reverse(gs,V[0],V[1],adj(GS,u)if a else None,adj(GS,v)if b else None,A)
                        if a and P[1].new is not None:compose_reverse(gs,V[0],P[1].new,adj(GX,u),None,A)
                        if b and P[0].new is not None:compose_reverse(gs,P[0].new,V[1],None,adj(GX,v),A)
                elif node.kind==3:
                    j=node.args[0];o=M.ops[j]
                    # A b replacement is evaluated only on an OLD local
                    # op use; same-use local a marker ignores old K.
                    if j in K:
                        if live(gx):effect_exposure(E,M,j,V,gx)
                        if live(gs):
                            for k,p in enumerate(P):
                                if p.new is not None:effect_exposure(E,M,j,setarg(V,k,p.new),gs)
                    for k,u in enumerate(C):
                        if not T.nodes[u].deps&mask:continue
                        if live(gx):effect_reverse(E,M,j,V,gx,k,adj(GX,u))
                        if live(gs):
                            effect_reverse(E,M,j,V,gs,k,adj(GS,u))
                            for h,p in enumerate(P):
                                if h!=k and p.new is not None:effect_reverse(E,M,j,setarg(V,h,p.new),gs,k,adj(GX,u))
                            if j in D.by:
                                r=ChangedOp(D,j,"new").evaluator(M.types,A)
                                _break(E,M,o,r,V,gs,k,adj(GX,u))
                elif node.kind not in(0,1):raise ValueError("actual effect circuit node")
            finally:
                if gx is not None:gx.close()
                if gs is not None:gs.close()
                R.close()
        if GX or GS:raise ArithmeticError("actual complete pair adjoint extent")
        E.complete=True;E.receipt=dict(pair_route="cache"if B.P is not None else"recompute",pair_nodes=B.visits,shadow_relative=E.shadow)
        return E
    except BaseException:
        if E is not None:E.close()
        raise
    finally:
        for q in (*GX.values(),*GS.values()):q.close()
        H.close();B.close()

def rebind_activation(D,Mnew,L,*,owner_certified=False):
    """Preserve ACTUAL selected input row domains after neutral
    downstream code/default materialization. If physical row IDs
    changed, convert to exact extensional input selectors under cap;
    no stale physical-default assumption."""
    if owner_certified is not True or Mnew.structural()!=D.M.structural():raise ValueError("actual same source structural model after row edit")
    Q=[];H=Arena(L)
    try:
        for i,(P,R)in D.by.items():
            old=D.M.ops[i];new=Mnew.ops[i];A=frozenset(j for j,r in old.rows);B=frozenset(j for j,r in new.rows)
            same=all(j!=-1 and j in B or j==-1 and old.default is not None and new.default is not None and A==B for j in P)
            if same:
                H.add(len(P)+len(R));Q.extend(P.values());Q.extend(R.values());continue
            n=1
            for t in old.inputs:n*=D.M.types[t].dim
            for j in range(n):
                L.charge();e=D.match(i,unflat(D.M,old,j))
                if e is not None:H.add(1);Q.append(Edit(i,"input",j,e.q))
        return Direction(Mnew,tuple(Q),owner_certified=True)
    finally:H.close()
