"""Actual row-use degree geometry for adaptive positive all-rate proof.

On old+new UNION support of a fixed actual disjoint Direction, each
selected conditional operation use has degree1, every other act0.
Tropical min/max counts propagate through actual correlated source
matrix-message DAG; no numeric PPM/old target replay (strict reserve
makes every actual head diagonal support positive).
Root min/max selected-use count are exact path-extrema for complete
actual source expression, not structural invocation guess.

Max degree tightens positive insertion lower and bounds homogeneous
Bernstein coefficient records (degree+1 per actual positive union
matrix entry). If all root degrees <=1, each reset-factor likelihood is exactly
affine in eps and whole log score concave (corpus likelihood product
need not affine); otherwise degree geometry may admit exact positive
polynomial or existing general row-envelope fallback. No assumption
that degree bound alone guarantees wall/memory (limbs/scratch extra).
No raw source IO.
"""
from dataclasses import dataclass,replace
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_stack_language import Op
import latent_stack_effect_circuit as FX
from lsp_support_birth import flat,reachable,Marks

def plus(D,j,a,b,H):
    if j in D:
        x,y=D[j];D[j]=min(x,a),max(y,b)
    else:H.add(4);D[j]=a,b

def compose(X,Y,L,H):
    H.add(len(X));R=[]
    for row in X:
        D={}
        for i,(a,b)in row:
            for j,(x,y)in Y[i]:L.charge();plus(D,j,a+x,b+y,H)
        R.append(tuple(sorted(D.items())))
    return tuple(R)

def effect(M,D,i,X,L,H):
    o=M.ops[i];E=i in D.by;R=dict(o.rows);T=tuple(M.types[t]for t in o.inputs);O=M.types[o.output]
    def row(V):
        if o.default is None:
            X=tuple(x for t,z in zip(T,V)for x in t.decode(z));p=(O.encode(tuple(z//2 if z&1 else X[z//2]for z in o.coords)),)
            L.charge(1+len(X)+len(o.coords))
        else:p=tuple(j for j,q in R.get(flat(M,o,V),o.default).terms);L.charge(1+len(p))
        e=D.match(i,V)if E else None
        return (tuple(sorted(set(p)|{j for j,q in e.q.terms})),1)if e is not None else(p,0)
    K=M.types[o.inputs[0]].dim;H.add(K);Q=[]
    for x in range(K):
        W={};V=[x];P=[(0,0)];S=[]
        if X:S.append(iter(X[0][x]))
        else:
            Y,d=row((x,))
            for z in Y:plus(W,z,d,d,H)
        while S:
            j=len(S)-1;L.charge()
            try:v,(a,b)=next(S[-1])
            except StopIteration:
                S.pop()
                if len(V)>1:V.pop();P.pop()
                continue
            p,q=P[-1];p+=a;q+=b
            if j+1==len(X):
                Y,d=row(tuple(V)+(v,))
                for z in Y:plus(W,z,p+d,q+d,H)
            else:V.append(v);P.append((p,q));S.append(iter(X[j+1][v]))
        Q.append(tuple(sorted(W.items())))
    return tuple(Q)

def value(T,M,D,i,V,L,H):
    n=T.nodes[i]
    if n.kind==0:
        X=(tuple((j,(0,0))for j,p in M.prior.terms),);H.add(1+4*len(X[0]));return X
    if n.kind==1:
        K=M.types[n.args[0]].dim;H.add(5*K);return tuple(((j,(0,0)),)for j in range(K))
    if n.kind==2:return compose(*(V[j]for j in n.children),L,H)
    if n.kind==3:return effect(M,D,n.args[0],tuple(V[j]for j in n.children),L,H)
    raise ValueError("actual source effect node")

def cells(X):return len(X)+4*sum(map(len,X))
def coefficients(X):return sum(b+1 for row in X for j,(a,b)in row)

@dataclass(frozen=True)
class Geometry:
    trace:object
    direction:object
    roots:tuple # (actual root ID,multiplicity,min,max)
    receipt:dict

def geometry(T,M,D,L,*,owner_certified=False):
    if owner_certified is not True or M.mode:raise ValueError("actual bound full source/model")
    D.check(M);T.check(M);H=Arena(L);V={};C={};Q=[];total=peak=live=0;maxentry=0
    try:
        J,U=reachable(T,L,H)
        for i in J:
            R=Arena(L)
            try:
                X=value(T,M,D,i,V,L,R);z=coefficients(X);total+=z;peak=max(peak,live+z)
                maxentry=max(maxentry,max((b for row in X for j,(a,b)in row),default=0))
                if i in T.roots:
                    if not X[0]:raise ArithmeticError("actual strict positive union source support")
                    a=min(p for j,(p,q)in X[0]);b=max(q for j,(p,q)in X[0]);H.add(4);Q.append((i,T.roots[i],a,b))
                if U[i]:H.add(cells(X));V[i]=X;C[i]=z;live+=z
                for j in T.nodes[i].children:
                    U[j]-=1
                    if not U[j]:H.drop(cells(V.pop(j)));live-=C.pop(j)
            finally:R.close()
        return Geometry(T,D,tuple(Q),dict(nodes=len(J),max_root_degree=max((b for i,c,a,b in Q),default=0),
                    max_message_entry_degree=maxentry,coefficient_records_total_upper=total,coefficient_records_live_upper=peak,named=L.receipt()))
    finally:H.close()

def tighten(X,G):
    """Same actual Direction and root extent. Max UNION path count
    bounds both old and single-insertion paths, so valid substitute
    for structural n in finite positive lower."""
    if not isinstance(X,Marks)or X.direction is not G.direction or X.trace is not G.trace or X.source is not G.trace.source_token or len(X.roots)!=len(G.roots):raise ValueError("actual same complete marked/degree source")
    Q=[]
    for r,(i,c,a,b)in zip(X.roots,G.roots):
        if (r.node,r.count)!=(i,c)or b>r.n:raise ValueError("actual same source expanded count")
        if not b and (r.S[1]or r.T[1]):raise ArithmeticError("actual zero union degree contradicts marker")
        Q.append(replace(r,n=b))
    return replace(X,roots=tuple(Q),receipt=dict(X.receipt,degree=G.receipt))
