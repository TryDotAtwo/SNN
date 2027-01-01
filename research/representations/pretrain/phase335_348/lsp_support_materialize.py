"""Actual direct LCP proper conditional row support replacement codec.

Uses existing Op coordinate map or constant-default sparse Tickets
table; no new wrapper/tag. On a changed coordinate map, complete
finite input-table materialization is actual resource-limited fallback,
not a proof that compact encodings impossible. Actual table default
chosen by exact physical ULEB/index/row/count byte price over distinct
row values; optional deterministic coordinate re-encoding checks
all actual typed axes (not a semantic family assumption).

For interior eps in (0,1), selected row support is union(p,q).
Optimistic grouping by equal support and minimum positive ticket
wire provides mandatory table code LOWER within this actual direct
encoder; endpoints separately materialized. No arbitrary codec
lower or unpriced new parameter. Actual same LCP code/routers/RSG
and public source schedule; independent decoded replay required.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import prod,lcm,gcd
from causal_native_package import u,blob
from latent_stack_language import Op,Tickets
from joint_latent_parse import Arithmetic,Refused
from latent_rule_provenance import Arena
from bayesian_marked_forest import guard
from lsp_support_birth import f,flat,unflat

def tickets(P,L):
    D=tuple(sorted((i,f(x))for i,x in P if x))
    if not D or any(x<=0 for i,x in D)or sum(x for i,x in D)!=1:raise ValueError("actual proper categorical replacement")
    n=1
    for i,x in D:n=lcm(n,x.denominator);guard(L,F(n));L.charge()
    V=tuple((i,int(x*n))for i,x in D);return Tickets(V)

def mixture(p,q,e,L):
    e=f(e)
    if not 0<=e<=1:raise ValueError("actual proper row mixture")
    if not e or p==q:return p
    if e==1:return q
    a=sum(v for i,v in p.terms);b=sum(v for i,v in q.terms);D={}
    for i,v in p.terms:D[i]=(1-e)*F(v,a);guard(L,D[i]);L.charge()
    for i,v in q.terms:D[i]=D.get(i,F(0))+e*F(v,b);guard(L,D[i]);L.charge()
    return tickets(D.items(),L)

def row_evaluator(M,o,L):
    if o.default is not None:
        D=dict(o.rows)
        return lambda j:D.get(j,o.default)
    A=Arithmetic(L);R=o.evaluator(M.types,A)
    def row(j):
        v=R(unflat(M,o,j));P=[]
        for i,p in v:
            if p[0]!=p[1]:raise ArithmeticError("actual exact deterministic coordinate row")
            P.append((i,F(p[0])))
        return tickets(P,L)
    return row

def width_sum(n,L):
    """Exact sum len(ULEB(i)) over i in [0,n), no dense IDs."""
    s=0;a=0;b=128;k=1
    while a<n:
        c=min(n,b);s+=k*(c-a);a=b;b*=128;k+=1;L.charge()
    return s

def _stats(n,default,rows,length,L,H):
    D={}
    def add(r,c,w):
        if r not in D:H.add(3)
        a,b=D.get(r,(0,0));D[r]=a+c,b+w
    total=0
    for j,r in rows.items():
        w=len(u(j));total+=w;add(r,1,w);L.charge()
    k=n-len(rows)
    if k:add(default,k,width_sum(n,L)-total)
    x=sum(w+c*length(r)for r,(c,w)in D.items());return D,x

def best_default(n,default,rows,length,L,tie=lambda r:()):
    """Exact best table body byte length in this default codec."""
    H=Arena(L)
    try:
        D,z=_stats(n,default,rows,length,L,H);q=None
        for r,(c,w)in D.items():
            p=length(r)+len(u(n-c))+z-w-c*length(r);v=(p,tie(r),r);L.charge()
            if q is None or v[:2]<q[:2]:q=v
        return q[2],q[0]
    finally:H.close()

def table(M,o,n,default,rows,L,*,seek_min=True):
    """Actual proper table; optional exact default choice. If optional
    expanded re-encoding refuses, original exact sparse law remains."""
    R={j:r for j,r in rows.items()if r!=default};B=Op(o.mode,o.inputs,o.output,default,tuple(sorted(R.items())))
    if not seek_min:return B,False
    try:d,z=best_default(n,default,R,lambda r:len(r.wire()),L,lambda r:r.wire())
    except (Refused,MemoryError):return B,False
    if d==default:return B,True
    H=Arena(L)
    try:
        # Every implicit input row becomes explicit iff chosen
        # default differs. Actual candidate count already priced.
        c=n-sum(r==d for r in R.values());H.add(c);L.charge(n);Q=[]
        for j in range(n):
            r=R.get(j,default)
            if r!=d:Q.append((j,r))
        X=Op(o.mode,o.inputs,o.output,d,tuple(Q))
        if len(X.wire())>len(B.wire()):raise ArithmeticError("actual default byte minimum")
        return X,True
    except (Refused,MemoryError):return B,False
    finally:H.close()

def coordinate(M,o,n,row,L):
    """Exact coordinate-flat recognition of an actual full deterministic
    row function; every output axis constant or same-width input axis.
    Not an arbitrary deterministic program minimum."""
    I=tuple(k for t in o.inputs for k in M.types[t].axes);O=M.types[o.output];Q=None
    for j in range(n):
        p=row(j);L.charge(1+len(I)+len(O.axes))
        if len(p.terms)!=1:return None
        z=O.decode(p.terms[0][0]);X=tuple(v for t,i in zip(o.inputs,unflat(M,o,j))for v in M.types[t].decode(i))
        if Q is None:Q=[set((2*y+1,))|{2*k for k,d in enumerate(I)if d==w and X[k]==y}for y,w in zip(z,O.axes)]
        else:
            for k,y in enumerate(z):
                Q[k]={a for a in Q[k]if (a//2 if a&1 else X[a//2])==y}
                if not Q[k]:return None
    a=tuple(min(v,key=lambda z:(len(u(z)),u(z)))for v in Q)
    return Op(o.mode,o.inputs,o.output,None,(),a)

def effective(M,D,i,L):
    o=M.ops[i];P,Q=D.by[i];N=prod(M.types[t].dim for t in o.inputs);R=row_evaluator(M,o,L);Z=dict(o.rows)
    for j,e in P.items():
        if j==-1:
            if N-len(Z)>0 and e.q!=o.default:return True
        elif e.q!=Z[j]:return True
    return any(e.q!=R(j)for j,e in Q.items())

def _table_rows(M,D,i,e,L,*,support=False):
    """Actual full row function described by default+exceptions.
    For support-only path use union(p,q) on any interior epsilon."""
    o=M.ops[i];N=prod(M.types[t].dim for t in o.inputs);P,Q=D.by[i];H=Arena(L)
    def change(p,d):
        if support:return tuple(sorted({j for j,n in p.terms}|({j for j,n in d.q.terms}if d is not None else set())))
        return mixture(p,d.q,e,L)if d is not None else p
    try:
        if o.default is None:
            # Actual full coordinate fallback, no new CP format.
            H.add(N);L.charge(N);R=row_evaluator(M,o,L);d=change(R(0),Q.get(0));A={}
            for j in range(1,N):
                r=change(R(j),Q.get(j))
                if r!=d:A[j]=r
            return N,d,A
        D0=dict(o.rows);default=change(o.default,P.get(-1));R={}
        H.add(len(D0)+len(Q))
        for j,p in D0.items():
            r=change(p,Q.get(j,P.get(j)))
            if r!=default:R[j]=r
        for j,d in Q.items():
            if j in D0:continue
            r=change(o.default,d)
            if r!=default:R[j]=r
        return N,default,R
    finally:H.close()

@dataclass(frozen=True)
class Materialized:
    model:object
    wire:bytes
    fee_bits:int
    ops:tuple
    complete_default:bool
    complete_coordinate:bool

def full_length(M,op_lengths):
    from latent_stack_content import Model as Content
    if not isinstance(M,Content):raise ValueError("actual existing LCP direct codec framing")
    B=M.base.base;w=B.wire();s=len(w)-sum(len(o.wire())for o in B.ops)+sum(op_lengths)
    K=M.base;v=K.wire();t=len(v)-len(blob(w))+len(u(s))+s
    return len(M.wire())-len(blob(v))+len(u(t))+t

def materialize(M,D,epsilon,L,*,coordinate_offer=True):
    """Actual decoded LCP CP. No structural/public route changes;
    actual same source Trace may be replayed with numerical new bank."""
    D.check(M);e=f(epsilon)
    if not 0<=e<=1 or not callable(getattr(M,"with_ops",None))or type(coordinate_offer)is not bool:raise ValueError("actual LCP numerical op factory")
    O=list(M.ops);Q=[];dc=cc=True;H=Arena(L)
    try:
        for i in sorted(D.by):
            if not e or not effective(M,D,i,L):continue
            o=M.ops[i];n,d,R=_table_rows(M,D,i,e,L);H.add(len(R)+1)
            q,c=table(M,o,n,d,R,L);dc&=c
            if coordinate_offer and len(d.terms)==1 and all(len(a.terms)==1 for a in R.values()):
                try:
                    a=coordinate(M,o,n,lambda j:R.get(j,d),L)
                    if a is not None and len(a.wire())<len(q.wire()):q=a
                except (Refused,MemoryError):cc=False
            elif not coordinate_offer:cc=False
            O[i]=q;Q.append((i,len(o.wire()),len(q.wire()),len(q.rows),q.default is None))
        X=M.with_ops(tuple(O))if Q else M
        if X.structural()!=M.structural():raise ArithmeticError("actual same source structural public schedule")
        n=full_length(M,tuple(len(o.wire())for o in O));H.add(n);L.charge(n);w=X.wire()
        if len(w)!=n:raise ArithmeticError("actual full nested LCP byte tariff")
        Y=type(M).read(w)
        if Y.wire()!=w or Y.structural()!=M.structural():raise ArithmeticError("actual canonical portable LCP candidate")
        return Materialized(Y,w,8*(len(w)-len(M.wire())),tuple(Q),dc,cc)
    finally:H.close()

def _min_row(s):
    # Every actual positive ticket takes >=one ULEB byte.
    return len(u(len(s)))+sum(len(u(j))+1 for j in s)

def interior_code_lower(M,D,L):
    """Mandatory full direct LCP bytes for eps in (0,1) in this
    actual materializer's row-support codec. Distinct supports cannot
    share equal Tickets row; equal supports optimistically merge.
    No new wrapper or arbitrary representation exclusion. Endpoint
    deterministic coordinate map offers priced independently.
    """
    D.check(M);O=[len(o.wire())for o in M.ops];H=Arena(L);Q=[]
    try:
        for i in sorted(D.by):
            if not effective(M,D,i,L):continue
            o=M.ops[i];n,d,R=_table_rows(M,D,i,F(1,2),L,support=True);H.add(len(R)+1)
            # Nontrivial convex mixture old!=q on a reached row
            # has support>=2 or differing positive probabilities.
            # In either case at least one actual stochastic row,
            # except same one-hot value (excluded by effective()).
            if max(len(d),max(map(len,R.values()),default=0))<2:raise ArithmeticError("actual interior stochastic support")
            a,k=best_default(n,d,R,_min_row,L)
            prefix=1+len(u(len(o.inputs)))+sum(len(u(t))for t in o.inputs)+len(u(o.output))+1
            O[i]=prefix+k;Q.append((i,O[i]))
        # Exact actual nested framing size monotone in replaced body.
        z=full_length(M,O)
        return dict(bytes_lower=z,fee_bits_lower=8*(z-len(M.wire())),ops=tuple(Q),scope="actual direct table materializer, open epsilon interval")
    finally:H.close()
