"""Exact neutral typed latent state-axis birth for arbitrary LSP1 ops.

Augment one actual Type with a finite coordinate. For every augmented
input tuple, project to old input; old output law unchanged, additional
coordinate drawn from an explicitly proper conditional law. Heads
copied, prior lifted, public type IDs/clock/rules unchanged. Projection
of FULL retained stack posterior commutes at every emission and every
arbitrary-arity push/replace. Neutral mode also preserved; hard MAP
need not preserve under split and is explicitly excluded.

Pure coordinate maps retain their native representation when clone
is copied or fixed. Sparse defaults/overrides lift without full
Cartesian enumeration when a clone law is input independent.
Otherwise actual complete table fallback, resource refusal explicit.
No source/target labels, no runtime or fit claim.
"""
from dataclasses import dataclass
from itertools import product
from math import prod
from latent_rule_provenance import Arena
from joint_latent_parse import Refused


@dataclass(frozen=True)
class Clone:
    kind:int # 0 constant, 1 copy actual input occurrence, 2 fresh tickets
    value:object
    def __post_init__(self):
        if self.kind not in(0,1,2):raise ValueError('actual neutral clone coordinate law')
        if self.kind in(0,1)and(type(self.value)is not int or self.value<0):raise ValueError('actual clone coordinate/input index')
    @classmethod
    def constant(cls,j=0):return cls(0,j)
    @classmethod
    def copy(cls,j):return cls(1,j)
    @classmethod
    def fresh(cls,tickets):return cls(2,tickets)


def _flat(X,D):
    z=0
    for x,d in zip(X,D):
        if not 0<=x<d:raise ValueError('actual mixed state index')
        z=z*d+x
    return z

def _prod_cap(V,cap):
    z=1
    for v in V:
        if v>cap//z:return cap+1
        z*=v
    return z

def _decode(z,D):
    if not 0<=z<prod(D):raise ValueError('actual mixed row index')
    X=[]
    for d in reversed(D):z,x=divmod(z,d);X.append(x)
    return tuple(reversed(X))


def lift(M,which,K,prior_clone,L,records,*,clones=()):
    from latent_stack_language import Model,Type,Tickets,Emission,Head,Op
    if M.mode==2:raise Refused('hard MAP is not invariant under neutral carrier split')
    if type(which)is not int or not 0<=which<len(M.types)or type(K)is not int or K<2 or type(records)is not int or records<1 or not isinstance(prior_clone,Tickets):raise ValueError('actual finite neutral type-axis birth')
    prior_clone.check(K);C=dict(clones)
    if not set(C)<=set(range(len(M.ops)))or any(not isinstance(q,Clone)for q in C.values()):raise ValueError('actual physical operation clone laws')
    T=tuple(Type(t.axes+(K,))if i==which else t for i,t in enumerate(M.types));A=Arena(L);n=0;stats={'coordinate':0,'sparse':0,'full':0,'rows':0}
    def charge(k):
        nonlocal n
        if n+k>records:raise Refused('actual finite lifted operation table records')
        A.add(k);n+=k
    def expanded(row,clone):
        z=len(row.terms)*len(clone.terms)
        if z>records-n:raise Refused('actual lifted row term scratch')
        H=Arena(L)
        try:
            H.add(2*z)
            return Tickets(tuple((i*K+j,a*b)for i,a in row.terms for j,b in clone.terms))
        finally:H.close()
    def cc(o,q,X):
        if q.kind==0:return Tickets(((q.value,1),))
        if q.kind==2:return q.value
        return Tickets(((X[q.value]%K,1),))
    def default_clone(o):
        return Clone.copy(next(j for j,t in enumerate(o.inputs)if t==which))if which in o.inputs else Clone.constant()
    def validate(o,q):
        if q.kind==0 and q.value>=K:raise ValueError('actual clone literal in carrier')
        if q.kind==1 and(q.value>=len(o.inputs)or o.inputs[q.value]!=which):raise ValueError('actual cloned input occurrence')
        if q.kind==2:
            if not isinstance(q.value,Tickets):raise ValueError('actual proper fresh clone row')
            q.value.check(K)
    def coord(o,q):
        # Remap every old flattened axial input reference to its
        # same coordinate in the augmented actual tuple.
        I=[];R=[];z=0
        for t in o.inputs:
            d=len(M.types[t].axes);I.extend(range(z,z+d));z+=d
            R.append(z if t==which else None);z+=int(t==which)
        A0=tuple(x if x&1 else 2*I[x//2]for x in o.coords)
        if o.output==which:
            if q.kind==0:A0+=(2*q.value+1,)
            elif q.kind==1:A0+=(2*R[q.value],)
            elif len(q.value.terms)==1:A0+=(2*q.value.terms[0][0]+1,)
            else:return None
        return Op(o.mode,o.inputs,o.output,None,(),A0)
    def old_row(o,X):
        if o.default is not None:
            d=tuple(M.types[t].dim for t in o.inputs);return dict(o.rows).get(_flat(X,d),o.default)
        V=tuple(v for t,x in zip(o.inputs,X)for v in M.types[t].decode(x));w=M.types[o.output].encode(tuple(x//2 if x&1 else V[x//2]for x in o.coords));return Tickets(((w,1),))
    def new_row(o,q,X):
        Z=tuple(x//K if t==which else x for t,x in zip(o.inputs,X));r=old_row(o,Z)
        return r if o.output!=which else expanded(r,cc(o,q,X))
    def expand_input(o,j):
        d=tuple(M.types[t].dim for t in o.inputs);X=_decode(j,d);D=tuple(T[t].dim for t in o.inputs)
        if _prod_cap((K for t in o.inputs if t==which),records-n)>records-n:raise Refused('actual sparse lifted override expansion extent')
        H=Arena(L);H.add(sum(K if t==which else 1 for t in o.inputs))
        try:
            for Q in product(*(range(x*K,(x+1)*K)if t==which else (x,)for t,x in zip(o.inputs,X))):
                L.charge(1+len(Q));yield _flat(Q,D)
        finally:H.close()
    try:
        P=expanded(M.prior,prior_clone)if M.initial==which else M.prior;H=[];O=[]
        charge(len(P.terms)+len(T))
        for i,h in enumerate(M.heads):
            if i!=which:H.append(h);continue
            R=[]
            for j,r in h.rows:
                for k in range(K):charge(2+len(r.extra));R.append((j*K+k,r))
            H.append(Head(h.default,tuple(R)))
        for j,o in enumerate(M.ops):
            q=C.get(j,default_clone(o));validate(o,q)
            # If cloned output absent, clone policy unused and no
            # new hidden coordinate generated.
            if o.default is None:
                z=coord(o,q)
                if z is not None:charge(1+len(z.coords));O.append(z);stats['coordinate']+=1;continue
            # Input-independent lifted default can retain native
            # sparse exceptions; no raw-input Cartesian row search.
            independent=o.output!=which or q.kind!=1
            if o.default is not None and independent:
                f=lambda r:r if o.output!=which else expanded(r,cc(o,q,()))
                d=f(o.default);R=[];charge(1+len(d.terms))
                for i,r in o.rows:
                    s=f(r)
                    if s==d:continue
                    for k in expand_input(o,i):charge(2+len(s.terms));R.append((k,s))
                O.append(Op(o.mode,o.inputs,o.output,d,tuple(sorted(R))));stats['sparse']+=1;stats['rows']+=len(R);continue
            # General exact table. Admission includes ALL new input
            # tuples, never assume an unvisited old default is zero.
            D=tuple(T[t].dim for t in o.inputs);extent=_prod_cap(D,records-n)
            if extent>records-n:raise Refused('actual full neutral lifted row extent')
            R=[];hist={};J=Arena(L)
            try:
                J.add(sum(D))
                for i,X in enumerate(product(*(range(d)for d in D))):
                    L.charge(1+len(X));r=new_row(o,q,X);charge(2+len(r.terms));R.append(r);hist[r]=hist.get(r,0)+1
            finally:J.close()
            d=min(hist,key=lambda r:(-hist[r],len(r.wire()),r.wire()))
            O.append(Op(o.mode,o.inputs,o.output,d,tuple((i,r)for i,r in enumerate(R)if r!=d)));stats['full']+=1;stats['rows']+=extent
        Z=Model(M.old,M.bank,M.features,M.reset,M.segment_limit,T,M.initial,P,tuple(H),tuple(O),M.programs,M.rules,M.mode)
        from latent_model_wrappers import replace_inner
        Z=replace_inner(M,Z)
        stats.update(old_dims=tuple(t.dim for t in M.types),new_dims=tuple(t.dim for t in Z.types),named=n,proof='exact full stack pushforward, every input tuple and legal public schedule')
        return Z,stats
    finally:A.close()
