"""Positive paired all-use insertion bound and neutral downstream stage.

Directions a,b select disjoint actual row domains. b is certified
source-unused at original anchor by complete exposure. Zero a-branch
paths never reach b (no first divergence), so arbitrary proper b edit
does not alter anchor source law. One-a and one-a+one-b positive
components give finite joint likelihood lower; higher insertions
nonnegative. No all-history neutrality or stochastic superiority claim.

Strong practical route: materialize source-unused downstream b row(s)
at actual proper endpoint/tickets, preserve activation a's extensional
selected input rows through any physical default recoding, learn/audit
S_a on that actual full candidate bank and finite eps_a. Final full
decoded CP price vs original, independent source replay.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from latent_rule_provenance import Arena
from joint_latent_parse import Arithmetic,Refused
from latent_stack_language import effect,matrix_compose
import latent_stack_effect_circuit as FX
from lsp_support_birth import Direction,Bundle,ChangedOp,plus_terms,reachable,cache_check,_marker,_mass,power,interpolated,_rational,f
from lsp_insertion_shadow import overlaps,neutral_certificate,rebind_activation,one_new,Pair,setarg
from lsp_support_materialize import materialize
from predictive_state_operations import ticks

def contract(T,M,A,B,E):
    A.check(M);B.check(M);T.check(M);E.check(M)
    if E.trace is not T or any(overlaps(A,e)for e in B.edits):raise ValueError("actual same source and disjoint selected row domains")
    return neutral_certificate(E,B)

@dataclass(frozen=True)
class NeutralStage:
    model:object
    activation:object
    downstream:object # actual decoded materialized CP at chosen proper row edit
    certificate:tuple
    original:object

def neutral_stage(T,M,A,B,E,epsilon_b,L,*,owner_certified=False):
    if owner_certified is not True:raise ValueError("actual owner-certified anchor source evidence")
    proof=contract(T,M,A,B,E);X=materialize(M,B,epsilon_b,L)
    D=rebind_activation(A,X.model,L,owner_certified=True)
    return NeutralStage(X.model,D,X,proof,M)

@dataclass(frozen=True)
class Node:
    base:object
    a:object # one new a
    ta:object # one old a use
    b:object # one new b
    ab:object # distinct a,b insertions
    na:int
    nb:int

@dataclass(frozen=True)
class Root:
    count:int
    na:int
    nb:int
    Z:tuple
    Sa:tuple
    Ta:tuple
    Sb:tuple
    Sab:tuple

@dataclass(frozen=True)
class Paired:
    source:object
    roots:tuple
    neutral:tuple
    receipt:dict

def cross(M,A0,B0,node,P,A,H):
    k=node.kind;V=tuple(q.base for q in P);a=k==3 and node.args[0]in A0.by;b=k==3 and node.args[0]in B0.by
    def combine(X,R):
        return matrix_compose(X[0],X[1],A,R)if k==2 else effect(M,M.ops[node.args[0]],X,A,R)
    def terms():
        for i,q in enumerate(P):
            if q.ab is not None:
                X=setarg(V,i,q.ab);yield lambda R,X=X:combine(X,R)
            if q.a is not None:
                for j,p in enumerate(P):
                    if i!=j and p.b is not None:
                        X=setarg(setarg(V,i,q.a),j,p.b);yield lambda R,X=X:combine(X,R)
            if a and q.b is not None:
                o=ChangedOp(A0,node.args[0],"new");X=setarg(V,i,q.b);yield lambda R,o=o,X=X:effect(M,o,X,A,R)
            if b and q.a is not None:
                o=ChangedOp(B0,node.args[0],"new");X=setarg(V,i,q.a);yield lambda R,o=o,X=X:effect(M,o,X,A,R)
    return plus_terms(node.shape,terms(),A,H)

def paired_marks(T,M,A0,B0,E,A,*,cache=None,owner_certified=False):
    if owner_certified is not True or not isinstance(A,Arithmetic)or getattr(A,"support_only",False):raise ValueError("actual numeric directed source owner")
    proof=contract(T,M,A0,B0,E);cache_check(cache,T,M,A);L=A.L;H=Arena(L);D={};V={};Q={};held={}
    try:
        J,U=reachable(T,L,H)
        for i in J:
            node=T.nodes[i];R=Arena(L)
            try:
                X=cache.D[i]if cache is not None else FX.value(T,M,i,V,A,R);P=tuple(D[j]for j in node.children)
                if node.deps&A0.mask:
                    B={j:Bundle(p.base,p.a,p.ta,None,p.na)for j,p in zip(node.children,P)}
                    a,t,u,na=_marker(M,A0,node,B,A,R,False)
                else:a=t=None;na=0
                b=one_new(M,B0,node,tuple(Pair(p.base,p.b)for p in P),A,R)
                nb=sum(p.nb for p in P)+int(node.kind==3 and node.args[0]in B0.by)
                ab=cross(M,A0,B0,node,P,A,R)if na and nb else None
                q=Node(X,a,t,b,ab,na,nb)
                if i in T.roots:
                    z=_mass(X,A)
                    if z[0]<=0:raise Refused("actual positive anchor source")
                    y=_mass(b,A)
                    if y[1]:raise ArithmeticError("actual source-unused downstream row has anchor insertion mass")
                    H.add(12);Q[i]=Root(T.roots[i],na,nb,z,_mass(a,A),_mass(t,A),y,_mass(ab,A))
                if U[i]:
                    n=5+(0 if cache is not None else FX.cells(X))+sum(FX.cells(x)for x in(a,t,b,ab)if x is not None)
                    H.add(n);held[i]=n;D[i]=q;V[i]=X
                for j in node.children:
                    U[j]-=1
                    if not U[j]:H.drop(held.pop(j));del D[j];del V[j]
            finally:R.close()
        return Paired(T.source_token,tuple(Q[i]for i in sorted(Q)),proof,dict(evaluated=len(J),named=L.receipt()))
    finally:H.close()

def paired_lower(Q,epsilon_a,epsilon_b,A,bits):
    """Whole-source directed finite joint raw LOWER vs original.
    Source-unused b makes no-a component exact original suppressed
    only by old a uses. One-a/no-b and one-a/one-b components get safe
    actual structural suppression powers. For full deterministic b
    endpoint, neutral_stage + exact one-a marks usually much stronger.
    """
    e,h=map(f,(epsilon_a,epsilon_b))
    if not isinstance(A,Arithmetic)or getattr(A,"support_only",False)or not 0<=e<1 or not 0<=h<=1 or type(bits)is not int or bits<1:raise ValueError("actual proper activation rates and log tick scale")
    a=A.number(1-e);b=A.number(1-h);score=0;L=A.L
    for r in Q.roots:
        if not r.na:z=A.one
        else:
            z=interpolated(a,A.div(r.Ta,r.Z)[1],r.na,A)
            if e and r.Sa[0]>0:
                u=A.mul(A.number(e),A.div(r.Sa,r.Z));v=A.mul(power(a,r.na-1,A),power(b,r.nb,A))
                z=A.add(z,A.mul(u,v))
            if e and h and r.na and r.nb and r.Sab[0]>0:
                u=A.mul(A.number(e*h),A.div(r.Sab,r.Z));v=A.mul(power(a,r.na-1,A),power(b,r.nb-1,A))
                z=A.add(z,A.mul(u,v))
        if z[0]<=0:raise Refused("actual positive paired lower unresolved")
        score+=r.count*ticks(_rational(z[0],L),bits)[0]
    return dict(raw_lower_ticks=score,scale_bits=bits,source=Q.source,scope="actual paired positive lower, not global exclusion")
