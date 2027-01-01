"""Chronological actual Panel source scoring and local scratch retirement.

No corpus access here. Panel must be the training owner's complete
immutable actual prior-segment chart, bound to the same raw source,
causal provider/renderer/STOP and current old probability law. This
is target-likelihood execution, not a new target-conditioned provider.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bayesian_marked_forest import (Bank,Refused,C,V,A,M,vbytes,project)
from latent_identity_registry import MixedArena,IDENTITY
from segment_latent_bayes import (Factor,expert,mixture,GLOBAL,SCOPED,
                                    DenomCache)

def project_local(B,E):
    D=B.D;r=E.root
    if any(c.rows&E.identity_rows for c in B.components):raise ValueError("actual never-observed segment-local identity priors")
    K=D.scopes[r]-E.identity_rows
    if K!=D.scopes[r]:
        P=project(D,r,K)
        try:r=D.from_poly(P)
        finally:P.close()
    return r

def _truncate_rows(D,cut):
    """All suffix rows are now absent from every retained DAG node.
    Exact named metadata inverse of MixedArena.row. Registry IDs
    private, actual semantic scopes never read retired keys again."""
    n=0
    for i in range(cut,len(D.rows)):
        t,k=D.rows[i];a=D.alpha[i];p=D.params[i]
        n+=8+len(k)+4*len(a)+sum(map(vbytes,p))
    for i in range(cut,len(D.rows)):D.registered.pop(D.rows[i])
    for b in (D.rows,D.kind,D.alpha,D.active,D.params,D.index,D.tot):del b[cut:]
    D.owned-=n;D.base-=n;D.L.release(n)

def compact_trial_suffix(B,root,node_cut,row_cut,*,owner_certified=False,drop_rows=True):
    """Keep ONLY actual new subgraph needed by a projected target
    factor, discard other proposal/denominator/local-bind nodes. No
    traversal/copy of large previous posterior DAG: stop at old prefix.

    True same-lifetime local rows have been mathematically integrated
    first; retire only actual suffix rows absent from all live roots.
    Owner must release all other trial/cache roots and no future
    semantic key read of dropped identities. This is exact local
    resource recycling, not retrospective source last-use eviction.
    """
    D=B.D;L=D.L
    if not owner_certified or not isinstance(D,MixedArena)or not 2<=node_cut<=len(D.nodes)or not 0<=row_cut<=len(D.rows)or any(c.root>=node_cut for c in B.components):
        raise ValueError("actual sole live new suffix factor and frozen prior cut")
    if type(root)is not int or not 0<=root<len(D.nodes):raise ValueError("actual projected target factor")
    if drop_rows and any(r>=row_cut for r in D.scopes[root]):raise ValueError("integrate actual local suffix rows before retiring")
    S=set();todo=[root];held=0
    try:
        while todo:
            i=todo.pop();L.charge()
            if i<node_cut or i in S:continue
            L.take(2);held+=2;S.add(i);w=D.nodes[i]
            if w[0]in(A,M):todo.extend(w[1:])
        # If no dead graph nodes, and all retained nodes independent
        # of new retired keys, metadata can be truncated directly.
        if len(S)==len(D.nodes)-node_cut:
            if drop_rows:_truncate_rows(D,row_cut)
            return root
        L.take(2*len(S));held+=2*len(S)
        A0=tuple((i,D.nodes[i])for i in sorted(S))
        D.rollback(node_cut)
        if drop_rows:_truncate_rows(D,row_cut)
        I={}
        def ref(i):return i if i<node_cut else I[i]
        for i,w in A0:
            L.charge()
            if w[0]==C:j=D.constant(w[1])
            elif w[0]==V:j=D.var(w[1],w[2])
            else:j=(D.add if w[0]==A else D.mul)(ref(w[1]),ref(w[2]))
            I[i]=j
        return ref(root)
    finally:L.release(held)

@dataclass(frozen=True)
class SourceReceipt:
    complete:bool
    chart_rows_done:int
    occurrences_done:int
    occurrences_total:int
    raw_prefix_ticks:tuple
    full_raw_upper:object
    paid_ticks:object
    routes:tuple
    max_count_states:int
    named:dict
    refusal:object=None

def score_panel(P,B,keys,gate,reference_token,*,scope_for=None,retire_local=False,
                fallback="original",invalid_fallback="original",
                valid_rendered_certified=False,invalid_count=None,
                route="auto",reuse=False,prune_suffix=False,
                same_source_certified=False,source_token=None,old_token=None,
                safe_upper=None,fee_bits=None,
                incumbent_paid_lower=0):
    """Actual complete chronological target likelihood relative to
    SAME strongest current Q on all Panel frames. Caller separately
    binds actual full initial CP, any posterior state code and old
    feature/provider source identities; fee exact physical comparison.

    safe_upper (optional) is OWNER VERIFIED actual all-class upper
    over same whole chart, invalid/empty fallback and gate family in
    P.bits ticks; training Panel.all_class_upper alone only for fully
    valid rendering. Includes all latent mixtures of fixed maps
    (per-frame upper even allows local redraw). Never accept arbitrary
    unbound upper or source-prefix average. A hard refusal leaves
    committed prefix; no claim completed source law/accepted CP.
    """
    if not same_source_certified or not P.sealed or source_token is None or old_token is None or source_token!=P.source_token or old_token!=P.old_token or type(reference_token)is not bytes or len(reference_token)!=32:
        raise ValueError("actual immutable complete source/old law/provider/model certificate")
    if retire_local and keys.mode!=SCOPED:raise ValueError("local redraw must have actual scoped key policy")
    if keys.mode==SCOPED and scope_for is None:raise ValueError("actual decoded public scope token rule")
    if reuse and (retire_local or prune_suffix):raise ValueError("cache live roots must be explicitly retained before suffix reclamation")
    D=B.D;L=D.L;bits=P.bits
    if type(bits)is not int or bits<0:raise ValueError("actual score precision")
    old,join=gate
    if any(type(r)is not int or not 0<=r<len(D.nodes)for r in gate):raise ValueError("actual fixed/marked proper outer row factors")
    total=sum(f.count for f in P.frames);done=occ=lo=hi=peak=0;routes={};cache=None
    if fee_bits is not None and(type(fee_bits)is not int or type(incumbent_paid_lower)is not int):raise ValueError("actual exact physical fee/incumbent ticks")
    if safe_upper is not None and type(safe_upper)is not int:raise ValueError("actual certified all-source raw upper ticks")
    fee=0 if fee_bits is None else fee_bits*(1<<bits)
    if safe_upper is not None and fee_bits is not None and safe_upper-fee<=incumbent_paid_lower:
        return SourceReceipt(False,0,0,total,(0,0),safe_upper,None,(),0,L.receipt(),"certified whole offered family cannot beat incumbent paid lower")
    from predictive_state_operations import ticks,Refused as WorkRefused
    refusal=None
    try:
        if reuse:cache=DenomCache(D)
        for f in P.frames:
            L.charge();node_cut=D.snapshot();row_cut=len(D.rows)
            scope=None if scope_for is None else scope_for(f)
            if join==D.zero:E=Factor(D.one,frozenset(),"fixed-old",0)
            else:
                Q=expert(D,f,keys,scope,fallback=fallback,invalid_fallback=invalid_fallback,
                         route=route,cache=cache,owner_certified=True,
                         valid_rendered_certified=valid_rendered_certified,invalid_count=invalid_count)
                E=mixture(D,old,((join,Q),),owner_certified=True)
            r=project_local(B,E)if retire_local else E.root
            # All new rows in this source call are fresh scoped
            # identity rows (gate/op rows already registered). Exact
            # suffix reclamation preserves prior B node IDs.
            if retire_local:
                if any(i<row_cut for i in E.identity_rows)or any(D.kind[i]!=IDENTITY for i in range(row_cut,len(D.rows))):
                    raise ValueError("actual segment-local scope token must be fresh, no other new prior rows")
                r=compact_trial_suffix(B,r,node_cut,row_cut,owner_certified=True,drop_rows=True)
            elif prune_suffix:
                r=compact_trial_suffix(B,r,node_cut,row_cut,owner_certified=True,drop_rows=False)
            r=D.power(r,f.count)
            T=B.stage_relative(r,reference_token)
            l=ticks(T.probability[0],bits)[0];h=ticks(T.probability[1],bits)[1]
            # Score before commit; if tick precision refuses, no
            # posterior advance for this target. Public provider chart
            # already independently recorded exact causal chronology.
            B.commit(T);lo+=l;hi+=h;done+=1;occ+=f.count
            routes[E.route]=routes.get(E.route,0)+1;peak=max(peak,E.states)
    except (Refused,WorkRefused,MemoryError)as e:refusal=str(e)
    finally:
        if cache is not None:cache.close()
    complete=done==len(P.frames)
    if complete:
        if occ!=total:raise AssertionError("actual full source occurrence coverage")
        if safe_upper is not None:
            hi=min(hi,safe_upper)
            if hi<lo:raise ArithmeticError("actual same-family certified upper contradicts source interval")
        safe_upper=hi
    paid=None if not complete or fee_bits is None else(lo-fee,hi-fee)
    return SourceReceipt(complete,done,occ,total,(lo,hi),safe_upper,paid,tuple(sorted(routes.items())),peak,L.receipt(),refusal)

def all_class_upper(P,L,*,fallback="original",invalid_fallback="original",
                    invalid_possible=False,alpha=None,owner_certified=False):
    """Exact directed source upper for ALL deterministic class maps,
    hence latent mixtures. Per-frame arbitrary partition/outer gate
    relaxation; no posterior independence assumption. If invalid
    rendered bindings fallback, h/n <= Hbar and u/n <= 1-h/n, so
    expert mass <= Hbar + (1-Hbar)*B_invalid (also empty fallback).
    Training all_class_upper without this debit is not valid then.
    """
    if not owner_certified or not P.sealed:raise ValueError("actual complete source prior inverse/invalid fallback certificate")
    from predictive_state_operations import ticks
    g=None if alpha is None else F(alpha)
    if g is not None and not 0<=g<=1:raise ValueError("actual fixed outer gate")
    z=0
    for f in P.frames:
        p=F(0)
        for j in range(1,f.k):
            x=F(1)
            for H in f.roles:
                L.charge(1+len(H));x*=max((F(v[j],v[0])for v in H.values()),default=F(0))
            p+=x
        p=min(F(1),p)
        lo,hi=map(F,f.current);_,b=map(F,f.old)
        if not 0<lo<=hi<=1 or not 0<b<=1:raise ValueError("actual stopped target bounds")
        e=F(1)if fallback=="current"else b/lo if fallback=="original"else None
        if e is None:raise ValueError("actual empty fallback")
        if invalid_possible:
            if invalid_fallback=="current":r=1+p*(1/lo-1)
            elif invalid_fallback=="original":r=(p+(1-p)*b)/lo
            else:raise ValueError("actual invalid fallback")
        else:r=p/lo
        x=max(r,e)
        # Unknown/shared proper gate: relax independently each frame.
        x=max(F(1),x)if g is None else 1-g+g*x
        if x<=0:raise Refused("actual positive source upper unresolved")
        z+=f.count*ticks(x,P.bits)[1]
    return z
