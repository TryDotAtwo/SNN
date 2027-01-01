"""Actual stopped witness launch adapter for the joint binding filter.

Training owner's fixed-ticket joint query/answer law:
 Q(x,y) = [rho Bx(x) By(y|x) +
            sum_{actual distinct recipe bindings b}
                 t_b 1[render(b)=x] H_b(y|x)] / [rho+sum_b t_b].
This module changes no witness enumeration or raw extraction. The owner
supplies complete causal prior-source bindings, actual latent effect
identity and proper stopped old/output laws. Same raw string does NOT
make two semantic effects equivalent.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bayesian_marked_forest import (q,pair,guard,ONE,Refused)
from joint_binding_filter import Filter

@dataclass(frozen=True)
class Cursor:
    field:int # 0 query, 1 answer
    word:object # bytes literal, or None = actual externally tracked old law
    offset:int
    effect:object # immutable actual semantic payload; no private arena node IDs
    def __post_init__(self):
        if self.field not in (0,1)or not(type(self.word)is bytes or self.word is None)or type(self.offset)is not int or not 0<=self.offset<=(0 if self.word is None else len(self.word)):
            raise ValueError("actual stopped literal/old cursor")

@dataclass(frozen=True)
class Done:
    effect:object

@dataclass(frozen=True)
class Witness:
    word:bytes
    effect:object
    ticket:object

@dataclass(frozen=True)
class Recipe:
    """One physical recipe's complete finite prior witness choices.
    Weight is one actual proper categorical recipe mark; unavailable
    recipe routes to old instead of renormalizing an unknown θ."""
    weight:int
    witnesses:tuple

def _choices(W,L):
    for w in W:
        if not isinstance(w,Witness)or type(w.word)is not bytes:raise ValueError("actual prior-source render and semantic binding")
        k=q(w.ticket,L);guard(L,k)
        if k<=0:raise ValueError("actual positive binding ticket")
        yield w,k

def fixed_ticket_launch(D,witnesses,rho,old_effect,*,owner_certified=False):
    """Exactly training owner's fixed-ticket normalized prior source
    branch row, counting EVERY distinct actual binding once (including
    equal renderings with different binding/effect). The denominator
    is a known constant for this actual public/latent source state.
    Never filter witnesses by observed query/answer before launch."""
    if not owner_certified:raise ValueError("actual complete prior witness row certificate")
    L=D.L;rho=q(rho,L);guard(L,rho)
    if rho<=0:raise ValueError("actual positive old branch reserve")
    # Retain actual witnessed references only for the normalization
    # pass, then stream branch rows. Source payload ownership external.
    W=[];Z=rho;held=0
    try:
        for w,k in _choices(witnesses,L):
            L.charge();L.take(3);held+=3;W.append((w,k));Z+=k;guard(L,Z)
        yield Cursor(0,None,0,old_effect),D.constant((rho/Z,)*2)
        for w,k in W:yield Cursor(0,w.word,0,w.effect),D.constant((k/Z,)*2)
    finally:L.release(held)

def categorical_launch(D,recipes,old_effect,*,old_weight=None,owner_certified=False):
    """Proper positive ALTERNATIVE for learnable recipe rows or latent
    identities. A declared categorical row chooses actual recipe;
    within chosen recipe select from complete current finite witnesses
    by FIXED positive tickets. If empty, go to old. Recipe weights
    (incl optional explicit old) jointly sum1 under the prior law.
    Unlike unknown all-awake τ*n normalization, this is polynomial.
    It is generally a DIFFERENT model from fixed_ticket_launch."""
    if not owner_certified:raise ValueError("actual proper full-domain recipe row and causal witness certificate")
    L=D.L
    if old_weight is not None:yield Cursor(0,None,0,old_effect),old_weight
    for R in recipes:
        if not isinstance(R,Recipe)or type(R.weight)is not int or not 0<=R.weight<len(D.nodes):raise ValueError("actual physical categorical recipe mark")
        W=[];Z=F(0);held=0
        try:
            for w,k in _choices(R.witnesses,L):
                L.charge();L.take(3);held+=3;W.append((w,k));Z+=k;guard(L,Z)
            if not W:yield Cursor(0,None,0,old_effect),R.weight
            else:
                for w,k in W:yield Cursor(0,w.word,0,w.effect),D.mul(R.weight,D.constant((k/Z,)*2))
        finally:L.release(held)

class Kernel:
    """Two actual stopped fields, query followed by answer.
    On query STOP, launch the actual conditional answer law based on
    that SAME retained witness/old branch effect and observed raw prefix.
    Answer launch can draw a proper shared operation row once to choose
    old vs finite raw output. No unknown-parameter conditional trie
    divisions. Public old observer updates once on every ACTUAL symbol
    irrespective of latent branch; caller supplies its prebyte context.
    """
    def __init__(self,D,stop,old_target,answer_launch,finish=None,*,owner_certified=False):
        if not owner_certified:raise ValueError("actual proper stopped old laws and complete answer effect/launch certificate")
        if type(stop)is int and 0<=stop<256:raise ValueError("STOP distinct from raw bytes")
        self.D=D;self.stop=stop;self.old_target=old_target;self.answer_launch=answer_launch
        self.finish=(lambda s,c:((Done(s.effect),D.one),))if finish is None else finish
    def _next(self,s,context):
        # Complete actual finite internal transition. STOP itself is
        # part of the visible raw law, not an unscored parser boundary.
        if s.field==0:
            for t,k in self.answer_launch(s.effect,context,s.word is None):
                if not isinstance(t,Cursor)or t.field!=1 or t.offset!=0:raise ValueError("actual conditional stopped answer launch")
                yield t,k
        else:
            for t,k in self.finish(s,context):
                if not isinstance(t,Done):raise ValueError("actual terminal joint frame state")
                yield t,k
    def __call__(self,s,symbol,context):
        D=self.D
        if not isinstance(s,Cursor):raise ValueError("actual live stopped-output field phase")
        if s.word is None:
            # Actual old law may depend on effect; the owner supplies
            # proper conditional row and its STOP proof. Do not assume
            # all hidden old laws share a scalar normalization.
            p=pair(self.old_target(s.field,s.effect,symbol,context),D.L)
            p=p[0],min(F(1),p[1])
            if p[0]>p[1]:raise ValueError("actual proper old event")
            k=D.constant(p)
            if symbol==self.stop:
                for t,w in self._next(s,context):yield t,D.mul(k,w)
            elif type(symbol)is int and 0<=symbol<256:yield s,k
            else:raise ValueError("actual raw byte or STOP")
        elif s.offset<len(s.word):
            if symbol==s.word[s.offset]:yield Cursor(s.field,s.word,s.offset+1,s.effect),D.one
        elif symbol==self.stop:yield from self._next(s,context)
    def gauged(self,scale):
        """Exact same law in public baseline ratio coordinates.
        scale(field,symbol,context) must be the SAME positive external
        scalar for EVERY hidden state. Actual old target might be only
        an interval; positive division encloses true same-law factor."""
        D=self.D
        def f(s,symbol,context):
            p=pair(scale(s.field,symbol,context),D.L)
            if not 0<p[0]<=p[1]<=1:raise ValueError("actual common external baseline target")
            z=(1/p[1],1/p[0]);guard(D.L,*z)
            k=D.constant(z)
            for t,w in self(s,symbol,context):yield t,D.mul(w,k)
        return f

def answer_cursor(word,effect,D):
    if not (word is None or type(word)is bytes):raise ValueError("actual known finite output or old law")
    return ((Cursor(1,word,0,effect),D.one),)

def begin(B,witnesses,rho,old_effect,kernel,reference_token,*,owner_certified=False,record_cost=None):
    """Actual fixed-ticket witness source formula, now an exact
    prefix-to-STOP posterior including semantic answer effect. For a
    previously live source latent frontier instead apply its complete
    launch via Filter.silent (same owner semantic effect)."""
    if kernel.D is not B.D:raise ValueError("actual same positive prior arena")
    H=fixed_ticket_launch(B.D,witnesses,rho,old_effect,owner_certified=owner_certified)
    try:return Filter(B,H,kernel,reference_token,owner_certified=owner_certified,record_cost=record_cost)
    finally:H.close()

def terminal(F):
    """Only the observed full query+answer STOP can yield Done state.
    Owner must additionally verify all effects not carried beyond reset
    or represented by persistent global variables/public state."""
    F._check()
    return bool(F.frontier) and all(isinstance(s,Done)for s,_ in F.frontier)
