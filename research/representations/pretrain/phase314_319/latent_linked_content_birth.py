"""Source-born linked content-code + shared operation + carrier birth.

A demanded actual pair is converted into an all-history neutral
public code refinement and a cloned same-signature physical op at
one actual argument key. Add the least nontrivial coordinate (a
two-element axis) ONLY to the selected op output type, copy old
heads, and turn on this coordinate at every physical clone use.
The lift with copied heads preserves the old complete predictive
law at every emission. The returned all-neutral head is then an
explicit proposal base for independent proper head fitting. The new
coordinate can be transported through actual operations (copy
first compatible old input, zero when absent), or *not transported*
through other producers (explicit reset control). Even the latter
may persist inside a live block until its next producer: it is a
matched transport control, not a memoryless model.

Only neutral proper head materialization is sent to the exact
packed source head fitter; actual color trajectory replay is the
authority, not the original residual pair. No labels/source IDs
in the checkpoint. Finite proposal, no global birth exclusion.
"""
from dataclasses import dataclass
from latent_content_terms import code_birth
from latent_stack_language import Tickets
from latent_axis_lift import lift,Clone
from latent_free_terms import head_model
from joint_latent_parse import Refused


@dataclass(frozen=True)
class Birth:
    model:object
    cp:bytes
    op:int
    type:int
    key:tuple
    transport:bool
    witness:tuple
    # Actual exact neutral projection, not a paid source receipt.
    lift_stats:object


def linked_births(D,M,offer,records,*,transport=(False,True)):
    """Actual complete source DAG and an offer from residual_offers.
    Both witnessed key orientations offered when physically distinct.
    Owner chooses remaining actual resource/physical tariff cap;
    refused neutral clone/axis expansion leaves unfinished domain,
    never evidence against any alternative.
    """
    if not D.valid or not D.sealed or type(records)is not int or records<1:raise ValueError('actual complete source and finite linked edit geometry')
    T=tuple(transport)
    if len(set(T))!=len(T)or any(type(v)is not bool for v in T):raise ValueError('actual transport controls')
    P,new=code_birth(M,offer);r=P.D[offer.op];a,b=offer.witnesses;W=[]
    for j in (a,b):
        t=D.terms[j]
        if t.op!=offer.op:raise ValueError('actual source-linked physical constructor')
        def label(i):
            if not i:return 0
            p=D.public[i];return P.code.value(p.features,p.y,D.L)+1
        W.append(tuple(label(t.content[i])for i in r.args))
    if W[0]==W[1]:return
    seen=set()
    for key in dict.fromkeys(W):
        # Actual cloned physical function (including all existing
        # rows and typed effects) is neutral for every code tuple.
        Q,i=P.clone(offer.op,r.args,key,D.L,require_neutral=True);t=Q.ops[i].output
        for move in T:
            if move:C=((i,Clone.constant(1)),)
            else:C=tuple((j,Clone.constant(int(j==i)))for j,o in enumerate(Q.ops)if o.output==t)
            Z,stats=lift(Q,t,2,Tickets(((0,1),)),D.L,records,clones=C)
            Z=head_model(Z,{})
            cp=Z.wire()
            if cp in seen:continue
            seen.add(cp);yield Birth(Z,cp,i,t,key,move,(a,b),stats)
