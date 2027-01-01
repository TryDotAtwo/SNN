"""Same actual PBI/RLI target packet for strongest JML/ECB/ECF old law.

Causal fixed dispatch reads only current pre-event public state. If a
past evidence tag is unresolved by the directed RLI interval, keep all
possible successor states and hull target probabilities; no guessed
tag or midpoint. Boundary ECB1 has singleton state exactly.
"""
from fractions import Fraction as F
from struct import unpack_from
from raw_graph_language import base_jml
from phase194_joint_local import read_jml
from jmr_online import PPMConfig
from jml_field_mass import pair


def masses(fields,old,pbi,rli,*,owner_certified=False,stats=None,L=None):
    if owner_certified is not True:raise ValueError("actual same old/source/ledger authentication")
    fields=tuple(fields);N=sum(len(a)+len(b)for a,b in fields);E=N+2*len(fields)
    if bytes(pbi[:4])!=b"PBI1"or bytes(rli[:4])!=b"RLI1"or len(pbi)!=12+32*N or len(rli)!=12+32*E or unpack_from("<Q",pbi,4)[0]!=N or unpack_from("<Q",rli,4)[0]!=E:
        raise ValueError("actual complete positive target packets")
    jml=base_jml(old);p,g,A=read_jml(jml);C=PPMConfig.read(p);base=F(*g)
    X=None;states=()
    if old!=jml:
        from causal_evidence_training import FixedModel,threshold
        X=FixedModel.read(old);states=(X.machine.initial,);cuts=threshold(X.machine.k)if X.machine.uses_tag else None
    u=v=12
    for i,ab in enumerate(fields):
        for j,w in enumerate(ab):
            n=len(w);a,b=C.length[j];P=[]
            for k in range(n+1):
                rlo,rhi=pair(rli,v);v+=32
                rates=(base,)if X is None else tuple({X.rates[X.assignment[X.machine.context(s,j)]]for s in states})
                if L is not None:L.charge(1+len(rates)+int(k<n))
                lo=min(1-x+x*rlo for x in rates);hi=max(1-x+x*rhi for x in rates)
                if k==n:lo*=F(a,a+b);hi*=F(a,a+b)
                else:
                    plo,phi=pair(pbi,u);u+=32;lo*=F(b,a+b)/phi;hi*=F(b,a+b)/plo
                if not 0<lo<=hi:raise ArithmeticError("actual positive stopped target probability")
                P.append((lo,min(F(1),hi)))
                if X is not None:
                    if cuts is None:T=(1,)
                    else:
                        l,h=cuts;T=tuple(t for t,ok in ((0,rlo<l),(1,rhi>=l and rlo<=h),(2,rhi>h))if ok)
                    if L is not None:L.charge(len(states)*len(T))
                    states=tuple(sorted({X.machine.advance(s,t,k==n)for s in states for t in T}))
                    if not states:raise ArithmeticError("actual causal old state support")
                    if stats is not None:
                        stats["ambiguous_old_states"]=stats.get("ambiguous_old_states",0)+int(len(states)>1)
                        stats["peak_old_states"]=max(stats.get("peak_old_states",0),len(states))
            yield i,j,tuple(P)
    if u!=len(pbi)or v!=len(rli):raise ArithmeticError("actual complete source chronology")

