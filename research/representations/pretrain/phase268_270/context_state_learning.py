"""Learn internal contextual representation separately from final key.

A sequence of linked typed state refinements is NOT forced to be the
actual equality gate at every intermediate state. Aggregate complete
actual donor counts by learned state vector; all possible final class
readouts have a certified source upper in this quotient. Then derive
proper raw query/answer class proposals on these state cells and compile
a compact shared output decision operation. Unused internal DAG nodes
are removed by the actual portable constructor. This is joint state,
operation and readout learning, not a full source-color lookup.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from types import MappingProxyType
from latent_join_keys import Panel as BasePanel,Frame,vadd
from latent_rule_provenance import Arena
from context_key_acquire import BankOffer,color_id
from context_key_birth import Chart,neutral
from context_key_demand import evidence,source_maps
from context_key_pilot import shared_mixture_upper
from partial_key_fractional_bound import panel_joint_uppers
from linear_key_operation import _pack
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


class StatePanel(BasePanel):
    """Exact all-use quotient by ACTUAL learned finite state values.
    Distinct raw witness counts add; no dedup across different raw
    variables. State cells use actual portable packed key components,
    not source node IDs. Class-map readout remains free for fitting.
    """
    def __init__(self,P,C):
        if C.P is not P or not P.sealed:raise ValueError('actual same immutable contextual state chart')
        super().__init__(P.P,P.L,P.W,P.bits,P.source_token,P.old_token)
        self.original=P;self.chart=C;self.color=P.color;self.graph=P.graph;self.blocks={};self.members={}
        try:
            for g,w in P.post:
                v=C.key(g,color_id(w));k=g,_pack(v,C.q)
                if k in self.blocks and self.blocks[k]!=v:raise AssertionError('actual fixed-width packed state injectivity')
                if k not in self.blocks:self.A.add(2+len(k[1])+len(v));self.blocks[k]=v
                self.A.add(3);self.members[g,w]=k
            for i,f in enumerate(P.frames):
                R=[]
                for T in f.roles:
                    D={}
                    for c,v in T.items():
                        k=self.members[c];self.W.charge(f.k,kind='actual learned-state sufficient count quotient')
                        if k not in D:self.A.add(f.k+2);D[k]=(0,)*f.k
                        D[k]=vadd(D[k],v)
                    j=len(R)
                    for k,v in D.items():self.A.add(3);self.post[k].append((i,j,v))
                    R.append(MappingProxyType(D))
                self.A.add(5+len(R));self.frames.append(Frame(f.token,f.old,f.current,tuple(R),f.k,f.count))
            self.seal(len(P.frames))
        except BaseException:self.close();raise
    def close(self):
        self.blocks.clear();self.members.clear();super().close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def lift(self,D):
        H=dict(D)
        if not set(H)<=set(self.blocks)or any(type(v)is not int or v<0 for v in H.values()):raise ValueError('actual source state readout label map')
        R=defaultdict(dict)
        for (g,w),k in self.members.items():R[g][color_id(w)]=H.get(k,0)
        return {g:dict(T)for g,T in R.items()}
    def upper(self,By,*,fee_floor=0,required=0,seconds=None):
        """All class counts/readouts of CURRENT learned state, shared
        gate, perfect new conditional answers; actual original fallback.
        This may exclude a final readout on this representation, not a
        future additional internal-refinement operation.
        """
        R=panel_joint_uppers(self,By,fallback='original',owner_certified=True)
        return shared_mixture_upper(((n,(F(1),u))for n,u,m,h in R),self.bits,self.W,self.L,fee_floor=fee_floor,required=required,seconds=seconds,expected_frames=len(self.frames),complete=True)


def readout(Q,D,*,layout='tree'):
    """Actual portable finite output function of learned state vector.
    Common class digit gauge across all groups. Tree or sparse actual
    state tests are equivalent on observed state support; off-source
    defaults explicit. Builder.finish drops unused internal operations.
    """
    if layout not in ('tree','table'):raise ValueError('actual output operation layout')
    C=Q.chart;B,O=C.builder();L=Q.L;W=Q.W;q=C.q;Y=dict(D);M=Q.lift(Y);K=defaultdict(dict)
    for c,v in Q.blocks.items():K[c[0]][v]=Y.get(c,0)
    max_label=max(Y.values(),default=0);width=1
    while max_label>=q**width:width+=1
    R={g:tuple(O[j]for j in I)for g,I in C.groups.items()};F0={};refs={}
    def eqvec(g,v):
        k=R[g],v
        if k not in F0:F0[k]=B.product(tuple(B.equal(r,z)for r,z in zip(R[g],v)))
        return F0[k]
    def digit(y,j):return y//q**j%q
    def table(g,T,j):
        A=Counter(digit(y,j)for y in T.values());d=max(A,key=lambda x:(A[x],-x));P=[]
        for v,y in T.items():
            a=digit(y,j)
            if a!=d:P.append((eqvec(g,v),a-d))
        return B.affine(tuple(P),bias=d)
    def tree(g,T,j,coords):
        X={digit(y,j)for y in T.values()}
        if len(X)==1:return B.constant(next(iter(X)))
        best=None;J=None
        for k in coords:
            D=defaultdict(dict)
            for v,y in T.items():D[v[k]][v]=y
            W.charge(len(T),kind='actual learned-state output decision proposal')
            if len(D)==1:continue
            # Exact number of still-conflicting source state pairs,
            # not guessed label loss or hidden semantic supervision.
            c=0
            for A in D.values():
                Z=Counter(digit(y,j)for y in A.values());n=len(A);c+=n*n-sum(v*v for v in Z.values())
            key=c,len(D),k
            if best is None or key<best:best=key;J=k,D
        if J is None:raise AssertionError('distinct actual state tuples must separate remaining desired output labels')
        k,D=J;C0={v:tree(g,A,j,tuple(h for h in coords if h!=k))for v,A in D.items()};H=Counter(C0.values());d=max(H,key=lambda r:(H[r],-r));A=[(d,1)]
        for v,r in sorted(C0.items()):
            if r!=d:A.append((B.product((B.equal(R[g][k],v),B.affine(((r,1),(d,-1))))),1))
        return B.affine(tuple(A))
    for g in C.groups:
        T=K[g]
        if not T:refs[g]=(B.constant(0),)*width;continue
        refs[g]=tuple(table(g,T,j)if layout=='table'else tree(g,T,j,tuple(range(len(R[g]))))for j in range(width))
    O0=[];I={};groups=[]
    for g,T in sorted(refs.items()):
        A=[]
        for r in T:
            if r not in I:I[r]=len(O0);O0.append(r)
            A.append(I[r])
        groups.append((g,tuple(A)))
    Z=B.finish(tuple(O0));return BankOffer(Z,tuple(groups),MappingProxyType({g:MappingProxyType(T)for g,T in M.items()}),(),dict(kind='learned internal-state class readout',layout=layout,state_blocks=len(Q.blocks),wire_bytes=len(Z.wire()),key_digits=width))


def class_offers(Q,answers,Y,By,rate,*,refine=True,price=None):
    """Whole-source raw likelihood directions on the CURRENT learned
    state quotient, not arbitrary full source-color truth table. Two
    actual portable decision representations repriced; retain shorter
    for the same source partition/common physical class digit gauge.
    """
    from contextual_join_recipe import Keys
    cost=(lambda x:len(Keys(x.program,x.groups).wire()))if price is None else price
    E=evidence(Q,answers,Y,By,rate)
    for D,kind in source_maps(Q,E,len(answers),rate,refine=refine):
        A=readout(Q,D,layout='tree');B=readout(Q,D,layout='table');Z=min((A,B),key=lambda x:(cost(x),x.program.wire(),x.groups));yield BankOffer(Z.program,Z.groups,Z.labels,Z.features,dict(Z.stats,source_direction=kind))


def disagreement(O,desired,weights=None):
    """Actual source residual pair mass within each learned-state
    block. Zero iff desired readout is a function of each physical
    group's current state. Weight is explicit actual source exposure or
    residual priority, not an invented likelihood claim.
    """
    D=defaultdict(lambda:defaultdict(F));W={}if weights is None else weights
    for g,T in desired.items():
        for c,y in T.items():
            w=F(1)if weights is None else F(W.get((g,c),0))
            if w<0:raise ValueError('actual nonnegative source residual weight')
            D[g,O.labels[g][c]][y]+=w
    return sum((sum(T.values())**2-sum(v*v for v in T.values()))/2 for T in D.values())


def progressive(P,Builder,desired,*,weights=None,physical=None,initial=None):
    """One linked state-refinement chain chosen by WHOLE observed
    source desired conflict reduction per ACTUAL added program byte.
    If no immediate desired reduction, use strict actual internal state
    refinement progress. Each step reuses learned operations so normal
    full-source readout optimization and bound can be done at a useful
    linked degree. Finite source partition progression; no arbitrary
    depth, no all-operation search completeness. Physical cap here is
    a proposal budget on actual Program.wire (not enclosing CP proof).
    """
    O=neutral(P,Builder)if initial is None else initial;D={g:dict(T)for g,T in desired.items()};prev=disagreement(O,D,weights);depth=0;seen=set()
    while True:
        key=O.program.wire(),O.groups
        if key in seen:raise AssertionError('strict internal state refinement repeated actual program')
        seen.add(key);yield O,dict(depth=depth,residual=prev,wire_bytes=len(key[0]),state_classes=len(set(v for T in O.labels.values()for v in T.values())))
        with_chart=Chart(P,O,Builder);B=None;best=None;old=len(O.program.wire())
        try:
            _,pairs=with_chart.conflicts(D)
            if not pairs:return
            old_global=len(set(with_chart.values.values()))
            for V in with_chart.birth(D,conditional=False,refine_only=True):
                n=len(V.program.wire())
                if physical is not None and n>physical:continue
                after=disagreement(V,D,weights);g=prev-after
                # Adding a learned state argument retains old state
                # coordinates, so desired conflicts cannot increase.
                if g<0:raise AssertionError('actual state refinement must retain old source information')
                # Strict desired progress preferred by actual code;
                # otherwise permit a true latent intermediate step.
                # Actual program byte growth can be zero/negative under
                # DAG compaction; positive denominator >=one byte is
                # only a proposal tariff normalization.
                classes=sum(len(set(T.values()))for T in V.labels.values());oldclasses=sum(len(set(T.values()))for T in O.labels.values());delta=classes-oldclasses;latent=V.stats.get('global_states',old_global)-old_global
                if delta<=0 and latent<=0:continue
                score=(g>0,g/max(1,n-old),F(delta+max(0,latent),max(1,n-old)),-n)
                if best is None or score>best:best=score;B=V
        finally:with_chart.close()
        if B is None:return
        O=B;prev=disagreement(O,D,weights);depth+=1
