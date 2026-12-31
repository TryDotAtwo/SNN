"""Exact coherent shared row edits on the neutral positive edge
interface. Actual additive fixed row-map SEH1 code. No corpus."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from phase75_sync_inside import WeightedModel,Inside
from phase75_sync_grammar import field,readfield
from latent_capture_factor import uv,cap
from latent_symbolic_factor import Decode
from latent_symbolic_decision import Arena,lift_positive
from latent_symbolic_mdl import likelihood,maximize,ScoreCompare
from pretrain_native_resource_circuit_20261231 import Circuit
from typed_interface_forest import observations,event_dd,eventmass,TypedInside
from edge_interface_kernel import qrow,readqrow,q,EdgeBank,Factorization
from edge_interface_deploy import EdgeModel
@dataclass(frozen=True)
class TiedShape:
    M:WeightedModel
    k:int
    mapping:tuple # all slot rows then rule rows ; fixed group IDs
    groups:int
    def __post_init__(self):
        m=tuple(self.mapping);arity=tuple(r.arity for r in self.M.grammar.decoded)
        if type(self.k)!=int or self.k<0 or type(self.groups)!=int or self.groups<1 or len(m)!=sum(arity)+len(arity)or set(m)!=set(range(self.groups)):raise ValueError("fixed shared row map")
        object.__setattr__(self,'mapping',m)
    @property
    def arity(self):return tuple(r.arity for r in self.M.grammar.decoded)
    def frame(self):
        # Map length is structural. Fixed-width packed, or ULEB, both
        # actual shortest offered form independent of row values.
        b=bytearray(b'SEH1'+field(self.M.wire())+uv(self.k)+uv(self.groups));n=(self.groups-1).bit_length();z=0
        for j in reversed(self.mapping):z=(z<<n)|j
        a=b'\0'+b''.join(map(uv,self.mapping));c=b'\1'+z.to_bytes((n*len(self.mapping)+7)//8,'little')
        return bytes(b)+min((a,c),key=lambda w:(len(w),w))
    def wire(self,R):
        R=tuple(tuple(map(q,v))for v in R)
        if len(R)!=self.groups or any(len(v)!=self.k for v in R):raise ValueError("shared row bank")
        return self.frame()+b''.join(map(qrow,R))
    @classmethod
    def from_model(cls,E):
        L=E.net.A+E.net.B;D={};V=[]
        for r in L:V.append(D.setdefault(r,len(D)))
        S=cls(E.M,E.net.k,tuple(V),len(D));R=tuple(D)
        return S,R
    @classmethod
    def read(cls,w):
        if w[:4]!=b'SEH1':raise ValueError("shared edge row model")
        z,p=readfield(w,4);M=WeightedModel.read(z);arity=tuple(r.arity for r in M.grammar.decoded);n=sum(arity)+len(arity);D=Decode(w,p);k,g=D.u(),D.count();tag=D.byte()
        if tag==0:m=tuple(D.u()for _ in range(n))
        elif tag==1:
            a=(g-1).bit_length();z=0
            for j in range((n*a+7)//8):z|=D.byte()<<(8*j)
            if z>>(n*a):raise ValueError("map padding")
            m=tuple((z>>(j*a))&((1<<a)-1)for j in range(n))
        else:raise ValueError("map coding")
        S=cls(M,k,m,g);R=tuple(readqrow(D,k)for _ in range(g))
        if D.i!=len(w)or S.wire(R)!=w:raise ValueError("canonical shared row model")
        return S,R
    def factor(self,R):
        v=tuple(R[j]for j in self.mapping);m=sum(self.arity)
        return EdgeModel(self.M,Factorization(v[:m],v[m:],self.k,"fixed_row_map"))
@dataclass(frozen=True)
class SharedEdgeModel:
    """Actual fixed group-map deployable model. Current neutral law,
    future coherent row edits have this explicit shared structure."""
    S:TiedShape
    rows:tuple
    def __post_init__(self):
        R=tuple(tuple(map(q,v))for v in self.rows)
        self.S.wire(R);object.__setattr__(self,'rows',R)
    @property
    def M(self):return self.S.M
    @property
    def arity(self):return self.S.arity
    @property
    def base(self):return self.M.base
    @property
    def gate(self):return self.M.gate
    @classmethod
    def from_model(cls,E):
        S,R=TiedShape.from_model(E);return cls(S,R)
    def wire(self):return self.S.wire(self.rows)
    @classmethod
    def read(cls,w):
        S,R=TiedShape.read(w);return cls(S,R)
    def factor(self):return self.S.factor(self.rows)
    def inside(self,memory,seconds,**caps):return self.factor().inside(memory,seconds,**caps)
    def table(self,raw,memory,seconds,**caps):return self.factor().table(raw,memory,seconds,**caps)
class EdgeLearn:
    def __init__(self,P,S,options,obs,*,max_circuit=None,max_mul=None,max_cache=None,max_queries=None,max_terms=None):
        self.S=S;self.O=tuple(obs);self.C=Circuit(max_circuit);self.D=tuple(tuple(tuple(map(q,r))for r in v)for v in options)
        if len(self.D)!=S.groups or any(not v or any(len(r)!=S.k for r in v)for v in self.D):raise ValueError("coherent row options")
        if tuple(P.weights)!=tuple(S.M.weights)or tuple(P.rules)!=tuple(S.M.grammar.decoded):raise ValueError("same source rule ABI")
        V=[]
        for g,R in enumerate(self.D):
            v=[]
            for j in range(S.k):
                a=tuple(r[j]for r in R);v.append(self.C.const(a[0])if all(x==a[0]for x in a)else self.C.var((g,j)))
            V.append(tuple(v))
        v=tuple(V[g]for g in S.mapping);m=sum(S.arity)
        B=EdgeBank(S.arity,S.k,v[:m],v[m:],tuple(self.C.const(x)for x in S.M.weights),self.C,max_mul,max_cache)
        self.roots,self.compiled=observations(P,B,self.O,max_queries=max_queries,max_terms=max_terms)
        self.fees=tuple(tuple(len(qrow(v))for v in R)for R in self.D)
    def rows(self,d):
        if len(d)!=len(self.D)or any(type(j)!=int or not 0<=j<len(v)for j,v in zip(d,self.D)):raise ValueError("edge row choice")
        return tuple(v[j]for v,j in zip(self.D,d))
    def valuation(self,d):
        R=self.rows(d);return self.C.values({k:R[k[0]][k[1]]for k in self.C.vars})
    def mass(self,V):
        out=F(1)
        for (z,j),o in zip(self.roots,self.O):out*=eventmass(V[z],V[j],o)**o.n
        return out
    def select(self,*,max_nodes=None,max_apply=None,max_dp_nodes=None,compare=None):
        A=Arena(tuple(map(len,self.D)),max_nodes,max_apply);roots={k:A.leaf(k[0],tuple(v[k[1]]for v in self.D[k[0]]))for k in self.C.vars}
        V=lift_positive(self.C,A,roots);L=likelihood(A,((event_dd(A,V[z],V[j],o),o.n)for (z,j),o in zip(self.roots,self.O)))
        R=maximize(A,L,self.fees,len(self.S.frame()),compare=compare,max_dp_nodes=max_dp_nodes);d=R['assignment'];w=self.S.wire(self.rows(d));v,s=self.valuation(d)
        if len(w)!=R['fee_bytes']or self.mass(v)!=R['mass']:raise RuntimeError("exact actual shared edge decision")
        return R,w,dict(circuit=self.C.report(),compile=self.compiled,arena=A.report(),evaluation=s)
    def direct(self,max_models=None,compare=None):
        from itertools import product
        from math import prod
        cap(max_models);C=ScoreCompare()if compare is None else compare;n=prod(map(len,self.D))
        if max_models is not None and n>max_models:
            from latent_capture_factor import Refused
            raise Refused("edge row complete menu cap")
        best=None
        for d in product(*(range(len(v))for v in self.D)):
            v,_=self.valuation(d);p=self.mass(v);w=self.S.wire(self.rows(d))
            c=1 if best is None else C.cmp(p,len(w),best[0],len(best[2]))
            if c>0 or c==0 and(len(w),d)<(len(best[2]),best[1]):best=(p,d,w)
        return best
