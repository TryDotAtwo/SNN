"""Complete SYN1 syntax + TYP1 interface checkpoint and finite
conditional native output sampler with selected recipe state. No
dependency on an annotated frame or gold output during generation.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from phase75_sync_grammar import Model,Rule,field,readfield,captures,ends,ns_wire,ResourceLimit
from phase75_sync_inside import Inside
from typed_interface_bank import Shape,Bank,Nat
from typed_interface_forest import TypedInside
from latent_capture_factor import uv,cap,Refused
from latent_symbolic_factor import Decode
def choose(V,randbelow):
    V=tuple((v,p)for v,p in V if p>0);Z=sum(p for v,p in V)
    if not Z:raise ValueError("no positive sampling weight")
    q=randbelow(Z)
    if type(q)!=int or not 0<=q<Z:raise ValueError("entropy provider")
    for v,p in V:
        if q<p:return v
        q-=p
    raise RuntimeError("positive choice partition")
@dataclass(frozen=True)
class Plan:
    """Selected recipe DAG, parent-first, one node per child draw.
    Repeated output variable expands the SAME selected recipe. Full
    raw materialized prefix/output not carried as state."""
    rules:tuple
    nodes:tuple
    def __post_init__(self):
        if not self.nodes:raise ValueError("empty sampled plan")
        hit=[0]*len(self.nodes)
        for j,(r,C)in enumerate(self.nodes):
            if not 0<=r<len(self.rules)or len(C)!=self.rules[r].arity or any(type(i)!=int or not j<i<len(self.nodes)for i in C):raise ValueError("plan topology/arity")
            for i in C:hit[i]+=1
        if hit[0]or any(n!=1 for n in hit[1:]):raise ValueError("one sampled node per child")
    def length(self):
        Z=[0]*len(self.nodes)
        for j in range(len(Z)-1,-1,-1):
            r,C=self.nodes[j];Z[j]=sum(len(v)if isinstance(v,bytes)else Z[C[v]]for v in self.rules[r].Y)
        return Z[0]
    def wire(self):
        return b'SPY1'+uv(len(self.nodes))+b''.join(uv(r)+b''.join(uv(i)for i in C)for r,C in self.nodes)
    @classmethod
    def read(cls,w,rules):
        if w[:4]!=b'SPY1':raise ValueError("plan wire")
        D=Decode(w,4);V=[]
        for _ in range(D.count()):
            r=D.u();V.append((r,tuple(D.u()for _ in range(rules[r].arity))))
        R=cls(tuple(rules),tuple(V))
        if D.i!=len(w)or R.wire()!=w:raise ValueError("canonical selected plan")
        return R
    def chunks(self):
        todo=[0]
        while todo:
            z=todo.pop()
            if isinstance(z,bytes):yield z
            else:
                r,C=self.nodes[z];todo.extend(v if isinstance(v,bytes)else C[v]for v in reversed(self.rules[r].Y))
    def materialize(self,max_bytes=None):
        cap(max_bytes);L=self.length()
        if max_bytes is not None and L>max_bytes:raise Refused("selected output byte cap; retain sampled plan")
        return b''.join(self.chunks())
def sample(I,x,randbelow,max_plan_nodes=None):
    """Numeric Nat bank with fixed positive potentials. Compile all
    source inside before entropy. Resource cap admission uses proven
    2|x|−1 invocation bound; no conditional rejection on output size.
    Caller supplied exact integer RNG; no wall/entropy bound implied."""
    cap(max_plan_nodes);B=I.B;sh=B.shape;P=I.P
    if B.S is not Nat or not x:raise ValueError("integer source plan")
    Z=I.total(x)
    if not I.partition(x):return None,dict(unavailable=True)
    H=2*len(x)-1
    if max_plan_nodes is not None and H>max_plan_nodes:raise Refused("source plan forecast before entropy")
    # All source inside and rule-specific backward list values needed
    # by any admissible derivation are gathered before first entropy.
    K={};todo=[x];seen=set();entries=0
    while todo:
        q=todo.pop()
        if q in seen:continue
        seen.add(q);V=[]
        for r,C in P.node(q).derivations:
            U=tuple(I.total(c)for c in C);h=[None]*(len(C)+1);h[-1]=B.R[1]
            for j in range(len(C)-1,-1,-1):
                v=U[j];h[j]=tuple(sum(w*v[u]*h[j+1][p]for u,p,w in row)for row in B.trans)
            R=tuple(sum(w*h[0][p]for p,w in row)for row in B.start[r]);entries+=len(h)*sh.d+len(U)*sh.k+sh.k
            V.append((r,C,U,tuple(h),R));todo.extend(C)
        K[q]=tuple(V)
    root=choose(((i,p*Z[i])for i,p in enumerate(B.R[0])),randbelow);nodes=[];todo=[(x,root,-1,0)];draws=1
    while todo:
        q,t,parent,slot=todo.pop()
        r,C,U,h,R=choose(((v,v[-1][t])for v in K[q]),randbelow);draws+=1
        p=choose(((j,w*h[0][j])for j,w in B.start[r][t]),randbelow);draws+=1
        children=[]
        for j,v in enumerate(U):
            u,p=choose((((u,k),w*v[u]*h[j+1][k])for u,k,w in B.trans[p]),randbelow);draws+=1
            children.append((C[j],u))
        n=len(nodes);nodes.append((r,[-1]*len(C)))
        if parent>=0:nodes[parent][1][slot]=n
        todo.extend((c,u,n,j)for j,(c,u)in reversed(tuple(enumerate(children))))
    if len(nodes)>H:raise RuntimeError("source plan size certificate")
    R=Plan(tuple(P.rules),tuple((j,tuple(C))for j,C in nodes))
    return R,dict(unavailable=False,sampled_nodes=len(nodes),invocation_upper=H,backward_table_records=entries,raw_source_keys=len(K),integer_draws=draws,plan_wire_bytes=len(R.wire()),output_bytes=R.length())
@dataclass(frozen=True)
class TypedModel:
    grammar:Model
    shape:Shape
    rows:tuple
    def wire(self):
        if self.grammar.marker!=b'\n' or any(b'\n'in v for r in self.grammar.decoded for v in r.Y if isinstance(v,bytes))or tuple(r.arity for r in self.grammar.decoded)!=self.shape.arity:raise ValueError("typed source grammar ABI")
        return b'STY1'+field(self.grammar.wire())+self.shape.wire(self.rows)
    @classmethod
    def read(cls,w):
        if w[:4]!=b'STY1':raise ValueError("typed synchronous checkpoint")
        g,p=readfield(w,4);G=Model.read(g);S,R=Shape.read(w[p:]);M=cls(G,S,R)
        if M.wire()!=w:raise ValueError("canonical full model")
        return M
    @property
    def base(self):return self.grammar.base
    @property
    def gate(self):return self.grammar.gate
    def inside(self,memory,seconds,**caps):
        P=Inside(self.grammar.decoded,(1,)*len(self.shape.arity),memory,seconds)
        return TypedInside(P,Bank(self.shape,Nat,self.rows),**caps)
    def table(self,raw,memory,seconds,*,return_inside=False,**caps):
        """Same native launch table contract as SYN2; input capture
        learned causal marker and stopped output closing suffix.
        Unresolved rows are reported, never silently scored as zero."""
        I=self.inside(memory,seconds,**caps);A=[];unresolved=positive=0;qmass=F(0)
        for i,c in captures(raw,ends(raw,self.grammar.marker),1,0,1):
            if i>=len(raw)or not c[0]:continue
            x=c[0]
            try:
                Z=I.partition(x)
                if not Z:continue
                j=raw.find(b'\n',i)
                if j<0:v=I.joint(x,raw[i:],True);k=(len(raw)-i,1)
                elif j+1==len(raw):v=I.joint(x,raw[i:j]);k=(len(raw)-i,1)
                elif raw[j+1]==10:v=I.joint(x,raw[i:j]);k=(j+2-i,0)
                else:v=0;k=None
                if not 0<=v<=Z:raise RuntimeError("typed event partition")
                T=Counter()
                if v:T[k]=F(v,Z);positive+=1;qmass+=F(v,Z)
                A.append((i,T))
            except (ResourceLimit,Refused,RecursionError):unresolved+=1
        stats=dict(active=len(A),matched=positive,positive=positive,matched_mass=float(qmass),matched_mass_num=qmass.numerator,matched_mass_den=qmass.denominator,unresolved=unresolved,**I.report(),**I.P.stats())
        return (ns_wire(A),stats,I)if return_inside else(ns_wire(A),stats)
