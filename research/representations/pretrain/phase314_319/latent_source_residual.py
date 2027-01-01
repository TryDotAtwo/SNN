"""Source-only partial deterministic predictive quotient and demand chart.

For a fixed actual causal expression DAG, residualize *all tied*
unknown cells (including a new code/router function) as shared typed
symbols. Equal residuals evaluate equally for every admitted total
completion, by the topological induction. Free proper categorical
heads on residual classes therefore relax every possible deployed
completion, even when many later uses of a single edit change.
This does not cover a changed public schedule/arity unless the actual
source DAG explicitly includes that regime. Unknown output geometry
is not presumed independent, and no code/labels from the raw source
are serialized here.

Reference gradient demand is a proposal-only aid. For one actual term
group at current proper row p, mixing toward literal y has derivative
D=sum grad_y - n. With C=sum (grad_y-1)^2, and 0<=t<=1/2, its
natural-log gain is >= t D-2t² C. Directed Dlo, Chi yield a robust
finite directional lower for a *hypothetical isolated term*.
An opposed term in the same current state provides a contrast to
route into an actual all-use structural edit. This is not a deployed
point or evidence that the proposed linked edit improves.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import floor
from array import array
from collections import defaultdict
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from sparse_relative_heads_native import grid
from predictive_state_operations import ln2_ticks


@dataclass(frozen=True)
class Cell:
    # Exactly one of known value, actual physical unresolved slot.
    value:object=None
    slot:object=None
    def __post_init__(self):
        if (self.value is None)==(self.slot is None):raise ValueError('actual known or tied unresolved physical cell')


@dataclass(frozen=True)
class Node:
    type:object
    # tag 0 fixed constant, 1 shared unresolved physical cell,
    # 2 deterministic function of actual typed residual arguments
    tag:int
    key:object
    args:tuple=()


class Partial:
    """A semantic congruence, not a predictor, over declared complete
    actual source AST. Caller provides actual known constants/fixed
    cells or *same physical slot* across all uses. Owner must certify
    total candidate interpretation of each opaque operation.
    """
    def __init__(self,L,W,source_token,old_token):
        if source_token is None or old_token is None:raise ValueError('actual source/old binding')
        self.L=L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.A=Arena(L);self.nodes=[];self.index={};self.tables={};self.valid=True
    def close(self):self.valid=False;self.nodes.clear();self.index.clear();self.tables.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def _node(self,z):
        if not self.valid:raise ValueError('actual retained residual arena')
        j=self.index.get(z)
        if j is None:
            self.A.add(4+len(z.args));j=len(self.nodes)
            if j>=1<<32:raise Refused('actual residual color index width')
            self.nodes.append(z);self.index[z]=j
        return j
    def cell(self,t,c):
        return self._node(Node(t,0,c.value))if c.slot is None else self._node(Node(t,1,c.slot))
    def constant(self,t,x):return self.cell(t,Cell(value=x))
    def call(self,t,op,args,resolve=None):
        args=tuple(args)
        if any(type(i)is not int or not 0<=i<len(self.nodes)for i in args):raise ValueError('actual causal topological residual arguments')
        self.W.charge(1+len(args),kind='actual tied partial deterministic residual')
        if resolve is not None:
            # Actual owner-proved cofactor: may return known/tied Cell,
            # or an already computed *semantic* residual ID (copy).
            p=resolve(tuple(self.nodes[j]for j in args))
            if isinstance(p,Cell):return self.cell(t,p)
            if type(p)is int:
                if not 0<=p<len(args)or self.nodes[args[p]].type!=t:raise ValueError('actual typed semantic projection')
                return args[p]
            if p is not None:raise ValueError('actual partial operation cofactor')
        return self._node(Node(t,2,op,args))
    def source_bound(self,P,packet,events,*,fee_floor=0,required=0,owner_certified=False):
        """events are actual pre-emission residual node IDs in complete
        same source order, not candidate-selected target groups.
        The same fixed physical operation-cell semantics must be valid
        for ALL completions under consideration; owner certifies this.
        """
        if not self.valid or owner_certified is not True or packet.P is not P or P.source_token!=self.source_token or P.old_token!=self.old_token:raise ValueError('actual complete residual/source/old binding')
        H=Arena(self.L);H.add(P.N)
        try:
            A=array('I')
            if A.itemsize!=4:raise Refused('actual uint32 residual color packet')
            import sys
            if sys.byteorder!='little':raise Refused('actual packed color endian')
            for i in events:
                if len(A)>=P.N or type(i)is not int or not 0<=i<len(self.nodes):raise ValueError('actual complete residual emission sequence')
                self.W.charge(1,kind='actual residual emission color');A.append(i)
            if len(A)!=P.N:raise ValueError('actual complete residual emission count')
            H.add(P.N);return packet.upper(A.tobytes(),fee_floor=fee_floor,required=required,owner_certified=True)
        finally:H.close()


class Table:
    """Partial shared deterministic table. Any unknown input dispatch
    remains an actual tied opaque call (NOT independently sampled).
    Explicit same default/row cells collapse even with symbolic inputs.
    No requirement to enumerate domain/arity Cartesian products.
    """
    def __init__(self,op,input_types,output_type,default,rows=(),projection=None):
        rows=tuple(rows);self.op=op;self.inputs=tuple(input_types);self.type=output_type;self.default=default;self.rows=dict(rows);self.projection=projection
        if not isinstance(default,Cell)or len(self.rows)!=len(rows)or any(len(x)!=len(self.inputs)or not isinstance(c,Cell)for x,c in self.rows.items()):raise ValueError('actual finite partial operation table')
        if projection is not None and (type(projection)is not int or not 0<=projection<len(self.inputs)or self.inputs[projection]!=self.type or self.rows):raise ValueError('actual typed native coordinate projection')
        self.same=not self.rows or all(x==self.default for x in self.rows.values())
        from types import MappingProxyType
        self.rows=MappingProxyType(self.rows)
    def apply(self,P,args):
        args=tuple(args)
        B=(self.inputs,self.type,self.default,self.rows,self.projection)
        if self.op in P.tables:
            if P.tables[self.op]!=B:raise ValueError('actual tied physical operation table changed inside one residual chart')
        else:P.A.add(4+sum(1+len(x)for x in self.rows));P.tables[self.op]=B
        if any(type(j)is not int or not 0<=j<len(P.nodes)for j in args)or tuple(P.nodes[j].type for j in args)!=self.inputs:raise ValueError('actual partial typed input signature')
        def resolve(A):
            if self.projection is not None:return self.projection
            if self.same:return self.default
            if all(x.tag==0 for x in A):return self.rows.get(tuple(x.key for x in A),self.default)
        # op identity is caller's physical tied operation, not row
        # value or a temporary sampled state ID.
        return P.call(self.type,self.op,args,resolve)


@dataclass(frozen=True)
class Demand:
    priority:int
    term:int
    opponent:int
    literal:int
    state:int
    positive_derivative:int
    negative_derivative:int
    isolated_lower:int


def demand_chart(packet,term_ids,reference_colors,*,scope=None,representative=None,owner_certified=False):
    """Actual source residual contrasts at current fitted rows.
    term_ids/reference_colors are complete aligned uint32 little
    source trajectories. Equal term must have equal current state;
    this is checked rather than inferred from an opaque hash. Optional
    actual scope/group representative maps restrict contrasts to one
    same physical constructor/row and use actual source witnesses. We
    retain only ONE strongest supported positive proposal and
    strongest negative opponent per actual state/literal, not all
    source term pairs or arbitrary symbol masks.
    """
    import numpy as np
    P=packet.P;S=P.S
    if packet.data is None or owner_certified is not True or len(term_ids)!=4*P.N or len(reference_colors)!=4*P.N or reference_colors!=packet.reference_colors:raise ValueError('actual complete same reference/source term incidence')
    if (scope is None)!=(representative is None)or scope is not None and len(scope)!=len(representative):raise ValueError('actual source residual scope/representative geometry')
    T=np.frombuffer(term_ids,dtype='<u4');C=np.frombuffer(reference_colors,dtype='<u4');A=Arena(P.L)
    try:
        A.add(3*P.N);P.W.charge(P.N*P.N.bit_length(),kind='actual source term occurrence sorting')
        I=np.argsort(T,kind='stable');post=defaultdict(list);positive={};negative={};_,lnhi=ln2_ticks(P.bits)
        def lg(x):
            # Exact integer lower log2, no costly interval log per term.
            a,b=x.numerator,x.denominator;e=a.bit_length()-b.bit_length()
            z=a>=b<<e if e>=0 else a<<(-e)>=b
            return e if z else e-1
        def commit(t,c,n,D,mask):
            if scope is not None:
                if t>=len(scope)or type(scope[t])is not int or scope[t]<0 or type(representative[t])is not int or representative[t]<0:raise ValueError('actual source residual group witness')
                c=(c,scope[t])
            # Per-term temporary D not retained. Only actual support
            # bitset/count needed for exact largest absent opponent.
            if c not in post:A.add(1)
            A.add(8);post[c].append((n,t,mask))
            for y,(l,h,q,k,hmin)in D.items():
                d=l-n*S;e=h-n*S;key=c,y
                if e<0:
                    z=-e,t
                    if key not in negative:A.add(3);negative[key]=z
                    elif z>negative[key]:negative[key]=z
                if d<=0:continue
                # q is outward sum ((g-1)^2)*S on actual hits.
                # Nonhits contribute exactly one.
                q+=(n-k)*S
                if q<=0:continue
                a=min(F(1,2),F(d,4*q));m=a*d-2*a*a*q
                gain=floor(m*S/lnhi)
                # Independent feasible strict-reserve direction using
                # hit minimum and hit fraction. In the all-hit case
                # n/(n+1) loses <1/ln2 bits from the boundary optimum.
                # Integer lower log2 is sufficient for proposal order.
                rate=F(k,n)if k<n else F(n,n+1);base=1-rate;v=base+rate*F(hmin,S)
                gain=max(gain,S*(k*lg(v)+(n-k)*lg(base)))
                if gain<=0:continue
                z=gain,d,t
                if key not in positive:A.add(4);positive[key]=z
                elif z>positive[key]:positive[key]=z
        t=c=None;n=0;D={};mask=0
        for j in I:
            i=int(j);u=int(T[i]);v=int(C[i]);y=int(P.y[i]);P.W.charge(1,kind='actual linked source term residual evidence')
            if u!=t:
                if t is not None:
                    commit(t,c,n,D,mask)
                    A.drop(6*len(D))
                t=u;c=v;n=0;D={};mask=0
            elif v!=c:raise ValueError('actual same source term different reference state')
            x=packet.data[i].literal;l=grid(x.lo,P.bits,False,P.L);h=grid(x.hi,P.bits,True,P.L);m=max(abs(l-S),abs(h-S))
            if P.L.bits is not None and 2*m.bit_length()+P.N.bit_length()+2>P.L.bits:raise Refused('actual source term residual moment limb cap')
            if y not in D:A.add(6);D[y]=[0,0,0,0,l]
            z=D[y];z[0]+=l;z[1]+=h;z[2]+=(m*m+S-1)//S;z[3]+=1;z[4]=min(z[4],l);n+=1;mask|=1<<y
        if t is not None:commit(t,c,n,D,mask);A.drop(6*len(D))
        # For every demanded literal, largest term missing that literal
        # is exact strongest unobserved opposite (derivative = -n).
        # Intersect still-demanded support masks once per actual term;
        # no scan of every term pair or every raw feature mask.
        by=defaultdict(int)
        for c,y in positive:by[c]|=1<<y
        for c,U in by.items():
            Q=post[c];P.W.charge(len(Q)*max(1,len(Q).bit_length()),kind='actual opposing term size ordering');Q.sort(reverse=True)
            for n,t,m in Q:
                P.W.charge(1,kind='actual absent opposing target bitset')
                z=U&~m
                while z:
                    bit=z&-z;y=bit.bit_length()-1;k=c,y;w=n*S,t
                    if k not in negative:A.add(3);negative[k]=w
                    elif w>negative[k]:negative[k]=w
                    z-=bit
                U&=m
                if not U:break
        R=[]
        for k,(g,d,t)in positive.items():
            z=negative.get(k)
            if z is None:continue
            e,v=z
            if t==v:raise AssertionError('disjoint certified term residual signs')
            state=k[0]if scope is None else k[0][0]
            if representative is not None:t,v=representative[t],representative[v]
            if t==v:raise ValueError('actual distinct scoped contrast witnesses')
            A.add(9);R.append(Demand(g,t,v,k[1],state,d,e,g))
        # Caller owns the returned actual finite proposal receipt.
        P.W.charge(len(R)*max(1,len(R).bit_length()),kind='actual finite source residual demand ordering')
        return tuple(sorted(R,key=lambda r:(-r.priority,-min(r.positive_derivative,r.negative_derivative),r.term,r.opponent,r.literal)))
    finally:A.close()
