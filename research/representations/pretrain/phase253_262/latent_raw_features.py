"""Actual raw-to-ambient coordinate provider for LQO1.

Uses the SAME decoded SpanBank pure operations and actual causal role argument
tuples. Canonical injective bit coordinates of each bounded output, including
length. Per-view direct-sum blocks on shared latent type avoid a hidden
per-value dictionary. Owner chooses actual channel bounds from resource/model
contract and pays feature+SpanBank+LQO+outer proper law code.

A semantic output-length domain miss returns None. Resource refusal or unknown
input is NOT a semantic miss; propagate. Outer CP must define proper old/raw
fallback at a missing key, never silently substitute arbitrary collision.
"""
from dataclasses import dataclass
from causal_native_package import u,Reader as Code,finish,index
from learned_span_operations import SpanBank

def _uint(x):
    if type(x)is not int or x<0:raise ValueError("actual nonnegative integer")
    return x

@dataclass(frozen=True)
class Channel:
    kind:int # 0 actual raw argument index, 1 actual shared SpanBank operation
    source:int
    bound:int # semantic length, not execution cap
    def __post_init__(self):
        if type(self.kind)is not int or self.kind not in(0,1):raise ValueError("actual feature channel")
        _uint(self.source);_uint(self.bound)
    @property
    def dim(self):return self.bound.bit_length()+8*self.bound
    def wire(self):return u(2*self.source+self.kind)+u(self.bound)
    @classmethod
    def read(cls,R):
        a=R.uint();return cls(a%2,a//2,R.uint())

@dataclass(frozen=True)
class View:
    type:int
    arity:int
    channels:tuple
    def __post_init__(self):
        _uint(self.type);_uint(self.arity)
        if type(self.channels)is not tuple or any(not isinstance(x,Channel)for x in self.channels):
            raise ValueError("actual immutable role feature view")
    @property
    def dim(self):return 1+sum(x.dim for x in self.channels) # explicit affine 1
    def wire(self):return u(self.type)+u(self.arity)+u(len(self.channels))+b"".join(x.wire()for x in self.channels)
    @classmethod
    def read(cls,R):
        t,a=R.uint(),R.uint();return cls(t,a,tuple(Channel.read(R)for _ in range(R.uint())))

def _bits(w,M):
    """Injective bounded byte representation without raw-value dictionary."""
    n=len(w)
    if n>M:raise ValueError("semantic feature domain")
    return tuple((n>>j)&1 for j in range(M.bit_length()))+tuple((a>>j)&1 for a in w for j in range(8))+(0,)*(8*(M-n))

class Features:
    def __init__(self,span,types,views):
        if not isinstance(span,SpanBank):raise ValueError("actual shared operation bank")
        _uint(types);self.span=span;self.types=types;self.views=tuple(views);D=[0]*types;A=[]
        for v in self.views:
            if not isinstance(v,View):raise ValueError("actual causal role view")
            t=index(v.type,types);A.append(D[t]);D[t]+=v.dim
            for c in v.channels:
                if c.kind==0:index(c.source,v.arity)
                elif span.ops[index(c.source,len(span.ops))].arity!=v.arity:raise ValueError("actual feature operation arity")
        self.dims=tuple(D);self.offsets=tuple(A)
    def wire(self):
        return b"LFP1"+u(self.types)+u(len(self.views))+b"".join(x.wire()for x in self.views)
    @classmethod
    def read(cls,w,span,L):
        R=Code(w)
        if R.raw(4)!=b"LFP1":raise ValueError("actual raw feature payload")
        t,n=R.uint(),R.uint();L.take(t+n);V=tuple(View.read(R)for _ in range(n));X=cls(span,t,V)
        finish(R,X.wire());return X
    def constant_observers(self,L):
        """Optional exact affine observable: each actual emitted in-domain
        raw feature vector has this covector value 1 for its type.
        Include in Problem.observe iff actual affine semantics requires."""
        D=[[]for _ in self.dims];L.take(sum(self.dims))
        try:
            for t,n in enumerate(self.dims):D[t]=[0]*n
            for v,i in zip(self.views,self.offsets):D[v.type][i]=1
            return tuple((t,tuple(v))for t,v in enumerate(D)if any(v))
        finally:L.release(sum(self.dims))
    def vector(self,view,args,L,max_output=None):
        """Return (actual latent type, ambient exact coordinate tuple),
        or None for physically declared semantic feature length miss.
        L is actual shared SpanBank Limits (.charge/.take/.release);
        output retained accounting is caller-owned."""
        v=self.views[index(view,len(self.views))];A=tuple(args)
        if len(A)!=v.arity or any(type(w)is not bytes for w in A):raise ValueError("actual causal role argument tuple")
        local=[1];held=1;L.take(held)
        try:
            for c in v.channels:
                w=A[c.source]if c.kind==0 else self.span.apply(c.source,A,L,max_output)
                if c.kind==0 and max_output is not None and len(w)>max_output:
                    from joint_latent_parse import Refused
                    raise Refused("actual raw feature execution output cap")
                if len(w)>c.bound:return None
                n=c.dim;L.charge(1+len(w)+n);L.take(n+len(w));held+=n
                try:local.extend(_bits(w,c.bound))
                finally:L.release(len(w))
            t=v.type;n=self.dims[t];i=self.offsets[view]
            L.take(n);held+=n
            return t,(0,)*i+tuple(local)+(0,)*(n-i-len(local))
        finally:L.release(held)
    def key(self,M,view,args,span_limits,field_budget,max_output=None):
        if M.ambient!=self.dims:raise ValueError("actual feature/coordinate schema")
        z=self.vector(view,args,span_limits,max_output)
        if z is None:return None
        t,v=z;return M.key(t,v,field_budget)

def difference(p,a,b):
    """Actual equal-key hypothesis or required discrimination from two
    SAME latent-type feature vectors. No answer label assumption."""
    _uint(p)
    if p==1:raise ValueError("actual field characteristic")
    if p:
        if len(a)!=len(b)or any(type(x)is not int for x in tuple(a)+tuple(b)):raise ValueError("actual finite feature vectors")
        return tuple((x-y)%p for x,y in zip(a,b))
    from fractions import Fraction as F
    if len(a)!=len(b)or any(not(type(x)is int or isinstance(x,F))for x in tuple(a)+tuple(b)):raise ValueError("actual exact feature extent")
    return tuple(F(x)-F(y)for x,y in zip(a,b))

