"""Portable physical mixture of actual proper raw pointer transports.

Each expert column chooses a prior raw start by uniform full domain,
or shifted causal query anchor, or shifted no-query context uniform;
invalid/empty anchor uses SAME full uniform. Integer ticket mixture,
then same actual raw-prefix STOP hazard and forced prior-field end.
Old reserve/copy gate and observed write law inherited from actual
owner base checkpoint. All provider descriptors physically charged
once. No semantic labels or gold offsets; state prior owners external.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from functools import reduce
from causal_native_package import Reader,u,blob,finish
from relative_pointer_matrix import Column,nat

def zig(d):return 2*d if d>=0 else -2*d-1
def unzig(d):return d//2 if not d&1 else -(d//2)-1
@dataclass(frozen=True)
class Model:
    old:bytes
    provider:bytes # actual portable linked causal origin provider
    context:bytes # actual portable no-query context domain selector
    row:tuple # ((actual Column,positive integer ticket),...)
    def __post_init__(self):
        if type(self.old)is not bytes or not self.old or type(self.provider)is not bytes or type(self.context)is not bytes or type(self.row)is not tuple or not self.row or any(not isinstance(c,Column)or not nat(w)or not w for c,w in self.row)or tuple(c for c,w in self.row)!=tuple(sorted({c for c,w in self.row})):raise ValueError("actual positive shared pointer expert tickets")
        R={c.kind for c,w in self.row};g=reduce(gcd,(w for c,w in self.row));object.__setattr__(self,"row",tuple((c,w//g)for c,w in self.row))
        if 1 in R:
            if not self.provider:raise ValueError("actual linked provider physically decoded")
        else:object.__setattr__(self,"provider",b'')
        if 2 in R:
            if not self.context:raise ValueError("actual causal context selector physically decoded")
        else:object.__setattr__(self,"context",b'')
    def wire(self):
        if self.row==((Column(0,0),1),):return self.old
        return b'RPO2'+blob(self.old)+blob(self.provider)+blob(self.context)+u(len(self.row))+b''.join(bytes((c.kind,))+u(zig(c.offset))+u(w)for c,w in self.row)
    @classmethod
    def read(cls,w,verify,*,owner_certified=False):
        if owner_certified is not True or not callable(verify):raise ValueError("actual full old/provider/context decode proof")
        R=Reader(w)
        if R.raw(4)!=b'RPO2':raise ValueError("actual active pointer mixture")
        old,p,c=R.blob(),R.blob(),R.blob();Q=tuple((Column(R.raw(1)[0],unzig(R.uint())),R.uint())for _ in range(R.uint()));M=cls(old,p,c,Q)
        if M.wire()==old or verify(old,p,c)is not True:raise ValueError("actual active proper pointer model")
        finish(R,M.wire());return M

def raw_hits(fields,w):
    """All exact overlapping starts, including empty raw field."""
    X=[]
    for f,s in enumerate(fields):
        if not w:X.extend((f,j,j==len(s))for j in range(len(s)+1));continue
        j=s.find(w)
        while j>=0:X.append((f,j,j+len(w)==len(s)));j=s.find(w,j+1)
    return tuple(X)

def target(M,fields,w,anchors,domain,hazard,*,owner_certified=False):
    """Exact full stopped-copy law for an arbitrary observed raw field.
    hazard(prefix) actual proper causal raw-prefix rate, independent of
    chosen donor start for identical observed prefix. Runtime starts
    and future writes use actual prior fields/provider ONLY; this
    function evaluates an observed target for full source verification.
    """
    if owner_certified is not True or not isinstance(M,Model)or type(fields)is not tuple or not fields or any(type(s)is not bytes for s in fields)or type(w)is not bytes or type(anchors)is not tuple or type(domain)is not tuple or not callable(hazard):raise ValueError("actual proper prior raw pointer model")
    if tuple(sorted(set(domain)))!=domain or any(not nat(f)or f>=len(fields)for f in domain):raise ValueError("actual causal detached context domain")
    A={}
    for f,j,p in anchors:
        p=F(p)
        if not nat(f)or f>=len(fields)or not nat(j)or j>len(fields[f])or p<=0:raise ValueError("actual positive causal origin posterior")
        A[f,j]=A.get((f,j),F(0))+p
    if A and sum(A.values(),F(0))!=1:raise ValueError("actual normalized nonzero origin posterior")
    survival=F(1)
    for j in range(len(w)):
        h=F(hazard(w[:j]))
        if not 0<=h<=1:raise ValueError("actual proper causal STOP hazard")
        survival*=1-h
    h=F(hazard(w))
    if not 0<=h<=1:raise ValueError("actual proper final-prefix STOP hazard")
    J={(f,j):F(1)if z else h for f,j,z in raw_hits(fields,w)}
    N=sum(len(s)+1 for s in fields);U=sum(J.values(),F(0))/N;D=sum(len(fields[f])+1 for f in domain)
    out=F(0);T=sum(a for c,a in M.row)
    for c,a in M.row:
        if c.kind==0:R=U
        elif c.kind==1:
            v=q=F(0)
            for(f,j),p in A.items():
                k=j+c.offset
                if 0<=k<=len(fields[f]):v+=p;q+=p*J.get((f,k),F(0))
            R=(1-v)*U+q
        elif not D:R=U
        else:
            v=sum(max(0,len(fields[f])+1-abs(c.offset))for f in domain)
            q=sum(p for(f,j),p in J.items()if f in domain and 0<=j-c.offset<=len(fields[f]))
            R=(1-F(v,D))*U+q/D
        out+=F(a,T)*R
    return survival*out

