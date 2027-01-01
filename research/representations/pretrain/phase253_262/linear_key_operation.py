"""Standalone physical direct modular key operation (LKO1).

Actual SpanBank integration can wrap this pure variable-arity primitive;
this source does NOT change any existing SpanBank decoder. The owner
binds actual role channels, semantic fallback key and proper outer law.

Synthesis proves finite-field properties when modulus is a verified prime.
The decoded operation itself only uses modular addition of actual bits, so
every modulus >=2 is a valid total deterministic key operation.
"""
from dataclasses import dataclass
from bisect import bisect_right
from causal_native_package import u,blob,Reader as Code,finish
from joint_latent_parse import Refused

def _uint(x):
    if type(x)is not int or x<0:raise ValueError("actual integer")
    return x
def _dim(M):return M.bit_length()+8*M
def _width(p):return (p-1).bit_length()
def _bytes(n,p):return (n*_width(p)+7)//8

def _pack(A,p):
    b=_width(p);z=k=0;out=bytearray()
    for a in A:
        if not 0<=a<p:raise ValueError("actual modular digit")
        z|=a<<k;k+=b
        while k>=8:out.append(z&255);z>>=8;k-=8
    if k:out.append(z)
    return bytes(out)
def _digits(R,n,p):
    b=_width(p);w=R.raw(_bytes(n,p));z=k=j=0
    for _ in range(n):
        while k<b:z|=w[j]<<k;k+=8;j+=1
        a=z&((1<<b)-1);z>>=b;k-=b
        if a>=p:raise ValueError("actual modular digit")
        yield a
    if z:raise ValueError("actual zero padding")

def _filled(entries,k):
    j=0
    for i,x in entries:
        while j<i:yield 0;j+=1
        yield x;j+=1
    while j<k:yield 0;j+=1

@dataclass(frozen=True)
class KeyOp:
    modulus:int
    bounds:tuple
    width:int # number of output field coordinates, not bit width
    columns:tuple # (actual feature coordinate, ((output coord,nonzero coeff),...))
    fallback:bytes
    def __post_init__(self):
        p=self.modulus;k=_uint(self.width)
        if type(p)is not int or p<2 or type(self.bounds)is not tuple or any(type(x)is not int or x<0 for x in self.bounds)or type(self.fallback)is not bytes or type(self.columns)is not tuple:
            raise ValueError("actual modular key operation")
        old=-1;n=self.dim
        for j,C in self.columns:
            if not old<_uint(j)<n or type(C)is not tuple or not C:raise ValueError("actual sparse feature column")
            old=j;last=-1
            for i,a in C:
                if not last<_uint(i)<k or type(a)is not int or not 0<a<p:raise ValueError("actual sparse modular coefficient")
                last=i
    @property
    def arity(self):return len(self.bounds)
    @property
    def dim(self):return 1+sum(_dim(M)for M in self.bounds)
    @property
    def output_bytes(self):return _bytes(self.width,self.modulus)
    @property
    def nonzero(self):return sum(len(C)for j,C in self.columns)
    @classmethod
    def from_rows(cls,p,bounds,rows,fallback=b""):
        """Actual linear feature map row matrix from Fit.full/sparse_rows."""
        A=tuple(tuple(x)for x in rows);B=tuple(bounds);n=1+sum(_dim(M)for M in B)
        if any(len(r)!=n or any(type(x)is not int or not 0<=x<p for x in r)for r in A):raise ValueError("actual coefficient matrix")
        z=[]
        if not A:return cls(p,B,0,(),fallback)
        for i in range(n):
            C=tuple((j,r[i])for j,r in enumerate(A)if r[i])
            if C:z.append((i,C))
        return cls(p,B,len(A),tuple(z),fallback)
    def _matrix(self):
        p,k,n=self.modulus,self.width,self.dim
        # Actual sparse-cell layout; binary coefficients all implicit 1.
        z=[b"\2",u(self.nonzero)];old=-1
        for j,C in self.columns:
            for i,a in C:
                x=j*k+i;z.append(u(x-old-1));old=x
                if p!=2:z.append(u(a))
        best=b"".join(z)
        # Sparse columns: per-column fixed packed field output coords.
        length=1+len(u(len(self.columns)));old=-1
        for j,C in self.columns:length+=len(u(j-old-1))+_bytes(k,p);old=j
        if length<=len(best):
            A=[b"\1",u(len(self.columns))];old=-1
            for j,C in self.columns:A.extend((u(j-old-1),_pack(_filled(C,k),p)));old=j
            best=min(best,b"".join(A),key=lambda w:(len(w),w))
        # Dense column-major packed layout only materialize if its exact
        # byte quote can beat/tie incumbent. No full zero matrix otherwise.
        if not k:return b"\0"
        if 1+_bytes(n*k,p)<=len(best):
            D=dict(self.columns)
            w=b"\0"+_pack((a for j in range(n)for a in _filled(D.get(j,()),k)),p)
            best=min(best,w,key=lambda w:(len(w),w))
        return best
    def payload(self):
        # Implicit actual zero-output fallback when equal to that key.
        f=b"\0"if len(self.fallback)==self.output_bytes and not any(self.fallback)else b"\1"+blob(self.fallback)
        return u(self.modulus)+u(self.arity)+b"".join(map(u,self.bounds))+u(self.width)+f+self._matrix()
    def wire(self):return b"LKO1"+self.payload()
    @classmethod
    def read_payload(cls,R,L=None):
        """Contextual reader; outer owner must canonical-rewire full CP.
        Optional actual named decoder Limits, output ownership caller.
        No dense matrix allocation for sparse route."""
        p=R.uint();a=R.uint()
        if p<2:raise ValueError("actual modular characteristic")
        if L is not None:L.charge(a)
        B=tuple(R.uint()for _ in range(a));k=R.uint();n=1+sum(_dim(M)for M in B);t=R.raw(1)[0]
        if t==0:
            z=_bytes(k,p)
            if L is not None:L.take(z)
            try:f=bytes(z)
            finally:
                if L is not None:L.release(z)
        elif t==1:f=R.blob()
        else:raise ValueError("actual fallback encoding")
        tag=R.raw(1)[0];A=[];held=0
        def add(j,C):
            nonlocal held
            if not C:raise ValueError("actual nonzero feature column")
            m=1+2*len(C)
            if L is not None:L.take(m)
            held+=m;A.append((j,C))
        try:
            if tag==0:
                V=_digits(R,n*k,p)
                # n*k=0 may permit huge n from a tiny code; skip empty.
                if k:
                    for j in range(n):
                        if L is not None:L.charge(k)
                        C=tuple((i,x)for i,x in enumerate(next(V)for _ in range(k))if x)
                        if C:add(j,C)
                # consume generator tail to check canonical zero padding.
                if next(V,None)is not None:raise AssertionError("actual matrix extent")
            elif tag==1:
                j=-1
                for _ in range(R.uint()):
                    j+=R.uint()+1
                    if j>=n:raise ValueError("actual column extent")
                    if L is not None:L.charge(k)
                    C=tuple((i,x)for i,x in enumerate(_digits(R,k,p))if x);add(j,C)
            elif tag==2:
                last=-1;cur=-1;C=[]
                for _ in range(R.uint()):
                    last+=R.uint()+1
                    if not k or last>=n*k:raise ValueError("actual cell extent")
                    j,i=divmod(last,k);v=1 if p==2 else R.uint()
                    if not 0<v<p:raise ValueError("actual coefficient")
                    if j!=cur:
                        if C:add(cur,tuple(C))
                        C=[];cur=j
                    if L is not None:L.charge()
                    C.append((i,v))
                if C:add(cur,tuple(C))
            else:raise ValueError("actual matrix layout")
            return cls(p,B,k,tuple(A),f)
        finally:
            if L is not None:L.release(held)
    @classmethod
    def read(cls,w,L=None):
        R=Code(w)
        if R.raw(4)!=b"LKO1":raise ValueError("actual key operation code")
        X=cls.read_payload(R,L);finish(R,X.wire());return X
    def apply(self,args,L=None,max_output=None):
        """Pure total byte operation; exact sparse selected coordinate bits.
        Out-of-domain is explicit physical fallback. Resource refusal
        propagates, never interpreted as a semantic missing key."""
        A=tuple(args)
        if len(A)!=self.arity or any(type(w)is not bytes for w in A):raise ValueError("actual typed raw key arguments")
        if L is not None:L.charge(1+len(A))
        missing=any(len(w)>M for w,M in zip(A,self.bounds))
        if missing:
            if max_output is not None and len(self.fallback)>max_output:raise Refused("actual key fallback output capacity")
            return self.fallback
        z=self.output_bytes
        if max_output is not None and z>max_output:raise Refused("actual key output capacity")
        if L is not None and getattr(L,"bits",None) is not None and self.modulus.bit_length()+1>L.bits:raise Refused("actual modular addition limb cap")
        n=self.width+z+len(A)+1
        if L is not None:L.take(n)
        try:
            start=[];a=1
            for M in self.bounds:start.append(a);a+=_dim(M)
            out=[0]*self.width;p=self.modulus
            for j,C in self.columns:
                if L is not None:L.charge(1+len(C))
                if j==0:b=1
                else:
                    t=bisect_right(start,j)-1;b=j-start[t];M=self.bounds[t];w=A[t];k=M.bit_length()
                    if b<k:b=(len(w)>>b)&1
                    else:
                        i,h=divmod(b-k,8);b=(w[i]>>h)&1 if i<len(w)else 0
                if b:
                    for i,v in C:out[i]=(out[i]+v)%p
            return _pack(out,p)
        finally:
            if L is not None:L.release(n)

def view_key_ops(Fit,Features,fallback_by_type,*,sparse=True):
    """Actual fitted classifier's raw channel-output operation per view.
    Each operation receives the SAME actual channel byte outputs in declared
    LFP order (caller evaluates shared SpanBank channel functions first).
    Same codeword gauge across views of one common type. No source labels
    persisted beyond actual row coefficients/fallback key.
    """
    if Fit.status!="complete"or Fit.structural is not None or Fit.problem.dims!=Features.dims:
        raise ValueError("actual complete matching classifier fit")
    R=Fit.sparse_rows if sparse else Fit.full_rows;A=[]
    for v,j in zip(Features.views,Features.offsets):
        t=v.type;M=tuple(c.bound for c in v.channels)
        A.append(KeyOp.from_rows(Fit.problem.p,M,tuple(r[j:j+v.dim]for r in R[t]),fallback_by_type[t]))
    return tuple(A)

