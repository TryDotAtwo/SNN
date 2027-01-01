"""Exact portable online PPM-C JPP1 law matching historical native PBI.
Uses actual physical record-admission cap, same exclusion escape and
flattened raw-byte history across source/query STOP boundaries.
No raw source IO. Canonical snapshot is actual mutable counts and suffix,
not a claim of the original unavailable later learned state.
"""
from fractions import Fraction as F
from collections import Counter
from causal_native_package import Reader as Code,u,blob,finish
STOP=256
class Model:
    def __init__(self,d,cap,h):
        if type(d)is not int or d<0 or type(cap)is not int or cap//12<=2 or cap//12>2**32-1 or len(h)!=2 or any(not 0<a<1 for a in h):raise ValueError('actual JPP1 resources and positive field hazards')
        self.d=d;self.cap=cap;self.h=tuple(map(F,h))
    def wire(self):return b'JPP1'+u(self.d)+u(self.cap)+b''.join(u(x.numerator)+u(x.denominator-x.numerator)for x in self.h)
    @classmethod
    def read(cls,w):
        R=Code(w);assert R.raw(4)==b'JPP1';d=R.uint();c=R.uint();P=[]
        for _ in range(2):a,b=R.uint(),R.uint();P.append(F(a,a+b))
        M=cls(d,c,tuple(P));finish(R,M.wire());return M
class Reader:
    def __init__(self,M):
        self.M=M;self.cp=M.wire();self.C={b'':Counter()};self.used=2;self.last=b'';self.fields=0;self.offset=0;self.dropped=0;self.valid=True
    @property
    def phase(self):return self.fields&1
    @property
    def stop_floor(self):return min(self.M.h)
    def reset_boundary(self):return self.offset==0 and self.phase==0
    def _paths(self):
        s=self.last[::-1];return tuple(s[:i]for i in range(0,len(s)+1)if s[:i]in self.C)
    def _byte(self,y):
        ex=set();q=F(1)
        for k in reversed(self._paths()):
            d=self.C[k];v=[(x,n)for x,n in d.items()if x not in ex];n=sum(a for x,a in v);z=len(v)
            if not z:continue
            h=256-len(ex);c=d.get(y,0)
            if y not in ex and c:return q*F(c,n+(0 if z==h else z))
            if z>=h:raise ArithmeticError('actual positive PPM target exclusion')
            q*=F(z,n+z);ex.update(x for x,n in v)
        if y in ex or len(ex)>=256:raise ArithmeticError('actual positive PPM uniform fallback')
        return q/F(256-len(ex))
    def probability(self,y):
        if not self.valid or type(y)is not int or not 0<=y<=STOP:raise ValueError('actual raw byte/STOP')
        h=self.M.h[self.phase];return h if y==STOP else(1-h)*self._byte(y)
    def law(self):
        h=self.M.h[self.phase];R=[F(0)]*256;ex=set();q=F(1)
        for k in reversed(self._paths()):
            v=[(x,n)for x,n in self.C[k].items()if x not in ex];n=sum(a for x,a in v);z=len(v)
            if not z:continue
            a=256-len(ex);D=n+(0 if z==a else z)
            for x,c in v:R[x]=(1-h)*q*F(c,D)
            ex.update(x for x,n in v)
            if z==a:q=F(0);break
            q*=F(z,D)
        if q:
            a=256-len(ex);assert a
            for x in range(256):
                if x not in ex:R[x]=(1-h)*q/a
        Q=tuple(R)+(h,);assert min(Q)>0 and sum(Q)==1;return Q
    def _update(self,k,y):
        C=self.C[k]
        if y not in C:
            if self.used>=self.M.cap//12:self.dropped+=1;return
            self.used+=1
        if C[y]>=2**32-1 or sum(C.values())>=2**32-1:raise OverflowError('actual PPM count exceeds native uint32 contract')
        C[y]+=1
    def observe(self,y):
        p=self.probability(y)
        try:
            if y==STOP:self.fields+=1;self.offset=0;return p
            self._update(b'',y);s=self.last[::-1]
            for i in range(1,len(s)+1):
                k=s[:i]
                if k not in self.C:
                    if self.used+2>self.M.cap//12:self.dropped+=1;break
                    self.C[k]=Counter();self.used+=2
                self._update(k,y)
            self.last=(self.last+bytes((y,)))[-self.M.d:]if self.M.d else b'';self.offset+=1;return p
        except BaseException:self.valid=False;raise
    def snapshot(self):
        if not self.valid:raise ValueError('actual live PPM state')
        b=b'JPT1'+blob(self.cp)+u(self.fields)+u(self.offset)+blob(self.last)+u(self.used)+u(self.dropped)+u(len(self.C))
        for k,C in sorted(self.C.items(),key=lambda a:(len(a[0]),a[0])):
            b+=blob(k)+u(len(C))+b''.join(bytes((y,))+u(n)for y,n in sorted(C.items()))
        return b
    @classmethod
    def restore(cls,w):
        R=Code(w);assert R.raw(4)==b'JPT1';M=Model.read(R.blob());a=cls(M);a.fields=R.uint();a.offset=R.uint();a.last=R.blob();a.used=R.uint();a.dropped=R.uint();a.C={}
        for _ in range(R.uint()):
            k=R.blob();d={}
            for j in range(R.uint()):
                y=R.raw(1)[0];n=R.uint();assert y not in d and 0<n<=2**32-1;d[y]=n
            assert k not in a.C and len(k)<=M.d and sum(d.values())<=2**32-1 and (not k or k[:-1]in a.C);a.C[k]=Counter(d)
        assert b'' in a.C and len(a.last)<=M.d and a.used==2+2*(len(a.C)-1)+sum(len(d)for d in a.C.values())<=M.cap//12;finish(R,a.snapshot());return a
