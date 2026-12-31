"""Exact shared arithmetic, ULEB/row coding and paid score helpers."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from functools import lru_cache
from decimal import Decimal,Context,ROUND_HALF_EVEN
from math import comb,gcd,lcm
from time import perf_counter
class Cap(Exception):pass
class Refused(Exception): pass
class Meter:
 def __init__(self,limits=None):
  self.count=Counter();self.limits=dict(limits or {})
 def add(self,k,n=1):
  assert n>=0
  v=self.count[k]+n
  if k in self.limits and v>self.limits[k]:raise Refused((k,v,self.limits[k]))
  self.count[k]=v

def put(n):
 if not isinstance(n,int)or n<0:raise ValueError('positive integer')
 z=bytearray()
 while n>=128:z.append(n%128+128);n//=128
 z.append(n);return bytes(z)
def get(z,p):
 a=0;k=0
 while p<len(z):
  b=z[p];p+=1;a+=(b%128)<<k;k+=7
  if b<128:return a,p
 raise ValueError('truncated')
def field(w):return put(len(w))+w
def readfield(w,p):
 n,p=get(w,p)
 if p+n>len(w):raise ValueError('truncated field')
 return w[p:p+n],p+n
def zig(k):return 2*k if k>=0 else -2*k-1
def zag(k):return k//2 if k%2==0 else -(k//2)-1

@lru_cache(None)
def ln_i(z,prec):
    assert z>0
    if z==1:return F(0),F(0)
    m=Decimal(z).ln(context=Context(prec=prec,rounding=ROUND_HALF_EVEN));a=m.as_tuple()
    u=int(''.join(map(str,a.digits)) or '0')*(-1 if a.sign else 1)
    s=F(10)**a.exponent
    return s*(u-1),s*(u+1)
def comp_rank(row,D):
    z=0;n=len(row);assert n and sum(row)==D and all(v>=0 for v in row)
    for i,a in enumerate(row[:-1]):
        k=n-i-1;z+=comb(D+k,k)-comb(D-a+k,k);D-=a
    return z

def comp_unrank(z,D,n):
    assert 0<=z<comb(D+n-1,n-1);out=[]
    for i in range(n-1):
        k=n-i-1;Z=comb(D+k,k);l=0;h=D
        while l<h:
            m=(l+h+1)//2
            if Z-comb(D-m+k,k)<=z:l=m
            else:h=m-1
        out.append(l);z-=Z-comb(D-l+k,k);D-=l
    out.append(D);assert z==0;return tuple(out)

class Paid:
    """Exact paid rational product comparison. Small products materialize;
    large ones compare rigorous directed log2 intervals, exact equality by
    gcd splitting (no factoring of huge path probabilities)."""
    def __init__(self,terms,wire,max_bits=None,max_prec=None,max_gcd=None):
        self.terms=tuple(terms);self.wire=wire;self.max_prec=max_prec;self.max_gcd=max_gcd;self.cache={}
        z=F(1);ok=True
        for p,k in self.terms:
            assert p>0 and isinstance(k,int) and k>0
            if max_bits is not None and k*max(p.numerator.bit_length(),p.denominator.bit_length())+max(z.numerator.bit_length(),z.denominator.bit_length())+8*wire>max_bits:ok=False;break
            z*=p**k
        self.raw=z if ok else None;self.value=z/F(1<<(8*wire)) if ok else None
    def interval(self,prec):
        if prec not in self.cache:
            # Reuse verified directed log primitive without retaining an
            # unbounded global cache of all candidate path fractions.
            f=getattr(ln_i,'__wrapped__',ln_i);l2,u2=f(2,prec);a=b=F(-8*self.wire)
            for p,k in self.terms:
                l,u=f(p.numerator,prec);v,w=f(p.denominator,prec);x,y=l-w,u-v
                a+=k*min(x/l2,x/u2);b+=k*max(y/l2,y/u2)
            self.cache[prec]=(a,b)
        return self.cache[prec]
    def equal(self,other):
        from math import gcd
        D=defaultdict(int)
        for sign,x in ((1,self),(-1,other)):
            D[2]-=sign*8*x.wire
            for p,k in x.terms:
                D[p.numerator]+=sign*k;D[p.denominator]-=sign*k
        D={a:k for a,k in D.items() if a>1 and k};work=0
        while D:
            K=tuple(D);pair=None
            for i,a in enumerate(K):
                for b in K[i+1:]:
                    work+=1
                    if self.max_gcd is not None and work>self.max_gcd:return None
                    g=gcd(a,b)
                    if g>1:pair=a,b,g;break
                if pair:break
            if pair is None:return False
            a,b,g=pair;x=D.pop(a);y=D.pop(b)
            for c,k in ((g,x+y),(a//g,x),(b//g,y)):
                if c>1 and k:
                    D[c]=D.get(c,0)+k
                    if not D[c]:del D[c]
        return True
    def compare(self,other):
        if self.value is not None and other.value is not None:return (self.value>other.value)-(self.value<other.value)
        p=16;first=True
        while self.max_prec is None or p<=self.max_prec:
            a,b=self.interval(p);c,d=other.interval(p)
            if a>d:return 1
            if b<c:return -1
            if first:
                e=self.equal(other)
                if e is True:return 0
                if e is None and self.max_prec is None:raise Cap('gcd equality unresolved')
                first=False
            p*=2
        raise Cap('log comparison unresolved')

def norm(t):
 D=sum(t)
 if D<=0:return None
 return tuple(F(x,D)for x in t)
def zeros(n):return [F(0)]*n
def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def add(C,k,v):
 if v:C[k]+=v
def row_wire(t):
 D=sum(t);n=len(t)
 if D<=0 or n<1 or min(t)<0:raise ValueError('ticket row')
 w=((comb(D+n-1,n-1)-1).bit_length()+7)//8
 return put(D)+comp_rank(t,D).to_bytes(w,'big')
def row_read(z,p,n):
 D,p=get(z,p);assert D>0 and n>0
 w=((comb(D+n-1,n-1)-1).bit_length()+7)//8
 assert p+w<=len(z);r=int.from_bytes(z[p:p+w],'big');p+=w
 return comp_unrank(r,D,n),p
def flat(A):return tuple(x for r in A for x in r)

class ExactCompare:
 """Shared previously audited Paid log comparator; clear rational count
 denominators only for exponent integers, no huge power materialization."""
 def __init__(self,max_bits=0,max_prec=None,max_gcd=None):
  self.max_bits=max_bits;self.max_prec=max_prec;self.max_gcd=max_gcd
 def __call__(self,A,feeA,B,feeB):
  A=tuple((F(p),F(n))for p,n in A if n);B=tuple((F(p),F(n))for p,n in B if n)
  assert all(n>0 and p>=0 for p,n in A+B)
  za=any(not p for p,n in A);zb=any(not p for p,n in B)
  if za or zb:return int(zb)-int(za)
  if not A and not B:return (feeB>feeA)-(feeB<feeA)
  A=A or ((F(1),F(1)),);B=B or ((F(1),F(1)),)
  D=1
  for _,n in A+B:D=lcm(D,n.denominator)
  a=Paid(((p,int(D*n))for p,n in A),int(D*feeA),self.max_bits,self.max_prec,self.max_gcd)
  b=Paid(((p,int(D*n))for p,n in B),int(D*feeB),self.max_bits,self.max_prec,self.max_gcd)
  return a.compare(b)

def ticket_fit(counts,D,cmp,positive=False,shape=None,meter=None,deadline=float('inf')):
 """Exact concave integer allocation at fixed denominator/code shape.
 Positive counts require one ticket. Optional all cells positive, or
 joint rank/output matrix with nonempty each row/column."""
 N=tuple(F(x)for x in counts);m=len(N)
 if not m or min(N)<0 or not isinstance(D,int)or D<=0:raise ValueError('nonnegative posterior counts, positive integer tickets')
 T=[int(x>0 or positive)for x in N]
 if shape:
  R,H=shape;assert R*H==m
  a=[r for r in range(R)if not any(T[r*H:(r+1)*H])]
  b=[h for h in range(H)if not any(T[r*H+h]for r in range(R))]
  # Minimum new cells covers one missing row/column jointly when possible;
  # all these cells zero posterior count, objective indifferent.
  for i in range(max(len(a),len(b))):
   r=a[i]if i<len(a)else 0;h=b[i]if i<len(b)else 0;T[r*H+h]=1
 if sum(T)>D:return None
 for _ in range(D-sum(T)):
  if perf_counter()>=deadline:raise Refused('deadline')
  best=None
  for i,n in enumerate(N):
   if best is None:best=i;continue
   j=best
   if not n:continue
   if not N[j]:best=i;continue
   assert T[i] and T[j]
   if meter:meter.add('ticket_marginal_compares')
   if cmp(((F(T[i]+1,T[i]),n),),0,((F(T[j]+1,T[j]),N[j]),),0)>0:best=i
  T[best]+=1
 return tuple(T)

def row_terms(t,N):
 p=norm(t);return tuple((a,b)for a,b in zip(p,N)if b)
def bits(S):return (S-1).bit_length()
def pack_ids(v,S):
 w=bits(S);z=0
 for i,x in enumerate(v):
  if not 0<=x<S:raise ValueError('state')
  z|=x<<(i*w)
 return z.to_bytes((len(v)*w+7)//8,'little')
def unpack_ids(z,p,n,S):
 w=bits(S);q=(n*w+7)//8;assert p+q<=len(z)
 a=int.from_bytes(z[p:p+q],'little');assert a>>(n*w)==0
 V=tuple((a>>(i*w))&((1<<w)-1)for i in range(n))
 assert all(x<S for x in V);return V,p+q

