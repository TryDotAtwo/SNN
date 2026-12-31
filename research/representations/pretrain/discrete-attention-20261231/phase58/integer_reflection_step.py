"""Exact integer execution of rational metric reflections at variable dyadic precision.
Each compiled rank-one operation has a shared positive denominator. Overflow
guards are derived from the actual input integers; general arbitrary-int path.
"""
from fractions import Fraction as F
from math import lcm
from rational_positional_shift import reflection
from adaptive_signed_precision import ceil_log2,delta_len

def compile_reflection(w,l):
 D=lcm(*(x.denominator for x in w));E=lcm(*(x.denominator for x in l))
 a=tuple(int(x*D)for x in w);b=tuple(int(x*E)for x in l)
 return a,b,D*E

def nearest_ratio(a,b):
 if b<=0:raise ValueError('denominator')
 q,r=divmod(a,b);k=2*r
 return q+int(k>b or k==b and q%2!=0)

def integer_op(C,X,p,q,wordbits=64):
 a,b,D=C
 if len(a)!=len(X)or len(b)!=len(X)or D<=0 or p<0 or q<0:raise ValueError('ABI')
 # Gross integer upper bound covers all products, partial dot sums and
 # numerator adds; input and descriptor operands also fit. No silent wrap.
 S=sum(abs(u)*abs(v)for u,v in zip(b,X))
 sh=q-p;den=D<<max(0,-sh)
 bound=max([D,den,S]+[abs(v)for v in X+a+b]+[(D*abs(x)+abs(u)*S)<<max(0,sh)for x,u in zip(X,a)])
 # divmod rounding can use compare of r and denominator-r, avoiding 2*r overflow.
 native=bound<1<<(wordbits-1) and max(0,sh)<wordbits
 dot1=sum(u*v for u,v in zip(b,X));Y=[]
 for x,u in zip(X,a):
  n=D*x-u*dot1
  Y.append(nearest_ratio(n<<max(0,sh),den))
 return tuple(Y),native,bound.bit_length()

def step(M,compiled,X,p,t,eps,H=None,wordbits=64):
 d=M.rank;k=len(compiled);eps=F(eps)
 if d==0 or k==0:return X,p,dict(native=0,fallback=0,max_bits=0)
 if eps<=0 or t<1 or H is not None and not t<=H:raise ValueError('precision contract')
 # Allocate total logical-step error across all k isometric reflections.
 a=F(d*k*k)*sum(M.G[i][i]for i in range(d))/(4*eps*eps)
 q=max(0,(ceil_log2(a)+1)//2+delta_len(t))if H is None else max(0,(ceil_log2(a*H*H)+1)//2)
 native=fallback=mx=0
 for C in compiled:
  X,ok,bits=integer_op(C,X,p,q,wordbits);p=q
  native+=int(ok);fallback+=int(not ok);mx=max(mx,bits)
 return X,p,dict(native=native,fallback=fallback,max_bits=mx)
