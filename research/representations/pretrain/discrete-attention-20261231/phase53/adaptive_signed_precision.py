"""Error-budgeted variable physical precision for nonexpansive recurrences.
No lost precision recovery or state replay. The infinite schedule follows
a complete prefix code on one-based time indices (Elias delta lengths).
"""
from fractions import Fraction as F
from math import prod

def delta_len(t):
 if t<1:raise ValueError('one based')
 b=t.bit_length()
 return b+2*(b.bit_length()-1)
def ceil_log2(q):
 q=F(q)
 if q<=0:raise ValueError('positive')
 k=q.numerator.bit_length()-q.denominator.bit_length()
 return k if q<=F(2)**k else k+1
def bits(t,d,eps,H=None):
 """Nearest dyadic rounding; each l2 error <= sqrt(d)*2^(-p-1).
 eps exact global absolute l2 allowance for rounding only."""
 eps=F(eps)
 if t<1 or d<1 or eps<=0 or H is not None and t>H:raise ValueError('contract')
 k=ceil_log2(F(d,4)/(eps*eps))
 base=(k+1)//2
 return max(0,base+delta_len(t))if H is None else max(0,(ceil_log2(F(d*H*H,4)/(eps*eps))+1)//2)
def round_dyadic(q,p):
 q=F(q);return F(round(q*(1<<p)),1<<p)
def step(A,b,x,t,eps,H=None):
 """Caller certifies each linear part A is l2 nonexpansive; affine offset cancels."""
 d=len(x);p=bits(t,d,eps,H)
 if len(A)!=d or len(b)!=d or any(len(row)!=d for row in A):raise ValueError('dimensions')
 y=tuple(round_dyadic(sum(F(a)*v for a,v in zip(row,x))+c,p)for row,c in zip(A,b))
 return y,p
def rotation_control(n=1000,eps=F(1,100)):
 # Same general contract instantiated once with exact rational orthogonal R.
 A=((F(3,5),F(-4,5)),(F(4,5),F(3,5)))
 x=(F(1),F(0));y=x;mx=F(0)
 for t in range(1,n+1):
  x=tuple(sum(a*v for a,v in zip(row,x))for row in A)
  y,p=step(A,(F(0),F(0)),y,t,eps)
  a=sum((u-v)**2 for u,v in zip(x,y));assert a<=eps**2;mx=max(mx,a)
 return dict(steps=n,eps=str(eps),precision_start=bits(1,2,eps),precision_end=p,max_squared_error_float=float(mx),exact_assertion=True)
if __name__=='__main__':print(rotation_control())
