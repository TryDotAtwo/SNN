"""Actual chronological directed JML1 byte/STOP target intervals,
for true causal first-delimiter source segment experiments.
"""
from fractions import Fraction as F
from struct import unpack_from
from causal_native_package import Reader
from jml_field_mass import pair

def symbol_masses(fields,ppcp,rate,pbi,rli,*,trusted,select=(0,1)):
 if trusted is not True:raise ValueError('owner-bound same actual ledgers')
 fields=tuple(fields);N=sum(len(s)+len(q)for s,q in fields);E=N+2*len(fields);rate=F(rate)
 if not 0<=rate<=1 or pbi[:4]!=b'PBI1'or rli[:4]!=b'RLI1'or len(pbi)!=12+32*N or len(rli)!=12+32*E or unpack_from('<Q',pbi,4)[0]!=N or unpack_from('<Q',rli,4)[0]!=E:raise ValueError('actual complete positive ledgers')
 R=Reader(ppcp);assert R.raw(4)==b'JPP1';R.uint();R.uint();lengths=tuple((R.uint(),R.uint())for _ in (0,1));assert R.i==len(R.z);p=q=12;select=frozenset(select)
 for i,A in enumerate(fields):
  for j,w in enumerate(A):
   n=len(w);a,b=lengths[j]
   if j in select:
    L=[]
    for k in range(n+1):
     l,h=pair(rli,q+32*k);lo=1-rate+rate*l;hi=1-rate+rate*h
     if k<n:
      l,h=pair(pbi,p+32*k);lo*=F(b,a+b)/h;hi*=F(b,a+b)/l
     else:lo*=F(a,a+b);hi*=F(a,a+b)
     if not 0<lo<=hi:raise ArithmeticError('actual positive target interval')
     L.append((lo,min(F(1),hi)))
    yield i,j,tuple(L)
   p+=32*n;q+=32*(n+1)
 if p!=len(pbi)or q!=len(rli):raise ArithmeticError('actual full chronology')

def first_delimiter_segments(w,delims):
 """Deterministic streaming event boundary: first completed actual raw
 delimiter, or STOP. No longest-token future lookahead. Last element
 carries the actual field STOP and may have zero raw bytes."""
 D=tuple(sorted(set(delims)));assert all(type(x)is bytes and x for x in D)
 a=0
 for b in range(1,len(w)+1):
  if any(b-len(d)>=a and w.startswith(d,b-len(d),b)for d in D):yield (a,b,False);a=b
 yield (a,len(w),True)
