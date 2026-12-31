"""Exact code-price product comparison via directed dyadic mantissas.
Finite rational factors; balanced exact fallback for equality/near ties.
"""
import math
from fractions import Fraction as F
from collections import Counter
def flog2(n,d):
 e=n.bit_length()-d.bit_length()
 if e>=0:
  if n<d<<e:e-=1
 else:
  if n<<(-e)<d:e-=1
 return e
def fromrat(n,d,p,up):
 e=flog2(n,d);s=p-1-e
 a,b=(n<<s,d) if s>=0 else (n,d<<(-s))
 m,r=divmod(a,b)
 if up and r:m+=1
 if m.bit_length()>p:assert m==1<<p;m>>=1;s-=1
 return m,-s
def mul(a,b,p,up):
 m,e=a;n,f=b;q=m*n;s=max(0,q.bit_length()-p)
 if s:
  u,r=divmod(q,1<<s);q=u+int(up and r>0)
 if q.bit_length()>p:assert q==1<<p;q>>=1;s+=1
 return q,e+f+s
def power(x,k,p,up):
 out=1,0
 while k:
  if k&1:out=mul(out,x,p,up)
  k>>=1
  if k:x=mul(x,x,p,up)
 return out
def compare(x,bits):
 m,e=x;f=m.bit_length()-1+e
 if f<bits:return -1
 if f>bits:return 1
 return 0 if m&(m-1)==0 else 1
def balanced(vals):
 A=list(vals)
 if not A:return 1
 while len(A)>1:A=[A[i]*A[i+1] if i+1<len(A) else A[i] for i in range(0,len(A),2)]
 return A[0]
def cert(C,bits):
 C={q:k for q,k in C.items() if q!=1 and k}
 if any(q<=0 or k<0 for q,k in C.items()):raise ValueError('positive rational count')
 # Reciprocal cancellation is exact and shrinks equality cases.
 for q in list(C):
  r=1/q
  if q>=r or r not in C:continue
  k=min(C[q],C[r]);C[q]-=k;C[r]-=k
 C={q:k for q,k in C.items() if k}
 count=sum(C.values());lo=sum(flog2(q.numerator,q.denominator)*k for q,k in C.items())
 # exact ceil log2 via shift compare, including powers <1.
 hi=lo
 for q,k in C.items():
  n,d=q.numerator,q.denominator;e=flog2(n,d);eq=(n==d<<e) if e>=0 else (n<<(-e)==d)
  if not eq:hi+=k
 diag=sum(k*(math.log(q.numerator)-math.log(q.denominator)) for q,k in C.items())-bits*math.log(2)
 if lo>bits:return True,dict(method='integer_log_bound',count=count,lo_bits=lo,hi_bits=hi,bits=bits,log_net=diag)
 if hi<=bits:return False,dict(method='integer_log_bound',count=count,lo_bits=lo,hi_bits=hi,bits=bits,log_net=diag)
 p=max(2,count.bit_length()+2);B=max(sum(q.numerator.bit_length()*k for q,k in C.items()),sum(q.denominator.bit_length()*k for q,k in C.items()))
 steps=sum(2*k.bit_length()+1 for k in C.values())
 # Compare a conservative schoolbook bit-operation proxy against one
 # balanced full product; no physical wall-time guarantee.
 while p<=B and max(1,steps)*p*p<=B*B:
  a=b=(1,0)
  for q,k in C.items():
   n,d=q.numerator,q.denominator
   a=mul(a,power(fromrat(n,d,p,False),k,p,False),p,False)
   b=mul(b,power(fromrat(n,d,p,True),k,p,True),p,True)
  c,d=compare(a,bits),compare(b,bits)
  if c>0 or d<=0:return c>0,dict(method='directed_dyadic',precision=p,count=count,bits=bits,
    lower_mantissa=a[0],lower_exp=a[1],upper_mantissa=b[0],upper_exp=b[1],log_net=diag)
  p*=2
 n=balanced(q.numerator**k for q,k in C.items());d=balanced(q.denominator**k for q,k in C.items())
 ok=n>(d<<bits) if bits>=0 else (n<<(-bits))>d
 return ok,dict(method='balanced_exact',count=count,bits=bits,num_bits=n.bit_length(),den_bits=d.bit_length(),log_net=diag)
def exactcmp(A,B,bits):
 C=Counter()
 for j,a in A.items():C.update(x/y for x,y in zip(a,B[j]) if x!=y)
 return cert(C,bits)
