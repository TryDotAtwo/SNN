"""Certified word-eligible dyadic raw scoring of SHN1 candidates.
Reset-dependent error radius, no arbitrary precision threshold. Exact full
score fallback for unresolved cases; no GPU execution claimed.
"""
from signed_hankel_native import F,dot,inverse,ceil_log2,raw_prob,advance,wire,read
from integer_reflection_step import nearest_ratio
from certified_log_accumulation import canonical,precision,score,select
from gcd_product_compare import compare
from collections import Counter
from math import lcm

def sqrt_upper(q):
 q=F(q)
 if q<0:raise ValueError('negative square')
 return F(0)if not q else F(2)**((ceil_log2(q)+1)//2)
def ceil(q):return -((-q.numerator)//q.denominator)
def lower_gap(v,r2a):return (v*v-r2a)/(2*v)
def envelope(B):
 V=[w+dot(c,B['center'])for w,c in B['readout']];A=B['readnorm'];R2=B['radius2']
 if any(v<=0 or v*v<=R2*a for v,a in zip(V,A)):raise ValueError('properness')
 floor=tuple(lower_gap(v,R2*a)for v,a in zip(V,A))
 hi=sqrt_upper(R2);lo=F(0);E=F(1)
 while not all(v*v>(hi+E)**2*a for v,a in zip(V,A)):
  E/=2;x=(lo+hi)/2
  if x*x<R2:lo=x
  else:hi=x
 GI=inverse(B['G'])
 U=tuple(abs(v)+(hi+E)*sqrt_upper(GI[i][i])for i,v in enumerate(B['center']))
 return E,U,floor
def row(a,b):
 T=tuple(map(F,a))+(F(b),);D=lcm(*(x.denominator for x in T));A=tuple(int(x*D)for x in T)
 return A[:-1],A[-1],D
def rows(B):
 d=len(B['init']);zero=(F(0),)*d
 I=tuple(row(zero,v)for v in B['init']);P=tuple(row(c,w)for w,c in B['readout'])
 O=[]
 for op in B['ops']:
  if op[0]=='reset':O.append(tuple(row(zero,v)for v in op[1]))
  else:O.append(tuple(row(a,b)for a,b in zip(op[1],op[2])))
 return I,tuple(O),P
def gross(R,U,S):
 a,b,D=R;return max((D,abs(b),*(abs(x)for x in a),sum(abs(x)*v for x,v in zip(a,U))+abs(b)*S))
def choose_precision(B,wordbits):
 if wordbits<2:raise ValueError('word width')
 E,U,Flo=envelope(B);I,O,P=rows(B);J=I+P+tuple(r for v in O for r in v);lim=(1<<(wordbits-1))-1
 for p in range(wordbits-2,-1,-1):
  S=1<<p;V=tuple(ceil(x*S)for x in U)
  if max((S,*V,*(gross(r,V,S)for r in J)),default=S)<=lim:
   return p,E,I,O,P,Flo
 return None
def evalrow(R,X,S):
 a,b,D=R
 return sum(x*y for x,y in zip(a,X))+b*S,D
def quantize(R,X,S):
 z,D=evalrow(R,X,S);return nearest_ratio(z,D)
def chain(B,docs):
 m=0
 for x,k in docs:
  t=1
  for a in x:
   m=max(m,t);t=1 if B['ops'][a][0]=='reset'else t+1
  if k:m=max(m,t)
 return m
def fadd(C,q):
 if q<=0:raise ValueError('positive factor')
 C[q.numerator]+=1;C[q.denominator]-=1
def exact_raw(B,docs):
 C=Counter();N=0
 for x,k in docs:
  z=B['init']
  for a in x:
   fadd(C,raw_prob(B,z)[a]);z=advance(B,z,a);N+=1
  if k:fadd(C,raw_prob(B,z)[-1]);N+=1
 C[2]-=8*len(wire(B))
 return canonical(C.items()),N

def interval_raw(B,docs,wordbits=64):
 Q=choose_precision(B,wordbits)
 if Q is None:
  e,n=exact_raw(B,docs);return e,e,dict(method='exact word fallback',events=n,precision=None)
 p,E,I,O,P,Flo=Q;S=1<<p;d=len(B['init'])
 err=sqrt_upper(F(d)*sum(B['G'][i][i]for i in range(d)))/(2*S)
 H=chain(B,docs)
 if H*err>E:
  e,n=exact_raw(B,docs);return e,e,dict(method='exact radius fallback',events=n,precision=p)
 L=Counter();U=Counter();N=0;M=0;A=tuple(sqrt_upper(v)for v in B['readnorm'])
 for x,k in docs:
  X=tuple(quantize(r,(0,)*d,S)for r in I);t=1
  for i,a in enumerate(tuple(x)+((len(B['alphabet']),)if k else ())):
   q,D=evalrow(P[a],X,S);q=F(q,D*S);g=A[a]*t*err
   lo=max(Flo[a],q-g);hi=min(F(1),q+g)
   fadd(L,lo);fadd(U,hi);N+=1;M=max(M,t)
   if i<len(x):
    X=tuple(quantize(r,X,S)for r in O[a]);t=1 if B['ops'][a][0]=='reset'else t+1
 L[2]-=8*len(wire(B));U[2]-=8*len(wire(B))
 return canonical(L.items()),canonical(U.items()),dict(method='word eligible interval',events=N,precision=p,chain=M,err=str(err))

def choose(candidates,docs,wordbits=64):
 B=[read(wire(c))for c in candidates];D=[(tuple(x),bool(k))for x,k in docs]
 if not B:raise ValueError('empty candidate menu')
 if any(c['alphabet']!=B[0]['alphabet']for c in B):raise ValueError('same alphabet')
 Z=[interval_raw(c,D,wordbits)for c in B]
 R=[v for a,b,s in Z for v in (a,b)]
 p,M=precision(R,wordbits)
 if p is None:
  j=0
  for i in range(1,len(Z)):
   v,_=compare(Z[i][0],Z[j][0],wordbits=wordbits)
   if v>0:j=i
  S=[i for i,(a,b,s)in enumerate(Z)if compare(b,Z[j][0],wordbits=wordbits)[0]>=0]
 else:
  V=[(score(a,p)[0],score(b,p)[1])for a,b,s in Z];l=max(a for a,b in V);S=[i for i,(a,b)in enumerate(V)if b>=l]
 if len(S)==1:return S[0],dict(candidates=[s for a,b,s in Z],survivors=1,exact_candidates=0,interval_log_precision=p)
 J=[];N=0
 for i in S:
  a,b,s=Z[i]
  if a==b:J.append(a)
  else:
   z,n=exact_raw(B[i],D);J.append(z);N+=1
 k,s=select(J,wordbits)
 return S[k],dict(candidates=[s for a,b,s in Z],survivors=len(S),exact_candidates=N,interval_log_precision=p,final=s)
