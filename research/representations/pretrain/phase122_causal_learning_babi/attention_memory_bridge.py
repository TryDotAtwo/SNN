"""Certified finite-bit latest-write softmax port.
No raw input, fitted parameters or neural benchmark. All scores
integer, robust convex output decoded to its exact bit vector.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import comb

def epsilon(x):
 x=F(x)
 if not 0<x<F(1,2):raise ValueError('robust bit margin')
 return x
def lam(eps):
 """Minimal integer lambda with 2/(2^lambda-1)<=eps/(1-eps)."""
 eps=epsilon(eps);p,q=eps.numerator,eps.denominator
 k=max(1,((2*q-p+p-1)//p-1).bit_length())
 if not 2*(q-p)<=p*((1<<k)-1):raise AssertionError('integer margin')
 if k>1 and 2*(q-p)<=p*((1<<(k-1))-1):raise AssertionError('minimal margin')
 return k
def code(address,bits):
 if type(address)!=int or not 0<=address<(1<<bits):raise ValueError('finite exact address')
 return tuple(1 if address>>i&1 else -1 for i in range(bits))
def addr(k,bits,valid=True):return (1 if valid else -1,)+code(k,bits)
def dot(a,b):
 if len(a)!=len(b):raise ValueError('dot dimensions')
 return sum(x*y for x,y in zip(a,b))

@dataclass(frozen=True)
class Port:
 bits:int
 eps:F=F(1,4)
 def __post_init__(self):
  if type(self.bits)!=int or self.bits<0:raise ValueError('address bit width')
  object.__setattr__(self,'eps',epsilon(self.eps));object.__setattr__(self,'l',lam(self.eps))
 @property
 def B(self):return self.bits+1 # valid-write type tag
 def query(self,k,n):
  if type(n)!=int or n<0:raise ValueError('actual horizon')
  M=(self.l*(n+1)+1)//2
  return tuple(M*x for x in addr(k,self.bits))+(1,M,n+1)
 def key(self,k,i,valid=True):
  if type(i)!=int or i<1:raise ValueError('actual position')
  return addr(k,self.bits,valid)+(self.l*i,0,0)
 def sentinel(self):return (0,)*self.B+(0,self.B-2,self.l)
 def score(self,k,q,i,n,valid=True):return dot(self.query(k,n),self.key(q,i,valid))
 def sentinel_score(self,k,n):return dot(self.query(k,n),self.sentinel())
 def offmass_bound(self,matched):
  """Upper on sum of nonwinning exp(logit difference).
  e^{-a}<2^{-a} for positive integer a; exact rational cert."""
  z=F(1,1<<self.l)
  return (2 if matched else 1)*z/(1-z)
 def weight_lower(self,matched):return 1/(1+self.offmass_bound(matched))
 def max_logit_bits(self,n):
  """Signed exact scalar logits magnitude bound (actual class,
  no hardware claim). Padded square-head scale separately."""
  M=(self.l*(n+1)+1)//2
  U=M*self.B+self.l*(n+1)
  return U.bit_length()+1
 def argmax(self,records,key):
  """records ordered actual tokens (address,valid-write,payload).
  Nonwrite register/scratch tokens have valid=False. Payload
  includes presence/tombstone bit when used by caller."""
  n=len(records);Q=self.query(key,n);best=dot(Q,self.sentinel());at=0
  for i,(k,v,x) in enumerate(records,1):
   s=dot(Q,self.key(k,i,v))
   if s>best:best=s;at=i
  return at
 def direct(self,records,key):
  for j in range(len(records)-1,-1,-1):
   k,v,x=records[j]
   if v and k==key:return j+1
  return 0
 def rounded(self,records,key,absent=()):
  """Certified rounded-softmax **semantic** result; no exp compute.
  It is not the original unrounded continuous attention value.
  Caller supplies actual bit payloads and same-width absent."""
  at=self.argmax(records,key)
  return absent if at==0 else records[at-1][2]

def masked_optimal(eps,n):
 """Exact positive weights (not logits) giving minimal same-key
 score range with always-present sentinel weight1 and hard
 equality mask; optimal w_i=tau^-1*sum previous incl sentinel."""
 eps=epsilon(eps);a=(1-eps)/eps
 if type(n)!=int or n<0:raise ValueError('horizon')
 W=[F(1)];z=F(1)
 for _ in range(n):
  x=a*z;W.append(x);z+=x
 return tuple(W)

def state_count(address_bits,value_bits,max_live):
 """Exact extensional last-write map count for all live states
 <=max_live, no free external tape or inaccessible keys."""
 if any(type(x)!=int or x<0 for x in(address_bits,value_bits,max_live)):raise ValueError('bit/scope')
 U=1<<address_bits
 if max_live>U:raise ValueError('live domain')
 return sum(comb(U,k)<<(value_bits*k)for k in range(max_live+1))
def fixed_state_bits(address_bits,value_bits,max_live):
 return (state_count(address_bits,value_bits,max_live)-1).bit_length()

def certify_weights(sentinel,matching,nonmatching_max,eps):
 """Sharp finite-horizon robust READ certificate for ANY fixed
 positive payload-independent weights. Each position can be a
 match or any nonmatch attaining supplied max, independently;
 payload bits arbitrary. Zero nonmatch max also covers hard mask.
 Actual source constraints may make failed witness unrealizable.
 """
 eps=epsilon(eps);w0=F(sentinel);m=tuple(map(F,matching));u=tuple(map(F,nonmatching_max))
 if w0<=0 or len(m)!=len(u)or any(x<=0 for x in m)or any(x<0 for x in u):raise ValueError('proper positive weight contract')
 total=sum(u,F(0));p=w0/(w0+total);winner=0;before=F(0)
 for j,(a,b)in enumerate(zip(m,u),1):
  total-=b # nonmatching maximum on strictly later positions
  q=a/(a+w0+before+total)
  if q<p:p=q;winner=j
  before+=max(a,b)
 return dict(certified=p>=1-eps,min_weight=p,worst_latest=winner)

