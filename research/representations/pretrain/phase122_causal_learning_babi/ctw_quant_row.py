"""Native proper binary probability rows: three actual self-delimiting
encodings, exact rational rectangle optimization without enumerating tickets.
No data or learned target denominator is assumed."""
from ctw_mdl import Score,Scorer,log2int,uv,ul,vi,F,Refuse
from math import gcd
from collections import Counter
from functools import lru_cache

ODD,DYADIC,RATIONAL=0,1,2

def normalize(w):
 a,b=w
 if type(a)!=int or type(b)!=int or min(a,b)<=0:raise ValueError("positive integer odds")
 g=gcd(a,b);return a//g,b//g
def row_wire(w):
 a,b=normalize(w);D=a+b;Q=[(RATIONAL,uv(a-1)+uv(b-1))]
 if a&b&1:Q.append((ODD,uv((a-1)//2)+uv((b-1)//2)))
 if not D&(D-1):
  # Coprime dyadic: b odd, b in 1..D-1. Index bitlen exactly precision.
  assert b&1;Q.append((DYADIC,uv(D//2+(b-1)//2)))
 return min(Q,key=lambda x:(len(x[1]),x[0]))
def read_row(s,i,mode):
 start=i;x,i=vi(s,i)
 if mode==DYADIC:
  if not x:raise ValueError("dyadic index")
  D=1<<x.bit_length();b=2*(x-D//2)+1;w=(D-b,b)
 elif mode in(ODD,RATIONAL):
  y,i=vi(s,i);w=(2*x+1,2*y+1)if mode==ODD else (x+1,y+1)
 else:raise ValueError("row mode")
 if normalize(w)!=w or row_wire(w)!=(mode,s[start:i]):raise ValueError("noncanonical odds")
 return w,i
def row_score(S,C,w,fee=0):
 a,b=w
 if min(a,b)<0 or sum(C)and not a+b:raise ValueError("mass")
 if not sum(C):return Score(0,0,fee)
 d=a+b;u,v=log2int(d,S.b);lo=hi=0;T=[]
 for c,p in zip(C,w):
  if c:
   if p<=0:raise ValueError("positive used probability")
   l,h=log2int(p,S.b);lo+=c*(u-h);hi+=c*(v-l);T.extend(((p,c),(d,-c)))
 return Score(max(0,lo),hi,fee,tuple(T))
def entropy_ticks(S,C):
 q=row_score(S,C,C);return q.lo,q.hi

def floor_sum(n,m,a,b):
 """sum_{i=0}^{n-1} floor((a*i+b)/m), nonnegative ints, Euclidean."""
 if min(n,a,b)<0 or m<=0:raise ValueError("floor sum")
 ans=0
 while True:
  q,a=divmod(a,m);ans+=q*n*(n-1)//2
  q,b=divmod(b,m);ans+=q*n
  y=a*n+b
  if y<m:return ans
  n,b=divmod(y,m);m,a=a,m

def lattice_count(A,B,r,step,strict=False):
 """#(a,b) with 1≤a≤A,1≤b≤B in 1+step*N, b/a≤r (or <).
 Rectangular clipping and one floor-sum, counts unreduced points."""
 if step not in(1,2)or min(A,B)<0:raise ValueError("lattice")
 r=F(r)
 if r<=0 or not A or not B:return 0
 nx=(A-1)//step+1;ny=(B-1)//step+1;p,q=r.numerator,r.denominator
 d=q*step;u=p*step;v=p+q*(step-1)-int(strict)
 # count each denominator = min(ny, floor((u*i+v)/d)); v≥0.
 cut=max(0,min(nx,(d*ny-v+u-1)//u))
 return floor_sum(cut,d,u,v)+(nx-cut)*ny

def direct_predecessor(A,B,r,step,axis='den'):
 """Scan a, largest allowed b at or below r; exact low-work reference."""
 r=F(r);best=None
 if axis=="den":
  for a in range(1,A+1,step):
   b=min(B,(r.numerator*a)//r.denominator);b-=((b-1)%step)
   if b>=1 and (best is None or b*best[0]>best[1]*a):best=(a,b)
 elif axis=="num":
  for b in range(1,B+1,step):
   a=max(1,(b*r.denominator+r.numerator-1)//r.numerator);a+=(1-a)%step
   if a<=A and (best is None or b*best[0]>best[1]*a):best=(a,b)
 else:raise ValueError("scan axis")
 return normalize(best)if best else None

def predecessor(A,B,r,step,log=None,force=None):
 """Nearest representable odds b/a≤r. Two representations: denominator
 scan, or floor-sum bisection avoiding a×b enumeration. Named-work
 selector (conservative proxy), no empirical input fit."""
 log=Counter()if log is None else log;r=F(r)
 if min(A,B)<1 or r<=0:return None
 A=1+step*((A-1)//step);B=1+step*((B-1)//step)
 if r>=B:return 1,B
 if r<F(1,A):return None
 a,b=r.denominator,r.numerator
 if a<=A and b<=B and (a-1)%step==(b-1)%step==0:
  log["exact_target"]+=1;return a,b
 # Bisection needs ≤ bit_length(B*A²)+1 splits and recovery
 # log2(A). Each Euclidean count costs ≤2*bitlength of positive
 # modulus after all dyadic bisections (worst named divisions).
 rounds=(B*A*A).bit_length()+1;recover=A.bit_length()+1
 # Two floor counts/recovery; exact scan has one division/denom.
 denom_bits=r.denominator.bit_length()+rounds+step.bit_length()
 proxy=(rounds+2*recover+3)*(6*denom_bits+5)
 n=(min(A,B)-1)//step+1;axis="den"if A<=B else "num"
 use=force or (("scan"if axis=="den"else"scan_num")if n<=proxy else"floor")
 if use in("scan","scan_num"):
  axis="den"if use=="scan"else"num";log["scan_"+axis]+=( (A if axis=="den"else B)-1)//step+1
  return direct_predecessor(A,B,r,step,axis)
 if use!="floor":raise ValueError("search method")
 def cnt(a,x):
  log["floor_counts"]+=1;return lattice_count(a,B,x,step)
 C=cnt(A,r)
 if not C:return None
 lo=F(0);hi=min(r,F(B));sep=F(1,A*A)
 while hi-lo>=sep:
  m=(lo+hi)/2
  if cnt(A,m)<C:lo=m
  else:hi=m
  log["bisect"]+=1
 # Each distinct reduced rational denominator ≤A, so separation
 # ≥1/A². Exactly one distinct ratio in (lo,hi]. Recover smallest
 # allowed denominator via the same prefix-count oracle.
 l=1;h=(A-1)//step+1
 while l<h:
  m=(l+h)//2;z=1+step*(m-1)
  if cnt(z,hi)>cnt(z,lo):h=m
  else:l=m+1
 a=1+step*(l-1);b=min(B,hi.numerator*a//hi.denominator);b-=((b-1)%step)
 if b<1 or not lo<F(b,a)<=hi:raise AssertionError("fraction recovery")
 w=normalize((a,b));assert (w[0]-1)%step==(w[1]-1)%step==0 and w[0]<=A and w[1]<=B
 return w

def neighbors(C,A,B,step,log=None):
 c0,c1=C
 if not c1:return ((1+step*((A-1)//step),1),)
 if not c0:return ((1,1+step*((B-1)//step)),)
 r=F(c1,c0);u=predecessor(A,B,r,step,log);v=predecessor(B,A,1/r,step,log)
 return tuple(dict.fromkeys(t for t in (u,None if v is None else (v[1],v[0]))if t is not None))
def dyadic_neighbors(C,m):
 D=1<<(7*m);n=sum(C)
 if not n:return ((1,1),)
 a=(C[1]*D)//n
 return tuple(dict.fromkeys(normalize((D-t,t))for t in(max(1,min(D-1,a)),max(1,min(D-1,a+1)))))
def candidates(C,B,log):
 """One exact raw maximizer per side of each allowed representation
 box is sufficient for all actual-byte Pareto optima. Dyadic grids
 nested. No candidate needs to use exactly the nominal rectangle."""
 if B<1:return
 seen=set()
 def fresh(w):
  w=normalize(w)
  if w not in seen and len(row_wire(w)[1])<=B:seen.add(w);return w
 for m in range(1,B+1):
  for w in dyadic_neighbors(C,m):
   v=fresh(w)
   if v is not None:yield v
 if not all(C):return # pure: dyadic grid strictly dominates all same-fee ratios
 for total in range(2,B+1):
  for i in range(1,total):
   j=total-i
   # Even/odd parity is a representation choice, not imposed on law.
   for mode,step in ((ODD,2),(RATIONAL,1)):
    A=step*((1<<(7*i))-1)+1;B0=step*((1<<(7*j))-1)+1
    for w in neighbors(C,A,B0,step,log):
     v=fresh(w)
     if v is not None:yield v
class RowOptimizer:
 def __init__(self,S,byte_cap=None,cache_cap=None):
  if byte_cap is not None and byte_cap<1:raise ValueError("row byte cap")
  if S.price<=0 and byte_cap is None:raise ValueError("unbounded zero-price representation")
  self.S=S;self.cap=byte_cap;self.cache_cap=cache_cap;self.cache={};self.log=Counter()
 def fit(self,C):
  C=tuple(C)
  if len(C)!=2 or any(type(c)!=int or c<0 for c in C):raise ValueError("counts")
  self.log["queries"]+=1
  if C in self.cache:self.log["cache_hits"]+=1;return self.cache[C]
  S=self.S;B=self.cap
  if not sum(C):w=(1,1);q=row_score(S,C,w,len(row_wire(w)[1]));return self.keep(C,(q,w))
  # Mixed empirical distribution is exactly rational, and any larger
  # row fee cannot improve raw likelihood. For ANY binary empirical
  # p choose lattice ticket t in [(D-1)*p1,(D-1)*p1+1], clipped to
  # positive 1..D-1 (possible even pure). q_i >= (1-1/D)*p_i.
  # Raw regret <= N*log2(D/(D-1)) < 2N/(D-1); choose m so this
  # is < one extra byte price, excluding every wider representation.
  if all(C):
   m=len(row_wire(normalize(C))[1]);B=m if B is None else min(B,m)
  if S.price>0:
   r=2*sum(C)/S.price;T=r.numerator//r.denominator+2;m=max(1,((T-1).bit_length()+6)//7);B=m if B is None else min(B,m)
  # Jeffreys mean is another always-positive incumbent with empirical
  # entropy regret < log2(e), bounds actual price still further.
  U=[(1,1),normalize((2*C[0]+1,2*C[1]+1)),*dyadic_neighbors(C,1)]
  if all(C):U.append(normalize(C))
  v=None
  for w in U:
   m=len(row_wire(w)[1])
   if B is not None and m>B:continue
   q=row_score(S,C,w,m)
   if v is None or S.compare(q,v[0])>0:v=q,w
  assert v is not None
  if S.price>0:
   H=entropy_ticks(S,C)[0];q=v[0]
   # (H_lo+lambda*m)>incumbent upper => impossible; equality allowed.
   bound=(F(q.hi-H,S.Q)+S.price*q.byte)/S.price
   m=bound.numerator//bound.denominator
   B=m if B is None else min(B,m)
  assert B is not None and B>=1
  for w in candidates(C,B,self.log):
   m=len(row_wire(w)[1]);q=row_score(S,C,w,m);self.log["scored"]+=1
   if S.compare(q,v[0])>0:v=q,w
  self.log["max_fee_cap"]=max(self.log["max_fee_cap"],B);return self.keep(C,v)
 def keep(self,C,v):
  if self.cache_cap is None or len(self.cache)<self.cache_cap:self.cache[C]=v
  return v

def row_frontier(S,C,B,candidate_cap=None):
 """Exact fixed-byte cap nondominated rows, using a zero-price scorer."""
 if S.price!=0 or B<1:raise ValueError("raw frontier")
 if not sum(C):B=1
 elif all(C):B=min(B,len(row_wire(normalize(C))[1]))
 elif candidate_cap is not None and B>candidate_cap:raise Refuse("pure row frontier cap")
 best={};L=Counter()
 for w in candidates(C,B,L):
  L["scored"]+=1
  if candidate_cap is not None and L["scored"]>candidate_cap:raise Refuse("row candidate cap")
  m=len(row_wire(w)[1]);q=row_score(S,C,w,m)
  if m not in best or S.compare(q,best[m][0])>0:best[m]=q,w
 V=[];a=None
 for m,v in sorted(best.items()):
  if a is None or S.compare(v[0],a[0])>0:V.append(v);a=v
 return tuple(V),dict(L)

