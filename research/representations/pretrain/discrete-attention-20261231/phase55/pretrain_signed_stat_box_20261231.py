"""Exact signed interval relaxation and actual SHN1 varint code
branch-and-bound. Fixed descriptor topology; all canonical rational
gauges within actual byte budget represented, no truth denominator."""
from signed_stat_proposal import *
from heapq import heappush,heappop
from math import gcd

@dataclass(frozen=True)
class I:
 lo:F
 hi:F
 def __post_init__(self):
  if self.lo>self.hi:raise ValueError("empty interval")
 def __add__(self,Y):
  Y=ir(Y);return I(self.lo+Y.lo,self.hi+Y.hi)
 __radd__=__add__
 def __neg__(self):return I(-self.hi,-self.lo)
 def __sub__(self,Y):return self+-ir(Y)
 def __rsub__(self,Y):return ir(Y)+-self
 def __mul__(self,Y):
  Y=ir(Y);A=(self.lo*Y.lo,self.lo*Y.hi,self.hi*Y.lo,self.hi*Y.hi);return I(min(A),max(A))
 __rmul__=__mul__
 def has(self,z=0):return self.lo<=z<=self.hi
 def proper(self):
  a=max(self.lo,Z);b=min(self.hi,O);return I(a,b)if a<=b else None
def ir(x):return x if isinstance(x,I)else I(F(x),F(x))
def imv(A,x):return tuple(sum((a*b for a,b in zip(row,x)),ir(0))for row in A)
def imm(A,B):return tuple(tuple(sum((x*y for x,y in zip(row,col)),ir(0))for col in zip(*B))for row in A)
def detI(A):
 if not A:return ir(1)
 return sum((((-1)**j)*A[0][j]*detI(tuple(row[:j]+row[j+1:]for row in A[1:]))for j in range(len(A))),ir(0))
def row_upper(C,P):
 """Exact ML over normalized interval-constrained row. Positive-count
 cells water-filled; zero-count cells only absorb residual capacity."""
 Q=tuple(x.proper()for x in P)
 if any(x is None for x in Q):return Z
 if sum((x.lo for x in Q),Z)>1 or sum((x.hi for x in Q),Z)<1:return Z
 J=tuple(i for i,n in enumerate(C)if n);K=tuple(i for i,n in enumerate(C)if not n)
 if not J:return O
 R=1-sum((Q[j].lo for j in K),Z);U=sum((Q[j].hi for j in J),Z)
 if U<=R:return prod((Q[j].hi**C[j]for j in J),start=O)
 # p_i=clip(C_i*t,interval). Breakpoints exact rational.
 V=tuple(sorted(set([Z]+[v/C[j]for j in J for v in (Q[j].lo,Q[j].hi)])))
 def p(t,j):return min(Q[j].hi,max(Q[j].lo,C[j]*t))
 def f(t):return sum((p(t,j)for j in J),Z)
 for a,b in zip(V,V[1:]):
  x,y=f(a),f(b)
  if x<=R<=y:
   t=a if x==y else a+(b-a)*(R-x)/(y-x)
   return prod((p(t,j)**C[j]for j in J),start=O)
 if f(V[0])==R:return prod((p(V[0],j)**C[j]for j in J),start=O)
 raise AssertionError("feasible interval simplex")

def uvlen(n):return max(1,(n.bit_length()+6)//7)
def zig(p):return 2*p if p>=0 else -2*p-1
def numlen(x):return uvlen(zig(x.numerator))+uvlen(x.denominator-1)
def uv(n):
 if n<0:raise ValueError
 a=bytearray()
 while n>=128:a.append((n&127)|128);n>>=7
 a.append(n);return bytes(a)
def num(p):return uv(zig(p.numerator))+uv(p.denominator-1)
@dataclass(frozen=True)
class D:
 pl:int
 ph:int
 ql:int
 qh:int
 def box(self):
  R=tuple(F(p,q)for p in (self.pl,self.ph)for q in (self.ql,self.qh));return I(min(R),max(R))
 def lower(self):
  p=0 if self.pl<=0<=self.ph else self.pl if self.pl>0 else self.ph
  # Any rational in coordinate interval has at least code of simplest
  # signed rational (Euclidean minimum abs numerator and denominator).
  v=self.box();return max(uvlen(zig(p))+uvlen(self.ql-1),numlen(simplest(v.lo,v.hi)))
 def tighten(self,B):
  p=0 if self.pl<=0<=self.ph else self.pl if self.pl>0 else self.ph
  a=B-uvlen(self.ql-1);b=B-uvlen(zig(p))
  if a<1 or b<1:return None
  n=1<<(7*a-1);q=1<<(7*b)
  l=max(self.pl,-n);h=min(self.ph,n-1);u=self.ql;v=min(self.qh,q)
  if l>h or u>v:return None
  if l==h==0:
   if not u<=1<=v:return None
   u=v=1
  return D(l,h,u,v)
 def point(self):
  if self.pl!=self.ph or self.ql!=self.qh:return None
  if gcd(abs(self.pl),self.ql)!=1:return False # canonical fraction only
  return F(self.pl,self.ql)
 def approx(self):
  I0=self.box();x=simplest(I0.lo,I0.hi)
  if self.pl<=x.numerator<=self.ph and self.ql<=x.denominator<=self.qh:return x
  return None
 def splits(self):
  if self.ph-self.pl>=self.qh-self.ql:
   m=(self.pl+self.ph)//2
   return D(self.pl,m,self.ql,self.qh),D(m+1,self.ph,self.ql,self.qh)
  m=(self.ql+self.qh)//2
  return D(self.pl,self.ph,self.ql,m),D(self.pl,self.ph,m+1,self.qh)

class Template:
 """Actual canonical SHN1 dictionary topology; metric mode separate
 (identity vs nonidentity) so no unsafe compression lower bound.
 const optional declaration, not ABI by default."""
 def __init__(self,A,d,ids,kinds,metric_mode=0,const=(),isometry_only=False):
  self.A=tuple(A);self.d=d;self.ids=tuple(ids);self.kinds=tuple(kinds);self.mode=metric_mode;self.const=tuple(const);self.isometry_only=bool(isometry_only);m=len(A);t=len(kinds)
  if d<1 or tuple(dict.fromkeys(ids))!=tuple(range(t))or len(ids)!=m or any(x not in("reset","affine")for x in kinds)or metric_mode not in(0,1):raise ValueError("canonical template")
  self.fields=d+sum(d+(d*d if x=="affine"else 0)for x in kinds)+m*(d+1)+(d*(d+1)//2 if metric_mode else 0)
  self.overhead=4+uvlen(d)+uvlen(m)+sum(uvlen(a)for a in A)+uvlen(t)+t+sum(uvlen(i)for i in ids)+1
 def extract(self,B):
  if B["alphabet"]!=self.A or len(B["init"])!=self.d:raise ValueError("model")
  V=list(B["init"]);U=tuple(dict.fromkeys(B["ops"]))
  if tuple(x[0]for x in U)!=self.kinds or tuple(U.index(x)for x in B["ops"])!=self.ids:raise ValueError("dictionary")
  for x in U:
   if x[0]=="affine":V.extend(v for r in x[1]for v in r);V.extend(x[2])
   else:V.extend(x[1])
  V.extend(v for w,c in B["readout"][:-1]for v in (w,)+c)
  if self.mode:V.extend(B["G"][i][j]for i in range(self.d)for j in range(i,self.d))
  return tuple(V)
 def pack(self,V):
  if len(V)!=self.fields:raise ValueError("fields")
  d=self.d;n=len(self.A);t=len(self.kinds);i=0
  def readn(k):
   nonlocal i
   x=V[i:i+k];i+=k;return b"".join(num(v)for v in x)
  z=b"SHN1"+uv(d)+uv(n)+b"".join(uv(a)for a in self.A)+readn(d)+uv(t)
  for x in self.kinds:z+=(b"\0"if x=="reset"else b"\1")+readn(d if x=="reset"else d*d+d)
  z+=b"".join(uv(i)for i in self.ids)+readn(n*(d+1))+bytes([self.mode])
  if self.mode:z+=readn(d*(d+1)//2)
  assert i==len(V)
  return z
 def ranges(self,B):
  R=B-self.overhead-2*(self.fields-1)
  if R<2:return None
  p=1<<(7*(R-1)-1);q=1<<(7*(R-1));return tuple(D(-p,p-1,1,q)for i in range(self.fields))
 def lower(self,V):return self.overhead+sum(x.lower()for x in V)
 def tighten(self,V,B):
  V=tuple(V)
  while True:
   L=self.lower(V)
   if L>B:return None
   X=tuple(x.tighten(B-L+x.lower())for x in V)
   if None in X:return None
   if X==V:return V
   V=X
 def decode_intervals(self,V):
  V=tuple(map(ir,V));d=self.d;i=0
  def take(n):
   nonlocal i
   q=V[i:i+n];i+=n;return q
  init=take(d);U=[]
  for x in self.kinds:
   if x=="reset":U.append((x,take(d)))
   else:U.append((x,tuple(take(d)for _ in range(d)),take(d)))
  R=[]
  for a in self.A:
   w=take(1)[0];c=take(d);R.append((w,c))
  R.append((1-sum((w for w,c in R),ir(0)),tuple(-sum((c[j]for w,c in R),ir(0))for j in range(d))))
  if self.mode:
   T={(i,j):take(1)[0]for i in range(d)for j in range(i,d)}
   G=tuple(tuple(T[min(i,j),max(i,j)]for j in range(d))for i in range(d))
  else:G=tuple(tuple(ir(int(j==k))for k in range(d))for j in range(d))
  assert i==len(V)
  return init,tuple(U),tuple(R),G
 def structural(self,S):
  op=dict(zip(self.A,self.ids));R=tuple(i for i,t in enumerate(self.kinds)if t=="reset");G,L=history_classes(S,op,R);return tied_upper(S,G,self.const),L
 def upper(self,S,V,*,metric_checks=True):
  z,U,R,G=self.decode_intervals(V)
  if any(not R[j][1][i].has()for j in self.const for i in range(self.d)):return Z
  if metric_checks:
   # Exact interval necessary SPD leading minors and invariance.
   for i in range(1,self.d+1):
    if detI(tuple(row[:i]for row in G[:i])).hi<=0:return Z
   for op in U:
    if op[0]=="affine":
     T=imm(imm(tuple(zip(*op[1])),G),op[1])
     V=tuple(tuple(a-b for a,b in zip(x,y))for x,y in zip(G,T))
     if self.isometry_only:
      if any(not x.has()for row in V for x in row):return Z
     else:
      # Current loader allows all G-contractions, not merely
      # isometries. PSD residual necessary signs, no equality prune.
      if any(V[i][i].hi<0 for i in range(self.d)):return Z
      if any(detI(tuple(row[:i]for row in V[:i])).hi<0 for i in range(1,self.d+1)):return Z
  Q={():z};p=O;L=Counter()
  for h in S.hist:
   if h:
    op=U[self.ids[S.ids[h[-1]]]];a=Q[h[:-1]]
    Q[h]=op[1]if op[0]=="reset"else tuple(x+y for x,y in zip(imv(op[1],a),op[2]))
   a=Q[h];w=tuple(b+sum((c*x for c,x in zip(C,a)),ir(0))for b,C in R)
   p*=row_upper(S.C[h],w)
   if not p:return Z
  return p

def decode_law(w):
 try:return read(w)
 except (ValueError,IndexError,StopIteration,ZeroDivisionError,AssertionError):return None
def exact_law(S,w,const=()):
 B=decode_law(w)
 if B is None:return None
 return score_law(S,B,const)
def score_law(S,B,const=()):
 if B["alphabet"]!=S.A or not certified(B)or any(any(B["readout"][j][1])for j in const):return None
 states={():B["init"]};z=O
 for h in S.hist:
  if h:states[h]=advance(B,states[h[:-1]],S.ids[h[-1]])
  q=raw_prob(B,states[h])
  if sum(q,Z)!=1 or any(x<0 for x in q):raise AssertionError("certificate")
  z*=power(q,S.C[h])
 return z

def search(T,S,inc,cap,*,node_cap=None,delta=None,domains=None,full_score=None,proposal_wires=()):
 """Exact finite code search inside declared canonical template/
 ellipsoid certificate class. No invented denominators. Other
 templates, noncertified general signed laws, confidence-excluded
 models NOT covered by this result. On cutoff retain admissible gap."""
 inc=F(inc);C=F(0)if delta is None else S.confidence(delta);cap=min(cap,max_code_bytes(S.saturated,inc));U,L=T.structural(S);log=Counter(L);Q=[];serial=0;best=(inc,b"")
 if U<C:return best,inc,dict(log,confidence_excluded=True)
 def offer(w):
  nonlocal best
  if len(w)>cap:return
  B0=decode_law(w)
  log["full_candidates"]+=1
  if B0 is None:return
  try:v=T.extract(B0)
  except ValueError:return
  if T.pack(v)!=w:return
  if T.isometry_only and any(mm(mm(tr(x[1]),B0["G"]),x[1])!=B0["G"]for x in B0["ops"]if x[0]=="affine"):return
  if domains is not None and any(not (a.pl<=x.numerator<=a.ph and a.ql<=x.denominator<=a.qh)for a,x in zip(domains,v)):return
  p=score_law(S,B0,T.const)
  if p is None or p<C:return
  if full_score is not None:
   q=F(full_score(w))
   if not 0<=q<=p:raise ValueError("projection upper")
  else:q=p
  q/=1<<(8*len(w))
  if q>best[0]:best=q,w
 for w in proposal_wires:offer(w)
 def push(V):
  nonlocal serial
  V=T.tighten(V,cap)
  if V is None:log["code_excluded"]+=1;return
  B=T.lower(V);H=min(U,T.upper(S,tuple(x.box()for x in V)));log["bounds"]+=1
  if H<C:log["confidence_excluded"]+=1;return
  p=H/F(1<<(8*B))
  if p<=best[0]:log["paid_excluded"]+=1;return
  serial+=1;heappush(Q,(-p,serial,V))
 R=T.ranges(cap)if domains is None else domains
 if R is not None:push(R)
 while Q and (node_cap is None or log["nodes"]<node_cap):
  p,i,V=heappop(Q)
  if -p<=best[0]:continue
  log["nodes"]+=1;P=tuple(x.point()for x in V)
  if any(x is False for x in P):continue
  if all(x is not None for x in P):
   offer(T.pack(P));continue
  a=tuple(x.approx()for x in V)
  if all(x is not None for x in a):offer(T.pack(a))
  j=max((i for i,x in enumerate(V)if x.point()is None),key=lambda i:max(V[i].ph-V[i].pl,V[i].qh-V[i].ql));D0=V[j]
  for R in D0.splits():push(V[:j]+(R,)+V[j+1:])
 return best,max(best[0],-Q[0][0]if Q else best[0]),dict(log,queued=len(Q),cap=cap,confidence_restricted=delta is not None,complete=not Q or -Q[0][0]<=best[0])

def topology_search(S,d,inc,cap,*,metric_mode=0,const_affine=False,isometry_only=False,delta=None,node_cap=None):
 """All canonical operation partitions/tags at fixed dimension and
 metric encoding, branch on actual alphabet IDs. Partial unknown
 operations distinct placeholders, no equality asserted. Structural
 upper monotone under adding forced updates/resets/constant readout.
 Output concrete templates with their valid upper, not numeric fit.
 Second return is bound only for unprocessed partial queue (output
 templates still require numeric search)."""
 m=len(S.A);cap=min(cap,max_code_bytes(S.saturated,inc));C=Z if delta is None else S.confidence(delta);Q=[];L=Counter();out=[];serial=0
 def push(ids,kinds):
  nonlocal serial
  t=len(kinds);n=len(ids);P=ids+tuple(range(t,t+m-n));op=dict(zip(S.A,P));R=tuple(i for i,x in enumerate(kinds)if x=="reset")
  G,k=history_classes(S,op,R);L.update(k);const=tuple(j for j,i in enumerate(ids)if const_affine and kinds[i]=="affine")
  U=tied_upper(S,G,const);L["structural_bounds"]+=1
  if U<C:L["confidence_excluded"]+=1;return
  r=max(1,t);h=4+uvlen(d)+uvlen(m)+sum(uvlen(a)for a in S.A)+uvlen(r)+r+sum(uvlen(i)for i in ids)+m-n+1
  f=d+m*(d+1)+(d*(d+1)//2 if metric_mode else 0)+sum(d+(d*d if x=="affine"else 0)for x in kinds)+(d if not t else 0)
  B=h+2*f;p=U/F(1<<(8*B))
  if B>cap or p<=inc:L["paid_or_code_excluded"]+=1;return
  serial+=1;heappush(Q,(-p,serial,ids,kinds,U))
 push((),())
 while Q and(node_cap is None or L["nodes"]<node_cap):
  p,i,ids,kinds,U=heappop(Q);L["nodes"]+=1
  if len(ids)==m:
   const=tuple(j for j,i in enumerate(ids)if const_affine and kinds[i]=="affine");out.append((Template(S.A,d,ids,kinds,metric_mode,const,isometry_only),U));continue
  for j in range(len(kinds)):push(ids+(j,),kinds)
  for k in ("reset","affine"):push(ids+(len(kinds),),kinds+(k,))
 return tuple(out),max((inc,)+tuple(-q[0]for q in Q)),dict(L,complete=not Q,queued=len(Q),templates=len(out),cap=cap)
