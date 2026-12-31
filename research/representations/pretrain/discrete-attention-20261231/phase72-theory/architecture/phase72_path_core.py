"""Lexical stochastic closure (LCE1). Independent per-edge draws.
Generic raw feature profile, proper stochastic left fold, explicit readout.
All-use shared prefix DAG, transactional candidate cache and reverse credit.
Joint sparse bilinear birth from weak pair residual; no fixed semantics.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import Counter,defaultdict
from functools import reduce
from math import gcd,lcm,log2
from itertools import product
from time import perf_counter
"""Exact observable shallow closure, independent lexical draws.
Finite population laws only; empirical samples need separate uncertainty.
No corpus/generator/semantic labels. Left fold is explicit unless associativity verified.
"""
from fractions import Fraction as F
from itertools import product

def vec(x):return tuple(map(F,x))
def zero(n):return (F(0),)*n
def sub(a,b,k=1):return tuple(x-k*y for x,y in zip(a,b))
def add(a,b,k=1):return tuple(x+k*y for x,y in zip(a,b))
def scale(a,k):return tuple(k*x for x in a)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def outer(a,b):return tuple(x*y for x in a for y in b)
def proper(a):
 a=vec(a)
 if not a or min(a)<0 or sum(a)!=1:raise ValueError('proper stochastic row')
 return a
def mix(A,w):
 d=sum(w)
 if d<=0 or any(p<=0 for p in w)or len(A)!=len(w):raise ValueError('positive mixture')
 return tuple(sum(p*r[j]for p,r in zip(w,A))/d for j in range(len(A[0])))


def multiply(a,b,K):
 H=len(a)
 if len(b)!=H or len(K)!=H*H:raise ValueError('composition width')
 out=[F(0)]*H
 for i,u in enumerate(a):
  if not u:continue
  for j,v in enumerate(b):
   if not v:continue
   for k,w in enumerate(K[i*H+j]):
    if w:out[k]+=u*v*w
 return tuple(out)
def readout(a,R):
 return tuple(sum(u*r[j]for u,r in zip(a,R))for j in range(len(R[0])))
from phase72_common import put,get
from phase72_common import field,readfield

def primitive(q):
 q=proper(q);D=lcm(*(x.denominator for x in q));a=tuple(int(x*D)for x in q);g=reduce(gcd,a)
 return tuple(x//g for x in a)
def rowwire(q):
 a=primitive(q);z=[(i,v)for i,v in enumerate(a)if v]
 u=b'\x00'+put(len(z))+b''.join(put(i)+put(v)for i,v in z)
 v=b'\x01'+b''.join(put(x)for x in a)
 return min((u,v),key=lambda z:(len(z),z))
def rowread(w,n):
 p=1;a=[]
 if w[0]==0:
  m,p=get(w,p);a=[0]*n;last=-1
  for _ in range(m):
   i,p=get(w,p);v,p=get(w,p)
   if not last<i<n or v<=0:raise ValueError('sparse row')
   a[i]=v;last=i
 elif w[0]==1:
  for _ in range(n):v,p=get(w,p);a.append(v)
 else:raise ValueError('row form')
 q=proper(tuple(F(v,sum(a))for v in a))
 if p!=len(w)or rowwire(q)!=w:raise ValueError('canonical rational row')
 return q
def bankwire(rows):
 W=tuple(rowwire(r)for r in rows);D=tuple(sorted(set(W)));I={w:i for i,w in enumerate(D)}
 a=b'\x00'+b''.join(field(w)for w in W)
 b=b'\x01'+put(len(D))+b''.join(field(w)for w in D)+b''.join(put(I[w])for w in W)
 return min((a,b),key=lambda w:(len(w),w))
def bankread(w,count,width):
 p=1;A=[]
 if w[0]==0:
  for _ in range(count):z,p=readfield(w,p);A.append(rowread(z,width))
 elif w[0]==1:
  n,p=get(w,p);D=[]
  for _ in range(n):z,p=readfield(w,p);D.append(rowread(z,width))
  for _ in range(count):j,p=get(w,p);A.append(D[j])
 else:raise ValueError('row bank form')
 if p!=len(w)or bankwire(A)!=w:raise ValueError('canonical row bank')
 return tuple(A)
def eye(H):return tuple(tuple(F(i==j)for j in range(H))for i in range(H))
def opwire(K,H):
 # All actual offered constant defaults compared by exact wire lengths
 # with no H^4 materialized repeated tables. Dense/shared, left/right.
 W=tuple(rowwire(r)for r in K);cost=[len(put(i))+len(field(w))for i,w in enumerate(W)]
 A=[b'\x00'+field(bankwire(K))];I=eye(H);cnt=Counter(W);s=defaultdict(int)
 for w,c in zip(W,cost):s[w]+=c
 total=sum(cost);best=min(1+len(field(w))+len(put(len(W)-cnt[w]))+total-s[w]for w in cnt)
 w=min((w for w in cnt if 1+len(field(w))+len(put(len(W)-cnt[w]))+total-s[w]==best),key=field)
 n=len(W)-cnt[w]
 A.append(b'\x01'+field(w)+put(n)+b''.join(put(i)+field(z)for i,z in enumerate(W)if z!=w))
 for k,Q in ((2,tuple(I[i]for i,j in product(range(H),repeat=2))),(3,tuple(I[j]for i,j in product(range(H),repeat=2)))):
  E=[(i,W[i])for i,r in enumerate(K)if r!=Q[i]]
  A.append(bytes([k])+put(len(E))+b''.join(put(i)+field(w)for i,w in E))
 return min(A,key=lambda z:(len(z),z))
def opread(w,H):
 p=1;k=w[0]
 if k==0:z,p=readfield(w,p);K=bankread(z,H*H,H)
 else:
  I=eye(H)
  if k==1:z,p=readfield(w,p);K=[rowread(z,H)]*(H*H)
  elif k==2:K=[I[i]for i,j in product(range(H),repeat=2)]
  elif k==3:K=[I[j]for i,j in product(range(H),repeat=2)]
  else:raise ValueError('operation form')
  n,p=get(w,p);last=-1
  for _ in range(n):
   i,p=get(w,p);z,p=readfield(w,p);q=rowread(z,H)
   if not last<i<H*H or K[i]==q:raise ValueError('sparse operation')
   last=i;K[i]=q
  K=tuple(K)
 if p!=len(w)or opwire(K,H)!=w:raise ValueError('canonical operation')
 return K

@dataclass
class Model:
 H:int
 B:tuple
 E0:tuple
 E:dict
 K:tuple
 R:tuple
 def validate(self):
  h=self.H;c=len(self.B)
  proper(self.B);proper(self.E0)
  if type(h)!=int or h<1 or len(self.E0)!=h or len(self.K)!=h*h or len(self.R)!=h or any(not isinstance(f,bytes)or not f or len(q)!=h or proper(q)!=q or q==self.E0 for f,q in self.E.items())or any(len(q)!=h or proper(q)!=q for q in self.K)or any(len(q)!=c or proper(q)!=q for q in self.R):raise ValueError('LCE1 dimensions/proper rows')
 def prefix(self):
  self.validate()
  return b'LCE1'+put(self.H)+put(len(self.B))+field(rowwire(self.B))+field(rowwire(self.E0))+put(len(self.E))+b''.join(field(f)+field(rowwire(q))for f,q in sorted(self.E.items()))+field(opwire(self.K,self.H))
 def wire(self):return self.prefix()+field(bankwire(self.R))
 @classmethod
 def read(cls,w):
  if w[:4]!=b'LCE1':raise ValueError('LCE1')
  h,p=get(w,4);c,p=get(w,p);z,p=readfield(w,p);B=rowread(z,c);z,p=readfield(w,p);E0=rowread(z,h);n,p=get(w,p);E={}
  for _ in range(n):
   f,p=readfield(w,p);z,p=readfield(w,p)
   if f in E:raise ValueError('duplicate feature')
   E[f]=rowread(z,h)
  z,p=readfield(w,p);K=opread(z,h);z,p=readfield(w,p);R=bankread(z,h,c)
  M=cls(h,B,E0,E,K,R)
  if p!=len(w)or M.wire()!=w:raise ValueError('canonical LCE1')
  return M
 def edge(self,p):
  out=zero(self.H)
  for f,n in p:out=add(out,self.E.get(f,self.E0),n)
  return scale(out,F(1,sum(n for f,n in p)))
 def path(self,w):
  if not w:return self.B
  u=self.edge(w[0])
  for p in w[1:]:u=multiply(u,self.edge(p),self.K)
  return readout(u,self.R)

def profile(x):
 """Opaque raw features and positive integer multiplicity; no vocabulary.
 Empty profile explicitly uses neutral unknown sentinel b'\0' upstream.
 """
 a=Counter()
 for f,n in x:
  if not isinstance(f,bytes)or not f or type(n)!=int or n<=0:raise ValueError('raw feature profile')
  a[f]+=n
 if not a:raise ValueError('nonempty feature profile')
 g=reduce(gcd,a.values());return tuple(sorted((f,n//g)for f,n in a.items()))

def descriptors(R):
 # Each descriptor: iterable of (ordered edge profiles, positive path count).
 # Empty descriptor => base fallback. All alternatives weighted explicitly.
 A=[]
 for D in R:
  z=Counter()
  for w,n in D:
   if not w or type(n)!=int or n<=0:raise ValueError('path alternative')
   z[tuple(profile(p)for p in w)]+=n
  g=reduce(gcd,z.values())if z else 1
  A.append(tuple(sorted((w,n//g)for w,n in z.items())))
 return tuple(A)

class Bank:
 def __init__(self,R,deadline=None,record_cap=None):
  self.D=descriptors(R);self.edges=[];self.nodes=[];self.roots=[];self.inc=defaultdict(set);E={};N={}
  nrecords=0
  for d in self.D:
   r=Counter()
   for w,n in d:
    a=-1
    for p in w:
     if deadline is not None and perf_counter()>=deadline:raise TimeoutError('shared lexical path prep')
     if p not in E:
      e=E[p]=len(self.edges);self.edges.append(p);nrecords+=len(p)
      for f,v in p:self.inc[f].add(e)
     e=E[p];k=(a,e)
     if k not in N:N[k]=len(self.nodes);self.nodes.append(k);nrecords+=1
     a=N[k]
     if record_cap is not None and nrecords>record_cap:raise MemoryError('named path/feature records')
    r[a]+=n
   self.roots.append(tuple(sorted(r.items())))
  self.base=None;self.candidate=None;self.stats=None
 def evaluate(self,M,deadline=None,bits_cap=None):
  self.candidate=None;M.validate()
  old=self.base;compatible=old is not None and M.H==old[0].H and len(M.B)==len(old[0].B)
  P=old[0]if compatible else None;K=M.H
  if compatible:
   changed=set(M.E)|set(P.E);changed={f for f in changed if M.E.get(f,M.E0)!=P.E.get(f,P.E0)}
   ec=set(range(len(self.edges)))if M.E0!=P.E0 else set().union(*(self.inc.get(f,set())for f in changed))
   kc=tuple(i for i,(a,b)in enumerate(zip(M.K,P.K))if a!=b)
  else:ec=set(range(len(self.edges)));kc=()
  uv=[];bad=[];ree=0
  for e,p in enumerate(self.edges):
   if deadline is not None and perf_counter()>=deadline:raise TimeoutError('edge bank')
   u=M.edge(p)if e in ec else old[1][e]
   if bits_cap is not None and any(x.numerator.bit_length()+x.denominator.bit_length()>bits_cap for x in u):raise MemoryError('named edge rational width')
   uv.append(u);different=not compatible or u!=old[1][e];bad.append(different);ree+=e in ec
  v=[];dirty=[];full=delta=reuse=0
  for i,(a,e)in enumerate(self.nodes):
   if deadline is not None and perf_counter()>=deadline:raise TimeoutError('shared path chart')
   if a<0:u=uv[e]
   elif not compatible or bad[e]or dirty[a]:u=multiply(v[a],uv[e],M.K);full+=1
   elif kc:
    # Exact signed hybrid row delta with unchanged operands; all-use.
    u=old[2][i]
    for k in kc:
     x,y=divmod(k,K);w=v[a][x]*uv[e][y]
     if w:u=add(add(u,P.K[k],-w),M.K[k],w)
    delta+=1
   else:u=old[2][i];reuse+=1
   if min(u)<0 or sum(u)!=1:raise ArithmeticError('proper stochastic path')
   if bits_cap is not None and any(x.numerator.bit_length()+x.denominator.bit_length()>bits_cap for x in u):raise MemoryError('named path rational width')
   v.append(u);dirty.append(not compatible or u!=old[2][i])
  Q=[]
  for D in self.roots:
   if not D:Q.append(M.B);continue
   y=zero(len(M.B));n=sum(w for r,w in D)
   for a,w in D:y=add(y,readout(v[a],M.R),F(w,n))
   Q.append(proper(y))
  self.candidate=(Model.read(M.wire()),tuple(uv),tuple(v),tuple(Q));self.stats=dict(edges=len(uv),recomputed_edges=ree,nodes=len(v),full=full,delta=delta,reuse=reuse)
  return tuple(Q),dict(self.stats)
 def commit(self):
  if self.candidate is None:raise ValueError('no candidate')
  self.base=self.candidate;self.candidate=None
 def credit(self,G,*,candidate=False,deadline=None):
  """Exact reverse derivatives/counts for arbitrary nonnegative upstream
  gradient G[d,y] of log-score wrt proper descriptor q[d,y].
  For ordinary conditional counts G=count/q; raw upstream may use SIO
  posterior probability / emitted event mass. No tied persistent draws.
  """
  W=self.candidate if candidate else self.base
  if W is None:raise ValueError('no evaluated model')
  M,U,V,Q=W;H=M.H;C=len(M.B)
  G=tuple(tuple(map(F,g))for g in G)
  if len(G)!=len(self.roots)or any(len(g)!=C or min(g)<0 for g in G):raise ValueError('positive upstream credit')
  A=[zero(H)for v in V];D=[zero(H)for u in U];R=[[F(0)]*C for _ in range(H)]
  K=[[F(0)]*H for _ in range(H*H)];E=defaultdict(lambda:[F(0)]*H)
  gR=[[F(0)]*C for _ in range(H)];gK=[[F(0)]*H for _ in range(H*H)];gE=defaultdict(lambda:[F(0)]*H)
  for roots,g in zip(self.roots,G):
   if not roots:continue
   n=sum(w for a,w in roots)
   for a,w in roots:
    p=F(w,n);A[a]=add(A[a],tuple(dot(r,g)for r in M.R),p)
    for i in range(H):
     for y in range(C):
      w0=p*V[a][i]*g[y];gR[i][y]+=w0;R[i][y]+=w0*M.R[i][y]
  for a in range(len(V)-1,-1,-1):
   if deadline is not None and perf_counter()>=deadline:raise TimeoutError('exact reverse shared path credit')
   parent,e=self.nodes[a];g=A[a]
   if parent<0:D[e]=add(D[e],g);continue
   x=V[parent];y=U[e];p=[F(0)]*H;q=[F(0)]*H
   for i,j in product(range(H),repeat=2):
    k=i*H+j;r=M.K[k];t=dot(r,g);p[i]+=y[j]*t;q[j]+=x[i]*t
    w=x[i]*y[j]
    if w:
     for c in range(H):
      gK[k][c]+=w*g[c];K[k][c]+=w*r[c]*g[c]
   A[parent]=add(A[parent],p);D[e]=add(D[e],q)
  for e,p in enumerate(self.edges):
   n=sum(w for f,w in p)
   for f,w in p:
    r=M.E.get(f,M.E0);q=E[f];z=gE[f]
    for j in range(H):
     x=F(w,n)*D[e][j];z[j]+=x;q[j]+=r[j]*x
  return dict(E={f:tuple(q)for f,q in E.items()},K=tuple(map(tuple,K)),R=tuple(map(tuple,R)),
   grad_E={f:tuple(q)for f,q in gE.items()},grad_E0=tuple(sum(q[j]for f,q in gE.items()if f not in M.E)for j in range(H)),
   grad_K=tuple(map(tuple,gK)),grad_R=tuple(map(tuple,gR)),edge_adj=tuple(D),path_adj=tuple(A))

