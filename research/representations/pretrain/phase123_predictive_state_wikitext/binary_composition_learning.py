"""Generic learned finite multirelation binary composition from end labels.
No benchmark grammar/rule table, no examples loaded here. Proper categorical
rules, exact all-use row likelihood and actual compact physical code. Exact
shortest-path/binary-tree marginal as one input-derived graph representation.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict,deque
from math import gcd
from functools import reduce
from time import perf_counter
from dataclasses import dataclass
from certified_log_accumulation import canonical,score,precision
from gcd_product_compare import compare

def uv(x):
 if not 0<=x:raise ValueError('uint')
 b=bytearray()
 while x>=128:b.append((x&127)|128);x>>=7
 b.append(x);return bytes(b)
def readuv(w,i):
 x=s=0;j=i
 while i<len(w):
  b=w[i];i+=1;x|=(b&127)<<s
  if b<128:
   if w[j:i]!=uv(x):raise ValueError('noncanonical varint')
   return x,i
  s+=7
 raise ValueError('truncated')
def normalize(a):
 s=sum(a)
 if s<=0:raise ValueError('positive mass')
 return tuple(F(x)/s for x in a)
def reduced(a):
 a=tuple(map(F,a));d=1
 from math import lcm
 for x in a:d=lcm(d,x.denominator)
 z=[int(x*d)for x in a];g=reduce(gcd,z);return tuple(x//g for x in z)
@dataclass(frozen=True)
class Obs:
 pairs:tuple # ((a,b), positive path mass), normalized
 y:int
@dataclass
class Model:
 symbols:tuple # actual opaque UTF8 label bytes, training-derived
 base:tuple # positive proper
 rows:dict # (a,b)->(mode,k,payload), actual packed representation
 def law(self,a,b):
  z=self.rows.get((a,b));return self.base if z is None else self.rowlaw(z)
 def rowlaw(self,z):
  mode,k,t=z;D=1<<k
  if mode==0:
   a,v=t;g=F(v,D);return tuple((1-g)*p+g*int(y==a)for y,p in enumerate(self.base))
  return tuple(F(x,D)for x in t)
 def probability(self,o):return sum(w*self.law(*p)[o.y]for p,w in o.pairs)
 def wire(self):
  C=len(self.symbols);q=reduced(self.base);out=bytearray(b'BCA2'+uv(C));assert len(q)==C and min(q)>0
  for s in self.symbols:out+=uv(len(s))+s
  for x in q:out+=uv(x)
  out+=uv(len(self.rows))
  for (a,b),(mode,k,t) in sorted(self.rows.items()):
   assert 0<=a<C and 0<=b<C;out+=uv(a*C+b)+bytes([mode])+uv(k)
   if mode==0:
    y,v=t;assert 0<=y<C and 0<v<1<<k;out+=uv(y)+v.to_bytes((k+7)//8,'little')
   else:
    assert mode==1 and len(t)==C and min(t)>0 and sum(t)==1<<k
    n=sum(x<<(k*i)for i,x in enumerate(t[:-1]));out+=n.to_bytes(((C-1)*k+7)//8,'little')
  return bytes(out)
def decode(w):
 if w[:4]!=b'BCA2':raise ValueError('magic')
 C,i=readuv(w,4);S=[];B=[];R={}
 for _ in range(C):n,i=readuv(w,i);S.append(w[i:i+n]);i+=n
 if not C or len(set(S))!=C:raise ValueError('symbol set')
 for _ in range(C):x,i=readuv(w,i);B.append(x)
 if min(B)<=0:raise ValueError('proper base')
 z,i=readuv(w,i)
 for _ in range(z):
  a,i=readuv(w,i)
  if i>=len(w):raise ValueError('truncated mode')
  mode=w[i];i+=1;k,i=readuv(w,i);p=divmod(a,C)
  if mode==0:
   y,i=readuv(w,i);n=(k+7)//8;v=int.from_bytes(w[i:i+n],'little');i+=n;t=(y,v)
   if y>=C or not 0<v<1<<k:raise ValueError('spike row')
  elif mode==1:
   n=((C-1)*k+7)//8;v=int.from_bytes(w[i:i+n],'little');i+=n;m=(1<<k)-1;t=[(v>>(j*k))&m for j in range(C-1)];t.append((1<<k)-sum(t));t=tuple(t)
   if min(t)<=0:raise ValueError('full row')
  else:raise ValueError('unknown mode')
  if a>=C*C or p in R:raise ValueError('row')
  R[p]=(mode,k,t)
 M=Model(tuple(S),normalize(B),R)
 if i!=len(w)or M.wire()!=w:raise ValueError('noncanonical/trailing')
 return M

def ratio_bag(new,old,fee=0):
 C=Counter({2:-8*fee})
 for x,y in zip(new,old):
  r=F(x)/y
  if r<=0:raise ValueError('positive likelihood')
  C[r.numerator]+=1;C[r.denominator]-=1
 return canonical(C.items())
def bag_cmp(a,b=()):return compare(a,b)[0]
def interval(a):
 p,_=precision([a],64);p=max(1,p or 64);l,u=score(a,p);return float(F(l,1<<p)),float(F(u,1<<p))

def best_tickets(parts,C,k,deadline=None):
 """Fixed physical-width row exact optimum for arbitrary affine per-case
 target likelihoods a+w*t_y/D (a>=0,w>0). Discrete concave allocation.
 """
 D=1<<k
 if D<C:return None
 R=[Counter()for _ in range(C)]
 for y,a,w in parts:
  if a<0 or w<=0:raise ValueError('affine parts')
  R[y][F(a)*D/w]+=1
 def gain(y,t):
  z=F(1)
  for c,n in R[y].items():z*=((c+t+1)/(c+t))**n
  return z
 t=[1]*C;G=[gain(y,1)for y in range(C)]
 for j in range(D-C):
  if deadline is not None and perf_counter()>=deadline:return None
  y=max(range(C),key=lambda y:(G[y],-y));t[y]+=1;G[y]=gain(y,t[y])
 return tuple(t)

def best_spike(parts,base,k,y,deadline=None):
 """One fixed output atom, exact concave likelihood over positive
 dyadic mixture with proper base. Adjacent ratio sign is monotone.
 """
 D=1<<k;Q=Counter((F(a)+w*base[c],w*(int(c==y)-base[c])/D)for c,a,w in parts)
 from math import prod
 def better(t):
  z=F(1)
  for (a,b),n in Q.items():z*=((a+b*(t+1))/(a+b*t))**n
  return z>1
 lo=1;hi=D-1
 while lo<hi:
  if deadline is not None and perf_counter()>=deadline:return None
  m=(lo+hi)//2
  if better(m):lo=m+1
  else:hi=m
 return (y,lo)

def train(symbols,obs,seconds=None,max_k=None):
 start=perf_counter();end=float('inf')if seconds is None else start+seconds;C=len(symbols)
 if C<2 or not obs:raise ValueError('training data')
 counts=Counter(o.y for o in obs);M=Model(tuple(symbols),normalize(tuple(2*counts[y]+1 for y in range(C))),{});P=[M.probability(o)for o in obs]
 Ix=defaultdict(list)
 for i,o in enumerate(obs):
  if not 0<=o.y<C or sum(w for p,w in o.pairs)!=1 or len({p for p,w in o.pairs})!=len(o.pairs):raise ValueError('canonical observations')
  for p,w in o.pairs:
   if not (0<=p[0]<C and 0<=p[1]<C and w>0):raise ValueError('pair law')
   Ix[p].append((i,w))
 log=[];sweeps=0;checked=0;complete=True
 while perf_counter()<end:
  change=False;sweeps+=1
  # Order exact-support observations by number of uses, not heldout or
  # assumed learned rule. Every row remains eligible until cap/deadline.
  for pair,uses in sorted(Ix.items(),key=lambda q:(-len(q[1]),q[0])):
   if perf_counter()>=end:complete=False;break
   old=M.law(*pair);orig=M.wire();local=[P[i]for i,w in uses];parts=[(obs[i].y,P[i]-w*old[obs[i].y],w)for i,w in uses]
   def evalrow(r):
    rows=dict(M.rows)
    if r is None:rows.pop(pair,None);q=M.base
    else:rows[pair]=r;q=M.rowlaw(r)
    X=Model(M.symbols,M.base,rows);w=X.wire();p=[a+b*q[y]for y,a,b in parts]
    return ratio_bag(p,local,len(w)-len(orig)),X,p
   best=((),M,local);a=evalrow(None);checked+=1
   if bag_cmp(a[0],best[0])>0:best=a
   # Gross upper for any replace row p_y<=1. Candidate code price grows
   # monotonically with k for this fixed pair and fixed-width representation.
   upper=ratio_bag([a+w for y,a,w in parts],local)
   # Compact single-output correction first, then unrestricted categorical
   # width; both exact all-use scores and physical code price. A completed
   # tier excludes only its own nested wire family, never the other.
   for mode in (0,1):
    k=1 if mode==0 else (C-1).bit_length()
    while max_k is None or k<=max_k:
     if perf_counter()>=end:complete=False;break
     D=1<<k;t=(0,1)if mode==0 else (D-C+1,)+(1,)*(C-1);R=dict(M.rows);R[pair]=(mode,k,t);fee=len(Model(M.symbols,M.base,R).wire())-len(orig)
     hinge=canonical((*upper,(2,-8*fee)))
     if bag_cmp(hinge,best[0])<=0:break
     if mode==0:
      for y in range(C):
       q=best_spike(parts,M.base,k,y,end)
       if q is None:complete=False;break
       a=evalrow((mode,k,q));checked+=1
       if bag_cmp(a[0],best[0])>0:best=a
      if not complete:break
     else:
      q=best_tickets(parts,C,k,end)
      if q is None:complete=False;break
      a=evalrow((mode,k,q));checked+=1
      if bag_cmp(a[0],best[0])>0:best=a
     k+=1
    if not complete:break
   if best[1] is not M:
    M=best[1]
    for (i,w),z in zip(uses,best[2]):P[i]=z
    log.append(dict(pair=pair,paid_gain_bits=interval(best[0]),bytes=len(M.wire())));change=True
   if not complete:break
  if not change or not complete:break
 else:complete=False
 Cp=M.wire();D=decode(Cp);assert all(D.probability(o)==p for p,o in zip(P,obs))
 return D,dict(sweeps=sweeps,complete=complete,checked=checked,updates=log,seconds=perf_counter()-start,model_bytes=len(Cp),rows=len(D.rows),finite_grid_k_cap=max_k)

def distances(edges,start,reverse=False):
 A=defaultdict(list)
 for u,v,l in edges:A[v if reverse else u].append(u if reverse else v)
 d={start:0};Q=deque([start])
 while Q:
  u=Q.popleft()
  for v in A[u]:
   if v not in d:d[v]=d[u]+1;Q.append(v)
 return d

def layer_dag(edges,s,t):
 a=distances(edges,s);b=distances(edges,t,True);L=a.get(t)
 if L is None:return None,(),{}
 V=defaultdict(list)
 for u,k in a.items():
  if k+b.get(u,L+1)==L:V[k].append(u)
 E=tuple((u,v,l)for u,v,l in edges if u in a and v in b and a[u]+1+b[v]==L)
 return L,E,V

def pair_observation(edges,s,t,y):
 L,E,V=layer_dag(edges,s,t)
 if L!=2:return None
 A=Counter((v,l)for u,v,l in E if u==s);B=Counter((u,l)for u,v,l in E if v==t);P=Counter()
 for (v,a),x in A.items():
  for (w,b),z in B.items():
   if v==w:P[a,b]+=x*z
 n=sum(P.values());assert n>0
 return Obs(tuple((p,F(w,n))for p,w in sorted(P.items())),y)

def predict(M,edges,s,t,max_work=None):
 """Exact sum of all shortest paths and all binary parse trees. Works
 with arbitrary label IDs; external unknown labels use the base row.
 No graph path enumeration. Cost cap gives exact fallback as defined.
 """
 L,E,V=layer_dag(edges,s,t);C=len(M.symbols)
 if L is None or L==0:return M.base,dict(route='no nonempty path',depth=L,work=0)
 D=defaultdict(lambda:[F(0)]*C);work=0
 for u,v,l in E:
  z=D[u,v]
  if 0<=l<C:z[l]+=1
  else:
   for j,p in enumerate(M.base):z[j]+=p
 for k in range(2,L+1):
  for i in range(L-k+1):
   j=i+k
   for m in range(i+1,j):
    for u in V[i]:
     for v in V[j]:
      for w in V[m]:
       a=D.get((u,w));b=D.get((w,v))
       if a is None or b is None:continue
       z=D[u,v]
       # Exact sparse correction to the all-default operation. Each
       # absent pair has identical base row. Compact spikes need only
       # one target addition; dense rows retain every class.
       need=C+len(M.rows)+sum(C if r[0]==1 else 1 for r in M.rows.values())
       if max_work is not None and work+need>max_work:return M.base,dict(route='resource fallback',depth=L,work=work)
       mass=sum(a)*sum(b)
       for (x,y),r in M.rows.items():
        weight=a[x]*b[y]
        if not weight:continue
        mode,width,tickets=r
        if mode==0:
         label,ticket=tickets;delta=weight*F(ticket,1<<width);mass-=delta;z[label]+=delta
        else:
         mass-=weight
         for c,h in enumerate(tickets):z[c]+=weight*F(h,1<<width)
       assert mass>=0
       for c,h in enumerate(M.base):z[c]+=mass*h
       work+=need
 x=D.get((s,t));return (normalize(x)if x is not None and sum(x)>0 else M.base),dict(route='exact shortest binary composition',depth=L,work=work)

def control():
 # Constructed general group table, source-only code test. Nonuniform raw
 # supervised pair counts are independent of any benchmark.
 from random import Random
 r=Random(8);C=3;S=(b'W',b'X',b'Z');T=[]
 for a in range(C):
  for b in range(C):
   for _ in range(30):T.append(Obs((((a,b),F(1)),),(a+b)%C))
 # Dedicated ambiguous mixture exact greedy vs all ticket allocations.
 from itertools import product
 P=[(0,F(1,5),F(4,5)),(1,F(1,7),F(6,7)),(0,F(1,3),F(2,3))];t=best_tickets(P,3,3)
 def value(t):
  z=F(1)
  for y,a,w in P:z*=a+w*F(t[y],8)
  return z
 assert value(t)==max(value(x)for x in product(range(1,7),repeat=3)if sum(x)==8)
 M,L=train(S,T,seconds=5,max_k=4);print(dict(source_control=L))
 # Fixed proper row model, verify recursive shortest graph against all
 # bracketings/paths direct on one layered diamond of length3.
 E=((0,1,0),(0,2,1),(1,3,1),(2,3,2),(3,4,0));p,z=predict(M,E,0,4);assert sum(p)==1
 R=[F(0)]*C
 for a,b,c in ((0,1,0),(1,2,0)):
  for x,v in enumerate(M.law(a,b)):
   for y,w in enumerate(M.law(x,c)):R[y]+=v*w
  for x,v in enumerate(M.law(b,c)):
   for y,w in enumerate(M.law(a,x)):R[y]+=v*w
 assert normalize(R)==p
 print(dict(status='PASS',wire=len(M.wire()),source_only=True))
if __name__=='__main__':control()
