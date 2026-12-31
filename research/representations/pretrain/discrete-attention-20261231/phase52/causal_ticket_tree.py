"""Gradient-free paid causal decision-tree architecture from raw documents.

Finite menu of observed causal binary state predicates (suffix, subsequence
parity/presence). Exact subset recursion and exact intrinsic ticket leaves.
No hand depth cap; code/empirical likelihood upper and resource stop. Any
incumbent is valid; incomplete search not globally optimal.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from heapq import heappush,heappop
from causal_squared_features import events,base_select,base_counts,base_wire,subcounts,count_word,seq
from intrinsic_ticket_layers import count,rank,law
from affine_address_template import uv
import math,time
def predicate(f,x):
 k,u=f
 if k==0:return len(u)<=len(x)and(not u or x[-len(u):]==u)
 n=count_word(x,u);return (n&1)if k==1 else n>0
def fcode(f):return bytes([f[0]])+seq(f[1])
def tree_wire(T,q):
 k=T[0]
 if k==0:return b'\0'
 if k==1:
  _,K,t0,v=T;D=t0+sum(v);caps=(K-1,)+(K,)*q;n=count(caps,D-1);L=((n-1).bit_length()+7)//8
  return b'\1'+uv(K)+uv(D)+rank((t0-1,)+v,caps).to_bytes(L,'little')
 _,f,A,B=T;return b'\2'+fcode(f)+tree_wire(A,q)+tree_wire(B,q)
def wire(M,q,T):return b'DTR1'+base_wire(M,q)[4:]+tree_wire(T,q)
def indices(m):
 while m:
  q=m&-m;yield q.bit_length()-1;m^=q
def predict(model,x):
 M,q,T=model;c=base_counts(M,x,q);D=sum(c);p=tuple(F(v,D)for v in c)
 while T[0]==2:
  _,f,A,B=T;T=B if predicate(f,x)else A
 return p if T[0]==0 else law(p,T[2],T[3])
def likelihood(model,E):return math.prod(predict(model,x)[y]**n for x,C in E for y,n in C.items())
def features(E,deadline):
 U=defaultdict(int);H=defaultdict(int);P=defaultdict(int);complete=True
 for i,(x,C)in enumerate(E):
  if time.perf_counter()>=deadline:complete=False;break
  for n in range(1,len(x)+1):H[x[-n:]]|=1<<i
  for u,n in subcounts(x).items():
   if not u:continue
   U[u]|=1<<i
   if n&1:P[u]|=1<<i
 if not complete:return (),False
 D={};full=(1<<len(E))-1
 for k,X in ((0,H),(1,P),(2,U)):
  for u,m in X.items():
   if m==0 or m==full:continue
   f=k,u
   # Same TRAIN split; mirror predicates might differ on unseen inputs, keep
   # minimum paid descriptor only for exact training objective.
   if m not in D or (len(fcode(f)),fcode(f))<(len(fcode(D[m])),fcode(D[m])):D[m]=f
 return tuple((f,m)for m,f in D.items()),complete
class Solver:
 def __init__(self,E,M,q,Fm,bits,deadline):
  self.E=E;self.M=M;self.q=q;self.F=Fm;self.bits=bits;self.end=deadline
  self.Q=[];self.base=[];self.ideal=[]
  for x,C in E:
   B=base_counts(M,x,q);D=sum(B);p=tuple(F(a,D)for a in B);self.Q.append(p)
   b=math.prod(p[y]**n for y,n in C.items());self.base.append(b)
   N=sum(C.values());self.ideal.append(math.prod(F(n,N)**n for y,n in C.items())/b)
  self.leaves={};self.done={};self.upper={};self.nodes=0;self.leaf_calls=0;self.split_calls=0;self.complete=True
 def U(self,S):
  if S not in self.upper:self.upper[S]=math.prod(self.ideal[i]for i in indices(S))
  return self.upper[S]
 def leaf(self,S):
  if S in self.leaves:return self.leaves[S]
  self.leaf_calls+=1;q=self.q;T=(0,);best=(F(1,256),T)
  E=defaultdict(Counter);N=0;base=F(1)
  for i in indices(S):
   C=self.E[i][1];p=self.Q[i];N+=sum(C.values());base*=self.base[i]
   for y,n in C.items():E[y][p[y]]+=n
  if self.U(S)<=1:self.leaves[S]=best;return best
  for b in range(1,self.bits+1):
   K=(1<<b)-1
   for t0 in range(1,K+1):
    if time.perf_counter()>=self.end:self.complete=False;break
    num=(t0**N)*base;H=[];v=[0]*q
    def m(y,k):return math.prod(((t0*p+k+1)/(t0*p+k))**n for p,n in E[y].items())
    for y in range(q):heappush(H,(-m(y,0),y))
    for j in range(1,q*K+1):
     if time.perf_counter()>=self.end:self.complete=False;break
     z,y=heappop(H);num*=-z;v[y]+=1
     if v[y]<K:heappush(H,(-m(y,v[y]),y))
     tr=1,K,t0,tuple(v);L=len(tree_wire(tr,q));raw=num/F((t0+j)**N)/base;score=raw/F(1<<(8*L))
     if score>best[0]:best=score,tr
    if not self.complete:break
   if not self.complete:break
  if self.complete:self.leaves[S]=best
  return best
 def solve(self,S):
  if S in self.done:return self.done[S]
  self.nodes+=1;best=self.leaf(S)
  if not self.complete:return best
  U=self.U(S);C=[]
  # Internal tag + shortest feature descriptor + two leaf tags. The MLE
  # context likelihood bound applies to all possible tree depth.
  for f,m in self.F:
   A=S&~m;B=S&m
   if not A or not B:continue
   n=1+len(fcode(f))
   if U/F(1<<(8*(n+2)))<=best[0]:continue
   C.append((f,A,B,n))
  # Evaluate cheap complete one-level alternatives first. Exact leaf
  # scores also rank deeper work; deadline keeps valid incumbents.
  R=[]
  for f,A,B,n in C:
   if time.perf_counter()>=self.end:self.complete=False;break
   a=self.leaf(A);b=self.leaf(B);v=a[0]*b[0]/F(1<<(8*n));T=(2,f,a[1],b[1]);self.split_calls+=1
   if v>best[0]:best=v,T
   R.append((v,f,A,B,n))
   if not self.complete:break
  if not self.complete:return best
  for _,f,A,B,n in sorted(R,key=lambda z:z[0],reverse=True):
   if U/F(1<<(8*(n+2)))<=best[0]:continue
   a=self.solve(A);b=self.solve(B);v=a[0]*b[0]/F(1<<(8*n));T=2,f,a[1],b[1]
   if v>best[0]:best=v,T
   if not self.complete:break
  if self.complete:self.done[S]=best
  return best
def fit(docs,q,bits,seconds):
 t=time.perf_counter();end=t+seconds;E=events(docs);M,p,base=base_select(E,q);F,gen=features(E,end)
 S=Solver(E,M,q,F,bits,end);v,T=S.solve((1<<len(E))-1)
 z=(M,q,T);w=wire(*z);loss=likelihood(z,E)
 assert v==loss/p/__import__('fractions').Fraction(1<<(8*len(tree_wire(T,q))))
 return z,dict(base_order=M[0],base_bytes=len(wire(M,q,(0,))),wire=len(w),events=sum(sum(C.values())for x,C in E),contexts=len(E),features=len(F),complete=gen and S.complete,nodes=S.nodes,leaf_calls=S.leaf_calls,split_calls=S.split_calls,raw_gain_bits=math.log2((loss/p).numerator)-math.log2((loss/p).denominator),paid_gain_bits=math.log2(v.numerator)-math.log2(v.denominator)+8,seconds=time.perf_counter()-t,tree=T)
def control():
 from itertools import product
 # Constructed raw multi-output documents. No roles exposed to the learner.
 def raw(x):return [x+(3,y)for y in ((4,5)if x.count(1)%2==0 else(6,7))]
 D=[z for n in range(7)for x in product((1,2),repeat=n)for z in raw(x)]
 M,r=fit(D,8,2,120)
 # Do not use new fresh fixture for selection; report independent longer docs.
 T=[z for x in product((1,2),repeat=7)for z in raw(x)]
 E=events(T);a=likelihood(M,E);b=likelihood((M[0],M[1],(0,)),E);q=a/b
 r['fresh_raw_gain_bits']=math.log2(q.numerator)-math.log2(q.denominator)
 return r
if __name__=='__main__':
 import json;print(json.dumps(control()))
