"""Joint selected compressed context topology / actual proper probability
weights / row format and precision. Exact scalar-price DP, no prescribed
row statistic beyond actual routed observations. Causal raw MSB model.
No data fetched or used by this module on import."""
from ctw_mdl import Model,ModelNode,Scorer,F,Z,O,Score,Refuse,bits,uv,vi,edgecost,compressed_children
from ctw_quant_row import *
from ctw_expand_driver import ScaledScorer
from collections import Counter,defaultdict
from dataclasses import dataclass
from time import perf_counter
@dataclass(frozen=True)
class QChoice:
 score:Score
 idx:int
 weights:tuple
 term:object=None
 children:tuple=()
 @property
 def leaf(self):return self.term is None and not self.children

def pack_joint(A,roots):
 out=bytearray(b"CTQ1");Q=[("node",x)for x in reversed(roots)]
 while Q:
  kind,x=Q.pop()
  if kind=="edge":
   j,b,k,L,key,v=x
   if key is None:key,n=A.label(j,k,b,L);assert n==L
   out+=uv(L)+(key>>1).to_bytes((L-1+7)//8,"little");Q.append(("node",v));continue
  mode,row=row_wire(x.weights);f=mode<<3;T=b""
  if x.term is not None:m,T=row_wire(x.term);f|=4|(m<<5)
  f|=sum(1<<b for b,k,L,key,v in x.children);out.append(f);out+=row+T
  for b,k,L,key,v in reversed(x.children):Q.append(("edge",(x.idx,b,k,L,key,v)))
 return bytes(out)
class QModel(Model):
 """Weight pairs rather than pseudocounts. Only route/index/history
 transitions inherited; every probability consumer uses actual masses."""
 def __init__(self,wire):
  wire=bytes(wire);self.wire=wire;self.maxdepth=0;self.roots=[]
  if not wire:
   self.roots=tuple(ModelNode((1,1),None,())for _ in range(8));self.index();self.reset();return
  if wire[:4]!=b"CTQ1":raise ValueError("magic")
  i=4
  def node(depth):
   nonlocal i
   if i>=len(wire):raise ValueError("node")
   f=wire[i];i+=1
   if f>127 or (not f&4 and f>>5):raise ValueError("flags")
   w,i=read_row(wire,i,(f>>3)&3);t=None
   if f&4:t,i=read_row(wire,i,(f>>5)&3)
   self.maxdepth=max(self.maxdepth,depth)
   return [w,t,[b for b in(0,1)if f>>b&1],[],depth,None]
  for _ in range(8):
   Q=[node(0)]
   while Q:
    x=Q[-1]
    if x[2]:
     b=x[2].pop(0);L,i=vi(wire,i);n=(L-1+7)//8
     if not L or i+n>len(wire):raise ValueError("edge")
     k=int.from_bytes(wire[i:i+n],"little");i+=n
     if k>>(L-1):raise ValueError("padding")
     v=node(x[4]+L);v[-1]=(b,(k<<1)|b,L);Q.append(v)
    else:
     w,t,_,C,d,e=Q.pop();v=ModelNode(w,t,tuple(C))
     if any(not z.children and z.term is None and L!=1 for b,k,L,z in C):raise ValueError("leaf edge")
     if Q:Q[-1][3].append((*e,v))
     else:self.roots.append(v)
  if i!=len(wire):raise ValueError("trailing")
  self.roots=tuple(self.roots);self.index();self.reset()
 def prob_n_d(self):
  i,w=self.context();return i,w[1],sum(w)
 def predict_bit(self,b=1):
  if b not in(0,1):raise ValueError("bit")
  _,w=self.context();return F(w[b],sum(w))
 def vec(self):
  if self.phase:raise ValueError("byte phase")
  Q=[(self.h,self.n,O)];m=(1<<self.maxdepth)-1
  for p in range(8):
   R=[]
   for h,n,u in Q:
    w=self.locate(h,n,p)
    for b in(0,1):R.append((((h<<1)|b)&m,min(self.maxdepth+1,n+1),u*F(w[b],sum(w))))
   Q=R
  return tuple(x for h,n,x in Q)
 def mask_mass(self,mask):
  if self.phase or type(mask)!=int or mask<0 or mask>>256:raise ValueError("mask")
  Q=[(self.h,self.n,0,mask,O)];m=(1<<self.maxdepth)-1;z=Z
  while Q:
   h,n,p,M,u=Q.pop();span=1<<(8-p)
   if M==(1<<span)-1:z+=u;continue
   if not M:continue
   w=self.locate(h,n,p);L=span//2
   for b,k in enumerate((M&((1<<L)-1),M>>L)):
    if k:Q.append((((h<<1)|b)&m,min(self.maxdepth+1,n+1),p+1,k,u*F(w[b],sum(w))))
  return z
 def score(self,docs):
  C=defaultdict(lambda:[0,0])
  for d in docs:
   self.reset()
   for b in bits(d):
    _,w=self.context();C[w][b]+=1;self.observe_bit(b)
  N=sum(map(sum,C.values()));S=ScaledScorer(N,0);q=S.combine(tuple(row_score(S,tuple(c),w)for w,c in C.items()),len(self.wire))
  return q,S,dict(raw_bits=N,distinct_probability_rows=len(C))

def choose_row(RO,C,j):
 q,w=RO.fit(C);return QChoice(RO.S.combine((q,),1),j,w)
def subtract(c,C):
 a,b=c
 for x,y in C:a-=x;b-=y
 assert min(a,b)>=0;return a,b

def masks(S,A,j,leaf,prune=True):
 """All local nonempty selected subsets. Counts for fallback row
 depend only on omitted child/terminal. Entropy + real minimum bytes
 excludes soundly before any descendant DP, not old fixed KT gain."""
 c=A.counts(j);t=A.term(j);D=[]
 if sum(t):D.append((2,-1,0,None,t))
 for b,k,L,key in compressed_children(A,j):D.append((b,k,L,key,A.counts(k)))
 if prune and not all(c):return D,() # pure pool proof
 R=[];u=F(leaf.score.hi,S.Q)+S.price*leaf.score.byte
 for m in range(1,1<<len(D)):
  V=[x for i,x in enumerate(D)if m>>i&1];r=subtract(c,(x[4]for x in V))
  # Node flag1 + at least1 byte local row; term at least1, selected
  # child at least edge1+flag1+row1. Ignore all child NLL safely.
  fee=2+sum(1 if x[0]==2 else 3 for x in V);lo=F(entropy_ticks(S,r)[0],S.Q)+S.price*fee
  if not prune or lo<=u:R.append((m,r))
 return D,tuple(R)
def fit_joint(A,price_bits=8,*,row_byte_cap=None,row_cache_cap=None,node_visit_cap=None,allow_off=True,prune=True):
 """Global exact optimum over this declared actual compressed topology
 menu and every proper rational row in the admitted wire modes. Price
 positive gives endogenous finite precision; at price0 row cap required.
 Named visit/cache restrictions refuse or recompute, never hide pruning."""
 start=perf_counter();N=sum(sum(A.counts(j))for j in A.roots);S=ScaledScorer(N,price_bits);RO=RowOptimizer(S,row_byte_cap,row_cache_cap);L=Counter();roots=[];R={}
 for root in A.roots:
  Q=[(root,None)]
  while Q:
   j,pending=Q.pop()
   if pending is None:
    if node_visit_cap is not None and L["visited"]>=node_visit_cap:raise Refuse("joint context node visit cap")
    L["visited"]+=1;c=A.counts(j);leaf=choose_row(RO,c,j);D,B=masks(S,A,j,leaf,prune);L["split_masks_excluded"]+=(1<<len(D))-1-len(B)
    if not B:R[j]=leaf,None;continue
    U=0
    for m,r in B:U|=m
    Q.append((j,(leaf,D,B,U)))
    for i,(b,k,L0,key,C)in enumerate(D):
     if b!=2 and U>>i&1:Q.append((k,None))
    continue
   leaf,D,B,U=pending;P={}
   for i,(b,k,L0,key,C)in enumerate(D):
    if not U>>i&1:continue
    if b==2:P[i]=RO.fit(C);continue
    l,r=R.pop(k);v=S.combine((l.score,),edgecost(1));item=(b,k,1,b,l)
    if r is not None:
     q=S.combine((r.score,),edgecost(L0))
     if S.compare(q,v)>0:v=q;item=(b,k,L0,key,r)
    P[i]=v,item
   best=None
   for m,r in B:
    a,w=RO.fit(r);terms=[a];T=None;C=[]
    for i,(b,k,L0,key,_)in enumerate(D):
     if not m>>i&1:continue
     q,v=P[i];terms.append(q)
     if b==2:T=v
     else:C.append(v)
    q=S.combine(tuple(terms),1);v=QChoice(q,j,w,T,tuple(C));L["scored_masks"]+=1
    if best is None or S.compare(q,best.score)>0:best=v
   R[j]=leaf,best if best is not None and S.compare(best.score,leaf.score)>0 else None
  l,r=R.pop(root);roots.append(l if r is None else r)
 sc=S.combine(tuple(x.score for x in roots),4);off=row_score(S,(N,0),(1,1))
 if allow_off and S.compare(off,sc)>=0:w=b"";q=off
 else:w=pack_joint(A,roots);q=sc
 assert len(w)==q.byte;QModel(w)
 return w,q,S,dict(scope="exact scalar code-price optimum in declared joint CTQ1 compressed menu",raw_bits=N,model_bytes=len(w),row_cap=row_byte_cap,row_cache_entries=len(RO.cache),price=str(S.price),row_work=dict(RO.log),tree_work=dict(L),score_work=dict(S.log),loss_ticks=[q.lo,q.hi],tick_bits=S.b,seconds=perf_counter()-start)

def convert_ctp(wire):
 """Exact law reference only: preserve an existing CTM/CTP topology
 and transform every row to minimal actual mode. No training."""
 M=Model(wire)
 if not wire:return b""
 out=bytearray(b"CTQ1");Q=[("node",z)for z in reversed(M.roots)]
 while Q:
  kind,x=Q.pop()
  if kind=="edge":
   b,k,L,z=x;out+=uv(L)+(k>>1).to_bytes((L-1+7)//8,"little");Q.append(("node",z));continue
  w=normalize(tuple(2*p+1 for p in x.counts));m,row=row_wire(w);f=m<<3|sum(1<<b for b,k,L,z in x.children);T=b""
  if x.term is not None:
   w=normalize(tuple(2*p+1 for p in x.term));m,T=row_wire(w);f|=4|(m<<5)
  out.append(f);out+=row+T
  for e in reversed(x.children):Q.append(("edge",e))
 assert len(out)<=len(wire);QModel(bytes(out));return bytes(out)

