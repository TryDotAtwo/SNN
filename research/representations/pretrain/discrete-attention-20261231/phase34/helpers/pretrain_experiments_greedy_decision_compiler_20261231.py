"""Exact complete greedy-decision prefix compiler for fixed proper mixtures.
Observed target used only to build training constraints. Actual unassisted
consumer receives no target, and target correctness iff all prefix cuts incl EOS.
"""
from fractions import Fraction as F
from collections import defaultdict
from decision import *
EOS=256
class FiniteLaw:
 def __init__(self,dist):
  self.s={bytes(k):F(v)for k,v in dist.items()if v};assert all(v>0 for v in self.s.values())and sum(self.s.values())==1
  self.p=defaultdict(F);self.c=defaultdict(lambda:defaultdict(F))
  for x,v in self.s.items():
   for i in range(len(x)+1):
    h=x[:i];self.p[h]+=v;self.c[h][x[i]if i<len(x)else EOS]+=v
 def prefix(self,h):return self.p.get(h,F(0))
 def stop(self,h):return self.s.get(h,F(0))
 def children(self,h):return self.c.get(h,{})
def vectors(laws,w,h,alphabet):
 R=[f.children(h)for f in laws];P=[f.prefix(h)for f in laws]
 for f,r,p in zip(laws,R,P):
  assert sum(r.values())==p and all(v>=0 for v in r.values())and all(z in alphabet for z in r)
 return {z:tuple(a*F(r.get(z,0))for a,r in zip(w,R))for z in alphabet}
def compile_greedy(laws,w,y,alphabet=tuple(range(257)),tie=lambda z:z,weight=1):
 assert len(laws)==len(w)and all(x>0 for x in w)and EOS in alphabet and isinstance(y,bytes)
 assert all(z in alphabet for z in y)and all(f.prefix(b'')==1 for f in laws)
 order=sorted(set(alphabet),key=tie);assert len({tie(z)for z in order})==len(order)
 cuts=[];rawcuts=0;duplicates=0;positions=0;impossible=False;by=[]
 for j in range(len(y)+1):
  h=y[:j];z=y[j]if j<len(y)else EOS;V=vectors(laws,w,h,order);positions+=1
  if all(not any(v)for v in V.values()):impossible=True;break
  A={}
  for k in order:A.setdefault(V[k],k)
  duplicates+=len(order)-len(A)
  if A[V[z]]!=z:impossible=True;break
  C=[]
  for v,k in A.items():
   if k==z:continue
   c=Cut.from_margin([a-b for a,b in zip(V[z],v)],tie(k)<tie(z))
   C.append(c)
  cuts+=C;rawcuts+=len(C);by.append(tuple(C))
 a=tuple(w0*f.stop(y)for w0,f in zip(w,laws));term=Term(integerize(a),integerize(w),weight)
 row=Row(tuple(dict.fromkeys(cuts)),weight,impossible)
 return row,term,dict(positions=positions,rawcuts=rawcuts,unique_cuts=len(row.cuts),output_quotient_duplicates=duplicates,impossible=impossible,by_position=by)
def rollout(laws,w,t,alphabet=tuple(range(257)),tie=lambda z:z,max_steps=None):
 assert len(t)==len(laws)and sum(t)>0
 h=b'';steps=0
 while max_steps is None or steps<max_steps:
  V=vectors(laws,w,h,alphabet);p={z:dot(v,t)for z,v in V.items()};M=max(p.values());assert M>0
  z=min((z for z,v in p.items()if v==M),key=tie);steps+=1
  if z==EOS:return h,True,steps
  h+=bytes([z])
 return h,False,steps
def finite_map(laws,w,t):
 U=set().union(*(set(f.s)for f in laws))
 p={s:sum(t0*w0*f.stop(s)for f,w0,t0 in zip(laws,w,t))for s in U};m=max(p.values())
 return min(s for s,v in p.items()if v==m)

