"""Query-specific exact observational ambiguity from raw FIT cell support.
Uses only zero/nonzero counts, not any semantic/reference output. No corpus
or parameter fit. Counterfactual in-memory equal-size checkpoint witness.
"""
from pathlib import Path
from collections import defaultdict
from heapq import heappush,heappop
from functools import lru_cache
from itertools import count
from hashlib import sha256
import json,sys
from learned_native_fst import Native,Reader,ABC,AI,N,PP,PAD,EOS
I=tuple(range(10));L=tuple(range(1,10));Z=(None,)
def columns(n,m):
 if n==m:return [(I,I)]*(n-1)+[(I,I) if n==1 else (L,L)]
 if n>m:return [(I,I)]*(m-1)+[(I,I if m==1 else L)]+[(I,Z)]*(n-m-1)+[(L,Z)]
 return [(I,I)]*(n-1)+[(I if n==1 else L,I)]+[(Z,I)]*(m-n-1)+[(Z,L)]
def code(a,b):return AI[PAD if a is None else 48+a]*N+AI[PAD if b is None else 48+b]
class Audit:
 def __init__(self,P,zero,kind):
  self.P=P;self.zero=zero;self.kind=kind
 @lru_cache(None)
 def step(self,z,u):
  s,v,halt=z
  if halt:return z
  v=v or (s,u) in self.zero;d,y=self.P.mode_cell(s,u)
  return (0 if self.kind=='mode' and y==EOS else d,v,self.kind=='mode' and y==EOS)
 def end(self,z):
  seen=set()
  while not z[2] and z not in seen:
   seen.add(z);z=self.step(z,PP)
  return bool(z[2]),bool(z[1])
 def counts(self,n,m):
  D={(0,False,False):1}
  for A,B in columns(n,m):
   C=defaultdict(int)
   for z,w in D.items():
    for a in A:
     for b in B:C[self.step(z,code(a,b))]+=w
   D=C
  out=defaultdict(int)
  for z,w in D.items():out[self.end(z)]+=w
  return {str(k):v for k,v in sorted(out.items())}
 def first(self):
  # Dijkstra shortest total canonical input digits, not score-selected.
  # Flags=(count class0/1/2+, most recent digit zero, ended).
  def cand(f):
   n,z,e=f
   if e:return ((None,f),)
   out=[(a,(min(n+1,2),a==0,False)) for a in I]
   if n and (n==1 or not z):out.append((None,(n,z,True)))
   return out
  start=((0,False,False),(0,False,False),(0,False,False))
  H=[];ix=count();heappush(H,(0,next(ix),start,(),()));seen={}
  while H:
   d,i,state,A,B=heappop(H)
   if state in seen:continue
   seen[state]=d;z,fa,fb=state
   for a,ga in cand(fa):
    for b,gb in cand(fb):
     if a is None and b is None:
      fin,un=self.end(z)
      if un and (fin or self.kind=='law'):
       return (bytes(48+x for x in A[::-1]),bytes(48+x for x in B[::-1]),d,len(seen))
      continue
     k=(self.step(z,code(a,b)),ga,gb)
     if k not in seen:
      X=A if a is None else A+(a,);Y=B if b is None else B+(b,)
      heappush(H,(len(X)+len(Y),next(ix),k,X,Y))
  return None
def patch(w,s,u,new):
 r=Reader(w);assert r.get(4)==b'NFTR'
 for _ in range(3):r.field()
 r.get(2);v=r.field();assert r.i==len(w)
 r=Reader(v);assert r.get(4)==b'NFM1';kind,o,g=r.get(3)
 for _ in range(N):r.u()
 K=r.u();assert kind==ord('M') and r.get(1)==b'\0'
 b=max(1,(K*(N+1)-1).bit_length());off=(s*N*N+u)*b
 q=int.from_bytes(v[r.i:],'little');q=(q&~(((1<<b)-1)<<off))|(new<<off)
 x=v[:r.i]+q.to_bytes(len(v)-r.i,'little')
 return w[:-len(v)]+x
def go(support):
 w=Path('learned_native_fst.bin').read_bytes();P=Native.load(w);assert P.wire_sha256==support['checkpoint_sha256']
 assert P.orientation==7 and P.kind=='M' and P.noise>128 
 H={(s,code(a,b)):n for s,a,b,n in support['support']};assert len(H)==242
 zero={k for k,n in H.items() if n==0};assert len(zero)==24
 M=Audit(P,zero,'mode');U=Audit(P,zero,'law')
 A,B,d,st=M.first();assert len(A)+len(B)==d
 # First unseen cell on its actual finite native mode trajectory.
 from learned_native_fst import pair_views
 pairs=pair_views(A,B,P.orientation);t=s=0;seen=set();vis=[]
 while True:
  u=pairs[t] if t<len(pairs) else PP
  if (s,u) in zero:
   dest,old=P.mode_cell(s,u);new_y=49 if old==EOS else EOS
   new=dest*(N+1)+AI[new_y];W=patch(w,s,u,new);Q=Native.load(W)
   assert P.orientation==Q.orientation and P.q==Q.q and P.noise==Q.noise and P.gate==Q.gate and len(W)==len(w)
   assert all(P.cell(i,j)[0]==Q.cell(i,j)[0] for i in range(len(P.cells)) for j in range(N*N))
   assert all(P.cells[i][j]==Q.cells[i][j] for i in range(len(P.cells)) for j in range(N*N) if (i,j)!=(s,u))
   a=P.greedy(A,B);b=Q.greedy(A,B);assert a is not None and a!=b
   wit=dict(a=A.decode(),b=B.decode(),total_digits=len(A)+len(B),states_explored=st,first_unseen_time=t,cell=[s,u],old_code=P.cells[s][u],new_code=new,
            old_mode=a.decode(),alternate_mode=None if b is None else b.decode(),alternate_sha=sha256(W).hexdigest(),wire_bytes=len(W))
   break
  d,y=P.mode_cell(s,u);assert y!=EOS;t+=1;s=d
 rows=[]
 for n,m in [(i,i) for i in range(1,9)]+[(2,1),(1,2),(4,1),(1,4),(8,1),(1,8),(8,4),(4,8)]:
  a=M.counts(n,m);b=U.counts(n,m);Npairs=(10 if n==1 else 9*10**(n-1))*(10 if m==1 else 9*10**(m-1))
  assert sum(a.values())==sum(b.values())==Npairs
  ma=a.get('(True, True)',0);law=b.get('(False, True)',0)
  rows.append(dict(n=n,m=m,all_pairs=Npairs,mode_categories=a,law_categories=b,
      finite_mode_ambiguity=ma/Npairs,law_ambiguity=law/Npairs))
 # Exact two-step safe-path contraction for full-law exposure.
 from fractions import Fraction as F
 V=[[0]*len(P.cells) for _ in P.cells]
 for s in range(len(P.cells)):
  for a in I:
   for b in I:
    u=code(a,b)
    if H[s,u]>0:V[s][P.cell(s,u)[0]]+=1
 v=[F(1)]*len(V);r=0
 for r in range(1,len(V)+1):
  v=[sum(F(w,100)*x for w,x in zip(row,v)) for row in V]
  if max(v)<1:break
 leak=dict(matrix=V,block=r,kappa=str(max(v)))
 print(json.dumps(dict(safe_path_contraction=leak,cp_sha=P.wire_sha256,fit_support=218,zero_support=24,shortest_finite_mode_witness=wit,
   shortest_law_witness=[x.decode() if isinstance(x,bytes) else x for x in U.first()],
   rows=rows,scope='same-wire zero-FIT-observed-likelihood perturbation of one unobserved cell emission, fixed all transitions and grammar; no semantic truth or data retune')))
if __name__=='__main__':go(json.loads(Path(sys.argv[1]).read_text()))
