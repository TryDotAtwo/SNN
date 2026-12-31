"""Exact all-use shared binary row replacement in a latent path/tree chart.
Positive homogeneous Bernstein coefficients, whole paid finite grid search.
No dataset access or benchmark-specific op semantics.
"""
from fractions import Fraction as F
from math import comb
from collections import defaultdict
from functools import lru_cache
from time import perf_counter
from binary_composition_learning import Model,decode,layer_dag,normalize,ratio_bag,bag_cmp,interval,predict

def chart_polynomial(M,e,s,t,y,pair,P0,P1,work_cap=None):
 """Each span length k polynomial homogeneous degree k−1 in u,1-u.
 Returns normalized Bernstein coefficients for actual target probability.
 """
 C=len(M.symbols);L,E,V=layer_dag(e,s,t)
 if L is None or L==0:return (M.base[y],),dict(work=0,depth=L)
 if not 0<=y<C or any(len(P)!=C or min(P)<0 or sum(P)!=1 for P in (P0,P1)):raise ValueError('proper endpoint rows')
 D={};work=0;W=defaultdict(int)
 def vec(u,v,k):
  if (u,v)not in D:D[u,v]=[[F(0)]*k for _ in range(C)]
  return D[u,v]
 for u,v,a in E:
  z=vec(u,v,1);W[u,v]+=1
  if 0<=a<C:z[a][0]+=1
  else:
   for j,p in enumerate(M.base):z[j][0]+=p
 laws={(a,b):M.law(a,b)for a in range(C)for b in range(C)}
 for k in range(2,L+1):
  for i in range(L-k+1):
   j=i+k
   for q in range(i+1,j):
    for u in V[i]:
     for v in V[j]:
      for w in V[q]:
       A=D.get((u,w));B=D.get((w,v))
       if A is None or B is None:continue
       X=vec(u,v,k);W[u,v]+=W[u,w]*W[w,v]
       for a,P in enumerate(A):
        if not any(P):continue
        for b,Q in enumerate(B):
         if not any(Q):continue
         r0,r1=(P0,P1)if (a,b)==pair else (laws[a,b],laws[a,b])
         for m,p in enumerate(P):
          if not p:continue
          for n,z in enumerate(Q):
           if not z:continue
           if work_cap is not None and work+C>work_cap:return None,dict(status='resource fallback',depth=L,work=work)
           h=p*z
           for c,(r,s0)in enumerate(zip(r0,r1)):
            X[c][m+n]+=h*r;X[c][m+n+1]+=h*s0
           work+=C
   for i in range(L-k+1):
    for u in V[i]:
     for v in V[i+k]:
      if (u,v)in D:
       X=D[u,v];assert all(sum(row[r]for row in X)==W[u,v]*comb(k-1,r)for r in range(k))
 X=D[s,t][y];return tuple(v/(W[s,t]*comb(L-1,r))for r,v in enumerate(X)),dict(status='complete',depth=L,work=work,structural_mass=W[s,t])

def at(B,t):
 t=F(t);a=list(B)
 while len(a)>1:a=[(1-t)*x+t*y for x,y in zip(a,a[1:])]
 return a[0]
def split(B,t):
 t=F(t);a=list(B);L=[a[0]];R=[a[-1]]
 while len(a)>1:
  a=[(1-t)*x+t*y for x,y in zip(a,a[1:])];L.append(a[0]);R.append(a[-1])
 return tuple(L),tuple(reversed(R))
def restrict(B,a,b):
 a,b=F(a),F(b)
 if not 0<=a<=b<=1:raise ValueError('range')
 if a==b:return (at(B,a),)*len(B)
 if b<1:B=split(B,b)[0]
 if a>0:B=split(B,a/b)[1]
 return B

def spike_wire(M,pair,y,j,k):
 R=dict(M.rows)
 if not j:R.pop(pair,None)
 else:
  while not j&1:j//=2;k-=1
  R[pair]=(0,k,(y,j))
 return Model(M.symbols,M.base,R)

def best_spike_all_use(M,pair,y,docs,max_k,seconds=None,work_cap=None):
 """docs (directed edges,source,target,gold y). Whole grid incl OFF.
 Actual portable full code price, exact positive log-product comparison.
 Time/cap refusal leaves incumbent. No global optimum over architecture.
 """
 if max_k<1:raise ValueError('grid')
 docs=tuple(docs)
 start=perf_counter();end=float('inf')if seconds is None else start+seconds;C=len(M.symbols);D=1<<max_k;P0=M.base;P1=tuple(F(c==y)for c in range(C));B=[];old=[];work=0
 for e,s,t,z in docs:
  if perf_counter()>=end:return M,dict(status='unresolved polynomial prep')
  # Original law is computed only once per document; caller may supply
  # cached immutable original prediction in a scalable implementation.
  p,_=predict(M,e,s,t);old.append(p[z]);r,d=chart_polynomial(M,e,s,t,z,pair,P0,P1,None if work_cap is None else work_cap-work)
  if r is None:return M,dict(status='unresolved polynomial payload',work=work+d['work'])
  B.append(r);work+=d['work']
 if min(old)<=0:raise ValueError('positive incumbent needed')
 base_len=len(M.wire())
 def fee(j):return len(spike_wire(M,pair,y,j,max_k).wire())-base_len
 def fee_min(a,b):
  P=[fee(0)]if a==0 else[];a=max(1,a)
  if a<=b:
   # Nonzero canonical dyadic width minimized by greatest power of two
   # dividing some grid numerator in this interval; actual BCA2 wire
   # price nondecreasing with it. No full grid model allocation.
   for r in range(max_k-1,-1,-1):
    q=1<<r;j=((a+q-1)//q)*q
    if j<=b:P.append(fee(j));break
  return min(P)
 best=();model=M;leaves=0;pruned=0;nodes=0;stack=[(0,D-1)]
 while stack and perf_counter()<end:
  a,b=stack.pop();nodes+=1;P=[max(restrict(r,F(a,D),F(b,D)))for r in B]
  if min(P)<=0:pruned+=1;continue
  u=ratio_bag(P,old,fee_min(a,b))
  if bag_cmp(u,best)<=0:pruned+=1;continue
  if a==b:
   p=[at(r,F(a,D))for r in B];leaves+=1
   if min(p)<=0:continue
   z=ratio_bag(p,old,fee(a))
   if bag_cmp(z,best)>0:best=z;model=spike_wire(M,pair,y,a,max_k)
   continue
  m=(a+b)//2;stack.extend(((a,m),(m+1,b)))
 # One complete direct decoded replay only for accepted changed candidate.
 if model is not M:
  model=decode(model.wire());new=[predict(model,e,s,t)[0][z]for e,s,t,z in docs]
  a=ratio_bag(new,old,len(model.wire())-base_len);assert bag_cmp(a,best)==0
 return model,dict(status='complete finite gate grid'if not stack else'unresolved incomplete grid',nodes=nodes,leaves=leaves,pruned=pruned,work=work,seconds=perf_counter()-start,paid_gain_bits=interval(best),checkpoint_bytes=len(model.wire()))

def control():
 S=(b'A',b'B',b'C');M=Model(S,normalize((1,2,3)),{(0,1):(0,3,(2,7)),(1,2):(1,3,(4,3,1))});e=((0,1,0),(1,2,1),(2,3,0),(0,4,1),(4,2,2),(3,5,1));pair=(0,1);P0=M.base;P1=(F(1),F(0),F(0));N=0
 for y in range(3):
  B,d=chart_polynomial(M,e,0,5,y,pair,P0,P1)
  for j in range(8):
   W=spike_wire(M,pair,0,j,3);p,_=predict(W,e,0,5);assert p[y]==at(B,F(j,8));N+=1
  R=restrict(B,F(1,8),F(5,8))
  for j in range(1,6):assert min(R)<=at(B,F(j,8))<=max(R)
 docs=[(e,0,5,0)]*70
 W,d=best_spike_all_use(M,pair,0,docs,3,seconds=10);assert d['status'].startswith('complete')
 p0=[predict(M,e,0,5)[0][0]]*70;z=ratio_bag([predict(W,e,0,5)[0][0]]*70,p0,len(W.wire())-len(M.wire()))
 for j in range(8):
  x=spike_wire(M,pair,0,j,3);a=ratio_bag([predict(x,e,0,5)[0][0]]*70,p0,len(x.wire())-len(M.wire()));assert bag_cmp(z,a)>=0
 print(dict(status='PASS',exact_grid_checks=N,fit=d,scope='constructed only, no natural/heldout'))
if __name__=='__main__':control()
