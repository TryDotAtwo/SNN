"""Exact hard-cap CTQ1 topology/row-format/precision frontier and
scalar-price dual fallback. Named record budget, no hidden cap optimum."""
from ctw_quant_joint import *
from ctw_pareto import Frontier
class JointFrontier(Frontier):
 def charge(self,n):
  self.log["records"]+=n
  if self.cap is not None and self.log["records"]>self.cap:raise Refuse("joint Pareto record cap")
def pareto_joint(A,B,record_cap=None,*,row_byte_cap=None,row_cache_cap=None,allow_off=True):
 if B<0:raise ValueError("code budget")
 start=perf_counter();N=sum(sum(A.counts(j))for j in A.roots);S=ScaledScorer(N,0);off=row_score(S,(N,0),(1,1))
 if B<20: # tag4 + eight root flags and one-byte proper rows
  if not allow_off:raise Refuse("minimum active code")
  return b"",off,S,dict(complete=True,reason="minimum active code",records=0)
 bcap=B-4;F0=JointFrontier(S,bcap,record_cap);cache={};results={};roots=[]
 m=min(bcap-1,row_byte_cap)if row_byte_cap is not None else bcap-1
 if m<1:raise ValueError("row byte cap")
 def rows(c):
  c=tuple(c)
  if c in cache:F0.log["row_cache_hits"]+=1;return cache[c]
  left=None if F0.cap is None else max(0,F0.cap-F0.log["records"])
  V,L=row_frontier(S,c,m,left);F0.charge(L.get("scored",0));F0.log["row_calls"]+=1
  for k,v in L.items():F0.log["row_"+k]+=v
  if row_cache_cap is None or len(cache)<row_cache_cap:cache[c]=V
  return V
 def select(A):return F0.select(A)
 def local(C,j):
  return select((S.combine((q,),1),QChoice(S.combine((q,),1),j,w))for q,w in rows(C))
 for root in A.roots:
  Q=[(root,None)]
  while Q:
   j,z=Q.pop()
   if z is None:
    c=A.counts(j);L=local(c,j);F0.log["visited"]+=1
    D=[];T=A.term(j)
    if sum(T):D.append((2,-1,0,None,T))
    for b,k,n,key in compressed_children(A,j):D.append((b,k,n,key,A.counts(k)))
    # Pure routed pool cannot be improved by split at same cap:
    # use best-probability row of the split once, no larger code.
    if not all(c):results[j]=L,();continue
    masks0=[];U=0
    for mask in range(1,1<<len(D)):
     X=[x for i,x in enumerate(D)if mask>>i&1]
     if 2+sum(1 if x[0]==2 else 3 for x in X)<=bcap:
      masks0.append((mask,subtract(c,(x[4]for x in X))));U|=mask
    if not masks0:results[j]=L,();continue
    Q.append((j,(L,D,masks0,U)))
    for i,(b,k,n,key,C)in enumerate(D):
     if b!=2 and U>>i&1:Q.append((k,None))
    continue
   L,D,masks0,U=z;P={}
   for i,(b,k,n,key,C)in enumerate(D):
    if not U>>i&1:continue
    if b==2:P[i]=rows(C);continue
    l,r=results.pop(k);V=[(S.combine((q,),edgecost(1)),(b,k,1,b,v))for q,v in l]
    V.extend((S.combine((q,),edgecost(n)),(b,k,n,key,v))for q,v in r)
    P[i]=select(V)
   split=[]
   for mask,c in masks0:
    X=select((S.combine((q,),1),(w,None,()))for q,w in rows(c))
    for i,(b,k,n,key,C)in enumerate(D):
     if not mask>>i&1:continue
     X=select((S.combine((q,u)),(w,v,children)if b==2 else (w,t,children+(v,)))for q,(w,t,children)in X for u,v in P[i])
    split.extend((q,QChoice(q,j,w,t,children))for q,(w,t,children)in X)
   V=select(split)
   # Leaf incoming fee never larger than split incoming; dominance
   # can be tested in same node before external edge choice.
   P0=[];i=0;last=None
   for q,v in V:
    while i<len(L)and L[i][0].byte<=q.byte:last=L[i][0];i+=1
    if last is None or S.compare(q,last)>0:P0.append((q,v))
   results[j]=L,tuple(P0)
  l,r=results.pop(root);roots.append(select(tuple(l)+tuple(r)))
 Q=((S.zero,()),)
 for V in roots:Q=select((S.combine((q,u)),v+(x,))for q,v in Q for u,x in V)
 best=(off,b"")if allow_off else None
 for q,v in Q:
  z=S.combine((q,),4)
  if best is None or S.compare(z,best[0])>0:
   w=pack_joint(A,v);assert len(w)==z.byte<=B;best=(z,w)
 if best is None:raise Refuse("no active feasible model")
 q,w=best;QModel(w)
 return w,q,S,dict(F0.log,complete=True,model_bytes=len(w),raw_bits=N,tick_bits=S.b,loss_ticks=[q.lo,q.hi],seconds=perf_counter()-start,row_cache_entries=len(cache))
def pareto_work_upper(A,B):
 # Loose but input/resource-derived count upper with ≤8 local masks,
 # each ≤4 row/child factors merged on no more than B+1 cost cells.
 # At most two dyadic + four odds candidates/rectangle and all
 # root/leaf/split bookkeeping. Named records, not machine/RSS.
 n=len(A.depth);k=B+1
 return (64*n+16)*k*k
def budget_joint(A,B,record_cap,pass_cap,*,row_byte_cap=None,row_cache_cap=None,allow_off=True,initial_price=8):
 if B<0 or pass_cap<0 or initial_price<=0:raise ValueError("budget/price")
 N=sum(sum(A.counts(j))for j in A.roots);S=ScaledScorer(N,0)
 upper=pareto_work_upper(A,B)
 if B<20 or record_cap is None or upper<=record_cap:
  w,q,T,L=pareto_joint(A,B,record_cap,row_byte_cap=row_byte_cap,row_cache_cap=row_cache_cap,allow_off=allow_off)
  return w,q,T,dict(L,selected="exact Pareto",work_upper=upper,raw_lower=str(F(q.lo,T.Q)),raw_upper=str(F(q.hi,T.Q)))
 # Do not spend nearly whole named record budget on likely-refused
 # huge Pareto just to discover it. Exact scalar DP lower envelope;
 # only actual feasible CP is incumbent, upper/lower gap explicit.
 off=row_score(S,(N,0),(1,1));best=(off,b"")if allow_off else None;low=F(0);x=F(initial_price);a=b=None;L=[];start=perf_counter()
 for _ in range(pass_cap):
  if x<=0:raise AssertionError("positive scalar price")
  t=perf_counter();w,q,T,R=fit_joint(A,x,row_byte_cap=row_byte_cap,row_cache_cap=row_cache_cap,allow_off=allow_off)
  dual=F(q.lo,T.Q)+x*(len(w)-B);low=max(low,dual)
  if len(w)<=B:
   b=x if b is None else min(b,x)
   if best is None or S.compare(q,best[0])>0:best=q,w
  else:a=x if a is None else max(a,x)
  L.append(dict(price=str(x),model_bytes=len(w),dual_lower=str(dual),ledger=R,seconds=perf_counter()-t))
  if best is not None and F(best[0].hi,S.Q)-low<=1:break
  if a is None:x/=2
  elif b is None:x*=2
  else:x=(a+b)/2
 if best is None:return None,None,S,dict(complete=False,reason="no feasible active CP discovered",selected="scalar dual",work_upper=upper,passes=L,raw_lower=str(low),seconds=perf_counter()-start)
 q,w=best
 return w,q,S,dict(complete=False,selected="scalar dual",work_upper=upper,passes=L,raw_lower=str(low),raw_upper=str(F(q.hi,S.Q)),gap=str(max(F(0),F(q.hi,S.Q)-low)),model_bytes=len(w),seconds=perf_counter()-start)

