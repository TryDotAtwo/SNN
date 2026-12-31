"""Actual matched-code CTM1 reinvestment. Exact Pareto under supplied
byte cap with explicit work-record refusal; exact scalar price DP dual
fallback and certified raw loss gap. Never call a weak depth baseline
the hard-cap optimum."""
from ctw_mdl import *
from time import perf_counter
class Frontier:
 def __init__(self,scorer,B,record_cap):
  self.S=scorer;self.B=B;self.cap=record_cap;self.log=Counter()
 def select(self,A):
  D={}
  for s,v in A:
   self.log["records"]+=1
   if self.cap is not None and self.log["records"]>self.cap:raise Refuse("Pareto transition record cap")
   if s.byte>self.B:continue
   p=D.get(s.byte)
   if p is None or self.S.compare(s,p[0])>0:D[s.byte]=(s,v)
  R=[];best=None
  for b,(s,v)in sorted(D.items()):
   if best is None or self.S.compare(s,best)>0:R.append((s,v));best=s
  self.log["largest_frontier"]=max(self.log["largest_frontier"],len(R));return tuple(R)
 def merge(self,A,B):
  return self.select((self.S.combine((s,t)),u+(v,))for s,u in A for t,v in B)
def pareto(A,B,record_cap=None,*,reduced=False):
 """Complete exact hard-cap frontier for declared compressed codec
 menu unless named record cap refuses. All future fallback semantics
 same as MDL; leaf/split incoming code distinction preserved."""
 if B<0:raise ValueError("budget")
 N=sum(sum(A.counts(j))for j in A.roots);S=Scorer(N,0);P=reduce_counts if reduced else lambda x:x;F0=Frontier(S,max(0,B-4),record_cap);R={};roots=[];start=perf_counter()
 inc=S.local((N,0),(0,0));minimum=sum(nodecost(P(A.counts(j)))for j in A.roots)+4
 if B<minimum:return b"",inc,dict(complete=True,records=0,reason="minimum active root code")
 for root in A.roots:
  Q=[(root,None)]
  while Q:
   j,stage=Q.pop();c=A.counts(j);base=nodecost(P(c))
   if stage is None:
    leaf=Choice(S.local(c,P(c),base),j)
    C=()if not all(c)else compressed_children(A,j)
    # Pure bit count: every descendant has same bit and no larger
    # training count, KT cannot improve fit; leaf dominates.
    if not all(c):R[j]=(leaf,());continue
    info=[];ad=[]
    for b,k,L,key in C:
     yes=base+edgecost(1)+nodecost(P(A.counts(k)))<=B-4
     info.append((b,k,L,key,yes))
     if yes:ad.append(k)
    Q.append((j,(leaf,tuple(info))))
    for k in ad:Q.append((k,None))
   else:
    leaf,C=stage;t=A.term(j);T=[(S.local(t,P(c)),None)]
    if sum(t):T.append((S.local(t,P(t),termcost(P(t))),True))
    X=tuple((a,(v,))for a,v in T)
    for b,k,L,key,yes in C:
     u=S.local(A.counts(k),P(c));D=[(u,None)]
     if yes:
      l,V=R.pop(k);D.append((S.combine((l.score,),edgecost(1)),(b,k,1,b,l)))
      for r in V:D.append((S.combine((r.score,),edgecost(L)),(b,k,L,key,r)))
     X=F0.merge(X,D)
    V=[]
    for z,ops in X:
     if not any(x is not None for x in ops):continue
     q=S.combine((z,),base);w=Choice(q,j,ops[0]is True,tuple(y for y in ops[1:]if y is not None))
     # Split must have extra model bytes and beat leaf raw to be
     # nondominated, including its >= leaf incoming edge length.
     if S.compare(q,leaf.score)>0:V.append((q,w))
    R[j]=leaf,tuple(v for s,v in F0.select(V))
  l,V=R.pop(root);roots.append(((l.score,l),)+tuple((v.score,v)for v in V))
 Q=((S.zero,()),)
 for C in roots:Q=F0.merge(Q,C)
 best=(inc,b"")
 for q,r in Q:
  z=S.combine((q,),4)
  if S.compare(z,best[0])>0:
   w=pack(A,r,reduced);assert len(w)==z.byte<=B;best=(z,w)
 F0.log.update(S.log);F0.log.update(complete=True,model_bytes=len(best[1]),seconds=perf_counter()-start)
 return best[1],best[0],dict(F0.log)

def reinvest(A,B,pass_cap,*,initial=None,target_loss=None,reduced=False):
 """Exact feasible models + global Lagrangian dual raw-NLL lower.
 pass_cap is actual caller work allowance; stop if target contender
 becomes decided. No claim hard-cap optimum unless gap closes.
 Uses code-based adaptive dyadic prices, not hand-chosen depths."""
 N=sum(sum(A.counts(j))for j in A.roots);S=Scorer(N,0);best=(S.local((N,0),(0,0)),b"");lower=Z;L=[];seen={};a=None;b=None;x=F(8)
 if initial is not None:
  w,q=initial
  if len(w)<=B and S.compare(q,best[0])>0:best=q,w
 for _ in range(pass_cap):
  if x in seen:break
  z,q,M,C=fit_arena(A,price_bits=x,reduced=reduced);seen[x]=(len(z),q)
  assert C.Q==S.Q
  low=F(q.lo,C.Q)+x*(len(z)-B);lower=max(lower,low)
  if len(z)<=B:
   if S.compare(q,best[0])>0:best=q,z
   b=x
  else:a=x
  L.append(dict(price=str(x),bytes=len(z),raw_loss_bounds=[str(F(q.lo,C.Q)),str(F(q.hi,C.Q))],ledger=dict(M),dual_lower=str(low)))
  upper=F(best[0].hi,S.Q)
  if target_loss is not None and (upper<=target_loss or lower>=target_loss):break
  if lower>=upper or x==0 or len(z)==B:break
  if a is None:
   # Search toward lower code pressure until cap crossed. Finite
   # caller work limit; exact price0 also possible next if lower bound
   # evidence sufficient, but no unproved break-point claim.
   x=x/2
  elif b is None:x=x*2
  else:x=(a+b)/2
 return best[1],best[0],dict(complete=False,passes=L,raw_lower=str(lower),raw_upper=str(F(best[0].hi,S.Q)),gap=str(max(Z,F(best[0].hi,S.Q)-lower)),model_bytes=len(best[1]))
