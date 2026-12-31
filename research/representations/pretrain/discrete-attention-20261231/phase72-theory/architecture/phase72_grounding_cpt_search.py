"""Exact finite shared-vs-independent lexical/semantic transport
search. For fixed q source and prior, transport-only raw paired gain
equals conditional-answer gain (q marginal independent C)."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from math import prod
from time import perf_counter
from phase72_common import Meter,Refused,put
from phase72_common import ExactCompare,Cap,norm,row_wire
from phase72_common import bits
from phase72_grounding_transport import Transport,primitive,onehot
from phase72_circuit import aggregate,compare_cancel

@dataclass(frozen=True)
class Obs:
 alpha:tuple # actual q-only lexical type posterior
 answer:tuple # actual proper per-op probability of raw observed answer
 weight:F=F(1)
 def __post_init__(self):
  if not self.alpha or not self.answer or min(self.alpha)<0 or sum(self.alpha)!=1 or min(self.answer)<0 or max(self.answer)>1 or self.weight<0:raise ValueError('conditional observation')

def paid_terms(T,O):
 return aggregate(tuple((sum((a*sum((p*x for p,x in zip(r,o.answer)),F(0))for a,r in zip(o.alpha,T.P)),F(0)),F(o.weight))for o in O if o.weight))

def codec_lower(rows):
 """Actual CPT1 partial code lower over remaining row alternatives,
 minimum across all declared exact representation routes."""
 U=len(rows);V=len(rows[0][0]);h=4+len(put(U))+len(put(V))+1
 A=[h+sum(min(len(row_wire(r))for r in R)for R in rows)] # dense
 if U==V and all(any(onehot(r)==i for r in R)for i,R in enumerate(rows)):A.append(h)
 S=set(rows[0])
 for R in rows[1:]:S.intersection_update(R)
 if S:A.append(h+min(len(row_wire(r))for r in S))
 if all(any(onehot(r)is not None for r in R)for R in rows):A.append(h+(U*bits(V)+7)//8)
 # Dictionary row count/ID width monotone. Every forced unique row
 # shipped; if none forced at least one actual row from union.
 F0={R[0]for R in rows if len(R)==1};n=max(1,len(F0));fee=sum(len(row_wire(r))for r in F0)if F0 else min(len(row_wire(r))for R in rows for r in R)
 A.append(h+len(put(n))+fee+(U*bits(n)+7)//8)
 return min(A)

@dataclass
class Result:
 status:str
 best:Transport
 nodes:int
 leaves:int
 pruned:int
 root_bound:tuple|None
 work:dict

def search(incumbent,observations,menus,wire_cap,common_fee=0,deadline=float('inf'),limits=None,cmp=None,tangent=True):
 """Exact finite row menu, actual CPT code and all-use conditional
 likelihood. Per-record rowwise maximum upper and global AM-GM dual
 sharing each row across all records. If cap, retains valid incumbent
 or actual best checked; unvisited options unresolved."""
 m=Meter(limits);cmp=cmp if cmp is not None else ExactCompare();O=tuple(o for o in observations if o.weight);U,V=incumbent.U,incumbent.V
 assert len(menus)==U and all(len(o.alpha)==U and len(o.answer)==V for o in O)
 M=tuple(tuple(sorted(set(primitive(r)for r in R)))for R in menus);assert all(R and all(len(r)==V for r in R)for R in M)
 best=incumbent;b=paid_terms(best,O);fee=common_fee+len(best.wire())
 if fee>wire_cap:raise ValueError('exact transport search requires feasible incumbent')
 nodes=leaves=pruned=0;status='complete';root=None
 W=sum((o.weight for o in O),F(0));R0=[None]*len(O);C=[]
 try:
  # Shared exact per-record/row choice contribution. Actual row CPT
  # alternatives can be deterministic/zero support, not stale EM.
  for i,o in enumerate(O):
   if perf_counter()>=deadline:raise Refused('deadline')
   A=[]
   for u,R in enumerate(M):
    B=[]
    for r in R:
     m.add('transport_contribution_cells',V);B.append(o.alpha[u]*sum((p*x for p,x in zip(norm(r),o.answer)),F(0)))
    A.append(tuple(B))
   C.append(tuple(A));R0[i]=sum((o.alpha[u]*sum((p*x for p,x in zip(incumbent.P[u],o.answer)),F(0))for u in range(U)),F(0))
  H=None
  if tangent and W and all(R0):
   H=[]
   for u,R in enumerate(M):
    H.append(tuple(sum((o.weight*C[i][u][k]/R0[i]for i,o in enumerate(O)),F(0))for k in range(len(R))))
  old=tuple(o.weight for o in O);order=tuple(sorted(range(U),key=lambda u:(-sum(o.weight*o.alpha[u]for o in O)/len(M[u]),u)))
  choice=[None]*U
  def visit(d):
   nonlocal best,b,fee,nodes,leaves,pruned,root
   if perf_counter()>=deadline:raise Refused('deadline')
   m.add('transport_branch_nodes');nodes+=1
   R=tuple((M[u][choice[u]],)if choice[u] is not None else M[u]for u in range(U));f=common_fee+codec_lower(R)
   if f>wire_cap:pruned+=1;return
   if d==U:
    leaves+=1;T=Transport(tuple(x[0]for x in R));q=paid_terms(T,O);g=common_fee+len(T.wire());assert g>=f
    if g<=wire_cap and compare_cancel(cmp,q,g,b,fee)>0:best=T;b=q;fee=g
    return
   q=[]
   for i,o in enumerate(O):
    m.add('transport_bound_cells',U)
    p=sum((C[i][u][choice[u]]if choice[u] is not None else max(C[i][u])for u in range(U)),F(0));q.append((p,F(o.weight)))
   q=aggregate(q)
   if H is not None:
    S=sum((H[u][choice[u]]if choice[u] is not None else max(H[u])for u in range(U)),F(0));t=aggregate(tuple((p,F(o.weight))for p,o in zip(R0,O))+((S/W,W),))
    if compare_cancel(cmp,t,f,q,f)<0:q=t
   if d==0:root=q
   if compare_cancel(cmp,q,f,b,fee)<=0:pruned+=1;return
   u=order[d];K=list(range(len(M[u])));K.sort(key=lambda k:(M[u][k]!=incumbent.rows[u],len(row_wire(M[u][k])),M[u][k]))
   for k in K:choice[u]=k;visit(d+1)
   choice[u]=None
  visit(0)
 except (Refused,Cap,RecursionError):status='unresolved resource/deadline'
 return Result(status,best,nodes,leaves,pruned,root,dict(m.count))

def independent_search(incumbent,observations,rows,wire_cap,common_fee=0,cmp=None):
 """Same q source, independent semantic op (every C row same).
 Exact full offered row menu, actual independent code. Return best
 independent or None if no admitted, not incumbent from other family."""
 cmp=cmp if cmp is not None else ExactCompare();O=tuple(observations);best=None;b=None;fee=None
 for r in rows:
  T=Transport((tuple(r),)*incumbent.U);f=common_fee+len(T.wire())
  if f>wire_cap:continue
  q=paid_terms(T,O)
  if best is None or compare_cancel(cmp,q,f,b,fee)>0:best=T;b=q;fee=f
 return best

def design_rank(probes,U,V):
 """Exact affine identifiability of C on row-sum-zero tangent, given
 ACTUAL q posterior alpha and full output event coefficients K_v(y|q).
 Caller supplies observable event probes, not merely target labels.
 Rank U(V−1) iff these linear observations determine all C rows."""
 piv={}
 for alpha,K in probes:
  assert len(alpha)==U and len(K)==V
  a=[F(alpha[u])*(F(K[v])-F(K[-1]))for u in range(U)for v in range(V-1)]
  for j,r in sorted(piv.items()):
   if a[j]:
    x=a[j];a=[u-x*v for u,v in zip(a,r)]
  j=next((i for i,x in enumerate(a)if x),None)
  if j is not None:piv[j]=tuple(x/a[j]for x in a)
 return len(piv),U*(V-1)
