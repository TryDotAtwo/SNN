"""Positive joint row-table enclosure on a finite causal forest.

For any fixed public row dispatch per parent state, tied Bernoulli
row parameters are in [0,1]^R. Homogenize every realized edge in every
row by multiplying unused rows by q+(1-q). Positive multi-row
Bernstein control coefficients give a simultaneous all-rate upper.
No splitting of latent roles, no edge labels or independent posterior.
Explicit named resource refusal: high row count/degree uses other
positive execution/interval route, not a model exclusion.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb,prod
from array import array
from dataclasses import replace
from predictive_state_operations import Refused,ticks
from latent_role_program import Op,role_sign
from role_chain_score import box_ticks

def observed_forest(G,M,Q,W,allow_missing=False):
 """Exact positive proper-family reduction, roots fair. Keep ancestor
 closure of nonroot informative roles (including informative roots
 when their descendant reaches an observation). Every deleted
 unobserved subtree integrates one. Root-only informative comps
 integrate one under the unchanged fair root. No parity-specific
 query omission transferred without this proof."""
 N=G.N;roots=[];alive=bytearray(N);active=set();info=bytearray(N)
 for i,p in enumerate(G.parent):
  r=i if p<0 else roots[p];roots.append(r);s=role_sign(M.roles[0],G.byte(i));info[i]=bool(s)
  if s and p>=0:alive[i]=1;active.add(r)
  W.charge(1,3*N,'actual general observable forest support')
 for i in range(N-1,-1,-1):
  p=int(G.parent[i])
  if alive[i] and p>=0:alive[p]=1
 A=tuple(i for i in range(N)if alive[i]);B={i:j for j,i in enumerate(A)}
 missing=tuple(i for i in A if info[i]and not Q.contains(i))
 if missing and not allow_missing:raise Refused('actual new conditional graph requires counterpart packet')
 G0=tuple(-1 if G.parent[i]<0 else B[int(G.parent[i])]for i in A)
 return A,G0,dict(original_roles=N,original_calls=G.called,retained_roles=len(A),retained_calls=sum(p>=0 for p in G0),retained_components=len(active),omitted_informative=sum(info)-sum(info[i]for i in A),additional_required_counterparts=len(missing))

def add(A,B):
 D=dict(A)
 for k,v in B.items():D[k]=D.get(k,0)+v
 return D

def scale(A,v):
 return {k:x*v for k,x in A.items()if x*v}
def conv(A,B,W,cap,live=0):
 if live>cap:raise Refused('actual joint bound named record cap')
 D={}
 for a,x in A.items():
  for b,y in B.items():
   k=tuple(i+j for i,j in zip(a,b));D[k]=D.get(k,0)+x*y
  W.charge(len(B),live+len(A)+len(B)+len(D),'actual joint positive coefficient convolution')
  if live+len(A)+len(B)+len(D)>cap:raise Refused('actual joint bound convolution cap')
 return D
def branch(A,B,row,rows,W,cap,live=0):
 # A=child plus, B=child minus. Row index actual tied table
 # dispatch for this parent state. All other rows are dummy
 # q+(1−q), preserving common homogeneous degree for every term.
 others=tuple(i for i in range(rows)if i!=row)
 if len(others)>=cap.bit_length()or (1<<len(others))>cap:raise Refused('actual joint homogeneous dummy row extent')
 D={}
 for state,P in ((1,A),(0,B)):
  for k,x in P.items():
   for d in product((0,1),repeat=len(others)):
    a=list(k);a[row]+=state
    for j,b in zip(others,d):a[j]+=b
    q=tuple(a);D[q]=D.get(q,0)+x
   W.charge(1<<len(others),live+len(A)+len(B)+len(D),'actual tied Bernoulli row branch')
   if live+len(A)+len(B)+len(D)>cap:raise Refused('actual joint bound branch cap')
 return D

def component_upper(P,degree,rows,exp,bits,W):
 """Normalized homogeneous Bernstein coefficients. Binomial basis
 sums to one separately per tied row, so max controls entire box."""
 if not P:return None
 c=[comb(degree,k)for k in range(degree+1)];best=F(0)
 for k,v in P.items():
  if len(k)!=rows or any(not 0<=j<=degree for j in k):raise ValueError('actual joint coefficient index')
  z=F(v,prod(c[j]for j in k)*(1<<exp));best=max(best,z)
  W.charge(rows+1,len(P),'actual joint Bernstein normalized coefficient')
 return ticks(best,bits)[1]if best else None

def upper(G,M,means,Q,W,bits,rows,row_dispatch,cap,physical=None,allow_missing=False):
 if type(rows)is not int or rows<1 or type(cap)is not int or cap<1:raise ValueError('actual joint rate resources')
 A,P,meta=observed_forest(G,M,Q,W,allow_missing);S=1<<bits;n=len(A);Z=(0,)*rows;D={};sizes={};records=0;high=0;coeff_n=0;roots_n=0;max_degree=0;max_coeff=0
 # Positive upper emission endpoints from same paired actual boxes.
 for i in range(n-1,-1,-1):
  old=A[i];p=P[i];l,h=box_ticks(*means.get(old),S);e0,e1=S+h,S-l
  if min(e0,e1)<0:raise ValueError('actual nonnegative role channel')
  if i in D:
   a,b=D.pop(i);records-=len(a)+len(b);size=sizes.pop(i)
  else:a=b={Z:1};size=1
  a=scale(a,e0);b=scale(b,e1)
  if p<0:
   q=add(a,b);d=size-1;v=component_upper(q,d,rows,bits*size+1,bits,W)
   if v is None:raise Refused('actual upper component zero')
   high+=v;roots_n+=1;coeff_n+=len(q);max_degree=max(max_degree,d);max_coeff=max(max_coeff,len(q))
  else:
   rp,rm=row_dispatch(old,1),row_dispatch(old,-1)
   if any(type(r)is not int or not 0<=r<rows for r in (rp,rm)):raise ValueError('actual proper row dispatch')
   u=branch(a,b,rp,rows,W,cap,records);v=branch(a,b,rm,rows,W,cap,records+len(u))
   if p in D:
    x,y=D.pop(p);records-=len(x)+len(y);u=conv(x,u,W,cap,records+len(y)+len(v));v=conv(y,v,W,cap,records+len(u));size+=sizes.pop(p)-1
   D[p]=(u,v);sizes[p]=size+1;records+=len(u)+len(v)
  if records>cap:raise Refused('actual retained joint coefficient cap')
  W.charge(1,records,'actual retained joint positive coefficient forest')
  if physical is not None:physical.admit(0)
 if D or roots_n!=meta['retained_components']:raise AssertionError('actual complete forest bound extent')
 return dict(raw_upper_ticks=high,rows=rows,components=roots_n,coefficient_count=coeff_n,max_component_degree=max_degree,max_component_coefficients=max_coeff,**meta)
def min_fee(M,bits):
 # All realizable one-argument finite proper binary conditional maps
 # covered by direct table or sparse Walsh with one/two terms. Each
 # required integer varint emits at least one byte; these witnesses
 # attain one-byte values on every relevant field.
 candidates=[Op.table(1,(F(1,2),F(0))),Op.sparse(1,(((),F(1,2)),)),Op.sparse(1,(((0,),F(1,2)),)),Op.sparse(1,(((),F(1,4)),((0,),F(1,4))))]
 return 8*min(replace(M,ops=(a,)).payload_bytes for a in candidates)*(1<<bits)
