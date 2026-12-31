"""Constructed source-only controls, full raw masks/row wire/dual bounds.
No natural, PrOntoQA or external data access.
"""
from raw_block_search import *
from raw_block_fit import *
from raw_block_bounds import *
from raw_additive_block import Design,dual,line,fit as add_fit
from raw_additive_block import endpoints as add_endpoints
from bcd_chart_aux import empirical,bag,join,negate,paid,cmp,bounds
from itertools import combinations,product
from random import Random
from time import perf_counter
from fractions import Fraction as F
import json,resource


def bound_check():
 r=Random(613);N=12;C=3;Y=[0]*C
 for i in range(N):Y[r.randrange(C)]|=1<<i
 P=tuple(m.bit_count()+1 for m in Y);B=base(P);T=Ticks(Y,P);ALL=(1<<N)-1;features=tuple(((i%2,bytes([33+i])),r.randrange(1,ALL))for i in range(15));I=Index(features,Y,ALL);q=I.root;checks=0;nodecount=0
 def g(c):return join(empirical(c),negate(bag(c,B)))
 def rec(q,A,k,charged):
  nonlocal checks,nodecount
  U=I.bound(T,A,q,k,None,charged);fee=key_bytes(k)+1 if charged else 0
  for _,_,f,m in I.A[q.lo:q.hi]:
   z=[]
   for p in partition(A,m):
    x=paid(g(counts(p,Y)),1,fee)
    if cmp(x)>0:z.extend(x)
   assert cmp(join(tuple((n,c*T.S)for n,c in z),((2,-U),)))<=0;checks+=1
  nodecount+=1
  if q.left:rec(q.left,A,k,charged);rec(q.right,A,k,charged)
 for j in range(5):
  A=partition((ALL,),r.randrange(1,ALL));rec(q,A,j+1,True);rec(q,A,j+1,False)
 return dict(node_bounds=nodecount,exact_factor_leaf_checks=checks,table_bits=T.p)

def xor():
 D=[];Y=[]
 for a,b in product(range(2),repeat=2):
  for i in range(64):D.append((b'x'if a else b'_',b'y'if b else b'_'));Y.append(b'1'if a^b else b'0')
 M,L=raw_fit(D,Y,10,mode='exact',partition_cap=10000,group_cap=40)
 assert L['status']=='certified optimum value' and len(M.features)==2 and F(L['paid_gain_bits'][0])>0
 assert L['targets'][0]['popped']==0
 # Additive model cannot recover raw independent XOR. Exact all-feature
 # gradient zero at equal prior (unbounded coefficient upper, not units).
 T=Design(D,Y,float('inf'));z,A=dual(T,tuple(T.P for _ in D),sum(T.P),None,float('inf'));assert z==0
 return dict(search=L,checkpoint_hex=M.wire().hex(),unbounded_additive_dual_zero=True,additive_features=len(T.F))

def parity():
 # Explicit offered library of three raw tests, all <3 subsets
 # population independent, no claim about OTHER substring tests.
 D=[];Y=[];F0=((0,b'x'),(0,b'y'),(1,b'z'))
 for a,b,c in product(range(2),repeat=3):
  for _ in range(64):D.append(((b'x'if a else b'_')+b'!'+(b'y'if b else b'_'),b'z'if c else b'_'));Y.append(b'1'if a^b^c else b'0')
 FM=tuple((f,sum(1<<i for i,x in enumerate(D)if f[1]in x[f[0]]))for f in F0);M,L=raw_fit(D,Y,15,mode='exact',features=FM,partition_cap=50000,group_cap=100)
 assert len(M.features)==3 and L['status']=='certified optimum value' and F(L['paid_gain_bits'][0])>0 and M.entries
 # Matched inline-only complete fixed-feature row optimum via exact
 # no-sharing row profile + full physical active count. On 8 atoms,
 # all pure equal class counts. Enumerate all 2^8 active subsets.
 I={f:m for f,m in FM};Y0=(sum(1<<i for i,a in enumerate(Y)if a==b'0'),sum(1<<i for i,a in enumerate(Y)if a==b'1'));R=FitRows((b'0',b'1'),(257,257),Y0,D,mode='exact');A=signatures(tuple(sorted(F0)),(1<<len(Y))-1,I);C={s:counts(m,Y0)for s,m in A.items()};Q={s:R.row(c)for s,c in C.items()};best=R.prior;g=()
 for v in range(1<<len(C)):
  X=R.make(tuple(sorted(F0)),{s:('i',Q[s])for j,s in enumerate(sorted(C))if v>>j&1});z=R.measured(X,C)
  if cmp(z,g)>0:best,g=X,z
 assert cmp(R.measured(M,C),g)>0
 return dict(search=L,checkpoint_hex=M.wire().hex(),matched_inline_bytes=len(best.wire()),matched_inline_gain_bits=[str(x)for x in bounds(g,1)],inline_subsets=1<<len(C))

def suppressor():
 D=[];Y=[]
 for n in range(2,66):
  for j in(-1,1):
   for _ in range(4):D.append((b'x'*n,b'y'*(n+j)));Y.append(b'1'if j>0 else b'0')
 w,L=add_fit(D,Y,8,coefficient_cap=63,limb_cap=1<<16);assert F(L['paid_gain_bits'][0])>0
 T=Design(D,Y,float('inf'));best=();one=0;maxscore=0
 for f in T.F:
  for y in range(T.C):
   for d in(-1,1):
    w0,g,A=line(T,{(*f,y):d},63,float('inf'));one+=1;maxscore=max(maxscore,A.get('exact_scores',0));assert A['status']=='complete direction'
    if cmp(g,best)>0:best=g
 assert cmp(best)==0
 return dict(fit=L,checkpoint_hex=w.hex(),all_single_coordinate_signed_lines=one,each_line_max_exact_scores=maxscore,best_single_paid_gain='0 (OFF)')

def budget_check():
 # Force unresolved frontier on the existing XOR mechanism, without
 # any body or benchmark. Upper must include exact known optimum.
 D=[];Y=[]
 for a,b in product(range(2),repeat=2):
  for i in range(64):D.append((b'x'if a else b'_',b'y'if b else b'_'));Y.append(b'1'if a^b else b'0')
 M,L=raw_fit(D,Y,10,mode='exact',partition_cap=10000,node_cap=1,vertex_budget=0,bound_cache_cap=0,group_cap=0);assert L['status']=='unresolved valid upper'
 return L
from raw_block_search import fit as raw_fit
if __name__=='__main__':
 t=perf_counter();R=dict(bounds=bound_check(),xor=xor(),parity=parity(),suppressor=suppressor(),budget=budget_check(),scope='constructed only; no data/model quality result');R['seconds']=perf_counter()-t;R['peak_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;print(json.dumps(R,indent=2,default=str))
