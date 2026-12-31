"""Exact/fallback categorical signature dictionary fitting and complete
whole decoded raw score. No source/label loader. Physical RBP1/RBD1 wire.
"""
from raw_block_codec import *
from raw_block_bounds import counts,signatures
from bcd_chart_aux import exact_row,fast_rows,bag,negate,paid,join,cmp,bounds
from itertools import combinations,chain
from time import perf_counter
from ctw_mdl import Refuse
from collections import Counter,defaultdict

class FitRows:
 def __init__(self,S,P,Y,docs,*,mode,payload_cap=None,max_width=None,tier_cap=None,sparse_node_cap=None,cmp_cap=None,deadline=float('inf')):
  self.S=tuple(S);self.P=tuple(P);self.B=base(P);self.Y=tuple(Y);self.docs=docs;self.N=len(docs);self.ys=tuple(next(j for j,y in enumerate(Y)if y>>i&1)for i in range(self.N));self.mode=mode;self.end=deadline;self.kw=dict(payload_cap=payload_cap,max_width=max_width,deadline=deadline);self.more=dict(tier_cap=tier_cap,sparse_node_cap=sparse_node_cap,cmp_cap=cmp_cap);self.cache={};self.complete={};self.log=Counter();self.prior=unpack(off(S,P));self.base_bag=score(self.prior,docs,self.ys)
 def row(self,c,m=1):
  c=tuple(c);k=c,m
  if k in self.cache:self.log['row_cache_hits']+=1;return self.cache[k]
  if perf_counter()>=self.end:raise Refuse('row deadline')
  if self.mode=='exact':q,z,L=exact_row(c,self.B,1,m,**self.kw,**self.more);self.complete[k]=L['complete'];self.log['row_tiers']+=L.get('tiers',0)
  elif self.mode=='fast':q,L=fast_rows(c,self.B,1,m,**self.kw);self.complete[k]=False;self.log['row_proposals']+=L.get('candidates',0)
  else:raise ValueError('row mode')
  self.cache[k]=q;self.log['row_fits']+=1;return q
 def relative(self,c,q):return join(bag(c,q),negate(bag(c,self.B)))
 def make(self,features,A):
  E=tuple(sorted(set(q for k,q in A.values()if k=='r'and q!=self.B)));J={q:j for j,q in enumerate(E)};M=Model(self.S,self.P,features,{s:q for s,(k,q)in A.items()if k=='i'and q!=self.B},E,{s:J[q]for s,(k,q)in A.items()if k=='r'and q!=self.B});return unpack(M.wire())
 def measured(self,M,C):
  z=join(*(self.relative(c,M.law(s))for s,c in C.items()),((2,-8*(len(M.wire())-len(self.prior.wire()))),));return z
 def full(self,M,g):
  # Actual independent replay of all raw predicate tests and decoded rows,
  # no cached training mask assumed correct here.
  M=unpack(M.wire());b=join(tuple(score(M,self.docs,self.ys).items()),negate(tuple(self.base_bag.items())));assert cmp(b,g)==0;self.log['whole_decoded_replays']+=1;return b


def exact_partition(R,Fm,C,cap):
 V=tuple(sorted(C));N=len(V);S=R.S;P=R.P;B=R.B;k=key_bytes(len(Fm));H=len(header(S,P,Fm,b'RBP1'));old=len(R.prior.wire());memo={};log=Counter();used=set()
 def row(c):
  c=tuple(c);used.add((c,1));return R.row(c)
 def pooled(ids):return tuple(sum(C[i][j]for i in ids)for j in range(len(S)))
 def dp(mask,r,h):
  z=mask,r,h
  if z in memo:return memo[z]
  if perf_counter()>=R.end or cap is not None and log['states']>=cap:raise Refuse('signature partition cap')
  log['states']+=1
  if not mask:
   cost=old if not r else price(H,(0,)*len(h),h,r,0);ans=paid((),1,cost-old),()
  else:
   a=mask&-mask;i=a.bit_length()-1;p=V[i];rem=mask^a;best=None
   def offer(g,A,z):
    nonlocal best
    v=join(g,z[0]);log['transitions']+=1
    if best is None or cmp(v,best[0])>0:best=v,A+z[1]
   offer((),(),dp(rem,r,h));q=row(C[p]);offer(paid(R.relative(C[p],q),1,k+len(row_wire(B,q))),((p,('i',q)),),dp(rem,r+1,h))
   x=rem
   while True:
    ids=tuple(V[j]for j in range(N)if (x|a)>>j&1);c=pooled(ids);q=row(c);g=paid(R.relative(c,q),1,len(ids)*(k+1)+len(row_wire(B,q)));offer(g,tuple((j,('r',q))for j in ids),dp(mask^(x|a),r+len(ids),tuple(sorted(h+(len(ids),)))))
    if not x:break
    x=(x-1)&rem
   ans=best
  memo[z]=ans;return ans
 try:g,A=dp((1<<N)-1,0,())
 except Refuse:return R.prior,(),dict(log,complete=False,status='partition cap')
 M=R.make(Fm,dict(A));z=R.measured(M,C);assert cmp(z,g)>=0
 return M,z,dict(log,complete=all(R.complete[x]for x in used),status='all signature partitions; unknown rows complete only when row tiers finish',used_row_profiles=len(used))

def fallback(R,Fm,C,group_cap):
 B=R.B;k=key_bytes(len(Fm));V=tuple(sorted(C));A={};log=Counter();best=R.prior,();Rows={}
 def offer(A0):
  nonlocal best,A
  M=R.make(Fm,A0);z=R.measured(M,C);log['wire_trials']+=1
  if cmp(z,best[1])>0:best=M,z;A=dict(A0);return True
  return False
 # With no shared dictionary, exact prefix of individually profitable
 # row proposals gives best actual active-count choice in that library.
 from functools import cmp_to_key
 try:
  for p in V:
   q=R.row(C[p]);Rows[p]=q
  G=[]
  for p,q in Rows.items():
   if q!=B:G.append((p,q,paid(R.relative(C[p],q),1,k+len(row_wire(B,q)))))
  G.sort(key=cmp_to_key(lambda a,b:-cmp(a[2],b[2])or(a[0]>b[0])-(a[0]<b[0])));Z={}
  for p,q,g in G:
   if cmp(g)<=0:break
   Z[p]=('i',q);offer(Z)
  # Shared row may justify many signatures even when each alone cannot
  # pay. Seed possible values from each observed profile and all pooled
  # count-label groups; assign to every subset by rank of local gain
  # for fixed first-entry candidate (actual full wire on prefixes).
  By=defaultdict(list)
  for p in V:By[max(range(len(B)),key=lambda y:(C[p][y],-y))].append(p)
  pool=lambda G:tuple(sum(C[p][j]for p in G)for j in range(len(B)))
  E=set(q for q in Rows.values()if q!=B)
  for G in chain(By.values(),(V,)):
   q=R.row(pool(G));
   if q!=B:E.add(q)
  def rank(q):
   T=[]
   for p in V:
    oldq=A.get(p,('i',B))[1];z=R.relative(C[p],q);w=R.relative(C[p],oldq);T.append((p,join(z,negate(w))))
   T.sort(key=cmp_to_key(lambda a,b:-cmp(a[1],b[1])or(a[0]>b[0])-(a[0]<b[0])));return T
  for q in sorted(E):
   if perf_counter()>=R.end or log['groups']>=group_cap:break
   log['groups']+=1;T=rank(q);Z=dict(A)
   for p,g in T:
    if perf_counter()>=R.end:break
    Z[p]=('r',q);offer(Z)
  # Pair union can relearn unknown row, including heterogeneous old q.
  for G in combinations(V,2):
   if perf_counter()>=R.end or log['groups']>=group_cap:break
   log['groups']+=1;q=R.row(pool(G));Z=dict(A)
   for p in G:Z[p]=('r',q)
   offer(Z)
 except Refuse:pass
 return best[0],best[1],dict(log,complete=False,status='bounded signature mapping proposals; no exact partition claim')

def fit_block(R,features,lookup,*,partition_cap,group_cap):
 Fm=tuple(sorted(features));M=(1<<R.N)-1;A=signatures(Fm,M,lookup);C={s:counts(m,R.Y)for s,m in A.items()};L=[]
 if partition_cap is not None and (1<<len(A))-1<=partition_cap:
  X,g,st=exact_partition(R,Fm,C,partition_cap);L.append(st)
  if st['complete']:return X,g,dict(complete=True,atoms=len(A),search=L)
 else:X,g=R.prior,()
 if perf_counter()<R.end:
  Z,z,st=fallback(R,Fm,C,group_cap);L.append(st)
  if cmp(z,g)>0:X,g=Z,z
 return X,g,dict(complete=False,atoms=len(A),search=L)
