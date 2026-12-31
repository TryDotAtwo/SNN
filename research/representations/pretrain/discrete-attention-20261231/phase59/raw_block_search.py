"""Resource-bounded joint predicate block search with exact supports,
certified whole decoded score and honest unresolved upper. No data loader.
Input decoded byte channel pairs and finite categorical outcomes only.
"""
from raw_block_codec import *
from raw_block_bounds import *
from raw_block_fit import FitRows,fit_block
from raw_substring_presence import masks
from bcd_codec import dense_fee,spike_fee,sparse_fee
from bcd_chart_aux import cmp,bounds,join
from time import perf_counter
from heapq import heappush,heappop
from itertools import accumulate
from math import ceil
from ctw_mdl import Refuse


def min_row(C):return min(dense_fee(C,(C-1).bit_length()),min(spike_fee(C,1,j)for j in range(C)),*(sparse_fee(C,s.bit_length(),s)for s in range(2,C)))
class Search:
 def __init__(self,docs,A,*,deadline,mode='exact',features=None,vertex_budget=None,bound_cache_cap=None,partition_cap=None,group_cap=0,node_cap=None,payload_cap=None,max_width=None,tier_cap=None,sparse_node_cap=None,cmp_cap=None):
  self.t=perf_counter();self.end=deadline;self.docs=tuple(docs);A=tuple(A);self.N=len(A)
  if self.N!=len(docs)or not self.N or any(type(x)!=bytes for row in docs for x in row)or any(len(row)!=2 for row in docs)or any(type(a)!=bytes for a in A):raise ValueError('decoded raw byte ABI')
  self.S=tuple(sorted(set(A)));C=len(self.S)
  if C<2:raise ValueError('multiple categorical outcomes')
  y={x:i for i,x in enumerate(self.S)};Y=[0]*C
  for i,a in enumerate(A):Y[y[a]]|=1<<i
  self.P=tuple(m.bit_count()+1 for m in Y);self.Y=tuple(Y);self.ALL=(1<<self.N)-1;self.T=Ticks(Y,self.P,deadline=deadline,cache_cap=bound_cache_cap);F=[];self.source=[]
  if features is None:
   for ch in(0,1):
    if perf_counter()>=deadline:raise Refuse('raw mask preparation deadline')
    D,n=masks([row[ch]for row in docs]);F.extend(((ch,f),m)for m,f in D.items());self.source.append(dict(channel=ch,sam_states=n,masks=len(D)))
  else:
   # Explicit offered feature library permits full proof within that menu.
   # Validate each supplied support against actual decoded raw strings.
   F=list(features)
   for f,m in F:
    ch,w=f;feature_wire(f);assert m==sum((1<<i)for i,x in enumerate(docs)if w in x[ch])
  self.I=Index(F,Y,self.ALL,deadline);self.F=len(self.I.A);self.rows=FitRows(self.S,self.P,Y,docs,mode=mode,payload_cap=payload_cap,max_width=max_width,tier_cap=tier_cap,sparse_node_cap=sparse_node_cap,cmp_cap=cmp_cap,deadline=deadline);self.best=self.rows.prior;self.g=();self.lower=0;self.log=Counter();self.vertex_budget=vertex_budget;self.partition_cap=partition_cap;self.group_cap=group_cap;self.node_cap=node_cap;self.serial=0;self.omitted=0;self.history=[];self.done=[];self.RF=min_row(C);self.features_explicit=features is not None
  # Raw finest-partition bound, no per-cell code charge (a descendant
  # can pool rows). Once every observation singleton, no further split.
  V=(self.ALL,)
  for c,k,f,m in self.I.A:
   if perf_counter()>=deadline:raise Refuse('finest partition deadline')
   V=partition(V,m)
   if len(V)==self.N:break
  self.fine=sum(self.T.gain(counts(m,Y))for m in V);self.finest=len(V)
  self.fees=[0]+list(accumulate(sorted(k for c,k,f,m in self.I.A)));self.hprofit=[0]+list(accumulate(sorted((self.T.entropy_gain(self.N,m.bit_count(),m.bit_count())-8*self.T.S*k for c,k,f,m in self.I.A),reverse=True)))
  self.kmax=0
  for k in range(1,self.F+1):
   if self.fine-8*self.T.S*(self.fees[k]+self.overhead(k))<=0:break
   self.kmax=k
 def overhead(self,k):
  # Feature-count framing replaces prior count; active count at least
  # one byte. At least one local key+tag and one positive row payload;
  # for split charged bounds the local key+tag already subtracted.
  return ul(k)+(self.RF-1)+key_bytes(k)+1
 def fixed_fee(self,k):return ul(k)+(self.RF-1)
 def size_upper(self,k):
  root=self.T.gain(counts(self.ALL,self.Y));S=self.T.S
  return min(self.fine-8*S*self.fees[k],root+self.hprofit[k])-8*S*self.overhead(k)
 def node_bound(self,sel,A,cost,k,node):
  left=k-len(sel);S=self.T.S
  if node.hi<=(sel[-1]+1 if sel else 0):return None
  # Need enough distinct later features. Index contains unique masks;
  # if candidate node ends too late, this weak check is still safe.
  if self.F-max(node.lo,sel[-1]+1 if sel else 0)<left:return None
  if left==1:
   z=self.I.bound(self.T,A,node,k,self.vertex_budget,True)-8*S*(cost+node.fee+self.fixed_fee(k));return z
  raw=self.I.bound(self.T,A,node,k,self.vertex_budget,False)
  rem=left-1;z=min(self.fine-8*S*(cost+node.fee+self.fees[rem]),raw-8*S*(cost+node.fee)+self.hprofit[rem])-8*S*self.overhead(k)
  return min(z,self.size_upper(k))
 def push(self,Q,sel,A,cost,k,node):
  z=self.node_bound(sel,A,cost,k,node);self.log['bounds']+=1
  if z is None or z<=self.lower:self.log['excluded_clusters']+=1;return
  self.serial+=1;heappush(Q,(-z,self.serial,sel,A,cost,node));self.log['peak_queue']=max(self.log['peak_queue'],len(Q))
 def check(self,sel,A,cost,k,u):
  z=self.T.uppart(A,k)-8*self.T.S*(cost+self.fixed_fee(k))
  if z<=self.lower:self.log['excluded_blocks']+=1;return
  f=tuple(self.I.A[j][2]for j in sel);M,g,L=fit_block(self.rows,f,self.I.lookup,partition_cap=self.partition_cap,group_cap=self.group_cap);self.log['row_block_fits']+=1
  if cmp(g,self.g)>0:
   g=self.rows.full(M,g);self.best=M;self.g=g;l,h=bounds(g,1);self.lower=max(self.lower,int(l*self.T.S));self.history.append(dict(features=len(M.features),bytes=len(M.wire()),paid_gain=[str(l),str(h)],atoms=len(A),search=L,seconds=perf_counter()-self.t))
  if not L['complete']:self.omitted=max(self.omitted,z);self.log['incomplete_row_blocks']+=1
 def target(self,k):
  Q=[];self.push(Q,(),(self.ALL,),0,k,self.I.root);Seen=defaultdict(list);local=0
  while Q:
   if perf_counter()>=self.end or self.node_cap is not None and self.log['popped']>=self.node_cap:break
   nz,_,sel,A,cost,node=heappop(Q);u=-nz;self.log['popped']+=1;local+=1
   if u<=self.lower:continue
   if node.left is not None:
    self.push(Q,sel,A,cost,k,node.left);self.push(Q,sel,A,cost,k,node.right);continue
   j=node.lo
   if sel and j<=sel[-1]:continue
   c,fee,f,m=self.I.A[j];B=partition(A,m)
   if B==A:self.log['redundant_feature']+=1;continue
   J=sel+(j,);d=cost+fee
   # Same partition/selected width, earlier last ID and no greater
   # physical feature bytes dominates all future strict refinements.
   s=(len(J),B);V=Seen[s]
   if any(a<=j and b<=d for a,b in V):self.log['partition_dominance']+=1;continue
   Seen[s]=[(a,b)for a,b in V if not(j<=a and d<=b)]+[(j,d)]
   if len(J)==k:self.check(J,B,d,k,u)
   else:self.push(Q,J,B,d,k,self.I.root)
  upper=max(0,-Q[0][0])if Q else 0;self.omitted=max(self.omitted,upper);self.done.append(dict(target=k,popped=local,complete_frontier=not Q,pending=len(Q),remaining_upper_ticks=upper))
  return not Q
 def run(self):
  if self.I.root is not None:
   for k in range(1,self.kmax+1):
    u=self.size_upper(k)
    if u<=self.lower:self.done.append(dict(target=k,proven_cost_exclusion=True));continue
    if perf_counter()>=self.end or self.node_cap is not None and self.log['popped']>=self.node_cap:
     self.omitted=max(self.omitted,u);continue
    try:self.target(k)
    except MemoryError:
     self.log['memory_refusal']+=1;self.omitted=max(self.omitted,u,*[self.size_upper(j)for j in range(k+1,self.kmax+1)]);break
  l,h=bounds(self.g,1);upper=max(h,F(self.omitted,self.T.S));return self.best,dict(scope='all strict-refinement raw signature blocks in disclosed feature menu; exact decoded accepts, upper includes unfinished size/row search',status='certified optimum value'if self.omitted<=self.lower else'unresolved valid upper',features=self.F,feature_menu='explicit'if self.features_explicit else'all distinct raw substring presence supports',sam=self.source,index_nodes=self.I.nodes,finest_atoms=self.finest,kmax_from_cost=self.kmax,classes=len(self.S),rows=self.N,baseline_bytes=len(self.rows.prior.wire()),bytes=len(self.best.wire()),paid_gain_bits=[str(l),str(h)],global_upper_bits=str(upper),seconds=perf_counter()-self.t,history=self.history,targets=self.done,search=dict(self.log),row_search=dict(self.rows.log),bound_work=dict(self.T.log,box_cache_entries=len(self.T.cache)),scope_note='duplicate FIT masks and redundant feature partitions represented by cheaper observed-equivalent raw feature; unseen laws may differ')

def fit(docs,A,seconds,**kw):
 t=perf_counter();S=tuple(sorted(set(A)));P=tuple(sum(a==s for a in A)+1 for s in S)
 try:R=Search(docs,A,deadline=t+seconds,**kw)
 except Refuse as e:return unpack(off(S,P)),dict(status=str(e),scope='unresolved preparation, no feature exclusions',seconds=perf_counter()-t)
 M,L=R.run();return M,L
