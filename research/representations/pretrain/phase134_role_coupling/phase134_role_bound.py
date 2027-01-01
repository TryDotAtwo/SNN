"""Actual counterpart-refined all-rate bound on admitted latest forest.
No fitted coefficient required for exclusion. Exact even-character
sum and min-weight information-set upper, matched static coarse bound.
Only source/aggregate output, private packets retained.
"""
import argparse,hashlib,json,resource,math,struct
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from collections import defaultdict
from bisect import bisect_left
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from role_chain_score import Manifest,Means,kind
from latent_role_program import role_sign,target_query_only_box
from predictive_state_operations import Work,ticks
from pst_structured_memory_fit import Physical
T0=perf_counter();R=struct.Struct('<QqQq')
def sha(x):return hashlib.sha256(x).hexdigest()
def dy(m,e):return F(m<<e)if e>=0 else F(m,1<<-e)
def box(q):return tuple(dy(*z)for z in q)
class PairPacket:
 def __init__(self,root,plan,offer,M,G,Q,L):
  self.cp=M.old;self.raw=G.raw;self.O=G.O;self.L=L;self.K=tuple(int(G.pos[i])for i in Q.ids);self.role=M.roles[0];self.receipt=J=json.loads(Path(root).with_suffix('.json').read_text());p=Path(plan)
  if not J['complete']or J['source']!=L.receipt['source']or J['old_sha256']!=sha(self.cp)or J['plan_manifest_sha256']!=sha((p/'manifest.json').read_bytes())or J['offer_index']!=offer or J['offer_sha256']!=sha((p/f'offer-{offer}.json').read_bytes())or J['query_count']!=len(self.K)or J['native_selected_target_overlap']!=len(self.K):raise ValueError('actual same counterpart plan/old/source')
  self.data=Path(str(root)+'.counterpart.private.bin').read_bytes();a=J['counterpart']
  if len(self.data)!=a['bytes']or len(self.data)!=32*len(self.K)or sha(self.data)!=a['sha256']:raise ValueError('actual counterpart integrity')
 def bind(self,cp,raw,O):
  if cp!=self.cp or raw is not self.raw or tuple(O)!=self.O:raise ValueError('actual counterpart source binding')
  return self
 def mean(self,t,c,strength,s):
  i=bisect_left(self.K,t)
  if i==len(self.K)or self.K[i]!=t:raise KeyError('actual unqueried role')
  y=self.raw[t];pair=self.role.pair
  if y not in pair or c!=pair[y==pair[0]]or s!=role_sign(self.role,y)or strength!=self.role.strength:raise ValueError('actual same paired role channel')
  a,b=box(self.L.pair(t));m,e,n,f=R.unpack_from(self.data,32*i);x,z=dy(m,e),dy(n,f)
  if not 0<a<=b<=1 or not 0<x<=z<=1:raise ValueError('actual positive directed probability endpoints')
  l=F(strength)*min(1,x/b);h=F(strength)*min(1,z/a)
  return (l,h)if s>0 else(-h,-l)
def product(A):
 # Pairwise exact product avoids huge sequential rational operands.
 if not A:return F(1)
 while len(A)>1:A=[A[i]*A[i+1]for i in range(0,len(A)-1,2)]+([A[-1]]if len(A)%2 else[])
 return A[0]
def latest_bound(G,M,means,W,bits):
 if kind(M)[0]!='latest' or G.all:raise ValueError('actual latest forest needed')
 S=1<<bits;roots=[];groups=defaultdict(list);paired=0
 for i,p in enumerate(G.parent):
  r=i if p<0 else roots[p];roots.append(r);lo,hi=means.get(i);u=max(abs(lo),abs(hi))
  if not 0<=u<=1:raise ValueError('actual bounded neutral contrast')
  if u:groups[r].append(u);paired+=1
  W.charge(1,len(roots)+paired,'actual latest forest component membership')
 U=V=0;nontrivial=0;largest=0
 for A in groups.values():
  if len(A)<2:continue
  nontrivial+=1;largest=max(largest,len(A));A.sort();U+=sum(ticks(1+m,bits)[1]for m in A[:-1])
  z=(product([1+m for m in A])+product([1-m for m in A]))/2
  V+=ticks(z,bits)[1];W.charge(len(A),len(roots)+paired,'actual even-character all-rate bound')
 raw=min(U,V);fee=8*M.payload_bytes*S
 return dict(roles=G.N,calls=G.called,nonzero_certified_means=paired,components=len(set(roots)),informative_components=nontrivial,largest_informative_component=largest,information_set_upper_ticks=U,even_character_sum_upper_ticks=V,raw_upper_ticks=raw,min_nonzero_fee_ticks=fee,paid_upper_ticks=raw-fee,neutral_zero_also_available=True,mean_stats=dict(means.stats))
def static_upper(G,M,means,W,bits):
 if kind(M)[0]!='static':raise ValueError('actual matched static')
 A=B=0
 for i in range(G.N):
  lo,hi=means.get(i)
  A+=ticks(1+max(F(0),hi),bits)[1];B+=ticks(1+max(F(0),-lo),bits)[1]
  W.charge(1,kind='actual matched static coarse all-rate upper')
 U=max(A,B);fee=8*M.payload_bytes*(1<<bits)
 return dict(raw_upper_ticks=U,fee_ticks=fee,paid_upper_ticks=U-fee,mean_stats=dict(means.stats),scope='separate static coefficient sign upper; no invented zero, omitted counterpart uses target-only box')
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','plan','pairs','incumbent-receipt','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);J=json.loads(Path(a.incumbent_receipt).read_text())
 if J['source']!=I or J['old_cp_sha256']!=sha(old):raise ValueError('actual same incumbent source')
 with FrozenLedger(a.ledger,old,raw,O)as L:
  D=Manifest(a.plan,old,raw,O,L.bits);X,M,static,latest=D.offer(a.offer)
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q:
   P=PairPacket(a.pairs,a.plan,a.offer,M,G,Q,L);means=Means(G,M,L,P,certificate_model=M,query=Q);res=latest_bound(G,M,means,W,L.bits)
   C=Means(G,static,L,P,unknown=True);ctrl=static_upper(G,static,C,W,L.bits)
 bits=L.bits;scale=1<<bits;threshold=F(J['verified']['paid_upper'],1<<J['bits']);thr=-(-threshold.numerator*scale//threshold.denominator)
 R0=dict(source=I,old_sha256=sha(old),offer_index=a.offer,bits=bits,incumbent_paid_upper_ticks=thr,latest=res,static=ctrl,latest_can_certify_strict_improvement=res['paid_upper_ticks']>thr,static_coarse_can_certify_strict_improvement=ctrl['paid_upper_ticks']>thr,scope='observed actual source paired probabilities; ALL coefficient values for fixed admitted latest forest and separate matched static coarse upper; no general role-bank exclusion, no heldout',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(R0,indent=2)+'\n').encode());print(json.dumps(R0,sort_keys=True),flush=True)
if __name__=='__main__':main()
