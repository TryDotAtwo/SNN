"""Root one actual selected OLD DGR counterpart pass for admitted RLC1 plan.
Each doc resets; replay only needed original prefixes through final
admitted query. Existing source target endpoint and exact overlap check.
Do not publish private query packet, labels or source/model bytes.
"""
import argparse,hashlib,json,math,os,resource,struct,bisect
from pathlib import Path
from time import perf_counter
from fractions import Fraction
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from role_chain_preflight import source_model
from dgr_selected_ledger import Schedule,Query,export
from semantic_shared_renewal_io import Unresolved
from pst_structured_memory_fit import Physical
T0=perf_counter();R=struct.Struct('<QqQq');U=struct.Struct('<Q')
def sha(x):return hashlib.sha256(x).hexdigest()
def checked(root,j):
 p=root/j['file'];b=p.read_bytes()
 if len(b)!=j['bytes']or sha(b)!=j['sha256']:raise ValueError('actual source-plan packet integrity')
 return b
def dy(q):
 m,e=q
 return Fraction(m<<e)if e>=0 else Fraction(m,1<<-e)
def interval(q):return tuple(map(dy,q))
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','plan','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));phys=Physical(a.as_limit,'as');raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();root=Path(a.plan);manifest=(root/'manifest.json').read_bytes();m=json.loads(manifest);out=Path(a.out);meta=out.with_suffix('.json')
 if m['source']!=I or m['old_sha256']!=sha(old)or m['old_bytes']!=len(old):raise ValueError('actual same source and old role plan')
 if not 0<=a.offer<len(m['offers']):raise IndexError('actual admitted plan index')
 ob=checked(root,m['offers'][a.offer]);o=json.loads(ob);g=m['graphs'][o['graph']];b=checked(root,g);qb=checked(root,o['query']);n=g['roles']
 if len(b)!=24*n or len(qb)!=8*o['query_count']:raise ValueError('actual graph/query extents')
 P=tuple(U.unpack_from(b,8*i)[0]for i in range(n));Q=tuple(x[0]for x in struct.iter_unpack('<Q',qb));M=source_model(old,bytes.fromhex(o['model']))
 if P!=tuple(sorted(set(P)))or Q!=tuple(sorted(set(Q)))or any(i>=n for i in Q)or M.payload_bytes!=o['extra_cp_bytes'] or not Q:raise ValueError('actual canonical role plan')
 pair=M.roles[0].pair;ends={};J=[]
 for j in Q:
  t=P[j];d=bisect.bisect_right(O,t)-1
  if not 0<=d<len(O)-1 or not O[d]<=t<O[d+1]or raw[t]not in pair:raise ValueError('actual paired sequence target')
  ends[d]=max(ends.get(d,O[d]),t+1);J.append((j,t,d,pair[raw[t]==pair[0]]))
 # A fresh doc prefix is exactly the original causal law up to the
 # final queried byte; DGR independently resets all state each doc.
 B=bytearray();O2=[0];start={}
 for d,t in sorted(ends.items()):
  start[d]=len(B);B.extend(raw[O[d]:t]);O2.append(len(B))
 X=bytes(B);del B;O2=tuple(O2);F=tuple(Query((1<<c,),(),True)for c in pair);ranges=[]
 for _,t,d,c in J:
  q=start[d]+t-O[d];i=pair.index(c)
  if ranges and ranges[-1][1]==q and ranges[-1][2]==i:ranges[-1]=(ranges[-1][0],q+1,i)
  else:ranges.append((q,q+1,i))
 # Reserve actual packed schedule and native storage using hard AS;
 # memory budget is explicit remaining headroom, not nominal RSS.
 memory=a.as_limit-phys.extent()
 if memory<=0:raise Unresolved('actual remaining query physical capacity')
 t0=perf_counter();S=Schedule(X,O2,F,ranges,memory,a.seconds-(perf_counter()-T0),physical=phys,physical_limit=a.as_limit);prep=perf_counter()-t0
 with FrozenLedger(a.ledger,old,raw,O)as L:
  if L.bits!=m['bits']:raise ValueError('actual frozen target source precision')
  z=export(a.lib,old,X,O2,S,a.as_limit-phys.extent(),a.seconds-(perf_counter()-T0),full_targets=False,selected_targets=True,physical=phys,physical_limit=a.as_limit);z.require_complete()
  try:
   if z.queries_done!=len(Q) or z.selected_rows!=len(Q)or z.events_done!=len(Q):raise AssertionError('complete actual query extent')
   complete=0
   for k,(_,t,d,c) in enumerate(J):
    oldlo,oldhi=interval(L.pair(t));nowlo,nowhi=interval(z.selected_pair(k));lo,hi=interval(z.query_pair(k))
    if max(oldlo,nowlo)>min(oldhi,nowhi)or not 0<lo<=hi<=1:raise ArithmeticError('actual cropped old replay endpoint mismatch')
    complete+=1
   v=z.queries;dest=str(out)+'.counterpart.private.bin';r=atomic_bytes(dest,v);v.release();rec=z.receipt
  finally:z.close()
 J0=dict(complete=True,source=I,old_sha256=sha(old),plan_manifest_sha256=sha(manifest),offer_sha256=sha(ob),offer_index=a.offer,query_count=len(Q),query_docs=len(ends),prefix_bytes=len(X),native_selected_target_overlap=complete,counterpart=r,selected_native=rec,prepare_seconds=prep,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual directed counterpart packet in canonical admitted role query order; one cropped doc-prefix selected old DGR replay')
 atomic_bytes(meta,(json.dumps(J0,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in J0.items()if k not in('counterpart','selected_native')},sort_keys=True),flush=True)
if __name__=='__main__':main()
