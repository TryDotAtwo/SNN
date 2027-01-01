"""Actual source context library candidates; shared old pair packet.
Finite suffix partition proposals, whole canonical RLL code, direct
positive forest score and matched detached control. No new old query.
"""
import argparse,json,math,resource,struct
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from phase134_role_bound import PairPacket,sha
from forest_conditional_bernstein import observed_forest
from role_chain_score import Manifest,Means
from predictive_state_operations import Work,Refused
from context_suffix_learning import propose,materialize,dispatch,forest_score
T0=perf_counter();NODE=struct.Struct('<qQQQQqQ');U=struct.Struct('<Q')
def packet(root,name,j,fmt):
 p=Path(str(root)+name);z=p.read_bytes()
 if len(z)!=j['bytes']or sha(z)!=j['sha256']or len(z)%fmt.size:raise ValueError('actual source tree packet integrity')
 return tuple(fmt.iter_unpack(z))
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','plan','pairs','tree','incumbent-receipt','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);J=json.loads(Path(a.incumbent_receipt).read_text());out=Path(a.out);T=json.loads(Path(a.tree).with_suffix('.json').read_text())
 if J['source']!=I or J['old_cp_sha256']!=sha(old)or T['source']!=I or T['old_sha256']!=sha(old)or T['offer_index']!=a.offer or T['plan_manifest_sha256']!=sha((Path(a.plan)/'manifest.json').read_bytes()):raise ValueError('actual same source tree/old/plan')
 p=T['private_packets'];nodes=packet(a.tree,'.nodes.private.bin',p['nodes'],NODE);calls=tuple(x[0]for x in packet(a.tree,'.call_roles.private.bin',p['calls'],U));leaves=tuple(x[0]for x in packet(a.tree,'.leaf_assignment.private.bin',p['leaves'],U))
 if len(nodes)!=T['tree']['nodes']or len(calls)!=len(leaves)or any(j>=len(nodes)for j in leaves)or nodes[0][0]!=-1 or any(not 0<=n[0]<j for j,n in enumerate(nodes[1:],1)):raise ValueError('actual tree grammar')
 with FrozenLedger(a.ledger,old,raw,O)as L:
  if J['bits']!=L.bits:raise ValueError('actual same incumbent precision')
  D=Manifest(a.plan,old,raw,O,L.bits);X,M,st,_=D.offer(a.offer);scale=1<<L.bits
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q:
   P0=PairPacket(a.pairs,a.plan,a.offer,M,G,Q,L);m=Means(G,M,L,P0,certificate_model=M,query=Q);A,P,scope=observed_forest(G,M,Q,W)
   if calls!=tuple(i for i,j in zip(A,P)if j>=0):raise ValueError('actual source context call identity')
   t=perf_counter();offers,F0,witness,meta=propose(nodes,calls,leaves,G,M,m,W,L.bits);fit_seconds=perf_counter()-t
   results=[];seen=set();best=None
   for route,ids,l,h in offers:
    C=materialize(M,ids,F0,witness)
    if C is None:results.append(dict(route=route,status='neutral/off proposal',rules=0));continue
    M2,z=C;key=sha(z)
    if key in seen:results.append(dict(route=route,status='same canonical CP as prior proposal'));continue
    seen.add(key);t=perf_counter();rows=dispatch(G,M,M2,A,P,W);b,c=forest_score(A,P,m,rows,W,L.bits);fee=8*M2.payload_bytes*scale
    # Exact source dispatch verifies current chosen role-clock/argument,
    # score all observed-relevant forest components. Inactive unseen
    # source events are neutral by the positive proof.
    R=dict(route=route,status='actual decoded policy source geometry and full directed positive forest',rules=len(M2.policies[0].rules),ops=len(M2.bank.functions),active_nonzero_calls=sum(x!=(0,0)for x in rows.values()),extra_bytes=M2.payload_bytes,cp_bytes=len(z),cp_sha256=key,neutral_jensen_lower=l,neutral_jensen_upper=h,raw_lower=b[0],raw_upper=b[1],paid_lower=b[0]-fee,paid_upper=b[1]-fee,detached_raw_lower=c[0],detached_raw_upper=c[1],detached_paid_lower=c[0]-fee,detached_paid_upper=c[1]-fee,score_seconds=perf_counter()-t)
    results.append(R)
    if best is None or R['paid_lower']>best[0]['paid_lower']:best=(R,z)
   if best:atomic_bytes(str(out)+'.proposal.private.bin',best[1])
   data=dict(source=I,old_sha256=sha(old),offer_index=a.offer,bits=L.bits,incumbent_lower_ticks=J['verified']['paid_lower'],incumbent_upper_ticks=J['verified']['paid_upper'],tree_nodes=len(nodes),context_calls=len(calls),source_scope=scope,proposal_meta=meta,materialized=len(seen),fit_seconds=fit_seconds,results=results,best=None if best is None else best[0],accepted=False,scope='finite causal suffix context partition proposal priorities; all other policies/rates/architectures deferred, not excluded; same source pair packet, full positive score and detached algebraic comparator; independent complete decoded provider rebind required if winning',full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(data,indent=2)+'\n').encode());print(json.dumps(data,sort_keys=True),flush=True)
if __name__=='__main__':main()
