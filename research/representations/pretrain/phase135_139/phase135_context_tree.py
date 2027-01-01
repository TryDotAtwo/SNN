"""Actual causal role context partition provider. Private tree packet."""
import argparse,json,math,resource,struct,os
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import meta_source,FrozenLedger,atomic_bytes
from role_chain_score import Manifest
from phase134_role_bound import sha
from forest_conditional_bernstein import observed_forest
from causal_suffix_partitions import build
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
T0=perf_counter();U=struct.Struct('<Q');NODE=struct.Struct('<qQQQQqQ')
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','ledger','plan','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--offer',type=int,required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as');out=Path(a.out)
 with FrozenLedger(a.ledger,old,raw,O)as L:
  D=Manifest(a.plan,old,raw,O,L.bits);X,M,st,_=D.offer(a.offer)
  with D.graph(X,W)as G,D.queries(X,G,M,W)as Q:
   A,P,scope=observed_forest(G,M,Q,W);C=tuple(i for i,p in zip(A,P)if p>=0);pos=tuple(int(G.pos[i])for i in C);starts=tuple(O[G.doc(i)]for i in C)
   rc=(a.as_limit-phys.extent())//8;t=perf_counter();T=build(raw,pos,starts,W,rc);elapsed=perf_counter()-t
   # Private node record: parent, minimum suffix depth, actual common
   # depth, representative index in C, count, incoming byte or terminal,
   # terminal flag; children reconstruct from parents. No raw literals
   # in packet, actual source witness recovered causally when needed.
   b=b''.join(NODE.pack(n.parent,n.entry,n.common,n.rep,n.count,n.incoming,int(n.terminal))for n in T.nodes)
   c=b''.join(U.pack(i)for i in C);d=b''.join(U.pack(i)for i in T.leaves)
   q=atomic_bytes(str(out)+'.nodes.private.bin',b);r=atomic_bytes(str(out)+'.call_roles.private.bin',c);s=atomic_bytes(str(out)+'.leaf_assignment.private.bin',d)
   stats=T.stats();R=dict(source=I,old_sha256=sha(old),offer_index=a.offer,plan_manifest_sha256=sha((Path(a.plan)/'manifest.json').read_bytes()),scope=scope,tree=stats,private_packets=dict(nodes=q,calls=r,leaves=s),source_tree_seconds=elapsed,named_work=W.n,peak_named_records=W.peak,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in R.items()if k not in('private_packets','plan_manifest_sha256')},sort_keys=True),flush=True)
if __name__=='__main__':main()
