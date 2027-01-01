"""Actual TRAIN one-parent interaction panel on decoded ROP semantic
recipes. One native grouped pass; collapse to global tie by summing exact
directed coefficients (no repeated scan). No TEST or old observer."""
import argparse,json,math,resource,mmap,hashlib,os
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import FrozenPublicTape
from remote_odds_model import RemoteOdds
from frozen_remote_provider import Provider
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
from phase140_remote_ancestor import verify_map
from persistent_remote_native import collect,NativePanel
from persistent_independent_interaction import Quadratic
T0=perf_counter()
def badd(a,b):return (a[0]+b[0],a[1]+b[1])
def pack_box(a):return tuple((x.numerator,x.denominator)for x in a)
def serial(P):
 return dict(keys=P.quadratic.keys,events=P.events,cold=[[i,pack_box(a)]for i,a in P.cold.items()],pair=[[i,j,pack_box(a)]for(i,j),a in P.pair.items()],moments=[[g,asdict(x)]for g,x in P.moments.items()],curvature=[[g,[pack_box(x)for x in a]]for g,a in P.curvature.items()])
def collapse(P):
 D=defaultdict(lambda:(F(0),F(0)));K=defaultdict(lambda:(F(0),F(0)));V=[(F(0),F(0))]*3;M=None
 for i,a in P.cold.items():D[i%2]=badd(D[i%2],a)
 for(i,j),a in P.pair.items():k=tuple(sorted((i%2,j%2)));K[k]=badd(K[k],a)
 for m in P.moments.values():M=m if M is None else M+m
 for g,v in P.curvature.items():
  for i,a in enumerate(v):V[i]=badd(V[i],a)
 return NativePanel(Quadratic(((0,'a'),(0,'b')),dict(D),dict(K),P.events),{0:M},{0:tuple(V)})
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','tape','proposal','score','provider','grid','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();cp=Path(str(a.proposal)+'.proposal.private.bin').read_bytes();R=RemoteOdds.read(cp);J=json.loads(Path(a.grid).with_suffix('.json').read_text());K=json.loads(Path(a.score).with_suffix('.json').read_text());N=len(raw);bits=J['bits'];S=1<<bits
 if not J['complete']or J['source']!=I or K['source']!=I or J['corrected_rop_sha256']!=sha(cp)or K['cp_sha256']!=sha(cp)or J['prior_rate_ids_sha256']!=K['rate_ids']['sha256']or J['old_dgr_sha256']!=sha(old):raise ValueError('actual same verified ROP training source')
 W=Work(math.inf,math.inf,a.seconds);phys=Physical(a.as_limit,'as')
 with Provider(a.provider,cp,raw,O,a.score)as P,FrozenPublicTape(a.tape,old,raw,O,W)as T,open(str(a.grid)+'.means.private.bin','rb')as f:
  if T.base!=R.base.cp or P.receipt['native']['output_width']!=4:raise ValueError('actual same semantic leaf/provider')
  with verify_map(f,16*N,J['mean_packet']['sha256'])as mu:
   leaf=np.frombuffer(T.leaf,dtype='<u4');L=np.asarray(R.ids,dtype=np.uint32);v=L[leaf];groups=np.where(v>0,v-1,np.uint32(0));del v,leaf
   G=tuple(range(1,len(R.recipes)+1));k=2*len(G);records=k*(k+1)//2
   t=perf_counter();Q,stats=collect(a.lib,P.remote,mu,O,S,G,group_ids=groups,missing_bias=False,records=records,memory=a.as_limit-phys.extent(),seconds=a.seconds-(perf_counter()-T0));elapsed=perf_counter()-t;del groups
 if Q is None or not stats['complete']or stats['present']!=P.receipt['native']['present']or stats['active']!=P.receipt['native']['present']or stats['visited']!=N:raise ValueError(('actual complete matched interaction panel',stats))
 G=collapse(Q);packet=dict(source=I,rop_sha256=sha(cp),bits=bits,semantic_recipe=serial(Q),global_shared=serial(G));q=atomic_bytes(str(a.out)+'.panel.private.json',(json.dumps(packet,separators=(',',':'))+'\n').encode())
 ret=dict(source=I,rop_sha256=sha(cp),bits=bits,complete=True,panel=q,native=stats,global_shared_parameters=len(G.keys),global_pair_terms=len(G.pair),full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,native_seconds=elapsed,scope='actual source exact centered interaction/cold/curvature over one-parent ROP graph; semantic recipe ties and global collapse; not full likelihood or latent advantage')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in ret.items()if k!='panel'},sort_keys=True),flush=True)
if __name__=='__main__':main()
