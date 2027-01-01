"""Actual BPX1 portable operator proposals using verified training-only
centered source panel. Exact directed Jensen/interaction/curvature and
actual CP tariff; complete decoded likelihood is a separate gate."""
import argparse,json,math,resource,hashlib
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from phase131_dgr_frozen_ledger import atomic_bytes
from phase134_role_bound import sha
from persistent_remote_native import NativePanel
from persistent_independent_interaction import Quadratic
from remote_shared_library import Moment
from persistent_remote_fit import propose
from broad_provider_overlay import Model
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
T0=perf_counter()
def box(a):return tuple(F(x,y)for x,y in a)
def unbox(a):return [(x.numerator,x.denominator)for x in a]
def panel(J):
 Q=Quadratic(tuple(tuple(k)for k in J['keys']),{i:box(a)for i,a in J['cold']},{(i,j):box(a)for i,j,a in J['pair']},J['events'])
 return NativePanel(Q,{g:Moment(**v)for g,v in J['moments']},{g:tuple(box(a)for a in v)for g,v in J['curvature']})
def main():
 p=argparse.ArgumentParser()
 for k in ('panel','proposal','score','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);p.add_argument('--scope',choices=('global','semantic_recipe'),required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));J=json.loads(Path(a.panel).with_suffix('.json').read_text());K=json.loads(Path(a.score).with_suffix('.json').read_text());old=Path(str(a.proposal)+'.proposal.private.bin').read_bytes();bits=J['bits']
 path=Path(str(a.panel)+'.panel.private.json')
 if not J['complete']or not K['result']['complete']or J['source']!=K['source']or J['rop_sha256']!=sha(old)or K['cp_sha256']!=sha(old)or sha(path.read_bytes())!=J['panel']['sha256']:raise ValueError('actual same complete accepted ROP source panel')
 R=json.loads(path.read_text())
 if R['source']!=J['source']or R['rop_sha256']!=sha(old)or R['bits']!=bits:raise ValueError('actual same source coefficient identity')
 Q=panel(R['global_shared'if a.scope=='global'else 'semantic_recipe'])
 if Q.events!=J['native']['active'] or sum(m.n for m in Q.moments.values())!=Q.events:raise ValueError('actual complete source operator inventory')
 W=Work(math.inf,math.inf,a.seconds);P=Physical(a.as_limit,'as')
 from bpx_grouped_factory import Factory
 factory=Factory(old)
 def build(ops,shared):
  # Cached immutable old CP and algebraic exact factory. Ordinary
  # canonical Model.read checked for the selected complete candidates.
  return factory(ops,shared,mode=0)
 Z=propose(Q,old,build,bits,bits,W,table_records=a.as_limit//128,physical=P,cp_cap=a.as_limit,also_global=False)
 A=[];out=Path(a.out)
 for i,r in enumerate(Z['candidates']):
  cp=r['cp'];M=Model.read(cp)
  if M.old!=old or M.mode!=0:raise ValueError('actual same old portable full candidate')
  q=atomic_bytes(str(out)+f'.candidate{i}.private.bin',cp)
  z=dict(index=i,cp=q,origin=r['origin'],shared=r['shared'],operator_count=len(r['ops']),jensen=r['jensen'],paid_jensen_lower=r['paid_jensen_lower'],detached_moment_bounds=r['detached_moment_bounds'],detached_paid_lower=r['detached_paid_lower'],cold=unbox(r['cold']),pair=unbox(r['pair']),full_quadratic=unbox(r['full_quadratic']),fee=r['fee']);A.append(z)
 if not A:raise ValueError(('actual no completed BPX candidate',Z['reason']))
 ret=dict(source=J['source'],old_rop_sha256=sha(old),bits=bits,scope=a.scope,candidates=A,actual_priced=Z['actual_priced'],partial_reason=Z['reason'],full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,claim='actual finite source operator CP offers; pair/curvature not full likelihood or latent advantage, TRAIN only')
 atomic_bytes(out.with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps(ret,sort_keys=True),flush=True)
if __name__=='__main__':main()
