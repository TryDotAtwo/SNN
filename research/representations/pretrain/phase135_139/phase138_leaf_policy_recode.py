"""Exact source-independent re-encoding against already paid old FNG CP."""
import argparse,json
from pathlib import Path
from time import perf_counter
from phase131_dgr_frozen_ledger import atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import fngbase
from frozen_context_native import ExactFrozen
from broad_role_transport import BroadBinary
from leaf_role_policy import LeafPolicy,choose_policy
from role_operator_library import SuffixPolicy
T0=perf_counter()
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--context',required=True);p.add_argument('--score',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 old=Path(a.base).read_bytes();J=json.loads(Path(a.context).with_suffix('.json').read_text());R=json.loads(Path(a.score).read_text());B=ExactFrozen(fngbase(old));rows=[]
 if J['old_sha256']!=sha(old)or R['old_sha256']!=sha(old)or not R['score']['complete']:raise ValueError('actual same model source score')
 V={(x['candidate'],x['mode']):x for x in R['score']['scores']};S=1<<R['bits']
 for j in J['outcomes']:
  if 'cp_sha256' not in j:continue
  z=Path(str(a.context)+'.'+j['route']+'.proposal.private.bin').read_bytes()
  if sha(z)!=j['cp_sha256']:raise ValueError('actual original context CP')
  M=BroadBinary.read(z);p0=M.policies[0]
  if M.old!=old or not isinstance(p0,SuffixPolicy)or p0.terminal_rules:raise ValueError('actual ordinary causal old suffix policy')
  p1=choose_policy(B,p0)
  oldmap=[p0.default];D=dict(p0.rules)
  for i,c in enumerate(B.contexts,1):oldmap.append(D.get(c,oldmap[B.parent[i]]))
  if isinstance(p1,LeafPolicy):
   if p1.compiled_leaves()!=tuple(oldmap):raise AssertionError('actual all-history old suffix ancestor semantic equality')
  else:
   if p1!=p0:raise AssertionError('actual same literal fallback')
  N=BroadBinary(M.old,M.channels,M.bank,M.programs,M.roles,(p1,),0);q=N.wire();Z=BroadBinary.read(q)
  if Z.wire()!=q or Z.channels[0].wire()!=M.channels[0].wire()or Z.bank.wire()!=M.bank.wire()or tuple(x.wire()for x in Z.programs)!=tuple(x.wire()for x in M.programs)or Z.roles!=M.roles:raise AssertionError('actual same causal operation semantics')
  rs=[]
  for mode in (0,1,2):
   b=N.with_mode(mode).wire();x=V[j['route'],mode];fee=8*(len(b)-len(old))*S;rs.append(dict(mode=mode,cp_bytes=len(b),cp_sha256=sha(b),raw_lower_ticks=x['raw_lo'],raw_upper_ticks=x['raw_hi'],paid_lower_ticks=x['raw_lo']-fee,paid_upper_ticks=x['raw_hi']-fee))
   if mode==0:atomic_bytes(str(a.out)+'.'+j['route']+'.proposal.private.bin',b)
  rows.append(dict(route=j['route'],old_cp_bytes=len(z),new_cp_bytes=len(q),saved_bytes=len(z)-len(q),repr=type(p1).__name__,all_actual_old_context_ids_verified=len(oldmap),scores_reused=rs))
 x=dict(source=J['source'],old_sha256=sha(old),bits=R['bits'],rows=rows,full_seconds=perf_counter()-T0,scope='same causal suffix policy on every history, exact same operation channel bank and role clock; only physical old dictionary reference representation changed; reuse verified raw scores, no new source replay')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(x,indent=2)+'\n').encode());print(json.dumps(x,sort_keys=True),flush=True)
if __name__=='__main__':main()
