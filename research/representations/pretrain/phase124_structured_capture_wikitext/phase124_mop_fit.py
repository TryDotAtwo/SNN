"""Actual same-source typed structured memory birth, bounded source only."""
from time import perf_counter
START=perf_counter()
from pathlib import Path
from hashlib import sha256
import argparse,json,math,resource
from predictive_state_operations_cli import limit_as,load_source,atomic,atomic_json,nowusage
def run(a):
 limit=limit_as(a.as_limit);deadline=START+a.seconds
 from predictive_state_operations import Model as PST,Tape,Work,Refused
 from frozen_context_native import Unresolved
 from pst_structured_memory_model import Model
 from pst_structured_memory_fit import fit
 from pst_compact_acquire_v2 import Postings
 import event_cursor_gate_v2 as scorer
 oldcp=Path(a.old).read_bytes();old=PST.read(oldcp);base=old.base
 out=a.out;atomic(out+'.bin',oldcp)
 W=None;source=None;stages={};winner=None;R=None;status='prep pending';verified=0;controls={};admitted=[];last_guard=None
 def progress(M,meta):
  nonlocal verified,winner
  I=dict(meta);z=I.pop('_wire');X=Model.read(z)
  if X.wire()!=z or M.wire()!=z:raise AssertionError('actual accepted MOP CP')
  verified+=1;winner=X;atomic(out+'.bin',z)
  rec=dict(I,cp_sha256=sha256(z).hexdigest(),source=source,elapsed=perf_counter()-START)
  atomic_json(out+'.partial.json',rec);print(json.dumps(dict(event='verified strict structured memory source incumbent',**rec),default=str),flush=True)
 def control_progress(M,meta):
  I=dict(meta);z=I.pop('_wire');X=Model.read(z);assert X.wire()==z
  q=I['classification'];controls[q]=dict(I,cp_sha256=sha256(z).hexdigest(),elapsed=perf_counter()-START)
  atomic(out+'.'+q+'.bin',z);atomic_json(out+'.controls.json',controls)
  print(json.dumps(dict(event='verified structured copy control',**controls[q]),default=str),flush=True)
 def admission(event,meta):
  nonlocal last_guard
  I=dict(meta);g=I.pop('guard',None)
  I['guard_code_bytes']=None if g is None else len(bytes.fromhex(g))
  I['guard_code_sha256']=None if g is None else sha256(bytes.fromhex(g)).hexdigest()
  I['event']=event;I['elapsed']=perf_counter()-START;last_guard=I
  # Preserve aggregate progress without raw guard/event field bytes.
  if event=='finish' or not admitted:print(json.dumps(dict(event='route_'+event,**{k:v for k,v in I.items()if k!='event'}),default=str),flush=True)
  admitted.append(I)
 try:
  raw,O,source=load_source(a)
  left=deadline-perf_counter()
  if left<=0:raise Refused('actual source read time')
  W=Work(math.inf if a.work is None else a.work,math.inf if a.records is None else a.records,left)
  q=perf_counter();T=Tape.from_raw(base,raw,O,W);del raw;stages['compact_public_tape_seconds']=perf_counter()-q
  q=perf_counter();P=Postings(T,W,T.N+len(T.P));stages['shared_guard_postings_seconds']=perf_counter()-q
  winner,R=fit(T,old,W,competitor_paid=0,cp_cap=None,progress=progress,control_progress=control_progress,scorer=scorer,max_guard_fields=1,max_term_nodes=3,physical_bytes=limit,memory_scope='as',postings=P,admission_progress=admission)
  status=R['status']
  if winner is not None and verified==0:atomic(out+'.bin',winner.wire())
 except (Refused,MemoryError,Unresolved) as e:status='resource partial: '+type(e).__name__+' '+str(e)
 z=Path(out+'.bin').read_bytes()
 Z=dict(scope='same actual WikiText raw source, old trained PST fixed, first typed structured operation birth; finite offered grammar, no unseen or global optimum',source=source,old_cp_bytes=len(oldcp),old_cp_sha256=sha256(oldcp).hexdigest(),base_cp_sha256=sha256(base).hexdigest(),cp_bytes=len(z),cp_sha256=sha256(z).hexdigest(),verified_callbacks=verified,controls=controls,status=status,fit=R,stages=stages,admission_records=admitted,last_guard=last_guard,elapsed_seconds=perf_counter()-START,actual_as_limit_bytes=limit,seconds_contract=a.seconds,named_work=None if W is None else W.n,peak_named_records=None if W is None else W.peak,work_by_kind=None if W is None else dict(W.stats),**nowusage())
 atomic_json(out+'.json',Z);print(json.dumps({k:Z[k]for k in ('status','cp_bytes','cp_sha256','verified_callbacks','elapsed_seconds','peak_rss_kib','stages')},default=str),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('raw','metadata','old','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);p.add_argument('--work',type=int);p.add_argument('--records',type=int)
 a=p.parse_args();assert math.isfinite(a.seconds)and a.seconds>0;run(a)
