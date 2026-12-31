"""Predeclared separate frozen native expression→execution metric on new conditional panel."""
import math,json,hashlib,time
from collections import Counter,defaultdict
from invocation_train import read,expression_rows,parse,Native
from invocation_deploy import Invocation
from invocation_eval import viterbi
from learned_composition_fit import modal
from mixed_native_lm import ArOffer
from learned_native_fst import AI
def eligible(g,F,G):return bool(g) and (all(x==F.op for x in g) or len(g)==1 and g[0]==G.op)
def predict(expr,F,G):
 if expr is None:return None
 e,w,g=parse(expr,0,F.bound)
 if w is None or e!=len(expr) or not eligible(g,F,G):return None
 if all(x==F.op for x in g):
  if len(w)==2:
   v=F.greedy(*w);return None if v is None else v+bytes([F.marker])
  return modal(F,w,False)
 v=G.greedy(*w);return None if v is None else v+bytes([G.marker])
def go():
 t=time.perf_counter();R=json.load(open('invocation_freeze.json'));z=R['winner'];w=open('invocation_'+z['arm']+'.bin','rb').read();assert hashlib.sha256(w).hexdigest()==z['sha'];M=Invocation(w)
 F=Native.load(open('learned_native_fst.bin','rb').read());G=Native.load(open('learned_native_fst2.bin','rb').read())
 A=ArOffer(open('gsm_joint.bin','rb').read(),open('gsm_compose.bin','rb').read());D,V=read();C=Counter();by=defaultdict(Counter)
 for d in V:
  for p,e,w,g,h,b in expression_rows(d,F):
   C['all']+=1;target=d[p:e];end=d.find(bytes([F.marker]),e);out=d[e:end+1] if end>=0 else None
   pred=viterbi(M,d[:p]);v=predict(pred,F,G);is_eligible=eligible(g,F,G)
   C['pred_expr_offered']+=pred is not None;C['pred_expr_exact']+=pred==target
   C['learned_result_offered']+=v is not None;C['learned_result_exact']+=v is not None and v==out
   C['joint_exact']+=pred==target and v is not None and v==out
   if is_eligible:
    C['target_supported']+=1;C['supported_marker_missing']+=out is None
    C['supported_expr_exact']+=pred==target;C['supported_learned_offered']+=v is not None
    C['supported_result_exact']+=v is not None and v==out;C['supported_joint_exact']+=pred==target and v is not None and v==out
    z0=by['plus' if all(x==F.op for x in g) else 'second'];z0['count']+=1;z0['expr_exact']+=pred==target;z0['joint']+=pred==target and v is not None and v==out
   if pred is not None:
    A.reset();a=None
    for x in d[:p]+pred:a=A.step(x)
    q=a[0] if a is not None else None
    C['known_offered']+=q is not None;C['known_result_exact']+=q is not None and q==out;C['known_joint_exact']+=pred==target and q is not None and q==out
    if is_eligible:C['supported_known_joint']+=pred==target and q is not None and q==out
 result=dict(counts=dict(C),by=dict(by),winner=R['winner'],seconds=time.perf_counter()-t,scope='new conditional prose and observed trigger; Viterbi expression and learned modal execution, raw observed results not semantic oracle; no Q-only/full LM greedy')
 open('invocation_pipeline_result.json','w').write(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':go()
