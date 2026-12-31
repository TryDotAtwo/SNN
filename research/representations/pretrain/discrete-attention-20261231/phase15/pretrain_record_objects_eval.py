"""Frozen independent evaluator. Primary: complete chronological raw LL of full vs strong matched lexical/statistical control. Evaluate a prospective source at most once; do not refit. No game/event prediction is requested or made."""
import math,hashlib,statistics
from collections import defaultdict,Counter
from pretrain_record_objects_fit import unpack,gain
from pretrain_record_objects_memory import Memory
def evaluate(D,bg,w0,w1,train_values=None):
 heads=[unpack(w0),unpack(w1)];stats=defaultdict(lambda:[0,0.,0.,0.,0,0,0,0]);L=WB=HIST=0.;B=0;docdiff=[];ages=Counter();byop=Counter()
 for d in D:
  h=Memory(bg);e0=e1=0.;B+=len(d)
  for ctx,prefix,y,c,lp,delim in bg.events(d):
   outputs=[t.get(ctx,(None,0)) for t in heads];read=[h.read(pg,prefix) for pg,j in outputs]
   (a,j0),(b,j1)=outputs;(v0,t0),(v1,t1)=read
   q0=gain(lp,v0,y,c,j0);q1=gain(lp,v1,y,c,j1)
   alt,_=h.read(b,prefix,True);qa=gain(lp,alt,y,c,j1)
   e0+=q0;e1+=q1;keys=['all','complete' if c else 'censored']
   m=[bool(w is not None and (w==y if c else w.startswith(y))) for w in (v0,v1,alt)]
   keyed=b is not None and b[0] in (3,4) and v1 is not None
   if keyed:
    byop[b[0]]+=1;keys+=['live_object_lookup']
    if v1!=alt:keys.append('identity_changes_value_vs_matched_unkeyed')
    if v1!=v0:keys.append('object_vs_full_lexical_suggest_different')
    if t1 is not None:ages[h.serial-t1]+=1
    if train_values is not None and v1 not in train_values:keys.append('object_emits_value_absent_from_fit_vocabulary')
   if train_values is not None and y not in train_values:keys.append('observed_field_absent_fit_vocabulary')
   for k in keys:
    g=stats[k];g[0]+=1;g[1]+=q0;g[2]+=q1;g[3]+=qa;g[4]+=m[0];g[5]+=m[1];g[6]+=m[2];g[7]+=bool(keyed)
   if c:
    h.field(y)
    if delim==10:h.record(prefix+(y,))
  L+=bg.last_hist;WB+=bg.last_raw;HIST+=bg.last_hist_only;docdiff.append(e1-e0)
 s=stats['all'];l0=L+s[1];l1=L+s[2]
 return dict(documents=len(D),raw_bytes=B,fields=s[0],base_wb_nll=-WB,base_hist_only_nll=-HIST,base_universal_nll=-L,control_nll=-l0,object_nll=-l1,baseline_bpb=-L/(B*math.log(2)),control_bpb=-l0/(B*math.log(2)),object_bpb=-l1/(B*math.log(2)),same_slot_delta_nats=l1-l0,same_slot_after_incremental_wire_nats=l1-l0-8*math.log(2)*(len(w1)-len(w0)),same_activation_remove_key_delta_nats=s[2]-s[3],doc_wins_losses_tied=[sum(d>1e-9 for d in docdiff),sum(d< -1e-9 for d in docdiff),sum(abs(d)<=1e-9 for d in docdiff)],median_doc_delta_nats=statistics.median(docdiff),doc_delta_nats=docdiff,age_hist=dict(ages),which_read=dict(byop),cohorts=dict(stats),columns=['instances','control_loggain','keyed_loggain','same_wake_remove_key_loggain','control_field_match','keyed_field_match','remove_key_field_match','live_object_reads'])
