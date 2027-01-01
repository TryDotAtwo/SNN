"""Actual static affordable-rule menu screen, no nominal source grounding."""
import json,sys,time,resource
from pathlib import Path
from raw_lexical_odds import read_frames
from phase188_rule_packet import prepare
from phase194_joint_local import read_local
from phase190_structural_direct import features
from phase165_joint_raw_grammar import blob
from joint_latent_parse import Limits
from latent_rule_provenance import Compiler,relevant_rules
from latent_static_rule_fee import query_caps,static_screen
from predictive_state_operations import Work,ticks
t=time.perf_counter();sec=float(sys.argv[1]);rec=int(sys.argv[2]);I0,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');I=tuple((r['source'],r['query'])for r in I0);old=Path('phase194_local_joint_direct.private.bin').read_bytes();jml,(S,key,n,R0,B)=read_local(old);P,D,R,Q,meta=prepare(I,None,sec,rec);R=tuple(relevant_rules(P,R,Q));A=B.answers;bits=(128*len(I)).bit_length()+1;scale=1<<bits;W=Work(sys.maxsize,rec,sec);L=Limits(sys.maxsize,rec,sec)
oldprob=tuple(R0[int(features(S,s,q,W).get(key,0)>n)].prob(A,y)for(s,q),y in zip(I,Y));rawcap=sum(ticks(1/x,bits)[1]for x in oldprob);physical=len(old)+rawcap//(8*scale);C=Compiler(P,R,Q,L,physical-len(old))
def outer(P):return len(b'JSM1'+blob(old)+blob(P.wire())+blob(b''))
caps=query_caps(C,A,physical,outer);Q0=tuple(i for i,c in enumerate(caps)if c>=0);bad=tuple(i for i,c in enumerate(caps)if c<0)
Z=static_screen(C,max(0,*caps),queries=Q0,physical_query_exclusions=bad)
out=dict(scope='actual static affordable abstract rule use, no nominal grounding/heldout; fixed declared menu only',offered_rules=len(R),offered_queries=len(Q),absolute_cap=physical,one_query_rule_caps=list(caps),original_writable=len({w.pred for c in P.choices for e in c.effects for w in e}),complete=Z.complete,stats=Z.stats,retained_rules=len(Z.optional),retained_query_count=len(Z.queries),retained_input_pred_count=len(Z.inputs),seconds=time.perf_counter()-t,peak_named=L.peak,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
Path('phase204_static_fee.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
