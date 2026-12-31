"""Frozen eval, no training or labels. Reads user-supplied PREDECLARED docs from root's docload; returns native raw likelihood and descriptive strata only. A user of this module, not its model, decides which dataset is authorized. To avoid leakage this agent ran ONLY TRAIN."""
import math
from collections import defaultdict
from pretrain_value_arithmetic_bridge import ValueLM,collect
from pretrain_value_selector import parse,choice,action
from pretrain_value_run_law import logratio
def eval(docs,grammar,lex,full):
 r0=parse(lex);r1=parse(full);out=defaultdict(lambda:[0,0.,0.,0,0,0,0]);N=0;B=0;LL=0.;WB=0.;wlt=[0,0,0];eventn=0;seen=0
 for d,(rows,L,G,m) in enumerate(collect(docs,grammar)):
  gain=0.;N+=1;B+=len(docs[d]);LL+=L;WB+=G;eventn+=len(m)
  for i,(gap,y,c,lp,h,pr) in enumerate(rows):
   v,a=choice(r0,gap,h,pr);s,b=choice(r1,gap,h,pr);x=logratio(lp,v,y,a,c);z=logratio(lp,s,y,b,c);gain+=z-x
   u=bool(v and (v==y if c else v.startswith(y)));w=bool(s and (s==y if c else s.startswith(y)))
   mode=action(r1,gap);op=bool(mode and mode[0]==2 and s)
   cohorts=['ALL','complete' if c else 'right_censored','last' if i+1==len(rows) else 'notlast']
   if op:cohorts.append('emitted_producer_address')
   if c:
    cohorts+=['not_previously_observed' if y not in h else ('latest_raw' if h[0]==y else 'earlier_other_raw')]
    if y in pr and (not h or h[0]!=y):cohorts.append('earlier_produced_not_latest_raw')
    if op and (not h or s!=h[0]):cohorts.append('native_offer_not_latest_raw')
   for k in cohorts:
    o=out[k];o[0]+=1;o[1]+=x;o[2]+=z;o[3]+=u;o[4]+=w;o[5]+=w and not u;o[6]+=u and not w
  wlt[0 if gain>1e-10 else (1 if gain< -1e-10 else 2)]+=1
 return dict(docs=N,raw_bytes=B,accepted_native_values=eventn,root_joint_nll=-LL,root_wb_nll=-WB,lex_bpb=-(LL+out['ALL'][1])/(B*math.log(2)),full_bpb=-(LL+out['ALL'][2])/(B*math.log(2)),full_minus_lex_nats=out['ALL'][2]-out['ALL'][1],docs_win_loss_tied=wlt,cohorts=dict(out),columns=['n','lex_gain','full_gain','lex_correct_source_offers','full_correct_source_offers','only_full_correct','only_lex_correct'])
