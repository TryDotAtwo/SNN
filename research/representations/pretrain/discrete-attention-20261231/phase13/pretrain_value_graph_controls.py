"""Locked explanatory diagnostics, not a refit of the shipped raw-graph model. Equal second-slot recency-only baseline is trained with exactly the same normalized event objective and prefix tree wire. Preserve wake and selected role/type when substituting the latest record while ignoring the anchor identity."""
import math,hashlib,time,sys,resource
from collections import Counter,defaultdict
from gsm_raw_arithmetic import docload
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
from pretrain_value_graph import Records,Types,History,collect
from pretrain_value_graph_select import tree,label
from pretrain_value_selector import parse,choice,fit
from pretrain_value_run_law import logratio
def run(path,base,grammar,previous,gw):
 t=time.perf_counter();docs=docload(path);B,o=unpackbase(base);o1,rules=unpackgrammar(grammar);assert o==o1;T=Types(rules);M=Records(B,o,rules);p=parse(previous);r=tree(gw)
 X=[];stats=defaultdict(lambda:[0,0.,0.,0,0,0]);mesh=Counter();L=0.;LN=Counter();wins=Counter();record=Counter();C=0;U=0
 for doc,(row,rl,wb,ev) in zip(docs,collect(docs,M)):
  H=History(T);ix=0;at=0;baseL=rl;recent={};complete=set();cur=0.;orig=0.;v0=v1=0.
  for gap,y,c,lp,h,ops in row:
   at+=len(gap)
   while ix<len(M.recordlog) and M.recordlog[ix][0]<=at:H.producer(M.recordlog[ix][1]);ix+=1
   anchor=(h[0] if h else b'',ops[0] if ops else b'');old,rate=choice(p,gap,h,ops);g0=logratio(lp,old,y,rate,c);prec=lp+g0;baseL+=g0;X.append((gap,y,c,prec,h,ops))
   lab=label(r,gap)
   if lab:
    id,j=lab;bank=id&1;k=id>>1
    assert bank==0,'this frozen result has no semantic bank entries'
    w,pos=H.graphs[0].lookup(anchor,k);key=k//2;tg=key//6;edge=key%6;i=edge//2;d=edge%2;d+=d>=i
    if w:
     alt=recent[tg][d];f=j/256;g=logratio(prec,w,y,f,c);a=logratio(prec,alt,y,f,c);z=H.lexid-pos
     m=(w==y if c else w.startswith(y));m2=(alt==y if c else alt.startswith(y))
     beyond=w not in h[:5] and w not in ops[:1];remote=z>0
     orig+=g;cur+=a;v0+=g if not beyond else 0.;v1+=g if not remote else 0.
     keys=['live','closed' if c else 'censored','last' if (not c) else 'interior']
     if remote:keys.append('older_than_latest_raw_record')
     if w!=alt:keys.append('different_from_latest_same_type_field')
     if beyond:keys.append('outside_five_raw_and_latest_verified')
     if beyond and remote:keys.append('older_and_outside_old_storage')
     for Ck in keys:
      s=stats[Ck];s[0]+=1;s[1]+=g;s[2]+=a;s[3]+=m;s[4]+=m2;s[5]+=int(w!=alt)
     mesh[z]+=1;LN[(i,d,k%2,tg)]+=1
   at+=len(y)
   if c:
    H.raw(y,gap)
    if len(H.prev)==3:
     rec=tuple(x for x,g in H.prev);tp=H.prev[1][1];recent[0]=recent[T(tp)]=rec;complete.add((at+1,rec,tp))
  for off,rr in M.recordlog:
   if rr:
    record['eligible']+=1;record['same_offset_raw_type_and_all_fields']+=int((off,rr[0],rr[1]) in complete)
  wins['equal_anchor_control_doc_wins' if orig>cur+1e-9 else ('equal_anchor_control_doc_losses' if orig<cur-1e-9 else 'equal_anchor_control_doc_ties')]+=1
  C+=orig-v0;U+=orig-v1;L+=baseL
 tic=time.perf_counter();wire,m=fit(X,(1,2));rf=time.perf_counter()-tic
 return dict(docs=len(docs),runs=len(X),incumbent_nll=-L,extra_recency=m,extra_recency_sha=hashlib.sha256(wire).hexdigest(),rawgraph_vs_recency_nats=stats['live'][1]-m['gain'],rawgraph_vs_recency_after_wire_nats=stats['live'][1]-len(gw)*8*math.log(2)-m['net'],rawgraph_vs_latest_allowed_type_preserving_wakes=stats['live'][1]-stats['live'][2],rawgraph_vs_suppress_outside_allowed_five_raw_plus_one_verified=C,rawgraph_vs_suppress_older_raw_records=U,cohorts=dict(stats),cols=['offers','true_graph_gain','same_active_rate_and_type_latest_record_gain','graph_correct_offers','latesttype_correct_offers','different_returns'],age_hist=dict(mesh),frozen_usage={str(k):v for k,v in LN.items()},docs_vs_latesttype=dict(wins),record_audit=record,seconds=time.perf_counter()-t,recency_fit_seconds=rf,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),wire
