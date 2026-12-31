"""Blind, no-fitting paired comparison: fixed one additional record-lookup vs fixed one additional recency slot, atop identical trained VX1 pointer+AR+WB. Derived benefit only on raw question+authored answer streams. Driver neither opens test by default nor creates candidates; caller must authorize/declare the dataset. Uses actual causal source times and prices, including the unchanged common checkpoint."""
import math
from collections import defaultdict,Counter
from pretrain_value_graph import History,Types,collect
from pretrain_value_graph_select import tree,label
from pretrain_value_selector import parse,choice
from pretrain_value_run_law import logratio
def evaluate(docs,M,T,previous,graph,recency):
 p,r,g=parse(previous),parse(recency),tree(graph);sums=defaultdict(lambda:[0,0.,0.,0.,0,0,0,0]);L=0.;B=0;wlt=[0,0,0];hist=Counter();N=0
 for doc,(row,rootll,wb,ev) in zip(docs,collect(docs,M)):
  H=History(T);at=0;ix=0;last={};dl=0.;L+=rootll;B+=len(doc);N+=1
  for gap,y,c,lp,h,ops in row:
   at+=len(gap)
   while ix<len(M.recordlog) and M.recordlog[ix][0]<=at:H.producer(M.recordlog[ix][1]);ix+=1
   old,ra=choice(p,gap,h,ops);v0=logratio(lp,old,y,ra,c);L+=v0;logp=lp+v0
   h0,ra=choice(r,gap,h,ops);e0=logratio(logp,h0,y,ra,c);lab=label(g,gap);w=b'';alt=b'';rate=0.;age=-1
   if lab:
    ci,tick=lab;bank=ci&1;k=ci>>1;assert bank==0,'protocol is frozen positive RAW graph (no verified-bank paths)'
    anc=(h[0] if h else b'',ops[0] if ops else b'');w,step=H.graphs[0].lookup(anc,k)
    if w:
     rate=tick/256;age=H.lexid-step;key=k//2;tg=key//6;edge=key%6;d=edge%2;d+=d>=edge//2;alt=last[tg][d];hist[age]+=1
   gg=logratio(logp,w,y,rate,c);co=logratio(logp,alt,y,rate,c);dl+=gg-e0
   ok=[bool(n and (n==y if c else n.startswith(y))) for n in (h0,w,alt)]
   keys=['all','closed' if c else 'censored']
   if w and age>0:keys.append('older_raw_record')
   if w and w not in h[:5] and w not in ops[:1]:keys.append('outside_incumbent_store')
   if w and w!=alt:keys.append('different_from_latest_same_type_field')
   for key in keys:
    q=sums[key];q[0]+=1;q[1]+=e0;q[2]+=gg;q[3]+=co;q[4]+=ok[0];q[5]+=ok[1];q[6]+=ok[2];q[7]+=bool(w)
   at+=len(y)
   if c:
    H.raw(y,gap)
    if len(H.prev)==3:
     triple=tuple(x for x,h in H.prev);tag=T(H.prev[1][1]);last[0]=last[tag]=triple
  wlt[0 if dl>1e-9 else (1 if dl< -1e-9 else 2)]+=1
 all_=sums['all'];return dict(docs=N,bytes=B,common_nll=-L,recency_bpb=-(L+all_[1])/(B*math.log(2)),graph_bpb=-(L+all_[2])/(B*math.log(2)),logp_gain_graph_over_equally_trainable_second_recency=all_[2]-all_[1],logp_gain_graph_over_latest_same_type_field=all_[2]-all_[3],filter_older_outside_gain=sums['outside_incumbent_store'][2],doc_win_loss_tied=wlt,age_hist=dict(hist),metrics=sums,columns=['n','recency_logratio','graph_logratio','latest_same_type_logratio','recency_source_match','graph_source_match','latest_same_type_source_match','graph_nonempty'])
