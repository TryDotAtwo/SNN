"""Reproducible public TRAIN fit. No test access, labels, future evidence or hand-coded GSM markup. Both competitors share exactly the same root GRA1+GBG1 distribution. Optional shared provenance source changes finite address vocabulary only. Supply exact digests of BOTH frozen root dependencies, identity of official TRAIN pinned by this experiment."""
import json,math,sys,time,hashlib,gzip,base64,resource
from collections import Counter,defaultdict
from pathlib import Path
from gsm_raw_arithmetic import docload
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
from pretrain_value_arithmetic_bridge import ValueLM,collect
from pretrain_value_selector import fit,parse
from pretrain_value_selector import choice,action
from pretrain_value_deploy import bounds
from pretrain_value_run_law import logratio
TRAIN='17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'
def sha(b):return hashlib.sha256(b).hexdigest()
def fitmain(path,bpath,mfile,bsha,msha):
 t=time.perf_counter();dat=Path(path).read_bytes();assert sha(dat)==TRAIN
 b=Path(bpath).read_bytes();m=Path(mfile).read_bytes()
 assert sha(b)==bsha and sha(m)==msha
 docs=docload(path);B,order=unpackbase(b);o,rules=unpackgrammar(m);assert o==order
 M=ValueLM(B,order,rules);seg=[];index=[];L=0.;BG=0.;nprod=0;reclens=[];moments=0;opcats=Counter();dist=0
 for rows,ll,gg,op in collect(docs,M):
  index.append((len(seg),len(seg)+len(rows)));seg.extend(rows);L+=ll;BG+=gg;nprod+=len(op);moments+=len({v for _,v,_ in op});opcats.update((name+(':new-vs-both-operands' if new else ':equals-an-operand')) for _,v,(name,new) in op);dist=max(dist,max((len(x[0]) for x in rows),default=0))
 tcollect=time.perf_counter()-t;tic=time.perf_counter();w0,m0=fit(seg,(1,));dur0=time.perf_counter()-tic
 tic=time.perf_counter();w1,m1=fit(seg,(1,2));dur1=time.perf_counter()-tic
 root0=parse(w0);root1=parse(w1);agg=defaultdict(lambda:[0,0.,0.,0,0,0,0,0,0]);docsout=[0,0,0];posop=Counter();ctxstates=Counter()
 for lo,hi in index:
  dz=0
  for i in range(lo,hi):
   gap,y,c,lp,h,pr=seg[i];v,a=choice(root0,gap,h,pr);z,beta=choice(root1,gap,h,pr)
   g0=logratio(lp,v,y,a,c);g1=logratio(lp,z,y,beta,c);dz+=g1-g0
   p0=bool(v and (y==v if c else v.startswith(y)));p1=bool(z and (z==y if c else z.startswith(y)))
   sel=action(root1,gap);isop=bool(sel and sel[0]==2 and z)
   cohort=['all','complete' if c else 'censored','last_numeric_run' if i+1==hi else 'interior_numeric_run']
   if c:
    typ='never_seen' if y not in h else ('repeat_latest_raw' if h[0]==y else 'earlier_raw_not_latest')
    cohort +=[typ]
    if y in pr and h and h[0]!=y:cohort+=['prior_produced_not_latest_raw']
    if isop and (not h or z!=h[0]):cohort+=['producer_offer_differs_from_latest_raw']
    if isop and v!=z:cohort+=['producer_offer_differs_from_lexical_chosen']
   if isop:cohort+=['live_producer_offer'];posop[sel[1]]+=1;ctxstates[sel[2]]+=1
   for k in cohort:
    a0=agg[k];a0[0]+=1;a0[1]+=g0;a0[2]+=g1;a0[3]+=bool(v);a0[4]+=bool(z);a0[5]+=p0;a0[6]+=p1;a0[7]+=p1 and not p0;a0[8]+=p0 and not p1
  docsout[0 if dz>1e-10 else (1 if dz< -1e-10 else 2)]+=1
 assert abs(agg['all'][1]-m0['gain'])<1e-5 and abs(agg['all'][2]-m1['gain'])<1e-5
 return dict(train_source_sha=TRAIN,base_sha=bsha,grammar_sha=msha,docs=len(docs),raw_bytes=sum(map(len,docs)),root_base_bytes=len(b),root_grammar_bytes=len(m),source_qualified_events=nprod,unique_event_values_summed_within_docs=moments,producer_type_counts=dict(opcats),arithmetic_baseline_nll=-L,wb_nll=-BG,lex=m0,full=m1,lex_bounds=bounds(root0),full_bounds=bounds(root1),raw_gain_increment=m1['gain']-m0['gain'],net_gain_increment=m1['net']-m0['net'],doc_gain_win_loss_tie=docsout,metrics=dict(agg),metric_columns=['runs','lex_gain_nats','joint_gain_nats','lex_live_offers','joint_live_offers','lex_match','joint_match','joint_only_match','lex_only_match'],producer_ages=dict(posop),producer_rates=dict(ctxstates),lex_sha=sha(w0),joint_sha=sha(w1),build_seconds=tcollect,lex_fit_seconds=dur0,full_fit_seconds=dur1,full_seconds=time.perf_counter()-t,maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),w0,w1
if __name__=='__main__':
 a,l,f=fitmain(*sys.argv[1:]);print(json.dumps(a,separators=(',',':')));print(json.dumps([base64.b64encode(gzip.compress(w,mtime=0)).decode() for w in (l,f)]))
