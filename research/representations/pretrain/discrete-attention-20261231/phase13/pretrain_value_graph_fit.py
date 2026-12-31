"""One official TRAIN fit of content-addressed records over an immutable comparable baseline. Caller supplies physically declared SHA-pinned files, no answer metadata or heldout access. No final-answer oracle."""
import sys,math,time,resource,json,gzip,base64,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from gsm_raw_arithmetic import docload
from gsm_arithmetic_deploy import unpackbase,unpackgrammar
from pretrain_value_graph import Records,Types,History,items
from pretrain_value_graph_select import fit,tree,label,score
from pretrain_value_selector import parse
from pretrain_value_run_law import logratio
PIN=('17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465','c4ba8535702c331ab7dbe202fe61b33a09fd5db6df72a1def867461e6d55573c','3d394007e7eb936612f29f12d1a24373f6523c152aba11d97b905ee4ec322b4f','3cc2d9aed70f5527b7c910cd0bc477804adf0eb2fbaf513d067c80ef2090ff2a')
def sha(b):return hashlib.sha256(b).hexdigest()
def diagnose(B,rawrows,events,types,r0,r1,sg):
 H=History(types);ix=0;at=0;gain=0.;stats=Counter()
 for j,((gap,p,a,hit),(gap2,y,c,olp,h,o)) in enumerate(zip(B,rawrows)):
  assert gap==gap2;at+=len(gap)
  while ix<len(events) and events[ix][0]<=at:H.producer(events[ix][1]);ix+=1
  anchors=((h[0] if h else b''),(o[0] if o else b''));src=[];ids=[];gains=[];ok=[]
  for t in (r0,r1):
   delta,live,matched,lab=score(t,(gap,p,a,hit))
   if lab:
    key,rate=lab;bank=key&1;w,s=H.graphs[bank].lookup(anchors,key>>1)
   else:w=b'';s=-1;bank=-1;rate=0
   assert bool(w)==live and bool(w and (w==y if c else w.startswith(y)))==matched
   assert abs(delta-logratio(p,w,y,rate/256,c))<1e-9
   src.append(w);ids.append((bank,s));gains.append(delta);ok.append(matched)
  gain+=gains[1]-gains[0];keys=['all','closed' if c else 'right_censored','last_raw_digit_run' if j+1==len(rawrows) else 'interior']
  if ids[1][0]==1 and src[1]:
   keys.append('live_verified_graph_address');age=H.prodid-ids[1][1];stats['age:'+str(age)]+=1
   if age>0:keys.append('read_older_verified_record')
   if src[1] not in set(anchors):keys.append('readout_not_latest_raw_or_computed')
   if age>0 and src[1] not in set(anchors):keys.append('read_older_and_not_either_latest')
   if src[1]!=src[0]:keys.append('verified_offer_differs_from_rawgraph_control')
   if age>0 and src[1] not in set(anchors) and src[1]!=src[0]:keys.append('older_nonlatest_different_from_control')
  for k in keys:
   z=sg[k];z[0]+=1;z[1]+=gains[0];z[2]+=gains[1];z[3]+=bool(src[0]);z[4]+=bool(src[1]);z[5]+=ok[0];z[6]+=ok[1];z[7]+=ok[1] and not ok[0];z[8]+=ok[0] and not ok[1]
  at+=len(y)
  if c:H.raw(y,gap)
 return gain,stats
def start(file,base,gram,incumbent,real=True):
 t0=time.perf_counter();raw=Path(file).read_bytes();b=Path(base).read_bytes();g=Path(gram).read_bytes()
 if real:assert tuple(map(sha,(raw,b,g,incumbent)))==PIN
 D=docload(file);bg,order=unpackbase(b);o,rules=unpackgrammar(g);assert o==order
 T=Types(rules);R=Records(bg,order,rules);F=[];docs=[];L=0.
 for rr,q,rawrows,past in items(D,R,incumbent,T):
  lo=len(F);F.extend(rr);docs.append((lo,len(F),rawrows,past));L+=q
 collect_s=time.perf_counter()-t0;tic=time.perf_counter();w0,z0=fit(F,False);s0=time.perf_counter()-tic;tic=time.perf_counter();w1,z1=fit(F,True);s1=time.perf_counter()-tic
 r0=tree(w0);r1=tree(w1);sg=defaultdict(lambda:[0,0.,0.,0,0,0,0,0,0]);wlt=[0,0,0];ages=Counter()
 for lo,hi,rows,past in docs:
  delta,ag=diagnose(F[lo:hi],rows,past,T,r0,r1,sg);ages.update(ag);wlt[0 if delta>1e-9 else (1 if delta< -1e-9 else 2)]+=1
 assert abs(sg['all'][1]-z0['gain'])<1e-5 and abs(sg['all'][2]-z1['gain'])<1e-5
 return dict(base_nll=-L,raw_bytes=sum(map(len,D)),docs=len(D),rows=len(F),fit_pins=list(PIN),raw_type_count=len(T.val),raw=z0,verified=z1,reader_wire_sha=[sha(w0),sha(w1)],incremental_raw_nats=z1['gain']-z0['gain'],incremental_net_nats=z1['net']-z0['net'],metrics=dict(sg),metric_columns=['occurrences','rawgraph_extra_logp','jointgraph_extra_logp','rawgraph_nonempty','jointgraph_nonempty','rawgraph_source_match','jointgraph_source_match','jointgraph_only_match','rawgraph_only_match'],doc_wins_losses_ties=wlt,sem_record_ages=dict(ages),times_s=dict(collection=collect_s,raw=s0,union=s1,all=time.perf_counter()-t0),maxRSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),w0,w1
if __name__=='__main__':
 z,a,b=start(sys.argv[1],sys.argv[2],sys.argv[3],Path(sys.argv[4]).read_bytes());print(json.dumps(z));print(json.dumps([base64.b64encode(gzip.compress(w,mtime=0)).decode() for w in (a,b)]))
