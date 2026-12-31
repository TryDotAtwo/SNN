"""Owner-run source-only KRL1 public relation/constant acquisition.
No gold answer labels. The same raw KWR TAB/LF opportunity contract,
actual accepted writer groups, same positive frozen background.
"""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from time import perf_counter
import argparse,hashlib,json,resource
from causal_keyed_writer import Source as KSource,Model as KModel
from reward_transducer_search import Meter,Refuse
from relational_raw_program import *
def run(a):
 st=perf_counter();end=st+a.seconds
 raw=Path(a.raw).read_bytes();meta=json.loads(Path(a.metadata).read_text());off=meta['offsets'];sha=hashlib.sha256(raw).hexdigest()
 if meta.get('sha',sha)!=sha:raise ValueError('source metadata binding')
 old=Path(a.old).read_bytes();base=Path(a.base).read_bytes();M=Model.read(old);K=KModel.read(M.old)
 if K.base!=base:raise ValueError('actual incumbent frozen base')
 X=None
 if a.ledger:
  D=json.loads(Path(a.ledger).read_text())
  if D['source_sha']!=sha or D['base_sha']!=hashlib.sha256(base).hexdigest():raise ValueError('inverse ledger binding')
  X={int(i):(int(h),F(int(n),int(d)))for i,h,n,d in D['rows']}
  if len(X)!=len(D['rows']):raise ValueError('inverse ledger duplicate')
 Path(a.out+'.bin').write_bytes(old);C=Meter(a.work,a.records,max(0,end-perf_counter()));S=None;L=None;P=None;counts=Counter();stages=[]
 def save(status):
  z=P.M.wire()if P else old;Path(a.out+'.bin').write_bytes(z)
  R=dict(status=status,source_sha=sha,bytes=len(raw),docs=len(off)-1,old_bytes=len(old),cp_bytes=len(z),cp_sha=hashlib.sha256(z).hexdigest(),counts=dict(counts),stages=stages,named_work=C.work,peak_named=C.peak,seconds=perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='raw KWR public TAB/LF and actual prior writer groups; finite >=2 distinct capture tuple reader grammar, all arities by group field width, count/list/constant proposal; no gold labels or global optimum')
  if S:R.update(onsets=len(S.Q),line_types=len(S.line_types),query_types=len(S.query_types))
  if L:R.update(group_events=L.group_events,query_calls=L.calls,cached_reader_records=L._use_records,result_records=L.named)
  if P:R.update(accepted=P.accepted,raw_gain_lo=float(P.lo),raw_gain_hi=float(P.hi),paid_gain_lo=float(P.lo-8*(len(z)-len(old))))
  Path(a.out+'.json').write_text(json.dumps(R,indent=2));return R
 try:
  S=KSource(raw,off,base,C,X);L=Ledger(S);P=Fit(S,M,L)
  # No full 156k writer-color product: use exact actual trajectory
  # groups encoded in the incumbent accepted model; generic caller
  # may supply other groups to Ledger/shape_menu separately.
  W=tuple(sorted({m.writers for m in K.modules}|{p.shape.writers for p in M.programs if p.shape.writers},key=lambda W:tuple(w.wire()for w in W)))
  n=max((len(g[0].key)+len(g[0].value)for g in W),default=1)
  inc=tuple({m.reader for m in K.modules}|{p.shape.reader for p in M.programs})
  R,c=reusable_readers(S,n,inc);counts['reader_schemas_generated']=c;counts['reader_schemas_reuse_menu']=len(R);counts['prior_writer_groups']=len(W)
  save('source reader menu prepared')
  print(json.dumps(dict(prep_s=perf_counter()-st,readers=len(R),groups=len(W))),flush=True)
  menus=[]
  if a.mode in ('constant','both'):menus.append(('constant',((),)))
  if a.mode in ('relational','both')and W:menus.append(('relational',W))
  for stage,G in menus:
   k0=len(P.accepted);s0=P.lo;fee0=len(P.M.wire());bcap=a.batch_records
   if bcap is None:bcap=C.records-S.named-L._event_records-L._use_records
   if bcap<1:raise Refuse('no named result-record budget')
   bcap=min(bcap,C.records)
   for H in reader_batches(P,L,G,R,batch_records=bcap):
    B=L.compile(H,max_results=bcap);counts['batches']+=1
    for h in H:
     counts['shapes']+=1;best,stats=propose(P,h,B[h],a.count_states,include_lists=bool(h.writers));counts['renderer_proposals']+=stats.get('tested',0)
     if stats.get('status','').startswith('excluded'):counts['all_rate_excluded']+=1
     if 'partial' in stats.get('count_status',''):counts['count_bin_refusals']+=1
     if best:
      v,T,q=best;z=P.accept(h,T,B[h],q)
      if z:
       counts['accepted']+=1;save('strict source increment; remaining proposals unresolved')
       print(json.dumps(dict(accepted=len(P.accepted),stage=stage,paid=float(P.lo-8*(len(P.M.wire())-len(old))))),flush=True)
    del B
   stages.append(dict(name=stage,accepted=len(P.accepted)-k0,increment_paid_lo=float(P.lo-s0-8*(len(P.M.wire())-fee0))))
   save(stage+' finite proposal pass complete; not global optimum')
  return save('finite proposal pass exhausted; other writer groups/strict-only list and all-rate alternatives unresolved')
 except (Refuse,Refused,MemoryError)as e:return save('resource partial/unresolved: '+str(e))
def predict(a):
 M=Model.read(Path(a.cp).read_bytes());raw=Path(a.raw).read_bytes();meta=json.loads(Path(a.metadata).read_text());O=meta['offsets']
 P=Online(M);R=[]
 for i,j in zip(O,O[1:]):
  P.reset()
  for y in raw[i:j]:P.observe(y)
  Y=bytearray()
  for _ in range(a.cap):
   y=P.greedy();P.observe(y);Y.append(y)
   if y==10:break
  R.append(dict(output_hex=Y.hex(),terminated=bool(Y and Y[-1]==10)))
 Path(a.out).write_text('\n'.join(json.dumps(x)for x in R)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);q=sub.add_parser('fit')
 for k in ('raw','metadata','base','old','out'):q.add_argument('--'+k,required=True)
 q.add_argument('--ledger');q.add_argument('--mode',choices=('constant','relational','both'),default='both')
 q.add_argument('--seconds',type=float,required=True);q.add_argument('--records',type=int,required=True);q.add_argument('--work',type=int,required=True);q.add_argument('--batch-records',type=int);q.add_argument('--count-states',type=int)
 q=sub.add_parser('predict')
 for k in ('raw','metadata','cp','out'):q.add_argument('--'+k,required=True)
 q.add_argument('--cap',type=int,required=True);a=p.parse_args()
 if a.cmd=='fit':print(json.dumps(run(a)),flush=True)
 else:predict(a)

