"""Same predeclared tree arm: use remaining wall on joint predicate×alpha surrogate rank."""
import collections,json,math,sys,time,resource
from pathlib import Path
import numpy as np
import memory as M
def run(raw,base,lib,output,prior,fitlog):
 st=time.perf_counter();deadline=st+max(0.,M.EXTRA-prior);P=M.prepare(raw,base);root=M.node();n=len(raw);spare=M.CAP-len(base)
 rr=[json.loads(x) for x in Path(fitlog).read_text().splitlines() if x.startswith('{')]
 es=[x['alpha'] for y in rr if y.get('mode')=='raw' for x in y['detail']['history']]
 es += [y['model']['alpha'] for y in rr if y.get('mode')=='dense' and y['model'].get('mode')=='dense']
 center=sorted(es)[(len(es)-1)//2] if es else M.MEM.bit_length()-1
 order=sorted(M.alphas(),key=lambda e:(abs(e-center),e));L=[dict(t=root,idx=np.arange(n,dtype=np.int64),a=P['num'],b=P['den'],p=P['p'])];history=[];ranklog=[];gains=0.;rank_times=[];first=True
 while time.perf_counter()<deadline:
  old=len(M.treewire(root));new=old+6 if old else 13
  if new>spare:break
  code=8*(new-old);best=None
  # High optimistic loss upper bound first if partial time; no exact pruning.
  ids=sorted(range(len(L)),key=lambda i:-float(-np.log2(L[i]['p']).sum(dtype=np.float64)))
  for i in ids:
   q=L[i];ii=q['idx'];f=np.ascontiguousarray(P['F'][ii].T,np.int8);d=np.ascontiguousarray(P['docs'][ii]);y=np.ascontiguousarray(P['y'][ii]);p=np.ascontiguousarray(q['p'])
   for e in order:
    if first and e==12:continue # earlier root ranking already performed; all its proposed gains <=code.
    reserve=max(rank_times+[P['prep_sec']]) if best is not None and best[0]>code else 0.
    if time.perf_counter()+reserve>=deadline:break
    begin=time.perf_counter();a=np.empty(f.shape[0]*14,np.float64);lib.rank_splits(M.ptr(f),len(ii),f.shape[0],M.ptr(d),M.ptr(y),M.ptr(p),1<<e,M.ptr(a));duration=time.perf_counter()-begin;rank_times.append(duration)
    if np.any(np.isfinite(a)):
     j=int(np.argmax(a));v=float(a[j]);candidate=(v,i,j//14,j%14-7,e)
     if best is None or candidate>best:best=candidate
     ranklog.append(dict(leaf_records=len(ii),alpha=e,candidates=int(np.isfinite(a).sum()),best_gain=v,time=duration))
   if time.perf_counter()>=deadline:break
  first=False
  if best is None or best[0]<=code or time.perf_counter()>=deadline:break
  v,i,j,t,e=best;q=L[i];ii=q['idx'];side=P['F'][ii,j]>t;n1,c1=M.localcounts(P,ii,side)
  aa,bb,g,sg=M.apply(q['a'],q['b'],n1,c1,e,code=code,probe=v,deadline=deadline)
  if sg!=1:break
  t0=q['t'];t0.update(feature=j,threshold=t,left=M.node(e),right=M.node(e));w=M.treewire(root);assert len(w)==new
  gains+=g;history.append(dict(feature=j,threshold=t,alpha=e,gain=g,wire=len(w)));p2=M.floating(aa,bb);L.pop(i)
  for val,key in ((False,'left'),(True,'right')):
   z=side==val;L.append(dict(t=t0[key],idx=ii[z],a=aa[z],b=bb[z],p=p2[z]))
 w=M.treewire(root);loss=M.eval_memory(P,w,lib);assert abs(loss-(P['base_bits']-gains))<1e-5*max(1,loss)
 cp=base+w;Path(output).write_bytes(cp);extra=prior+time.perf_counter()-st
 print(json.dumps(dict(type='TREE_JOINT',wire=len(cp),module_bytes=len(w),module_hex=w.hex(),sha256=M.sha(cp),train_bits=loss,train_bpb=loss/len(raw),train_gain=P['base_bits']-loss,
  prior_extra=prior,reprep=P['prep_sec'],extra_wall=extra,total_wall=M.BASE_WALL+extra,model=M.parse(w),history=history,rank=ranklog,center_alpha=center,
  counters=dict(M.C),rss_highwater_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),M.loadlib(sys.argv[3]),sys.argv[4],float(sys.argv[5]),sys.argv[6])
