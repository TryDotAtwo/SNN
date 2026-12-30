"""Safe, greedy-only whole-span execution, with mandatory costly next-law materialization.
In deployment a cached model must append/forward every emitted token by the next consumer.
This real CPU reference has no KV cache: it recomputes attention over the full longer prefix.
"""
import base64,collections,hashlib,json,math,resource,sys,time
import numpy as np
from neural_fold import Base,Router,dep,summarize
def generate(base,m,p,cap,fast,stop):
 started=time.perf_counter_ns();r=Router(m);r.prime(p,base);pred=bytearray();calls=0;chunks=0;bypassed=0
 while len(pred)<cap:
  seg=r.target[r.at:] if r.target is not None else b''
  if (fast and seg and r.lc>r.lb and len(seg)<=cap-len(pred) and
      seg[-1]==r.o and r.o not in seg[:-1] and stop not in seg[:-1]):
   # Prefix joint likelihood need not be produced for this greedy-only consumer.
   # At the outer separator posterior resets independently of neural masses.
   r.row.extend(seg[:-1]);r.boundary(r.parse(bytes(r.row)));r.row.clear()
   p+=seg;pred.extend(seg);chunks+=1;bypassed+=len(seg)
   if seg[-1]==stop:break
  else:
   z=base.vec(p);u=r.vec(z);x=int(np.argmax(u));r.observe(x,float(z[x]));p+=bytes((x,));pred.append(x);calls+=1
   if x==stop:break
 before=time.perf_counter_ns();t=r.vec(base.vec(p));end=time.perf_counter_ns()
 return bytes(pred),t,(r.mem,r.row,r.target,r.at,r.lc,r.lb),dict(both=end-started,emission=before-started,successor=end-before,base_calls=calls+1,chunks=chunks,bypassed=bypassed)
def main(path,fd):
 import fold_transfer as f
 base=Base(open(path,'rb').read());_,m=dep.unpack(base64.b64decode(fd['checkpoint_base64']))
 tr=f.groups('train',2,65536);cap=max(len(l) for qq in tr for e in qq for l in e.raw.splitlines(True));O={}
 for L in (3,1):
  qs=f.fresh_groups(L,65536);a=[collections.defaultdict(list),collections.defaultdict(list)];n=ok=0;mx=0.
  for q in qs:
   for e in q:
    pair={};order=[n%2,1-n%2]
    for j in order:
     pred,zz,state,met=generate(base,m,e.p,cap,bool(j),10);pair[j]=(pred,zz,state)
     for k,v in met.items():a[j][k].append(v)
    left,right=pair[0],pair[1];assert left[0]==right[0] and np.array_equal(left[1],right[1]) and left[2]==right[2];mx=max(mx,abs(float(np.exp(left[1]).sum())-1));ok+=left[0]==e.y;n+=1
  def report(t):return {k:summarize(t[k]) if k in ('both','emission','successor') else sum(t[k]) for k in t}
  O[str(L)]=dict(n=n,digest=f.digest(qs),greedy_correct_both=ok,bitwise_equal_successor_laws_and_native_states=n,
                 sum_to_1_max_abs=mx,per_doc_including_successor_us_ratio_of_sums=sum(a[0]['both'])/sum(a[1]['both']),
                 scalar=report(a[0]),certified=report(a[1]))
 print(json.dumps(dict(results=O,peak_rss_whole_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,final_not_opened=True),indent=2))
if __name__=='__main__':main(sys.argv[1],json.load(open(sys.argv[2])))
