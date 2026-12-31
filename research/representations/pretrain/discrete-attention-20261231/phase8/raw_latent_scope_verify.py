"""Offline positive-probability oracle for exogenous-address typed folds in finite TRAIN docs.
Enumerates all independent convention bits on the finite field labels appearing in a checked
document; labels not used before a prefix integrate out, so it is permissible as a verifier,
not a production prefix predictor. Test positive branches, equivalent returns, and unknown keys.
"""
import itertools,collections,math
from record_fold import rows,trace_bg,bgp
from record_fold_deploy import ladd
from raw_mixture_grammar import unpackprogram
from raw_latent_scope import Kernel,lse
def det(d,logs,ops,scope,assign):
 cfg=[unpackprogram(o) for o in ops];s,g,_=cfg[0];o,i,a,ki,v,(left,right,rev,acc)=s;k=len(ki);mem=[{},{}];events=rows(d,o,i);offset=0;gain=0.;prev=None;rate=0.
 for row,tar,closed in events:
  lp=math.fsum(logs[offset:offset+len(tar)]);offset+=len(tar)
  if prev is not None and rate:
   ok=tar==prev if closed else prev.startswith(tar);gain+=ladd(math.log1p(-rate),math.log(rate)-lp) if ok else math.log1p(-rate)
  if not closed:continue
  def write(which):
   for u,(s,g,p) in enumerate(cfg):
    if bool(p&1)!=which or len(row)!=a:continue
    pkey=tuple(row[z] for z in s[3]);val=row[s[4]]
    if p&2:mem[u].setdefault(pkey,val)
    else:mem[u][pkey]=val
  write(False);seq=row[left:len(row)-right if right else len(row)][::(-1 if rev else 1)];x=None
  if seq and not (len(seq)-1)%(k-1):
   x=seq[0]
   for h in range(1,len(seq),k-1):
    args=tuple(seq[h:h+k-1]);key=None if scope=='global' else (args if scope=='operand' else x);u=assign[key];ax=cfg[u][0][-1][-1]
    x=mem[u].get(args[:ax]+(x,)+args[ax:])
    if x is None:break
  prev=x+bytes([o]) if x is not None else None;rate=g[int(len(row)==a)]/4;write(True)
 return gain
def run(ds,bg,ops):
 B=0;vecerr=err=0.;peak={};o,i=unpackprogram(ops[0])[0][:2]
 for d in ds:
  logs=trace_bg(bg,d);vals=list({w for r,_,_ in rows(d,o,i) for w in r})
  for scope in ['global','operand','accumulator']:
   keys=[None] if scope=='global' else ([(w,) for w in vals] if scope=='operand' else vals)
   # Uniform categorical prior already frozen, not estimated from these data.
   worlds=[dict(zip(keys,v)) for v in itertools.product((0,1),repeat=len(keys))];K=Kernel(ops,scope,2);S=0.;h=[256,256]
   for t,b in enumerate(d):
    pv=K.vector([bgp(bg,h,c) for c in range(256)]);vecerr=max(vecerr,abs(sum(pv)-1))
    v=K.observe(b,logs[t]);h=(h+[b])[-2:];vecerr=max(vecerr,abs(math.log(pv[b])-v));S+=v-logs[t]
    a=lse(det(d[:t+1],logs[:t+1],ops,scope,z) for z in worlds)-math.log(len(worlds))
    err=max(err,abs(a-S));B+=1
   old=peak.get(scope,(0,0,0));peak[scope]=max(old[0],K.boundary_peak),max(old[1],K.max_states),max(old[2],K.peak_map_slots)
 return dict(prefix_world_oracles=B,vector_normalization_and_predict_error=vecerr,max_oracle_error=err,execution_peaks=peak)
