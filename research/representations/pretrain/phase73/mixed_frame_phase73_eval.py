"""Frozen fresh raw tape evaluation, continuous state. Oracle targets select
only diagnostic retention; trigger/activation never uses them. Native
conditional word modes are NOT raw greedy or pending-boundary probabilities.
"""
from mixed_frame_phase73_mix import *
from mixed_frame_phase73_known_control import KnownFrame
from mixed_frame_phase73_score import BatchPrepared,logR,h,avail
from mixed_frame_phase73_combine import rule_identity,remap_events
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from collections import Counter,defaultdict
import json,subprocess,sys,os,bisect

def read(z):
 if z[:4]==b'FRM1':return FrameMix.read(z)
 if z[:4]==b'FRK1':return KnownFrame.read(z)
 return Frame.read(z)
def collect_frame(raw,F0,targets):
 Q=defaultdict(dict);W=defaultdict(dict);by=defaultdict(list)
 for j,r in enumerate(F0.decoded_rules):by[r.marker].append((j,r))
 for mark,R in by.items():
  E=tuple(ends(raw,mark));cache={}
  for j,r in R:
   M=F0.decoded_modules[r.module]
   for i,c in captures(raw,E,r.trim,r.mode,arity(M)):
    if i>=len(raw):continue
    k=(r.module,r.app,c)
    if k not in cache:cache[k]=native(M,c,r.app)
    L=cache[k]
    if L is None:continue
    Q[i][j]=native_match(raw,i,L)
    if i in targets:W[i][j]=L
 return Q,W

def collect_known(raw,M,targets):
 Q=defaultdict(dict);W=defaultdict(dict);p=0;lines=[]
 for i,c in enumerate(raw):
  if c!=10:continue
  w=raw[p:i];p=i+1
  if not w:lines=[];continue
  lines.append(w)
  if len(lines)>2 or p>=len(raw):continue
  for j,v in enumerate(M.decoded):
   if arity(v)!=len(lines):continue
   L=native(v,tuple(lines),1 if isinstance(v,NL)else 0)
   if L is not None:
    Q[p][j]=native_match(raw,p,L)
    if p in targets:W[p][j]=L
 return Q,W

def full_law(W,i,routes):
 z=W.get(i,{});A=tuple(sorted(z));
 if not A:return ()
 m=sum(1<<j for j in A);v=routes.get(m,(1,)*len(A));d=sum(v);P=Counter()
 for j,w in zip(A,v):
  if w:
   for x,p in z[j]:P[x]+=F(w,d)*p
 assert sum(P.values())==1;return tuple(P.items())
def diagnostics(raw,Q,W,routes,oracle):
 starts=[i for i,n,k,o,*_ in oracle];G=defaultdict(Counter);mass=defaultdict(F);true={o for i,n,k,o,*_ in oracle if o is not None};idx={o:(i,n,k,g[0]if g else k)for i,n,k,o,*g in oracle if o is not None}
 for i,R in Q.items():
  j=bisect.bisect_right(starts,i)-1
  if j<0:continue
  dom=oracle[j][2];G['all']['active']+=1;G[dom]['active']+=1
  if i not in true:G['all']['false_active']+=1;G[dom]['false_active']+=1
 for o,(i,n,k,s)in idx.items():
  gold=raw[o:i+n];L=full_law(W,o,routes);P=dict(L);v=P.get(gold,F(0));win=[x for x,p in L if p==max(P.values())]if L else []
  for g in ('all',k,k+'_'+s):
   C=G[g];C['requested']+=1;C['active_at_true']+=bool(L);C['positive_correct_native']+=v>0;C['certain_correct_native']+=v==1;C['native_mode_lower']+=win==[gold];C['native_mode_upper']+=gold in win;mass[g]+=v
 out={}
 for k,C in G.items():out[k]=dict(C,mean_correct_native=float(mass[k]/max(1,C['requested'])))
 return out

def evaluate_models(raw,oracle,models):
 targets={o for i,n,k,o,*g in oracle if o is not None};master=models['learned'];F0=master.frame if isinstance(master,FrameMix)else master;Q,W=collect_frame(raw,F0,targets);H={};D={};t=perf_counter()
 for k,M in models.items():
  routes=M.routes if isinstance(M,FrameMix)else {};N=M.frame if isinstance(M,FrameMix)else M
  if isinstance(N,KnownFrame):Z,V=collect_known(raw,N,targets)
  elif all(rule_identity(N,j)in {rule_identity(F0,i)for i in range(len(F0.rules))}for j in range(len(N.rules))):Z=remap_events(Q,F0,N);V=remap_events(W,F0,N)
  else:Z,V=collect_frame(raw,N,targets)
  H[k]=ledger(Z,routes)[0];D[k]=diagnostics(raw,Z,V,routes,oracle)
 return H,D

def main(manifest,out):
 t=perf_counter();C=json.load(open(manifest));assert C['test_not_generated']
 for f,v in C['source_sha'].items():assert h(Path(f).read_bytes())==v,(f,v)
 models={k:read(Path(r['path']).read_bytes())for k,r in C['models'].items()};B=Path(C['baseline']['path']).read_bytes();assert all(M.base==B for M in models.values());assert all(h(M.wire())==C['models'][k]['sha']for k,M in models.items());
 # Source oracle is a diagnostic AFTER source freeze, not selection.
 raw0=Path('mixed_frame_phase73_fit.raw').read_bytes();O0=json.load(open('mixed_frame_phase73_oracle.json'));_,source_diag=evaluate_models(raw0,O0,{'learned':models['learned']});Path('mixed_frame_phase73_source_diagnostic.json').write_text(json.dumps(source_diag,indent=2));print('source diagnostic',source_diag['learned']['all'],flush=True)
 env=dict(os.environ,PYTHONHASHSEED='0',PYTHONPATH=C['generator_env'],OPENBLAS_NUM_THREADS='1');subprocess.run([sys.executable,'mixed_frame_phase73_generate.py',manifest],env=env,check=True);raw=Path('mixed_frame_phase73_test.raw').read_bytes();J=json.load(open('mixed_frame_phase73_test_meta.json'));assert h(raw)==J['raw_sha'];oracle=json.load(open('mixed_frame_phase73_test_oracle.json'));assert h(Path('mixed_frame_phase73_test_oracle.json').read_bytes())==J['oracle_sha'];u=perf_counter();X,D=evaluate_models(raw,oracle,models);prep=perf_counter()-u;keys=tuple(models);heads=[X[k]for k in keys];d=C['baseline'];P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,d['depth'],d['capacity'],d['K'],d['a'],d['b'],C['native_memory'],C['native_seconds']);v=perf_counter();offers=[(i,*M.gate,len(M.wire())-len(B))for i,M in enumerate(models.values())];R,S=P.batch(heads,offers,C['native_memory'],C['native_seconds'],'auto');plan=P.plan;P.close();G={}
 for k,q,(_,a,b,fee)in zip(keys,R,offers):
  iv=logR(q['relative_paid']);G[k]=dict(bytes=len(models[k].wire()),gate=[a,b],paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),raw_gain_before_fee=list(map(float,[x+8*fee for x in iv])),raw_gain_bits_per_byte=list(map(float,[(x+8*fee)/len(raw)for x in iv])))
 O=dict(scope='continuous unannotated new raw tape; whole raw directed likelihood vs same base; native conditional diagnostics only, no raw unrestricted mode',meta=J,raw=G,diagnostics=D,source_diagnostic=source_diag,ledger_seconds=prep,native_prepare_seconds=v-u-prep,batch=S,plan=plan,seconds=perf_counter()-t);Path(out).write_text(json.dumps(O,indent=2));print('complete',{k:(v['paid_gain'],D[k]['all'])for k,v in G.items()},O['seconds'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
