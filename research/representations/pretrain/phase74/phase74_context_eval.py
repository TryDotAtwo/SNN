"""Phase74 frozen independent test, continuous raw likelihood + native-only diagnostics.
Oracle offsets only retain law for diagnostic; no activation changes.
"""
from phase74_context_router import *
from mixed_frame_phase73_eval import diagnostics
from mixed_frame_phase73_mix import ledger
from mixed_frame_phase73_score import BatchPrepared,logR,h
from time import perf_counter
import json,sys,os,subprocess

def collect_laws(raw,F0,targets):
 Q=defaultdict(dict);C=defaultdict(dict);W=defaultdict(dict);by=defaultdict(list)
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
    Q[i][j]=native_match(raw,i,L);C[i][j]=c
    if i in targets:W[i][j]=L
 return Q,C,W

def mix_laws(C,W,M):
 V={}
 for i,R in W.items():
  A=tuple(sorted(R));w=M.weights(A,C[i]);d=sum(w);L=Counter()
  for j,p in zip(A,w):
   if p:
    for x,y in R[j]:L[x]+=F(p,d)*y
  assert sum(L.values())==1;V[i]={0:tuple(L.items())}
 return V

def main(manifest,out):
 t=perf_counter();C=json.load(open(manifest));assert C['test_not_generated']
 for f,v in C['source_sha'].items():assert h(Path(f).read_bytes())==v,(f,v)
 old=Frame.read(Path(C['old']['path']).read_bytes());new=ContextRoute.read(Path(C['new']['path']).read_bytes());assert new.frame.wire()==old.wire()and h(old.wire())==C['old']['sha']and h(new.wire())==C['new']['sha'];assert not Path('phase74_context_test.raw').exists()
 env=dict(os.environ,PYTHONHASHSEED='0',PYTHONPATH=C['generator_env'],OPENBLAS_NUM_THREADS='1');subprocess.run([sys.executable,'phase74_context_generate.py',manifest],env=env,check=True);raw=Path('phase74_context_test.raw').read_bytes();J=json.load(open('phase74_context_test_meta.json'));assert h(raw)==J['raw_sha'];O=Path('phase74_context_test_oracle.json').read_bytes();assert h(O)==J['oracle_sha'];oracle=json.loads(O);targets={o for i,n,k,o,*_ in oracle if o is not None};u=perf_counter();Q,X,W=collect_laws(raw,old,targets);base,_=ledger(Q);ns,meta=routed_ledger(Q,X,new);D={'uniform':diagnostics(raw,Q,W,{},oracle),'context':diagnostics(raw,Q,mix_laws(X,W,new),{},oracle)};prep=perf_counter()-u;d=C['baseline'];P=BatchPrepared('./libsemantic_shared_renewal_batch.so',raw,d['depth'],d['capacity'],d['K'],d['a'],d['b'],C['native_memory'],C['native_seconds']);v=perf_counter();models=(old,new);offers=[(i,*M.gate,len(M.wire())-len(M.base))for i,M in enumerate(models)];R,S=P.batch([base,ns],offers,C['native_memory'],C['native_seconds'],'auto');plan=P.plan;P.close();G={}
 for k,q,M,(_,a,b,fee)in zip(D,R,models,offers):
  iv=logR(q['relative_paid']);G[k]=dict(bytes=len(M.wire()),gate=[a,b],paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),raw_gain_before_fee=list(map(float,[x+8*fee for x in iv])),raw_gain_bits_per_byte=list(map(float,[(x+8*fee)/len(raw)for x in iv])))
 O=dict(scope='fresh continuous raw likelihood vs shared base, causal context routing vs frozen uniform, native conditional diagnostics only',meta=J,raw=G,diagnostics=D,ledger=meta,ledger_seconds=prep,native_prepare_seconds=v-u-prep,batch=S,plan=plan,seconds=perf_counter()-t);Path(out).write_text(json.dumps(O,indent=2));print('complete',{k:(v['paid_gain'],D[k]['all'])for k,v in G.items()},O['seconds'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
