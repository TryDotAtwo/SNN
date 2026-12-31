"""Evaluator-only continuous raw answer cylinders for *frozen* Phase73/74.
The oracle chooses measurement cuts; it never changes activations, capture
state, pending COPY/native continuations, or model parameters. Exact outward
probabilities along actual observed tape, no alternative-word replay.
"""
from phase74_context_router import *
from phase74_context_eval import collect_laws
from mixed_frame_phase73_score import logR,h,avail
from semantic_prefix_cuts import PrefixPrepared,finite_rows,table,nsl_from_rows,divr,cmp,ONE
from semantic_shared_renewal_io import approximate_endpoint
from time import perf_counter
import json,sys,math

def laws(W,C,route):
 for i,R in sorted(W.items()):
  A=tuple(sorted(R));w=route.weights(A,C[i])if route is not None else (1,)*len(A);d=sum(w);P=Counter()
  for j,p in zip(A,w):
   if p:
    for s,v in R[j]:P[s]+=F(p,d)*v
  assert sum(P.values())==1
  yield i,tuple(P.items())

def collect_all(raw,F0):
 C=defaultdict(dict);W=defaultdict(dict);by=defaultdict(list)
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
    if L is not None:C[i][j]=c;W[i][j]=L
 return C,W

def aggregate(S,O,k):
 D=defaultdict(lambda:dict(n=0,certified_gt_half=0,upper_le_half=0,prob_lo=[],prob_hi=[],boundary_lo=[],boundary_hi=[],nll_lo=F(0),nll_hi=F(0)))
 half=(1<<63,-64)
 for i,n,d,o,*g in O:
  if o is None:continue
  p=S.cylinder(o,i+n,k);b=S.boundary(o,k);iv=logR(p)
  for label in ('all',d,d+'_'+(g[0]if g else d)):
   z=D[label];z['n']+=1;z['certified_gt_half']+=cmp(p[0],half)>0;z['upper_le_half']+=cmp(p[1],half)<=0;z['prob_lo'].append(approximate_endpoint(p[0]));z['prob_hi'].append(approximate_endpoint(p[1]));z['boundary_lo'].append(approximate_endpoint(b[0]));z['boundary_hi'].append(approximate_endpoint(b[1]));z['nll_lo']-=iv[1];z['nll_hi']-=iv[0]
 out={}
 for k,z in D.items():
  n=z['n'];out[k]=dict(n=n,certified_gt_half=z['certified_gt_half'],upper_le_half=z['upper_le_half'],unresolved_half=n-z['certified_gt_half']-z['upper_le_half'],mean_probability_approx_interval=[math.fsum(z['prob_lo'])/n,math.fsum(z['prob_hi'])/n],mean_boundary_approx_interval=[math.fsum(z['boundary_lo'])/n,math.fsum(z['boundary_hi'])/n],answer_nll_interval=list(map(float,[z['nll_lo']/n,z['nll_hi']/n])),answer_nll_exact=list(map(str,[z['nll_lo']/n,z['nll_hi']/n])))
 return out

def main(phase):
 t=perf_counter();v=int(phase);assert v in (73,74);prefix='mixed_frame_phase73_test'if v==73 else 'phase74_context_test';manifest='mixed_frame_phase73_frozen.json'if v==73 else 'phase74_context_frozen.json';M=json.load(open(manifest));r=json.load(open(prefix+'_result.json'));J=json.load(open(prefix+'_meta.json'));raw=Path(prefix+'.raw').read_bytes();O=Path(prefix+'_oracle.json').read_bytes();assert h(raw)==J['raw_sha']and h(O)==J['oracle_sha'];O=json.loads(O);Q={0,len(raw)}|{x for i,n,d,o,*g in O if o is not None for x in (o,i+n)};oldCP=Path(M['models']['learned']['path']if v==73 else M['old']['path']).read_bytes();assert h(oldCP)==(M['models']['learned']['sha']if v==73 else M['old']['sha']);old=Frame.read(oldCP);new=None if v==73 else ContextRoute.read(Path(M['new']['path']).read_bytes());assert new is None or(h(new.wire())==M['new']['sha']and new.frame.wire()==oldCP);models=[('learned'if v==73 else 'uniform',old,None)]+([]if new is None else [('context',new,new)]);C,W=collect_all(raw,old);rows=[finite_rows(raw,laws(W,C,R),cuts=Q)for k,H,R in models];heads=[table(raw,x,cuts=Q)for x in rows];prep=perf_counter()-t;B=M['baseline'];mem=min(M['native_memory'],avail());budget=M['native_seconds'];P=PrefixPrepared('./libsemantic_prefix_cuts.so',raw,B['depth'],B['capacity'],B['K'],B['a'],B['b'],mem,budget);u=perf_counter();cut=P.cuts(Q,memory=mem,seconds=budget);S=cut.batch(heads,[(i,*H.gate)for i,(k,H,R)in enumerate(models)],memory=mem,seconds=budget);G={};V={}
 for i,(k,H,R)in enumerate(models):
  q=logR(divr(S.mass(len(raw),i)['total'],P.plan['baseline']));fee=8*(len(H.wire())-len(H.base));iv=[z-fee for z in q];oldv=list(map(F,r['raw'][k]['paid_exact']));assert max(iv[0],oldv[0])<=min(iv[1],oldv[1]),(k,iv,oldv)
  G[k]=aggregate(S,O,i);V[k]=dict(final_paid_interval=list(map(float,iv)),prior_final_paid_interval=list(map(float,oldv)),parity_overlap=True,active=len(rows[i]),native_prefix_terms=sum(len(x[1])for x in rows[i]),prefix_wire_bytes=len(heads[i].wire))
 out=dict(scope='actual continuous raw answer cylinders; directed exact half-certificates, float display means; truth offsets evaluator only; no alternate output replay; final raw paid parity',phase=v,raw_sha=J['raw_sha'],cuts=len(Q),results=G,final_parity=V,ledger_seconds=prep,native_prepare_seconds=u-t-prep,cut_prepare=cut.stats,cut_score=S.stats,seconds=perf_counter()-t);Path(f'phase{v}_continuous_answer_cuts_result.json').write_text(json.dumps(out,indent=2));print('complete',{k:g['all']for k,g in G.items()},out['seconds'],flush=True);cut.close();P.close()
if __name__=='__main__':main(sys.argv[1])
