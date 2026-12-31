"""Evaluator-only replay of actual emitted tape (not gold repair/gen retry).
Track independent pending semantic mass and exact directed boundary ratio.
COPY pending is remainder of proper prefix mass; output aggregate only.
"""
from semantic_online_generation import *
from semantic_prefix_cuts import mulr,divr,ep
from semantic_shared_renewal_io import approximate_endpoint
from phase74_context_router import ContextRoute
from mixed_frame_phase73_score import h,avail
from fractions import Fraction as F
import json,math

def f(z):m,e=z;return F(m)*(F(2)**e)
def show(R):return [approximate_endpoint(R[0]),approximate_endpoint(R[1])]
def add(A,B):
 a=f(A[0])+f(B[0]);b=f(A[1])+f(B[1]);return ep(a,False),ep(b,True)
def main():
 t=perf_counter();B=json.load(open('phase77_deploy_run_result.json'));M=ContextRoute.read(Path('phase74_context_router_selected.bin').read_bytes());assert h(M.wire())==B['model_sha'];P=[bytes.fromhex(x)for x in json.load(open('phase77_deploy_prompts.json'))];Y=json.load(open('phase77_deploy_gold.json'));R=json.load(open('phase77_deploy_answers.json'));G=OnlineGen('./libsemantic_online_generation.so',M.base,M.gate,B['bytes']if 'bytes'in B else B['native_runtime']['bytes']+1,avail());T=FrameTracker(M);Q=[];S=[];C=[];N=0
 def step(c):
  nonlocal Q
  A,Z=G.mass();L=T.law;W=list(Q)
  if L:
   for w,p in L:
    v=F(M.gate[1],sum(M.gate))*p;W.append((w,mulr(A,(ep(v,False),ep(v,True)))))
  Q=[(w[1:],v)for w,v in W if w[0]==c and len(w)>1];G.launch(L);G.observe(c);T.append(c)
 for r in R:
  i=r['index'];q=P[i];gold=bytes.fromhex(Y[i]['answer']);out=bytes.fromhex(r['output']);ok=out==gold and r['status']=='terminated'
  for c in q+b'\n':step(c)
  A,Z=G.mass();U=((0,0),(0,0));
  for w,v in Q:U=add(U,v)
  rb=divr(A,Z);rs=divr(U,Z)if U[1][0]else U;lo=max(F(0),1-f(rb[1])-f(rs[1]));hi=min(F(1),1-f(rb[0])-f(rs[0]));rec=dict(boundary=show(rb),semantic_pending=show(rs),copy_pending=[float(lo),float(hi)],native_gold_mass=float(dict(T.law).get(gold,F(0))))
  (S if ok else C).append(rec)
  for c in out:step(c)
 assert h(T.raw)==B['stream_sha'];G.close()
 def agg(V,k):return [math.fsum(x[k][0]for x in V)/len(V),math.fsum(x[k][1]for x in V)/len(V)]
 O=dict(scope='replay actual committed stream only, after frozen outcome; no generated alternatives, no gold repairs; fraction endpoint display',exact=len(S),failed=len(C),success_means={k:agg(S,k)for k in ('boundary','semantic_pending','copy_pending')},failure_means={k:agg(C,k)for k in ('boundary','semantic_pending','copy_pending')},failure_boundary_minmax=[min(x['boundary'][0]for x in C),max(x['boundary'][1]for x in C)],failed_native_gold_modes=len(C),actual_stream_sha=h(T.raw),seconds=perf_counter()-t);Path('phase77_boundary_diagnostic_result.json').write_text(json.dumps(O,indent=2));print(O)
if __name__=='__main__':main()
