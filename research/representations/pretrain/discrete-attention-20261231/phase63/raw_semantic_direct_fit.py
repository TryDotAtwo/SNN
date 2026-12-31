from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
import hashlib,json,sys
from semantic_shared_renewal_io import Prepared,midpoint
from semantic_raw_training import Onsets,candidate_bundle
from raw_semantic_deploy import Semantic,base_params
from raw_semantic_heads import read_contexts,prepare
from raw_semantic_launch import pack
from raw_semantic_gate_select import logR
from weighted_composition_chart import Weighted
def main(rawfile,ctxfile,contexts,inc_cp,out,seconds):
 t=perf_counter();end=t+float(seconds);raw=Path(rawfile).read_bytes();assert hashlib.sha256(raw).hexdigest()=='df3fd9034ee513c8d15a805d092973d76eb0a3f492de0a3380a3e4b1c97b1190'
 inc=Path(inc_cp).read_bytes();G=Semantic(inc);assert G.kind=='weighted';W=G.M;E=read_contexts(contexts);S,Z,dep,s,A,Y,menu=prepare(raw,E,G.C);assert tuple(A)==G.A and tuple(S)==G.S and s==G.s
 O=Onsets(raw,Z,G.A);P0=O.laws(W,end);nsl=O.table(P0);assert nsl==Path('graphlog_rule13_launch_weighted.nsl').read_bytes()
 d,cap,K,a,b=base_params(G.base);N=json.load(open('graphlog_rule13_raw_ppm_result.json'));mem=N['AS_cap']-cap-64*len(raw);p=Prepared('./libsemantic_shared_renewal_io.so',raw,d,cap,K,a,b,mem,end-perf_counter())
 a0,b0,post=p.posterior(nsl,*G.gate,mem,end-perf_counter())
 f=logR(post['forward']);q=logR(post['backward']);assert max(f[0],q[0])<=min(f[1],q[1])
 prior=json.load(open('graphlog_rule13_semantic_fit_result.json'))['operation_best'];co=logR(p.plan['baseline']);iv=(f[0]-co[1]-8*(len(inc)-len(G.base)),f[1]-co[0]-8*(len(inc)-len(G.base)))
 old=tuple(map(F,prior['paid_gain_vs_copy']));assert max(iv[0],old[0])<=min(iv[1],old[1])
 Z0=[midpoint(x)for x in a0];Z1=[midpoint(x)for x in b0]
 w=lambda W,g:pack(G.C,G.s,'weighted',W.wire(),*g,G.base)
 s0=perf_counter();V,info=candidate_bundle(O,W,P0,Z0,Z1,G.gate,w,deadline=end,max_k=8);proposal_seconds=perf_counter()-s0
 rows=[];best=(old,inc,None);status='complete offered menu'
 for X,g,k,cp in V:
  if perf_counter()>=end:status='partial deadline';break
  try:
   Q=O.laws(X,end);ns=O.table(Q);r=p.score(ns,*g,len(cp)-len(G.base),end-perf_counter())
  except RuntimeError:status='partial native refusal/deadline';break
  l,u=logR(r['relative_paid']);z=dict(kind=k,gate=g,bytes=len(cp),paid_gain_vs_copy=[str(l),str(u)],paid_display=[float(l),float(u)],raw_ratio=logR(r['raw'])[0].__str__(),native=r,sha256=hashlib.sha256(cp).hexdigest())
  rows.append(z)
  if l>best[0][1]:best=((l,u),cp,z)
 res=dict(scope='one true raw posterior full checkpoint update; no parameter changes after eventual TEST',status=status,initial=prior,native_plan=p.plan,posterior=post,old_branch_mass_sum=sum(Z0),semantic_branch_mass_sum=sum(Z1),proposal=info,proposal_seconds=proposal_seconds,completed=len(rows),rows=rows,accepted=best[2]is not None,best=best[2],seconds=perf_counter()-t)
 p.close();Path(out+'_result.json').write_text(json.dumps(res,indent=2));Path(out+'_selected.bin').write_bytes(best[1]);print({k:v for k,v in res.items()if k in ('status','completed','accepted','best','seconds','old_branch_mass_sum','semantic_branch_mass_sum')})
if __name__=='__main__':main(*sys.argv[1:])
