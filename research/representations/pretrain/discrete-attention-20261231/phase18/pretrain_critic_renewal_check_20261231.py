"""Independent frozen MNL2 causal decoder replay on nested FIT only. No model fit/DEV."""
import json,math,hashlib,time
from native_renewal import nested,split,load_docs,proposals,base_arrays,graph,graph_score
from native_renewal_deploy import Model
def run():
 t=time.monotonic();f=json.load(open('native_renewal_freeze.json'))['winner'];w=open(f['file'],'rb').read();assert hashlib.sha256(w).hexdigest()==f['sha']
 M=Model(w);S=tuple(M.O.delimiters);aw=open('gsm_joint.bin','rb').read();cw=open('gsm_compose.bin','rb').read();ow=open('record_offer.bin','rb').read();seen=set();rows=[]
 for src,d in load_docs():
  if src in seen or split(d)==0 or nested(d)==0:continue
  E=proposals(d,aw,cw,ow)
  if src<2 and not E:continue
  L,Marr=base_arrays(d,M.B,S=S);G=graph(d,L,Marr,E)
  orig=L[-1]+graph_score(G,M.a,M.b,M.order)
  M.reset();ls=[];err=0.;norm=0.
  checks={0,len(d)//2,len(d)-1}
  checks.update(i for i,_,_ in E[:2] if i<len(d));checks.update(i+1 for i,_,_ in E[:2] if i+1<len(d))
  for i,y in enumerate(d):
   v=M.logp(y)
   if i in checks:norm=max(norm,abs(math.fsum(M.vec())-1))
   z=M.observe(y);ls.append(z);err=max(err,abs(z-v))
  actual=math.fsum(ls)
  rows.append(dict(src=src,bytes=len(d),offers=len(E),dag_positions=len(G),document_sha256=hashlib.sha256(d).hexdigest(),batch_logprob=orig,online_logprob=actual,error=actual-orig,perbyte_max=err,norm_max=norm))
  seen.add(src)
  if len(seen)==3:break
 # Hypothetical positive fallback under extremely unlikely observed prefix.
 M.reset();M.A=M.O=None;M.a=256;M.ao=(b'a'*300+b'b',.75);M.bo=None
 for i in range(300):assert math.isfinite(M.observe(97))
 before=dict(boundary_log=M.boundary,pending=len(M.open),mismatch_logp=M.logp(120),norm=math.fsum(M.vec()))
 v=M.observe(120);assert math.isfinite(v) and M.boundary==0. and not M.open
 return dict(sha=f['sha'],rows=rows,hypothetical=dict(before=before,mismatch_observe=v,norm_after=math.fsum(M.vec())),elapsed=time.monotonic()-t)
if __name__=='__main__':print(json.dumps(run(),indent=2))
