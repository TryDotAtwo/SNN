"""Alternate actual weighted CGM base and low-bit source gates with full true raw acceptance, FIT only."""
import source_gate as S
import edit_fit as E
import numpy as np, time, json, struct, copy, sys, subprocess,resource
from pathlib import Path
R=E.ROOT
BIN=Path('/tmp/asta_jointcg.b4c1uA/wctx')
def call(*args):
 p=subprocess.run([str(BIN),*map(str,args)],text=True,capture_output=True)
 if p.returncode not in (0,2):raise RuntimeError(p.stderr+p.stdout)
 return json.loads(p.stdout)
def proposal_rates(fit,cur):
 eta=np.empty(len(fit.X),np.float64)
 for a,(u,v,_)in zip(cur['eta'],fit.docs):eta[u:v]=a
 nt=cur['tree']
 for path,ix,old in S.leaves(cur['tree'],fit.X):
  if not len(ix):continue
  r=fit.r[ix];w=eta[ix]
  L=np.array([(np.log2(1+(g/256)*(r-1))*w).sum()for g in range(256)])
  g=int(np.argmax(L))
  if L[g]>L[old]:nt=S.replace(nt,path,[g])
 return nt
def run(name,seconds):
 st=time.perf_counter();oldcp=(R/(name+'.bin')).read_bytes();a,b=struct.unpack_from('<II',oldcp,4);base=oldcp[12:12+a];provider=oldcp[12+a:];assert len(provider)==b
 fit=S.Fit(E.Data(base),provider);cur=fit.score(fit.t);assert cur['cp']==oldcp
 print(json.dumps(dict(kind='INIT',name=name,wire=len(oldcp),paid=cur['score'].bits(),raw=cur['raw'].bits(),sec=time.perf_counter()-st)),flush=True)
 history=[];stop='wall';D=R/('joint_'+name);D.mkdir(exist_ok=True);current=D/'base.current';candidate=D/'base.cand';weights=D/'weights';current.write_bytes(base)
 rawN=len(fit.data.raw);scale=1<<(((1<<62)//rawN).bit_length()-1)
 while time.perf_counter()-st<seconds:
  tt=time.perf_counter();ww=fit.weights(cur);v=np.rint(ww*scale).astype('<u8');weights.write_bytes(v.tobytes())
  cap=E.CAP-12-len(S.wire(cur['tree'],cur['beta'],fit.lit))
  z=call('sweep',R/'raw_train.bin',current,candidate,cap,max(0.,seconds-(time.perf_counter()-st)),R/'positions.bin',weights,scale)
  if z.get('status'):stop=z['status'];break
  b=candidate.read_bytes();ts=time.perf_counter();sign=0
  if b!=base:
   pp=S.wire(cur['tree'],cur['beta'],fit.lit);nf=S.Fit(E.Data(b),pp);new=nf.score(nf.t);assert len(new['cp'])<=E.CAP
   sign=E.Q.cmp(new['score'],cur['score'])
   if sign>0:base=b;fit=nf;cur=new;current.write_bytes(base)
  tb=time.perf_counter()
  nt=proposal_rates(fit,cur);sg=0
  if nt!=cur['tree']:
   v=fit.score(nt,cur['beta']);sg=E.Q.cmp(v['score'],cur['score'])
   if sg>0:cur=v
  h=fit.gate_beta(cur);s2=0
  if h!=cur['beta']:
   v=fit.score(cur['tree'],h);s2=E.Q.cmp(v['score'],cur['score'])
   if s2>0:cur=v
  e=dict(kind='STEP',name=name,i=len(history)+1,base_sign=sign,gate_sign=sg,literal_sign=s2,wire=len(cur['cp']),provider=len(S.wire(cur['tree'],cur['beta'],fit.lit)),raw=cur['raw'].bits(),paid=cur['score'].bits(),wall=time.perf_counter()-st,proposal_wall=ts-tt,base_score_wall=tb-ts,gate_wall=time.perf_counter()-tb,sha=E.sha(cur['cp']))
  history.append(e);print(json.dumps(e),flush=True);E.Q.LOGCACHE.clear()
  if max(sign,sg,s2)<=0:stop='no exact coordinate gain';break
 # Same actual accepted checkpoint independently reprice with unchanged observed raw features.
 final=fit.score(cur['tree'],cur['beta']);assert final['cp']==cur['cp']and final['score'].S==cur['score'].S and final['score'].Z==cur['score'].Z
 (D/'model.bin').write_bytes(cur['cp']);(D/'base.bin').write_bytes(base)
 result=dict(kind='FIT',arm=name,wire=len(cur['cp']),provider=len(S.wire(cur['tree'],cur['beta'],fit.lit)),tree=cur['tree'],beta=cur['beta'],raw=cur['raw'].bits(),paid=cur['score'].bits(),stop=stop,wall=time.perf_counter()-st,iterations=len(history),scale=scale,history=history,sha256=E.sha(cur['cp']),own_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
 (D/'result.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
if __name__=='__main__':run(sys.argv[1],float(sys.argv[2]))

