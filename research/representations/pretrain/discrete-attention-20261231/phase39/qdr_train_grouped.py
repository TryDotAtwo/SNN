"""From-scratch QDR1 training. Native discrete head + trunk, no gradient.
Budget measured from initialization through accepted physical checkpoint.
Candidate scores can propose only; exact whole FIT acceptance mandatory."""
import sys,os,time,subprocess,json,hashlib,signal
from pathlib import Path
import numpy as np
import qdr_native as D
import qrnn as Q
def load(cp,raw):
 net=D.Net(Path(cp).read_bytes());data=Path(raw).read_bytes();x,y=Q.ids(data,net.a);return net,data,x,y
def save(path,cp):
 tmp=Path(str(path)+'.tmp');tmp.write_bytes(cp);tmp.replace(path)
def stage_head(cp,raw,out,prefix):
 st=time.perf_counter();net,data,x,y=load(cp,raw);base=Q.fullscore(net,x,y);print(json.dumps(dict(stage='head_start',loss=base.bits(),wire=len(net.cp),seconds=time.perf_counter()-st)),flush=True)
 ep=prefix+'.head.events';rpath=prefix+'.head_rank.json';e=D.head_export(net,x,y,ep)
 r=json.loads(subprocess.check_output(['./qrnn_head_grouped',ep,'major']));Path(rpath).write_text(json.dumps(r));os.unlink(ep)
 edits=[(9 if i<net.h else 10,i,j,v)for i,j,v in r.get('edits',[])]
 ncp=D.editcp(net,edits);new=Q.fullscore(D.Net(ncp),x,y);s=Q.cmp(new,base)
 if s>0:save(out,ncp)
 else:save(out,net.cp)
 result=dict(stage='head_result',old_bits=base.bits(),new_bits=new.bits(),exact_sign=s,accepted=s>0,edits=len(edits),wire=len(ncp),rank=r,export_seconds=e,total_seconds=time.perf_counter()-st,sha=hashlib.sha256(ncp if s>0 else net.cp).hexdigest());Path(prefix+'.stage_result.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
def dualbase(net,x,y):
 t=time.perf_counter();D0=net.h;P=np.zeros((x.shape[1],D0),np.int64);p=[];h=[];ns=[];us=[];azs=[];ans=[];z=[];l=[];s=Q.Score()
 for xt,yt in zip(x,y):
  p.append(P.copy());H,lg,aux=net.step(P,xt,True);u,n,az,an=aux;ns.append(n);us.append(u);azs.append(az);ans.append(an);h.append(H.copy())
  Z,S=Q.partition(lg,yt);assert isinstance(Z,np.ndarray);z.append(Z);l.append(lg[np.arange(len(yt)),yt]-lg.min(axis=1));s.add(Z,S);P=H
 p,h,ns,us,azs,ans,z,l=map(np.asarray,(p,h,ns,us,azs,ans,z,l));d=time.perf_counter()-t
 return {'z':(p,h,ns,azs,z,l,s,d),'n':(p,h,us,ans,z,l,s,d)}
def stage_trunk(cp,raw,out,prefix):
 st=time.perf_counter();net,data,x,y=load(cp,raw);b=dualbase(net,x,y);base=b['z'][-2];ranks=[]
 for mode,exe in [('z','./qrnn_recurrent_grouped'),('n','./qrnn_candidate_grouped')]:
  path=prefix+'.'+mode+'.events';es=D.gate_export(net,x,y,path,mode,b[mode]);r=json.loads(subprocess.check_output([exe,path]));os.unlink(path);r['mode']=mode;r['export_seconds']=es;ranks.append(r)
  Path(prefix+'.'+mode+'_rank.json').write_text(json.dumps(r));print(json.dumps(dict(stage='trunk_rank',**r)),flush=True)
 # This is a local score, not a guarantee. At most one local-method proposal
 # is selected because the matched wall budget must leave an exact replay.
 # Gate menu costs measured as same complete scan; pick largest raw local change.
 candidates=[r for r in ranks if r['tensor']>=0 and r['one_step_gain_bits']>0]
 if not candidates:save(out,net.cp);result=dict(stage='trunk_result',old_bits=base.bits(),new_bits=base.bits(),accepted=False,why='no positive local proposal',total_seconds=time.perf_counter()-st);Path(prefix+'.stage_result.json').write_text(json.dumps(result));print(json.dumps(result));return
 r=max(candidates,key=lambda x:x['one_step_gain_bits']);ncp,new,details=D.coalesced(net,x,y,r,b[r['mode']],r['mode']);s=Q.cmp(new,base)
 save(out,ncp if s>0 else net.cp)
 result=dict(stage='trunk_result',mode=r['mode'],old_bits=base.bits(),new_bits=new.bits(),exact_sign=s,accepted=s>0,details=details,wire=len(net.cp),total_seconds=time.perf_counter()-st,sha=hashlib.sha256(ncp if s>0 else net.cp).hexdigest());Path(prefix+'.stage_result.json').write_text(json.dumps(result));print(json.dumps(result),flush=True)
def driver(raw,prefix,budget):
 start=time.perf_counter();data=Path(raw).read_bytes();cp=D.init(data,9287);out=prefix+'.accepted.bin';save(out,cp)
 print(json.dumps(dict(stage='init',wire=len(cp),hidden=D.Net(cp).h,budget=budget,sha=hashlib.sha256(cp).hexdigest())),flush=True)
 hist={};i=0
 while True:
  rem=budget-(time.perf_counter()-start)
  if rem<=0:break
  if i<2:mode=['head','trunk'][i]
  else:
   # Measured greedy marginal improvement per full elapsed stage, no
   # invented probabilities. Nonstationary estimates are not guarantees.
   feasible=[m for m,(gain,cost) in hist.items()if gain>0 and cost<rem]
   if not feasible:break
   mode=max(feasible,key=lambda m:hist[m][0]/hist[m][1])
  prefixi=prefix+'.stage'+str(i);work=prefixi+'.bin';ts=time.perf_counter()
  proc=subprocess.Popen([sys.executable,__file__,mode,out,raw,work,prefixi],start_new_session=True)
  try:code=proc.wait(timeout=rem)
  except subprocess.TimeoutExpired:
   os.killpg(proc.pid,signal.SIGTERM)
   try:proc.wait(timeout=1)
   except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
   # Own scratch only.
   for f in Path('.').glob(prefixi+'.*.events'):f.unlink()
   print(json.dumps(dict(stage=mode+'_timeout',remaining_budget=rem,elapsed=time.perf_counter()-start)),flush=True);break
  if code!=0:
   for f in Path('.').glob(prefixi+'.*.events'):f.unlink()
   print(json.dumps(dict(stage=mode+'_error',code=code,elapsed=time.perf_counter()-start)),flush=True);break
  save(out,Path(work).read_bytes());r=json.loads(Path(prefixi+'.stage_result.json').read_text());hist[mode]=(max(0,r['old_bits']-r['new_bits'])if r['accepted']else 0,time.perf_counter()-ts)
  print(json.dumps(dict(stage='schedule',index=i,mode=mode,observed=hist,elapsed=time.perf_counter()-start)),flush=True)
  i+=1
 cp=Path(out).read_bytes();print(json.dumps(dict(stage='terminal',elapsed=time.perf_counter()-start,wire=len(cp),sha=hashlib.sha256(cp).hexdigest())),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='driver':driver(sys.argv[2],sys.argv[3],float(sys.argv[4]))
 elif sys.argv[1]=='head':stage_head(*sys.argv[2:])
 else:stage_trunk(*sys.argv[2:])
