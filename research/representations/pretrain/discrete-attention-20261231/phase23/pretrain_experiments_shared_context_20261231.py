"""Exact full-TRAIN factor acceptance for shared-context antichain proposals."""
import sys,collections,json,math,time,hashlib,subprocess,resource
from pathlib import Path
import qrnn as Q
CAP=9330
def call(bin,*args):
 z=subprocess.run([bin,*map(str,args)],capture_output=True,text=True)
 if z.returncode:
  if z.returncode==2 and z.stdout.startswith('{'):return json.loads(z.stdout)
  raise RuntimeError(z.stderr+z.stdout)
 return json.loads(z.stdout)
def ledger(r,code=True):
 s=Q.Score();s.N=sum(r['counts']);s.S=-8*s.N-(8*r['wire'] if code else 0);s.Z=collections.Counter({i:-x for i,x in enumerate(r['counts']) if i>0 and x});return s
def fit(bin,raw,initial,converted,output,seconds):
 st=time.perf_counter();now=lambda:time.perf_counter()-st;log=[];base=call(bin,'score',raw,initial);c=call(bin,'convert',initial,converted);score=call(bin,'score',raw,converted);assert base['counts']==score['counts'] and base['bits']==score['bits'];p=Path(converted).read_bytes();initwire=len(p);initMDL=score['bits']+8*score['wire'];attempts=accepted=0
 print(json.dumps(dict(kind='INITIAL',base=base,converted=score,conversion=c,exact_factor_ledger_equal=True,sec=now(),sha256=hashlib.sha256(p).hexdigest())),flush=True)
 cur=score;current=Path(output+'.current');current.write_bytes(p);candidate=Path(output+'.candidate');stop='wall'
 while now()<seconds:
  t=now();z=call(bin,'sweep',raw,current,candidate,CAP,max(0.,seconds-now()));t1=now()
  if z.get('status'):stop=z['status'];log.append(z);break
  q=candidate.read_bytes()
  if q==p:stop='identical';log.append(dict(kind='identical',**{k:v for k,v in z.items() if k!='kind'}));break
  assert len(q)<=CAP;v=call(bin,'score',raw,candidate);t2=now();sg=Q.cmp(ledger(v),ledger(cur));attempts+=1
  row=dict(proposal=z,iteration=attempts,score_wall=t2-t1,sweep_wall=t1-t,compare_sec=now()-t2,before=cur['bits'],candidate=v['bits'],before_mdl=cur['bits']+8*cur['wire'],candidate_mdl=v['bits']+8*len(q),observed_gain=cur['bits']-v['bits'],predicted_gain_difference=(cur['bits']-v['bits'])-z['predicted_gain_bits'],sign=sg,accepted=sg>0,wall=now(),candidate_sha256=hashlib.sha256(q).hexdigest())
  if sg>0:
   accepted+=1;p=q;cur=v;current.write_bytes(q)
  else:stop='exact rejection or tie'
  log.append(row);print(json.dumps(row),flush=True)
  if sg<=0:break
 bestgroup=cur;sg=Q.cmp(ledger(cur),ledger(base)) if len(p)<=CAP else -1
 if sg<=0:p=Path(initial).read_bytes();cur=base;chosen='original SBT1 fallback'
 else:chosen='CGM1'
 Path(output).write_bytes(p);final=call(bin,'score',raw,output);assert cur['counts']==final['counts'] and cur['wire']==final['wire']
 print(json.dumps(dict(kind='FIT',chosen=chosen,wire=len(p),initial_original_wire=base['wire'],initial_grouped_wire=initwire,initial_bits=base['bits'],initial_grouped_mdl=initMDL,train_bits=cur['bits'],train_bpb=cur['bpb'],final_mdl=cur['bits']+8*len(p),
  best_group_wire=bestgroup['wire'],best_group_bits=bestgroup['bits'],accepted=accepted,attempted=attempts,stop=stop,wall=now(),child_peak_rss_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,own_peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  exact_cmp=dict(Q.COUNTS),sha256=hashlib.sha256(p).hexdigest(),history=log)),flush=True)
if __name__=='__main__':fit(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],float(sys.argv[6]))
