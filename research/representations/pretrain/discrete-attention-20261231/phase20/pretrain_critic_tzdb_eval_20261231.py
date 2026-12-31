"""Independent one-shot tzdb-2024a southamerica evaluator.
Verify frozen checkpoint hashes before official read. No fit or tune.
Run with frozen tz_src.py, tz_base.py, tz_deploy.py, tz_eval.py, wires.json.
Extra observer logs only completed reentry matches and source byte age; never
feeds labels or future boundaries to model. Primary unchanged tz_eval.run.
"""
import json,hashlib,math,time
from collections import Counter
import tz_src,tz_deploy,tz_eval
EXPECTED={
 'base':(0,'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
 'lex':(363,'feab262b65ab6eaee2f5ea50ad23670c3a26d292414e9e9dc2e7bdf755cc0a45'),
 'decoy':(363,'feab262b65ab6eaee2f5ea50ad23670c3a26d292414e9e9dc2e7bdf755cc0a45'),
 'key':(410,'238382b9686e1627edbddbae6c40a494c2f373a08f8c40eec743aabd8d330254'),
 'matched':(410,'d2554b6bda48dfb25cd262082b898273941f625585d268344792cf5b1b10b5f9')}
class Audit(tz_deploy.Model):
 instances={}
 def __init__(self,w):
  self.sha=hashlib.sha256(w).hexdigest()
  super().__init__(w)
  self.instances[self.sha]=self
 def reset(self):
  super().reset();self.clock=0;self.when={};self.latest_when={};self.pending_audit=None;self.audit=[]
 def _close(self):
  if self.kind is not None:
   if self.pending_audit is not None:
    proposed,age=self.pending_audit
    self.audit.append((age,proposed==bytes(self.run),len(proposed),len(self.run)))
   self.pending_audit=None
   v=self.role
   if v in self.ls or (self.mode==2 and v in self.ns):self.latest_when[v]=self.clock
   if v in self.ns and self.owner is not None:self.when[self.owner,v]=self.clock
  super()._close()
 def _open(self,x):
  super()._open(x)
  v=self.role;owner=self.owner
  if self.ok and owner is not None and (owner,v) in self.payloads and self.owners.get(v)!=owner:
   if self.mode==1:proposed=self.payloads[owner,v];born=self.when[owner,v]
   else:proposed=self.latest.get(v);born=self.latest_when[v]
   assert proposed is not None and self.clock>=born
   self.pending_audit=(proposed,self.clock-born)
 def step(self,c):
  out=super().step(c);self.clock+=1;return out
 def extra(self):
  ages=[a for a,ok,_,_ in self.audit if ok];allages=[a for a,_,_,_ in self.audit]
  return dict(completed_reentry_queries=len(self.audit),exact_full_run_matches=len(ages),
    age_bytes_min=min(ages,default=None),age_bytes_max=max(ages,default=None),
    age_bytes_mean=math.fsum(ages)/len(ages) if ages else None,
    age_bytes_all_max=max(allages,default=None),pending_censored_reentry=int(self.pending_audit is not None))
def run(wires):
 assert set(wires)==set(EXPECTED)
 for k,w in wires.items():assert (len(w),hashlib.sha256(w).hexdigest())==EXPECTED[k],k
 assert tz_src.TEST==('southamerica',)
 print('CP_FREEZE_VERIFIED',json.dumps(EXPECTED),flush=True)
 docs,meta=tz_src.fetch(tz_src.TEST)
 assert len(docs)==len(meta)==1 and meta[0][0]=='southamerica'
 tz_eval.Model=Audit
 result=tz_eval.run(wires,docs,meta)
 result['completed_reentry_audit']={k:Audit.instances[sha].extra() for k,(n,sha) in EXPECTED.items()}
 result['scope']='one authorized official southamerica whole document; all eligible frozen arms scored once, no training'
 return result
