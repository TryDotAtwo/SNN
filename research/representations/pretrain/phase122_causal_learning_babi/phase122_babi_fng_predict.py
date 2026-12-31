"""Frozen FNG bytebase-only free generation on prompt-only inputs."""
from pathlib import Path
import json,argparse,time,resource,hashlib
from frozen_context_native import ExactFrozen
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Reader:
 def __init__(self,cp):
  self.B=ExactFrozen(cp);self.best={};self.h=b''
 def reset(self):self.h=b''
 def append(self,z):self.h=(self.h+z)[-self.B.D:]if self.B.D else b''
 def generate(self,horizon,deadline):
  out=bytearray()
  for _ in range(horizon):
   if time.monotonic()>deadline:return bytes(out),'resource_refusal'
   leaf=self.B.leaf(self.h);c=self.best.get(leaf)
   if c is None:
    c=max(range(256),key=lambda y:(self.B.probability(leaf,y),-y));self.best[leaf]=c
   z=bytes([c]);out.extend(z);self.append(z)
   if c==10:return bytes(out),'complete'
  return bytes(out),'horizon'
def main():
 a=argparse.ArgumentParser();a.add_argument('--cp',required=True);a.add_argument('--prompts',required=True);a.add_argument('--out',required=True);a.add_argument('--mode',choices=['fresh','free_sequential'],required=True);a.add_argument('--horizon',type=int,required=True);a.add_argument('--seconds',type=float,required=True);u=a.parse_args()
 t=time.monotonic();deadline=t+u.seconds;R=Reader(Path(u.cp).read_bytes());n=0;counts={}
 with open(u.out,'w')as f:
  def put(i,b,status):
   nonlocal n;n+=1;counts[status]=counts.get(status,0)+1;f.write(json.dumps({'id':i,'answer_hex':b.hex(),'status':status},separators=(',',':'))+'\n')
  for x in map(json.loads,Path(u.prompts).read_text().splitlines()):
   R.reset()
   if u.mode=='fresh':
    assert set(x)=={'id','prompt_hex'}
    if time.monotonic()>deadline:put(x['id'],b'','unattempted_resource');continue
    R.append(bytes.fromhex(x['prompt_hex']));b,s=R.generate(u.horizon,deadline);put(x['id'],b,s)
   else:
    assert set(x)=={'story_id','turns'};abort=False
    for row in x['turns']:
     assert set(row)in ({'raw_hex'},{'raw_hex','query_id'})
     if abort:
      if 'query_id'in row:put(row['query_id'],b'','aborted_story')
      continue
     R.append(bytes.fromhex(row['raw_hex']))
     if 'query_id'in row:
      if time.monotonic()>deadline:put(row['query_id'],b'','unattempted_resource');abort=True;continue
      b,s=R.generate(u.horizon,deadline);put(row['query_id'],b,s);abort=s!='complete'
 out={'scope':'exact FNG bytewise free greedy, no answer list/gold length or task labels','cp_sha':sha(u.cp),'input_sha':sha(u.prompts),'mode':u.mode,'horizon':u.horizon,'predictions':n,'statuses':counts,'cached_greedy_leaves':len(R.best),'seconds':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path(u.out+'.meta.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
