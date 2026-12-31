"""Prompt-only exact KWR/KCP greedy adapter; same causal reader in both modes."""
from pathlib import Path
import json,argparse,time,resource,hashlib
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--cp',required=True);p.add_argument('--kind',choices=['kwr','kcp','kel','krl'],required=True);p.add_argument('--prompts',required=True);p.add_argument('--out',required=True);p.add_argument('--mode',choices=['fresh','free_sequential'],required=True);p.add_argument('--horizon',type=int,required=True);p.add_argument('--seconds',type=float,required=True);a=p.parse_args()
 t=time.monotonic();deadline=t+a.seconds
 if a.kind=='kwr':from causal_keyed_writer import Model,Online
 elif a.kind=='kcp':from causal_composed_reader import Model,Online
 elif a.kind=='kel':from keyed_observed_effect import Model,Online
 else:from relational_raw_program import Model,Online
 raw=Path(a.cp).read_bytes();R=Online(Model.load(raw) if a.kind=='kel' else Model.read(raw));counts={};n=0
 def prefill(b):
  for c in b:
   if time.monotonic()>deadline:return False
   R.observe(c)
  return True
 def generate():
  out=bytearray()
  for _ in range(a.horizon):
   if time.monotonic()>deadline:return bytes(out),'resource_refusal'
   c=R.greedy();R.observe(c);out.append(c)
   if c==10:return bytes(out),'complete'
  return bytes(out),'horizon'
 with open(a.out,'w')as f:
  def put(i,b,s):
   nonlocal n;n+=1;counts[s]=counts.get(s,0)+1;f.write(json.dumps({'id':i,'answer_hex':b.hex(),'status':s},separators=(',',':'))+'\n')
  for x in map(json.loads,Path(a.prompts).read_text().splitlines()):
   R.reset()
   if a.mode=='fresh':
    assert set(x)=={'id','prompt_hex'}
    if not prefill(bytes.fromhex(x['prompt_hex'])):put(x['id'],b'','unattempted_resource');continue
    b,s=generate();put(x['id'],b,s)
   else:
    assert set(x)=={'story_id','turns'};abort=False
    for row in x['turns']:
     assert set(row)in ({'raw_hex'},{'raw_hex','query_id'})
     if abort:
      if 'query_id'in row:put(row['query_id'],b'','aborted_story')
      continue
     if not prefill(bytes.fromhex(row['raw_hex'])):
      if 'query_id'in row:put(row['query_id'],b'','unattempted_resource')
      abort=True;continue
     if 'query_id'in row:
      b,s=generate();put(row['query_id'],b,s);abort=s!='complete'
 out={'scope':'actual decoded keyed reader exact causal bytewise free greedy, no task/gold/target length','kind':a.kind,'mode':a.mode,'cp_sha':sha(a.cp),'input_sha':sha(a.prompts),'horizon':a.horizon,'predictions':n,'statuses':counts,'seconds':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path(a.out+'.meta.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
