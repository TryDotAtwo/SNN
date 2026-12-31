"""Prospective stronger training-cost control: one additional complete source pass."""
from pathlib import Path
import json,hashlib,time,resource,math
import numpy as np, torch
from torch.nn import functional as F
from phase96_tiny_transformer import decode,encode,chunks,batch,V
def run():
 t=time.monotonic();m=json.load(open('phase96_tinystories_train_meta.json'));old=json.load(open('phase96_transformer_train_result.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 z=Path('phase96_transformer_selected.bin').read_bytes();assert hashlib.sha256(z).hexdigest()==old['sha'];torch.set_num_threads(old['threads']);torch.set_num_interop_threads(1)
 M=decode(z);M.train();data=chunks(raw,m['offsets'],M.T)
 # Deterministic source-seed shuffle only; no validation-dependent tuning.
 rng=np.random.default_rng(int(m['sha'][16:32],16));order=rng.permutation(len(data));data=[data[i]for i in order]
 opt=torch.optim.AdamW(M.parameters());B=max(x['batch']for x in old['batch_history']);i=0;n=0;loss=0.;hist=[];start=time.monotonic();saved=False
 while i<len(data):
  x,y,k=batch(data,i,B);q=time.monotonic();opt.zero_grad(set_to_none=True);v=F.cross_entropy(M(x).reshape(-1,V),y.reshape(-1),ignore_index=-100,reduction='sum');(v/k).backward();opt.step();dt=time.monotonic()-q
  n+=k;loss+=float(v.detach());i+=B;hist.append({'targets':k,'seconds':dt,'total':n})
  if not saved and 2*n>=len(raw):torch.save({'model':M.state_dict(),'optimizer':opt.state_dict(),'step':i},'phase99_transformer_midtrain.pt');saved=True
  if len(hist)%20==0:print(n,loss/n/math.log(2),time.monotonic()-start,flush=True)
 assert n==len(raw);b=encode(M);assert len(b)==len(z);Path('phase99_transformer_2pass.bin').write_bytes(b);d={'scope':'additional complete source pass after one-pass checkpoint, no new validation access, optimizer reset from actual deployed fp16 weights, deterministic source shuffle; not optimized frontier','source_sha':m['sha'],'first_checkpoint_sha':old['sha'],'new_checkpoint_sha':hashlib.sha256(b).hexdigest(),'model_bytes':len(b),'additional_targets':n,'total_successful_targets':old['source_targets_exposed']+n,'additional_online_bpb':loss/math.log(2)/n,'additional_train_s':time.monotonic()-start,'additional_all_in_s':time.monotonic()-t,'first_successful_all_in_s':old['all_in_seconds'],'first_failed_work_separate':old['prior_stopped_attempt'],'threads':old['threads'],'batch':B,'steps':len(hist),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'history':hist}
 Path('phase99_transformer_continue_result.json').write_text(json.dumps(d,indent=2));print({k:v for k,v in d.items()if k!='history'})
if __name__=='__main__':run()
