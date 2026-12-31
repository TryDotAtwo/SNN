"""Controlled source-size scaling; same frozen conventional architecture and optimizer as Phase96."""
import argparse,hashlib,json,math,time,resource
from pathlib import Path
import torch
from torch.nn import functional as F
from phase96_tiny_transformer import Model,encode,init,chunks,batch,V
def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--meta',required=True);p.add_argument('--reference',required=True);p.add_argument('--reference-meta',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 start=time.monotonic();s=json.load(open(a.meta));old=json.load(open(a.reference));oldmeta=json.load(open(a.reference_meta));raw=Path(a.raw).read_bytes()
 assert hashlib.sha256(raw).hexdigest()==s['sha']
 assert hashlib.sha256(raw[:old['source_bytes']]).hexdigest()==oldmeta['sha']
 torch.set_num_threads(old['threads']);torch.set_num_interop_threads(1);torch.manual_seed(int(oldmeta['sha'][:16],16)&((1<<63)-1))
 M=Model(old['width'],old['heads'],old['layers'],old['context']);init(M);M.train();opt=torch.optim.AdamW(M.parameters())
 assert {k:str(v) for k,v in opt.defaults.items()}==old['optimizer']['defaults']
 data=chunks(raw,s['offsets'],old['context']);B=old['batch_history'][0]['batch'];nall=0;lossall=0.;steps=0;trainstart=time.monotonic()
 for i in range(0,len(data),B):
  x,y,n=batch(data,i,B);opt.zero_grad(set_to_none=True);loss=F.cross_entropy(M(x).reshape(-1,V),y.reshape(-1),ignore_index=-100,reduction='sum');(loss/n).backward();opt.step();nall+=n;lossall+=float(loss.detach());steps+=1
  if steps%20==0: print(steps,nall,lossall/nall/math.log(2),time.monotonic()-trainstart,flush=True)
  del x,y,loss
 assert nall==len(raw);z=encode(M);assert len(z)==old['model_bytes'];Path(a.out+'.bin').write_bytes(z)
 r={'scope':'same topology, initialization seed, optimizer and batch as Phase96; expanded nested source one pass; no validation','source_bytes':len(raw),'docs':s['docs'],'source_targets_exposed':nall,'model_bytes':len(z),'params':sum(q.numel() for q in M.parameters()),'train_bpb_online':lossall/nall/math.log(2),'steps':steps,'seconds':time.monotonic()-trainstart,'all_in_seconds':time.monotonic()-start,'threads':old['threads'],'batch':B,'sha':hashlib.sha256(z).hexdigest(),'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path(a.out+'.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
if __name__=='__main__':main()
