"""Prospective official validation, both source-frozen checkpoints, same raw documents."""
from pathlib import Path
import json,hashlib,time,math,resource
import torch
from phase96_tiny_transformer import decode,chunks,batch,V
# Native FNG module uses installed numpy/scipy stdlib; same exact local build.
from frozen_context_native import NativeFrozen
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
 man=json.load(open('phase96_validation_freeze.json'))
 for p,h in man['files'].items():assert sha(p)==h,p
 meta=json.load(open('phase96_tinystories_valid_meta.json'));raw=Path('phase96_tinystories_valid.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==meta['sha'];off=meta['offsets']
 fng=Path('phase96_smoothed_selected.bin').read_bytes();btm=Path('phase96_transformer_selected.bin').read_bytes();mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds']
 t=time.monotonic();M=NativeFrozen('./libfrozen_context_native.so',fng,mem,bud);ticks=(2*len(raw)-1).bit_length();Z=M.score(raw,bud,ticks,offsets=tuple(off),route='auto',goto='auto');f=Z.stats;Z.close();prep=M.preparation;M.close();ft=time.monotonic()-t
 # Decode actual fp16 physical checkpoint; no FP32 training state used.
 h=json.load(open('phase96_transformer_train_result.json'));torch.set_num_threads(h['threads']);torch.set_num_interop_threads(1);t=time.monotonic();B=decode(btm);B.eval();setup=time.monotonic()-t;data=chunks(raw,off,B.T)
 batchsize=max(x['batch']for x in h['batch_history']);loss=0.;n=0;start=time.monotonic()
 with torch.inference_mode():
  for i in range(0,len(data),batchsize):
   x,y,k=batch(data,i,batchsize);z=B(x).to(torch.float64);m=y!=-100;logp=torch.logsumexp(z,dim=-1);v=z.gather(-1,torch.clamp(y,min=0).unsqueeze(-1)).squeeze(-1);loss+=float((logp[m]-v[m]).sum())/math.log(2);n+=k
 assert n==len(raw)
 fticks=f['raw_ticks'];fb=[x/(2**ticks)for x in fticks]
 out={'scope':'prospective same official valid document bytes, frozen FNG2 and actual decoded fp16 byte Transformer, no validation tuning; native exact directed FNG log bounds and stable numerical transformer logits; same train bytes and near same physical storage but different training times/operations','raw_bytes':len(raw),'docs':meta['docs'],'raw_sha':meta['sha'],'FNG2_code_bytes':len(fng),'FNG2_raw_NLL_bounds':fb,'FNG2_bpb_bounds':[x/len(raw)for x in fb],'FNG2_full_code_paid_bpb_bounds':[(x+8*len(fng))/len(raw)for x in fb],'FNG2_score_s':ft,'FNG2_native':f,'FNG2_preparation':prep,'transformer_code_bytes':len(btm),'transformer_raw_NLL':loss,'transformer_bpb':loss/len(raw),'transformer_full_code_paid_bpb':(loss+8*len(btm))/len(raw),'transformer_decode_s':setup,'transformer_score_s':time.monotonic()-start,'transformer_context_chunk':B.T,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'freeze_sha':sha('phase96_validation_freeze.json')}
 Path('phase96_validation_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k not in ('FNG2_native','FNG2_preparation')},flush=True)
if __name__=='__main__':run()
