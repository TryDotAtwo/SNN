"""Same untouched post-retrieval-skip TinyStories slice for frozen models.
Only models named in the preregistered manifest are evaluated."""
from pathlib import Path
import json,hashlib,time,math,resource
import torch
from phase96_tiny_transformer import decode,chunks,batch
from frozen_context_native import NativeFrozen
from phase100_neutral_lift import NativeLift
from phase79_context_fit import disp
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run():
 man=json.load(open('phase108_validation_freeze.json'))
 for p,h in man['files'].items():assert sha(p)==h,p
 m=json.load(open('phase108_tinystories_valid_meta.json'));raw=Path('phase108_tinystories_valid.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']and m['freeze_sha']==sha('phase108_validation_freeze.json')
 off=m['offsets'];N=len(raw);mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds']
 base=Path(man['models']['FNG2']['path']).read_bytes()
 t=time.monotonic();M=NativeFrozen('./libfrozen_context_native.so',base,mem,bud);ticks=(2*N-1).bit_length();Z=M.score(raw,bud,ticks,offsets=tuple(off),route='auto',goto='auto');fb=[x/(2**ticks)for x in Z.stats['raw_ticks']];Z.close();M.close()
 results={'FNG2':{'raw_NLL':fb,'bpb':[x/N for x in fb],'paid_bpb':[(x+8*len(base))/N for x in fb],'code_bytes':len(base),'score_s':time.monotonic()-t}}
 for k in ('NCL1','NCL2'):
  if k not in man['models']:continue
  cp=Path(man['models'][k]['path']).read_bytes();t=time.monotonic();M=NativeLift('./libneutral_lift_native.so',base,mem,bud);q=M.score(cp,raw,off,bud-(time.monotonic()-t));M.close();g=disp(q['relative']);nll=[fb[0]-g[1],fb[1]-g[0]]
  results[k]={'raw_NLL':nll,'bpb':[x/N for x in nll],'paid_bpb':[(x+8*len(cp))/N for x in nll],'code_bytes':len(cp),'score_s':time.monotonic()-t,'relative_gain_directed_display':g,'native':q}
 for k in ('DPR1','DPC1'):
  if k not in man['models']:continue
  cp=Path(man['models'][k]['path']).read_bytes();t=time.monotonic()
  if k=='DPR1':
   from phase102_causal_provider import NativeProvider,provider_read
   b0,den,pr=provider_read(cp);assert b0==base;D=NativeProvider('./libdynamic_provider.so',base,mem,bud);q,_=D.run(raw,off,den,pr,bud-(time.monotonic()-t),code=cp);D.close()
  else:
   from phase103_joint_provider import score
   q=score('./libjoint_provider.so',cp,raw,off,mem,bud)
  g=disp(q['relative']);nll=[fb[0]-g[1],fb[1]-g[0]]
  results[k]={'raw_NLL':nll,'bpb':[x/N for x in nll],'paid_bpb':[(x+8*len(cp))/N for x in nll],'code_bytes':len(cp),'score_s':time.monotonic()-t,'relative_gain_directed_display':g,'native':q}
 for k in ('KMR1','PMR1'):
  if k not in man['models']:continue
  cp=Path(man['models'][k]['path']).read_bytes();t=time.monotonic()
  if k=='KMR1':
   from phase106_keyed_score import score,keyed_read
   writer,mode,rn,rd=keyed_read(cp);q=score('./libkeyed_score.so',writer,mode,rn,rd,raw,off,mem,bud,fee=len(cp)-len(base))
  else:
   from phase107_public_store import run,public_read
   writer,mode,rn,rd=public_read(cp);q,_=run('./libpublic_store.so',writer,mode,rn,rd,raw,off,mem,bud,fee=len(cp)-len(base))
  g=disp(q['relative']);nll=[fb[0]-g[1],fb[1]-g[0]]
  results[k]={'raw_NLL':nll,'bpb':[x/N for x in nll],'paid_bpb':[(x+8*len(cp))/N for x in nll],'code_bytes':len(cp),'score_s':time.monotonic()-t,'relative_gain_directed_display':g,'native':q}
 for k in ('MKN1','WB1'):
  if k not in man['models']:continue
  from mkn_native import Model as MKNModel,Native as MKNNative
  cp=Path(man['models'][k]['path']).read_bytes();t=time.monotonic();K=MKNModel.read(cp);X=MKNNative('./libmkn_native.so',mem,bud);_,_,_,_,hist,_,collect=X.collect(K.keys,raw,off,len(off)-1,onlyleaf=True);q=X.score(K,hist,len(cp));nll=q['raw_bits_interval']
  results[k]={'raw_NLL':nll,'bpb':[x/N for x in nll],'paid_bpb':[x/N for x in q['paid_bits_interval']],'code_bytes':len(cp),'score_s':time.monotonic()-t,'native':q,'collect':collect,'mode':K.mode,'method':K.method}
 h=json.load(open('phase96_transformer_train_result.json'));torch.set_num_threads(h['threads']);torch.set_num_interop_threads(1);bs=max(x['batch']for x in h['batch_history'])
 for name,row in man['models'].items():
  if not name.startswith('Transformer'):continue
  cp=Path(row['path']).read_bytes();t=time.monotonic();B=decode(cp);B.eval();setup=time.monotonic()-t;data=chunks(raw,off,B.T);n=0;loss=0.;t=time.monotonic()
  with torch.inference_mode():
   for i in range(0,len(data),bs):
    x,y,k=batch(data,i,bs);z=B(x).to(torch.float64);mask=y!=-100;l=torch.logsumexp(z,dim=-1);v=z.gather(-1,torch.clamp(y,min=0).unsqueeze(-1)).squeeze(-1);loss+=float((l[mask]-v[mask]).sum())/math.log(2);n+=k
  assert n==N
  results[name]={'raw_NLL':loss,'bpb':loss/N,'paid_bpb':(loss+8*len(cp))/N,'code_bytes':len(cp),'decode_s':setup,'score_s':time.monotonic()-t}
 out={'scope':'same untouched official validation slice, no test updates; native directed count/lift and numerical stable Transformer actual fp16 checkpoints; source storage/time not exactly matched','bytes':N,'docs':m['docs'],'raw_sha':m['sha'],'start':m['start'],'retrieved_prefix_bytes':m['retrieved_prefix_bytes'],'freeze_sha':m['freeze_sha'],'models':results,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase108_validation_result.json').write_text(json.dumps(out,indent=2));print({k:{'bpb':v['bpb'],'code_bytes':v['code_bytes'],'score_s':v['score_s']}for k,v in results.items()})
if __name__=='__main__':run()
