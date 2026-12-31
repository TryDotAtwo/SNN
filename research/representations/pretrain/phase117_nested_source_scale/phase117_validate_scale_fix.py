"""Prospective paired validation of frozen nested-source models. No selection on validation."""
from pathlib import Path
import hashlib,json,time,math,resource
import torch
from phase96_tiny_transformer import decode,chunks,batch
from frozen_context_native import NativeFrozen
from phase79_context_fit import disp
from phase109_direct_provider import direct_read,run as direct_run
from phase102_causal_provider import provider_read
from phase111_transducer import trans_read,score as trans_score,fields
from mkn_native import Model as MKNModel,Native as MKNNative
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def docs(raw,off):return (raw[a:b] for a,b in zip(off,off[1:]))
def run():
 man=json.load(open('phase117_validation_freeze.json'))
 for p,h in man['files'].items():assert sha(p)==h,p
 m=json.load(open('phase117_tinystories_valid_meta.json'));raw0=Path('phase117_tinystories_valid.raw').read_bytes();assert hashlib.sha256(raw0).hexdigest()==m['sha'] and m['freeze_sha']==sha('phase117_validation_freeze.json')
 s=json.load(open(man['source_meta']));train=Path(man['source_raw']).read_bytes();assert s['sha']==hashlib.sha256(train).hexdigest()
 seen={hashlib.sha256(x).digest() for x in docs(train,s['offsets'])};del train
 raw=bytearray();off=[0];excluded=0;duplicate_validation=0;val_seen=set()
 for x in docs(raw0,m['offsets']):
  h=hashlib.sha256(x).digest()
  if h in seen:excluded+=1;continue
  if h in val_seen:duplicate_validation+=1;continue
  val_seen.add(h);raw.extend(x);off.append(len(raw))
 raw=bytes(raw);N=len(raw);assert N>0
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=man['score_seconds']
 ticks=(2*N-1).bit_length();results={};cached={}
 def base_score(base):
  h=hashlib.sha256(base).hexdigest()
  if h not in cached:
   t=time.monotonic();M=NativeFrozen('./libfrozen_context_native.so',base,mem,bud);z=M.score(raw,bud,ticks,offsets=tuple(off),route='auto',goto='auto');cached[h]=([x/(2**ticks) for x in z.stats['raw_ticks']],time.monotonic()-t);z.close();M.close()
  return cached[h]
 torch.set_num_threads(man['neural_threads']);torch.set_num_interop_threads(1);bs=man['neural_batch']
 for name,r in man['models'].items():
  cp=Path(r['path']).read_bytes();kind=r['kind'];t=time.monotonic();extra={}
  assert len(cp)==r['bytes'] and hashlib.sha256(cp).hexdigest()==r['sha']
  if kind=='FNG2':nll,base_s=base_score(cp);extra['base_score_s']=base_s
  elif kind in ('DGR1','TRG1'):
   if kind=='DGR1':
    writer,dn,dd=direct_read(cp);base,_,_=provider_read(writer);q=direct_run('./libdirect_provider.so',writer,dn,dd,raw,off,mem,bud,fee=len(cp)-len(base))
   else:
    inc,a,b,tn,td=trans_read(cp);base,*_=fields(inc);q=trans_score('./libtransducer.so',inc,a,b,tn,td,raw,off,mem,bud,fee=len(cp)-len(base))
   fb,base_s=base_score(base);g=disp(q['relative']);nll=[fb[0]-g[1],fb[1]-g[0]];extra.update(relative_gain_directed_display=g,native=q,base_score_s=base_s)
  elif kind=='MKN':
   K=MKNModel.read(cp);X=MKNNative('./libmkn_native.so',mem,bud);_,_,_,_,hist,_,collect=X.collect(K.keys,raw,off,len(off)-1,onlyleaf=True);q=X.score(K,hist,len(cp));nll=q['raw_bits_interval'];extra.update(native=q,collect=collect,mode=K.mode,method=K.method)
  elif kind=='Transformer':
   B=decode(cp);B.eval();data=chunks(raw,off,B.T);n=0;loss=0.
   with torch.inference_mode():
    for i in range(0,len(data),bs):
     x,y,k=batch(data,i,bs);z=B(x).to(torch.float64);mask=y!=-100;l=torch.logsumexp(z,dim=-1);v=z.gather(-1,torch.clamp(y,min=0).unsqueeze(-1)).squeeze(-1);loss+=float((l[mask]-v[mask]).sum())/math.log(2);n+=k
   assert n==N;nll=loss
  else:raise ValueError(kind)
  bpb=[x/N for x in nll] if isinstance(nll,(list,tuple)) else nll/N
  paid=[(x+8*len(cp))/N for x in nll] if isinstance(nll,(list,tuple)) else (nll+8*len(cp))/N
  results[name]={'kind':kind,'raw_NLL':nll,'bpb':bpb,'paid_bpb':paid,'code_bytes':len(cp),'score_s':time.monotonic()-t,**extra}
  print(name,bpb,paid,len(cp),flush=True)
 out={'scope':'prospective same disjoint official validation complete stories, exact duplicate full-document exclusion against larger source and within panel; no validation updates; actual serialized checkpoints; full cost not exactly matched','bytes':N,'docs':len(off)-1,'raw_panel_bytes':len(raw0),'raw_panel_docs':m['docs'],'source_duplicates_removed':excluded,'validation_duplicates_removed':duplicate_validation,'filtered_sha':hashlib.sha256(raw).hexdigest(),'raw_sha':m['sha'],'start':m['start'],'retrieved_prefix_bytes':m['retrieved_prefix_bytes'],'freeze_sha':m['freeze_sha'],'models':results,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase117_validation_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
