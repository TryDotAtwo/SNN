"""Frozen source-only structural prefix provider, one fresh official panel."""
from pathlib import Path
import hashlib,json,time,resource
from frozen_context_native import NativeFrozen
from phase79_context_fit import disp
from phase109_direct_provider import direct_read,run as direct_run
from phase102_causal_provider import provider_read
from phase111_transducer import trans_read,score as trans_score,fields
from phase118_prefix_provider import prefix_read,run as prefix_run
from phase119_hazard_provider import hazard_read,run_hazard
from phase120_tied_rows import read as tied_read
from phase120_tied_provider import run_tied
from mkn_native import Model as MKNModel,Native as MKNNative
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def docs(raw,off):return (raw[a:b]for a,b in zip(off,off[1:]))
def run():
 man=json.load(open('phase120_validation_freeze.json'))
 for p,h in man['files'].items():assert sha(p)==h,p
 m=json.load(open('phase120_tinystories_valid_meta.json'));raw0=Path('phase120_tinystories_valid.raw').read_bytes();assert hashlib.sha256(raw0).hexdigest()==m['sha'] and m['freeze_sha']==sha('phase120_validation_freeze.json')
 s=json.load(open(man['source_meta']));train=Path(man['source_raw']).read_bytes();assert s['sha']==man['source_sha']==hashlib.sha256(train).hexdigest()
 seen={hashlib.sha256(x).digest()for x in docs(train,s['offsets'])};del train
 raw=bytearray();off=[0];excluded=0;duplicate_validation=0;vseen=set()
 for x in docs(raw0,m['offsets']):
  h=hashlib.sha256(x).digest()
  if h in seen:excluded+=1;continue
  if h in vseen:duplicate_validation+=1;continue
  vseen.add(h);raw.extend(x);off.append(len(raw))
 raw=bytes(raw);N=len(raw);assert N>0
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=man['score_seconds'];ticks=(2*N-1).bit_length();results={};cached={}
 def base_score(base):
  k=hashlib.sha256(base).hexdigest()
  if k not in cached:
   t=time.monotonic();M=NativeFrozen('./libfrozen_context_native.so',base,mem,bud);z=M.score(raw,bud,ticks,offsets=tuple(off),route='auto',goto='auto');cached[k]=([x/(2**ticks)for x in z.stats['raw_ticks']],time.monotonic()-t);z.close();M.close()
  return cached[k]
 for name,r in man['models'].items():
  cp=Path(r['path']).read_bytes();kind=r['kind'];t=time.monotonic();extra={}
  assert len(cp)==r['bytes'] and hashlib.sha256(cp).hexdigest()==r['sha']
  if kind=='FNG2':nll,bs=base_score(cp);extra['base_score_s']=bs
  elif kind in ('DGR1','APR1','HPX1','HBR1','TRG1'):
   if kind=='DGR1':
    w,dn,dd=direct_read(cp);base,_,_=provider_read(w);q=direct_run('./libdirect_provider.so',w,dn,dd,raw,off,mem,bud,fee=len(cp)-len(base))
   elif kind=='APR1':
    inc,pn,pd=prefix_read(cp);w,_,_=direct_read(inc);base,_,_=provider_read(w);q=prefix_run('./libprefix_provider.so',inc,pn,pd,raw,off,mem,bud,fee=len(cp)-len(base))
   elif kind=='HPX1':
    apr,_=hazard_read(cp);inc,_,_=prefix_read(apr);w,_,_=direct_read(inc);base,_,_=provider_read(w);q=run_hazard('./libhazard_provider.so',cp,raw,off,mem,bud,fee=len(cp)-len(base))
   elif kind=='HBR1':
    apr,_=tied_read(cp);inc,_,_=prefix_read(apr);w,_,_=direct_read(inc);base,_,_=provider_read(w);q=run_tied('./libtied_provider.so',cp,raw,off,mem,bud,fee=len(cp)-len(base))
   else:
    inc,a,b,tn,td=trans_read(cp);base,*_=fields(inc);q=trans_score('./libtransducer.so',inc,a,b,tn,td,raw,off,mem,bud,fee=len(cp)-len(base))
   fb,bs=base_score(base);g=disp(q['relative']);nll=[fb[0]-g[1],fb[1]-g[0]];extra.update(native=q,relative_gain_directed_display=g,base_score_s=bs)
  elif kind=='MKN':
   K=MKNModel.read(cp);X=MKNNative('./libmkn_native.so',mem,bud);_,_,_,_,hist,_,collect=X.collect(K.keys,raw,off,len(off)-1,onlyleaf=True);q=X.score(K,hist,len(cp));nll=q['raw_bits_interval'];extra.update(native=q,collect=collect,mode=K.mode,method=K.method)
  else:raise ValueError(kind)
  assert len(nll)==2;bpb=[x/N for x in nll];paid=[(x+8*len(cp))/N for x in nll]
  results[name]={'kind':kind,'raw_NLL':nll,'bpb':bpb,'paid_bpb':paid,'code_bytes':len(cp),'score_s':time.monotonic()-t,**extra};print(name,bpb,paid,len(cp),flush=True)
 out={'scope':'one new frozen natural panel, exact directed count/provider intervals, no test tuning; exact doc duplicate exclusion same as phase117','bytes':N,'docs':len(off)-1,'raw_panel_bytes':len(raw0),'raw_panel_docs':m['docs'],'source_duplicates_removed':excluded,'validation_duplicates_removed':duplicate_validation,'filtered_sha':hashlib.sha256(raw).hexdigest(),'raw_sha':m['sha'],'start':m['start'],'retrieved_prefix_bytes':m['retrieved_prefix_bytes'],'freeze_sha':m['freeze_sha'],'models':results,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase120_validation_result.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
