"""Preregistered one-shot PG1228 cross-domain evaluation. No fitting."""
from pathlib import Path
import hashlib,json,time,subprocess,sys,struct,os
P=Path
stem='darwin_apq'
raw=P(stem+'.raw'); seal=P(stem+'_frozen.json')
base='warpeace_scale_base_model.bin'
old='warpeace_scale_program_mix.bin'; temporal='warpeace_scale_temporal.bin'
q8='warpeace_scale_program_mix_q8_full.bin'; q8new='warpeace_scale_program_mix_q8_prior_full.bin'
ppm='warpeace_scale_ppm_capped.bin'; gru='warpeace_scale_gru.bin'
def sha(path):return hashlib.sha256(P(path).read_bytes()).hexdigest()
def run(out,args):
 st=time.perf_counter();r=subprocess.run(args,check=True,capture_output=True,text=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'});P(out).write_text(r.stdout);print(json.dumps({'result':out,'seconds':time.perf_counter()-st}),flush=True)
if __name__=='__main__':
 assert not raw.exists() and not seal.exists()
 models=[base,old,temporal,q8,q8new,ppm,gru]
 if not P(q8new).exists():models.remove(q8new)
 assets=['integer_attention_events.py','temporal_mixture_certlog.cpp','aex_native_quantized_certlog.cpp','integer_log_bounds.h','ppm_control.cpp','gru_continuous_eval.py','warpeace_scale_apx.abi',__file__]
 with seal.open('x') as f:json.dump({'models':[{ 'path':x,'sha256':sha(x),'bytes':P(x).stat().st_size} for x in models],'assets':[{ 'path':x,'sha256':sha(x)}for x in assets],'source':'https://www.gutenberg.org/cache/epub/1228/pg1228.txt','scope':'whole body; no fit or second test'},f,indent=2)
 source=P(stem+'_source.txt')
 assert not source.exists()
 subprocess.run(['curl','--fail','--silent','--show-error','--location','--max-time','90','https://www.gutenberg.org/cache/epub/1228/pg1228.txt','-o',str(source)],check=True)
 b=source.read_bytes();a=b.index(b'\n',b.index(b'*** START OF'))+1;z=b.index(b'*** END OF',a);assert z>a and b[z-1:z]==b'\n'
 # Same convention as previous PG2600: bytes beginning after START newline,
 # body ends at END marker (including preceding newlines).
 with raw.open('xb') as f:f.write(b[a:z])
 P(stem+'_source_manifest.json').write_text(json.dumps({'source_sha256':sha(source),'body_sha256':sha(raw),'source_bytes':len(b),'body_bytes':z-a,'offsets':[a,z],'raw_no_normalization':True},indent=2))
 run(stem+'_events.json',[sys.executable,'integer_attention_events.py',base,str(raw),stem+'.events'])
 run(stem+'_exact.json',['./temporal_mixture_certlog',stem+'.events',old,temporal])
 run(stem+'_q8.json',['./aex_native_quantized_certlog',q8,'warpeace_scale_apx.abi',str(raw),'score'])
 if q8new in models:run(stem+'_q8prior.json',['./aex_native_quantized_certlog',q8new,'warpeace_scale_apx.abi',str(raw),'score'])
 order,cap=struct.unpack('<BI',P(ppm).read_bytes()[4:]);run(stem+'_ppm.json',['./ppm_control',str(raw),str(order),str(cap*12)])
 run(stem+'_gru.json',[sys.executable,'gru_continuous_eval.py',str(raw),gru])
