"""Descriptive online same-work benchmark on already frozen phase104 models."""
from pathlib import Path
import json,time,hashlib,resource
from ncl_online_replay import NativeFNGReplay
from dpr_online import NativeDPRReplay
from phase79_context_fit import disp
def run():
 t=time.monotonic();raw=Path('phase104_tinystories_valid.raw').read_bytes();m=json.load(open('phase104_tinystories_valid_meta.json'));f=json.load(open('phase104_validation_freeze.json'));assert hashlib.sha256(raw).hexdigest()==m['sha']
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];R={};limit=124498
 for name in ('FNG2','DPR1'):
  cp=Path(f['models'][name]['path']).read_bytes();assert hashlib.sha256(cp).hexdigest()==f['models'][name]['sha'];a=time.monotonic()
  M=NativeFNGReplay('./libdpr_online.so',cp,mem,bud)if name=='FNG2'else NativeDPRReplay('./libdpr_online.so',cp,mem,bud,horizon=max(limit,len(raw)),route='interval',cache_bytes=0)
  prep=time.monotonic()-a;r=M.replay(raw,m['offsets'],bud-prep,greedy=False);st=M.stats();ps=M.provider_stats()if name=='DPR1'else None
  M.reset();g,gs=M.generate(limit,bud,mode='greedy');gp=hashlib.sha256(g).hexdigest();gn=len(g);del g
  z={'physical_bytes':len(cp),'preparation_s':prep,'teacher':r,'teacher_NLL_display':[-x for x in disp(r['product'])[::-1]],'teacher_model_stats':st,'teacher_provider_stats':ps,'generation':gs,'generation_sha':gp,'generation_bytes':gn,'generation_bytes_per_s':gn/gs['full_seconds']if gs['full_seconds']else None,'generation_provider_stats':M.provider_stats()if name=='DPR1'else None,'full_seconds':time.monotonic()-a};R[name]=z;M.close()
  print(name,{k:z[k]for k in ('preparation_s','teacher_NLL_display','generation_bytes','generation_bytes_per_s','full_seconds')},'generation_reason',gs['reason'],flush=True)
 o={'scope':'descriptive already frozen phase104 raw teacher replay, reset free greedy same requested bytes; actual interval provider, automatic cache, no raw history, explicit refusal, byte rate not LLM tokens/quality; no test selection','raw_sha':m['sha'],'raw_bytes':len(raw),'docs':m['docs'],'generation_limit':limit,'models':R,'elapsed_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase104_dpr_benchmark_result.json').write_text(json.dumps(o,indent=2))
if __name__=='__main__':run()
