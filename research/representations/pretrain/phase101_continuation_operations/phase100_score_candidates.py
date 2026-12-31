"""Reproducible source-only exact whole-document scoring of offered actual lift CPs."""
from pathlib import Path
import json,time,hashlib,argparse
from phase100_neutral_lift import NativeLift,read
from phase79_context_fit import disp
def exact_value(ep):
 m,e=ep
 return (1,e,m) if m else (0,0,0)
def run(paths,out):
 t=time.monotonic();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 base=Path('phase96_smoothed_selected.bin').read_bytes();mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];budget=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds']
 M=NativeLift('./libneutral_lift_native.so',base,mem,budget);rows=[];unresolved=[]
 for name in paths:
  try:
   cp=Path(name).read_bytes();assert read(cp)[0]==base;q=M.score(cp,raw,m['offsets'],budget-(time.monotonic()-t));a={'path':name,'bytes':len(cp),'sha':hashlib.sha256(cp).hexdigest(),'relative':disp(q['relative']),'paid':disp(q['paid']),'stats':q};rows.append(a);print({k:v for k,v in a.items()if k!='stats'},flush=True)
  except Exception as e:unresolved.append((name,str(e)))
 M.close();best=max(rows,key=lambda r:exact_value(r['stats']['paid'][0]))if rows else None
 z={'scope':'FIT-only whole exact relative source score incl strict censor and actual physical code fee once; unresolved explicit, no test','source_sha':m['sha'],'rows':rows,'unresolved':unresolved,'best':None if best is None else best['path'],'elapsed_s':time.monotonic()-t}
 Path(out).write_text(json.dumps(z,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--out',required=True);a=p.parse_args();run(a.paths,a.out)
