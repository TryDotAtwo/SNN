"""Actual whole-source provider code score, with immutable base and hashes."""
from pathlib import Path
import json,time,hashlib,argparse
from phase102_causal_provider import *
from phase79_context_fit import disp
def run(paths,out):
 t=perf_counter();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 base=Path('phase96_smoothed_selected.bin').read_bytes();mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];M=NativeProvider('./libdynamic_provider.so',base,mem,bud)
 rows=[];unresolved=[]
 for name in paths:
  try:
   cp=Path(name).read_bytes();b,den,pr=provider_read(cp);assert b==base;s,q=M.run(raw,m['offsets'],den,pr,bud-(perf_counter()-t),code=cp)
   row={'path':name,'programs':pr,'den':den,'code_bytes':len(cp),'raw_gain':disp(s['relative']),'paid_gain':disp(s['paid']),'stats':s,'sha':hashlib.sha256(cp).hexdigest()};rows.append(row);print({k:v for k,v in row.items()if k!='stats'},flush=True)
  except Exception as e:unresolved.append((name,str(e)))
 M.close();best=max(rows,key=lambda r:(r['stats']['paid'][0][1],r['stats']['paid'][0][0]))if rows else None
 Path(out).write_text(json.dumps({'scope':'FIT-only actual directed causal provider raw score and full physical fee, no validation','rows':rows,'unresolved':unresolved,'best':None if best is None else best['path'],'elapsed_s':perf_counter()-t},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--out',required=True);a=p.parse_args();run(a.paths,a.out)
