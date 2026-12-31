"""Refit genuine selected-suffix MKN only using previously frozen source calibration order."""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
import json,hashlib,resource
from mkn_native import *
from phase89_smoothing import cpread
def run():
 t=perf_counter();x=json.load(open('phase99_mkn_selected.json'));m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 base=Path('phase96_smoothed_selected.bin').read_bytes();_,r=cpread(base);keys=tuple(sorted(r,key=lambda c:(len(c),c)));mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];N=Native('./libmkn_native.so',mem)
 ra,_,ca,_,hist,_,counts=N.collect(keys,raw,m['offsets'],len(m['offsets'])-1)
 cand=sorted((r for r in x['calibration_menu'] if r['mode'] in (0,1) and r['method']==0),key=lambda r:F(r['raw_ticks'][1],1<<r['ticks']))
 for q in cand:
  M=from_counts(keys,q['mode'],q['method'],ra,ca,q['width']);cp=M.wire()
  if len(cp)>108344:continue
  M=Model.read(cp);score=N.score(M,hist,len(cp));Path('phase99_mkn_true_selected.bin').write_bytes(cp)
  z={'scope':'genuine selected continuation-count MKN, best earlier-cal tail raw upper among modes0/1 method0, actual full refit cap, no test','selected':q,'source_bpb':[a/len(raw)for a in score['raw_bits_interval']],'code_bytes':len(cp),'sha':hashlib.sha256(cp).hexdigest(),'score':score,'counts':counts,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};Path('phase99_mkn_true_selected.json').write_text(json.dumps(z,indent=2));print({k:v for k,v in z.items()if k not in ('score','counts')});return
 raise Unresolved('no genuine selected MKN fits cap')
if __name__=='__main__':run()
