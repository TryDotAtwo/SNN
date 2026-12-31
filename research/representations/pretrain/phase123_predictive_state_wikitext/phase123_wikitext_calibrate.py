from pathlib import Path
import json,struct,subprocess,time,hashlib
from fractions import Fraction
from phase88_frozen_context import read
from phase89_smoothing import cpwire
def run():
 t=time.monotonic();base=Path('phase123_wikitext_frozen_context_selected.bin').read_bytes();rows=read(base);m=json.load(open('phase123_wikitext_train_meta.json'))
 b=bytearray(struct.pack('<I',len(rows)))
 for c,r in rows.items():
  b.extend(struct.pack('<I',len(c)));b.extend(c);b.extend(struct.pack('<I',len(r)))
  for y,u in r:b.extend(struct.pack('<BQ',y,u))
 Path('phase123_wikitext_context_rows.bin').write_bytes(b)
 Path('phase123_wikitext_doc_offsets.bin').write_bytes(struct.pack('<I',m['docs'])+b''.join(struct.pack('<I',x)for x in m['offsets']))
 z=subprocess.check_output(['./phase96_story_calibration','phase123_wikitext_context_rows.bin','phase123_wikitext_train.raw','phase123_wikitext_doc_offsets.bin'],text=True)
 ls=z.splitlines();out=[]
 for s in ls[1:]:
  k,x=s.split();k=int(k);eta=Fraction(0)if k==-1000000 else Fraction(2)**k;code=base if not eta else cpwire(base,eta);v=float(x);out.append({'eta':str(eta),'leave_story_count_out_NLL':v,'bpb':v/m['bytes'],'code_bytes':len(code),'paid_NLL':v+8*len(code)})
 best=min(out,key=lambda x:x['paid_NLL']);eta=Fraction(best['eta']);code=base if not eta else cpwire(base,eta);Path('phase123_wikitext_smoothed_selected.bin').write_bytes(code)
 q={'scope':'FIT-only leave-one-complete-heading-document count removal, full-FIT context structure/quantization retained (not independent validation), numerical source log score and actual code','source_bytes':m['bytes'],'docs':m['docs'],'native_counts':ls[0],'selected':best,'candidates':out,'sha':hashlib.sha256(code).hexdigest(),'seconds':time.monotonic()-t};Path('phase123_wikitext_calibration_result.json').write_text(json.dumps(q,indent=2));print(ls[0],best,q['seconds'])
if __name__=='__main__':run()
