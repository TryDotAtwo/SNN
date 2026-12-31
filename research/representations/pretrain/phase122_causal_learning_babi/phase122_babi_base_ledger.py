"""Actual source-only exact raw answer-prefix base probability ledger.
The raw TAB/LF framing is observable source text. No heldout target length.
"""
from pathlib import Path
import hashlib,json,time,resource
from frozen_context_native import ExactFrozen
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
 t=time.monotonic();m=json.load(open('phase122_babi_train_meta.json'));raw=Path('phase122_babi_train.raw').read_bytes();assert sha(raw)==m['sha']
 cp=Path('phase122_babi_smoothed_selected.bin').read_bytes();B=ExactFrozen(cp);rows=[];cache={};matches=0
 # Only exact observed source answer prefix factors are needed, never
 # future heldout strings. Cache limited by finite leaf/byte combinations.
 for d,(a,b) in enumerate(zip(m['offsets'],m['offsets'][1:])):
  i=raw.find(b'\t',a,b)
  while i>=0:
   end=raw.find(b'\n',i+1,b);assert end>=0;on=i+1;p=__import__('fractions').Fraction(1)
   for j in range(on,end+1):
    st=B.leaf(raw[max(a,j-B.D):j]);key=st,raw[j];v=cache.get(key)
    if v is None:v=B.probability(st,raw[j]);cache[key]=v
    p*=v;matches+=1
   assert p>0;rows.append({'doc':d,'onset':on,'end':end+1,'inverse_num':hex(p.denominator),'inverse_den':hex(p.numerator)})
   i=raw.find(b'\t',end+1,b)
 assert len(rows)==m['source_questions']
 out={'scope':'source-only actual exact FNG probability for complete observed answer+LF at every raw TAB onset, no heldout access','source_sha':m['sha'],'base_sha':sha(cp),'base_bytes':len(cp),'onsets':len(rows),'matched_source_bytes':matches,'cache_entries':len(cache),'rows':rows,'seconds':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase122_babi_base_ledger.json').write_text(json.dumps(out,separators=(',',':')));print({k:v for k,v in out.items()if k!='rows'})
if __name__=='__main__':main()
