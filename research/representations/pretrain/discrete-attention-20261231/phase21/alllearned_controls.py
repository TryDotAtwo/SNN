"""Strong learned lexical-only and supplied-arithmetic comparators, same raw base."""
import math,time,json,hashlib
from alllearned_native import data,rawprep,graph,fit,wire
from native_tz_offers import Sources
from mixed_native_lm import ArOffer
from gsm_arithmetic_deploy import Cursor,unpackbase
from gsm_raw_arithmetic import field
from pathlib import Path
def known_events(d,aw,cw):
 A=ArOffer(aw,cw);E=[]
 for p,x in enumerate(d,1):
  q=A.step(x)
  if q is None or p>=len(d):continue
  v,g=q;e=min(p+len(v),len(d))
  if e<=p:continue
  r=0. if d[p:e]==v[:e-p] else -math.inf
  E.append((p,e,0,g,r))
 return E
def main():
 t=time.perf_counter();D=data();r=Cursor(Path('ALLLEARNED_off_.bin').read_bytes());assert r.take(4)==b'MNL6';r.take(2);base=r.field();B,o=unpackbase(base);assert o==4
 tw=Path('learned_native_tz.bin').read_bytes();tl=Path('learned_native_tz_lex.bin').read_bytes();aw=Path('gsm_joint.bin').read_bytes();cw=Path('gsm_compose.bin').read_bytes();TO=Sources(tw);rows=[]
 for s,d in D:
  P=rawprep(d,B,TO);E=known_events(d,aw,cw);rows.append((s,P,graph(len(d),E)))
 R=[]
 for name,active in [('lex',(0,)),('known',(2,)),('known_to',(0,1,2))]:
  order=(0,) if 2 in active else ()
  z,trail=fit(rows,active,order);k=z['k'];w=wire(base,tl if name=='lex' else tw,field(aw)+field(cw),b'',k,order)
  if 'known' in name:w=b'MNC6'+w[4:]
  Path('ALLLEARNED_CONTROL_'+name+'.bin').write_bytes(w)
  row=dict(arm=name,**z,wire=len(w),sha=hashlib.sha256(w).hexdigest(),priced=z['nll']+len(w)*8*math.log(2),trail=trail)
  R.append(row);print(row,flush=True)
 Path('alllearned_controls_result.json').write_text(json.dumps(dict(arms=R,seconds=time.perf_counter()-t),indent=2))
if __name__=='__main__':main()
