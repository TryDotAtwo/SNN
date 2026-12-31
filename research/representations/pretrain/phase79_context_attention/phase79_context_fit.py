from pathlib import Path
import json,math,time,hashlib,resource
from semantic_shared_renewal_io import Prepared,Unresolved
from semantic_context_copy import RankBank
from phase79_context_attention_model import ContextAttention,parse_base,put
def lg(z):return math.log2(z[0])+z[1] if z[0] else -math.inf
def disp(z):return [lg(z[0]),lg(z[1])]
def core(d,cap,K,a,b):
 p=b'PPM2'+put(d)+put(cap)
 return b'AIPC'+put(len(p))+p+put(K)+put(a)+put(b)
def run():
 base=Path('phase79_pg244_ppm_copy.bin').read_bytes();raw=Path('phase79_pg244_fit.raw').read_bytes()
 d,cap,K,a,b=parse_base(base)
 hist=json.load(open('phase79_pg244_ppm_result.json'));rank=json.load(open('phase79_context_rank_result.json'))
 budget=hist['full_seconds'];mem=hist['AS_cap'];lib='./libsemantic_context_copy.so'
 # Compare search time to complete measured baseline fit. No holdout accessed.
 t=time.monotonic();remaining=lambda:max(0.,budget-(time.monotonic()-t))
 gates=sorted({(x['a'],x['b']) for x in hist['candidates'] if x['K']==K})
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remaining())
 R=RankBank(P,lib,max(rank['depths']),mem,remaining())
 out={'scope':'FIT only, full causal raw relative mass with actual code fee; finite source proposal menu, no global optimum','budget_s':budget,'prep':P.plan,'rank':R.plan,'rows':[],'unresolved':[]}
 best=None
 for row in rank['score_rows']:
  ctx=row['d'];u=row['proposals'][0]['u']
  if remaining()<=0:out['unresolved'].append({'d':ctx,'why':'time'});continue
  try:
   X=R.context(ctx,mem,remaining())
   wires=[ContextAttention(core(d,cap,K,ga,gb),ctx,u).wire() for ga,gb in gates]
   offers=[(u,ga,gb,len(w)-len(base)) for (ga,gb),w in zip(gates,wires)]
   values,stats=X.score(offers,mem,remaining())
   rows=[]
   for (uu,ga,gb,fee),w,z in zip(offers,wires,values):
    p=disp(z['relative_paid']);item={'d':ctx,'u':uu,'a':ga,'b':gb,'code_bytes':len(w),'relative_paid':z['relative_paid'],'paid_gain':p,'raw_log_mass':disp(z['raw'])}
    rows.append(item)
    if best is None or p[0]>best[0]['paid_gain'][0]:best=(item,w)
   out['rows'].append({'d':ctx,'index':X.plan,'score':stats,'candidates':rows})
   print(ctx, max(x['paid_gain'][0] for x in rows), 'remaining',remaining(),flush=True)
  except Unresolved as e:out['unresolved'].append({'d':ctx,'why':str(e)})
  finally:
   if 'X' in locals():X.close();del X
  if best:
   out['best']=best[0];out['elapsed_s']=time.monotonic()-t
   Path('phase79_context_fit_partial.json').write_text(json.dumps(out,indent=2))
 if best:
  sel=best[1] if best[0]['paid_gain'][0]>0 else base
  Path('phase79_context_attention_selected.bin').write_bytes(sel)
  out['selected_sha']=hashlib.sha256(sel).hexdigest()
 out['elapsed_s']=time.monotonic()-t;out['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 Path('phase79_context_fit_result.json').write_text(json.dumps(out,indent=2))
 R.close();P.close()
if __name__=='__main__':run()
