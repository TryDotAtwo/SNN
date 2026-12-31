from pathlib import Path
import json,time,resource,numpy as np
from collections import defaultdict
from semantic_shared_renewal_io import Prepared,Unresolved
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from phase84_rectangle_model import Rectangle
from phase79_context_attention_model import ContextAttention
from phase79_context_fit import disp,parse_base,core
def run():
 raw=Path('phase79_pg244_fit.raw').read_bytes();base=Path('phase79_pg244_ppm_copy.bin').read_bytes();eq=ContextAttention.read(Path('phase79_context_attention_selected.bin').read_bytes())
 d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(eq.base);u0=eq.ticket
 hist=json.load(open('phase79_pg244_ppm_result.json'));prior=json.load(open('phase83_split_fit_result.json'));prop=json.load(open('phase84_rectangle_proposal.json'))
 ref=prior['incumbent'];strong=prior['best_uniform']['gain'];budget=hist['full_seconds'];mem=hist['AS_cap'];t=time.monotonic();remain=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_multi.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remain());R=RankBank(P,lib,1,mem,remain());X0=R.context(1,mem,remain())
 Q=np.empty(len(raw),np.uint32);Q[0]=NIL;Q[1:]=np.frombuffer(raw,dtype=np.uint8)[:-1]
 pairs=defaultdict(list)
 for o in prop['offers']:
  c=Rectangle.read(bytes.fromhex(o['wire_hex']));pairs[(c.query,c.donor)].append(c)
 rows=[];unresolved=[]
 for (qs,ds),cs in pairs.items():
  if remain()<=0:unresolved.extend(c.ticket for c in cs);continue
  X1=None
  try:
   q=np.where(np.isin(Q,np.array(qs,np.uint32)),1,NIL);k=np.where(np.isin(Q,np.array(ds,np.uint32)),1,NIL)
   X1=R.context_dual(list(map(int,k)),list(map(int,q)),mem,remain());M=MultiIndex([X0,X1])
   Z,S=M.score([((c.old_ticket,c.ticket),ga,gb,len(c.wire())-len(base))for c in cs],mem,remain())
   for c,z in zip(cs,Z):
    v=disp(z['relative_paid']);rows.append({'u':c.ticket,'old_u':c.old_ticket,'a':ga,'b':gb,'code_bytes':len(c.wire()),'wire_hex':c.wire().hex(),'gain':v,'gain_vs_strong_uniform':[v[0]-strong[1],v[1]-strong[0]],'exact':z['relative_paid']});print(c.ticket,rows[-1]['gain_vs_strong_uniform'],flush=True)
  except Unresolved as e:unresolved.append({'u':[c.ticket for c in cs],'why':str(e)})
  finally:
   if X1:X1.close()
 if rows and max(x['gain_vs_strong_uniform'][0]for x in rows)>0 and remain()>0:
  best=max(rows,key=lambda x:x['gain'][0]);c=Rectangle.read(bytes.fromhex(best['wire_hex']));q=np.where(np.isin(Q,np.array(c.query,np.uint32)),1,NIL);k=np.where(np.isin(Q,np.array(c.donor,np.uint32)),1,NIL)
  X1=R.context_dual(list(map(int,k)),list(map(int,q)),mem,remain());M=MultiIndex([X0,X1])
  # Refine shared and new tickets on source. Existing evidence-derived menu, no extra holdout.
  old_candidates=sorted({prior['best_uniform']['u'],u0});new_candidates=prop['tickets']
  cand=[Rectangle(eq.base,u,c.query,c.donor,v)for u in old_candidates for v in new_candidates]
  Z,S=M.score([((x.old_ticket,x.ticket),ga,gb,len(x.wire())-len(base))for x in cand],mem,remain())
  for x,z in zip(cand,Z):
   v=disp(z['relative_paid']);rows.append({'u':x.ticket,'old_u':x.old_ticket,'a':ga,'b':gb,'code_bytes':len(x.wire()),'wire_hex':x.wire().hex(),'gain':v,'gain_vs_strong_uniform':[v[0]-strong[1],v[1]-strong[0]],'exact':z['relative_paid']})
  best=max(rows,key=lambda x:x['gain'][0]);c=Rectangle.read(bytes.fromhex(best['wire_hex']))
  gates=sorted({(x['a'],x['b'])for x in hist['candidates']if x['K']==K});cand=[Rectangle(core(d,cap,K,g,h),c.old_ticket,c.query,c.donor,c.ticket)for g,h in gates]
  Z,S=M.score([((x.old_ticket,x.ticket),g,h,len(x.wire())-len(base))for x,(g,h)in zip(cand,gates)],mem,remain())
  for x,z,(g,h)in zip(cand,Z,gates):
   v=disp(z['relative_paid']);rows.append({'u':x.ticket,'old_u':x.old_ticket,'a':g,'b':h,'code_bytes':len(x.wire()),'wire_hex':x.wire().hex(),'gain':v,'gain_vs_strong_uniform':[v[0]-strong[1],v[1]-strong[0]],'exact':z['relative_paid']})
  X1.close()
 best=max(rows,key=lambda x:x['gain'][0])if rows else None
 out={'scope':'FIT only exact full source marginal raw score of additive directional rectangle proposals and source joint refinement, compare stronger uniform physically priced','incumbent':ref,'strong_uniform':strong,'rows':rows,'best':best,'unresolved':unresolved,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 if best and best['gain_vs_strong_uniform'][0]>0:Path('phase84_preliminary_selected.bin').write_bytes(bytes.fromhex(best['wire_hex']))
 Path('phase84_rectangle_fit_result.json').write_text(json.dumps(out,indent=2));print('best',best['gain_vs_strong_uniform']if best else None,out['seconds'],flush=True)
 X0.close();R.close();P.close()
if __name__=='__main__':run()
