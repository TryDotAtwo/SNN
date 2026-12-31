from pathlib import Path
import json,time,resource,numpy as np
from semantic_shared_renewal_io import Prepared,Unresolved
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from phase83_split_model import TicketSplit
from phase79_context_attention_model import ContextAttention
from phase79_context_fit import disp,parse_base,core
def run():
 raw=Path('phase79_pg244_fit.raw').read_bytes();base=Path('phase79_pg244_ppm_copy.bin').read_bytes();eq=ContextAttention.read(Path('phase79_context_attention_selected.bin').read_bytes());oldwire=eq.wire()
 d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(eq.base);u0=eq.ticket
 hist=json.load(open('phase79_pg244_ppm_result.json'));rank=json.load(open('phase79_context_rank_result.json'));menu=sorted({x['u']for x in next(x for x in rank['score_rows'] if x['d']==1)['proposals']}|{u0})
 prop=json.load(open('phase83_split_proposal.json'));budget=hist['full_seconds'];mem=hist['AS_cap'];t=time.monotonic();remain=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_multi.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remain());R=RankBank(P,lib,1,mem,remain())
 X=R.context(1,mem,remain())
 # Strong same-source comparison: refine the incumbent shared ticket before declaring split wins.
 wires=[ContextAttention(eq.base,1,u).wire()for u in menu];Z,S=X.score([(u,ga,gb,len(z)-len(base))for u,z in zip(menu,wires)],mem,remain())
 uni=[{'u':u,'a':ga,'b':gb,'wire_hex':w.hex(),'code_bytes':len(w),'gain':disp(z['relative_paid']),'exact':z['relative_paid']}for u,w,z in zip(menu,wires,Z)]
 ref=next(x['gain']for x in uni if x['u']==u0)
 bestuni=max(uni,key=lambda x:x['gain'][0])
 gates=sorted({(x['a'],x['b'])for x in hist['candidates']if x['K']==K})
 U=bestuni['u'];ws=[ContextAttention(core(d,cap,K,x,y),1,U).wire()for x,y in gates]
 zz,ss=X.score([(U,x,y,len(w)-len(base))for (x,y),w in zip(gates,ws)],mem,remain())
 uni.extend({'u':U,'a':x,'b':y,'wire_hex':w.hex(),'code_bytes':len(w),'gain':disp(z['relative_paid']),'exact':z['relative_paid']}for (x,y),w,z in zip(gates,ws,zz))
 bestuni=max(uni,key=lambda x:x['gain'][0]);X.close()
 Q=np.empty(len(raw),np.uint32);Q[0]=NIL;Q[1:]=np.frombuffer(raw,dtype=np.uint8)[:-1]
 split=[];unresolved=[]
 for offer in prop['offers']:
  if remain()<=0:unresolved.append(offer['u']);continue
  c=TicketSplit.read(bytes.fromhex(offer['wire_hex']));mask=np.array(c.mask,np.uint32)
  take=np.isin(Q,mask);q0=np.where(take,NIL,Q).astype(np.uint32);q1=np.where(take,Q,NIL).astype(np.uint32)
  X0=X1=None
  try:
   X0=R.context_keys(list(map(int,q0)),mem,remain());X1=R.context_keys(list(map(int,q1)),mem,remain());M=MultiIndex([X0,X1])
   Z,S=M.score([((c.default,c.special),ga,gb,len(c.wire())-len(base))],mem,remain())
   split.append({'u':offer['u'],'wire_hex':c.wire().hex(),'code_bytes':len(c.wire()),'default':c.default,'special':c.special,'mask':list(c.mask),'a':ga,'b':gb,'gain':disp(Z[0]['relative_paid']),'exact':Z[0]['relative_paid']})
   print('split',offer['u'],split[-1]['gain'],flush=True)
  except Unresolved as e:unresolved.append({'u':offer['u'],'reason':str(e)})
  finally:
   if X1:X1.close()
   if X0:X0.close()
 if split and remain()>0:
  bsplit=max(split,key=lambda x:x['gain'][0]);c=TicketSplit.read(bytes.fromhex(bsplit['wire_hex']));take=np.isin(Q,np.array(c.mask,np.uint32));q0=np.where(take,NIL,Q);q1=np.where(take,Q,NIL)
  X0=R.context_keys(list(map(int,q0)),mem,remain());X1=R.context_keys(list(map(int,q1)),mem,remain());M=MultiIndex([X0,X1])
  ws=[TicketSplit(core(d,cap,K,x,y),c.default,c.special,c.mask).wire()for x,y in gates]
  Z,S=M.score([((c.default,c.special),x,y,len(w)-len(base))for (x,y),w in zip(gates,ws)],mem,remain())
  split.extend({'u':bsplit['u'],'wire_hex':w.hex(),'code_bytes':len(w),'default':c.default,'special':c.special,'mask':list(c.mask),'a':x,'b':y,'gain':disp(z['relative_paid']),'exact':z['relative_paid']}for (x,y),w,z in zip(gates,ws,Z))
  X1.close();X0.close()
 bestsplit=max(split,key=lambda x:x['gain'][0]) if split else None
 choice=max([bestuni]+([bestsplit]if bestsplit else []),key=lambda x:x['gain'][0]);selected=bytes.fromhex(choice['wire_hex']);Path('phase83_preliminary_selected.bin').write_bytes(selected)
 out={'scope':'FIT only; actual stronger uniform ticket menu+gate refinement and posterior-proposed sparse split maps; exact full raw score with physical code costs','incumbent':ref,'uniform':uni,'split':split,'best_uniform':bestuni,'best_split':bestsplit,'selected':choice,'unresolved':unresolved,'elapsed_s':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase83_split_fit_result.json').write_text(json.dumps(out,indent=2));print('best uniform',bestuni['gain'],'best split',bestsplit['gain'] if bestsplit else None,'time',out['elapsed_s'])
 R.close();P.close()
if __name__=='__main__':run()
