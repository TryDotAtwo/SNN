from pathlib import Path
import json,time,resource,math,hashlib,numpy as np
from fractions import Fraction
from semantic_shared_renewal_io import Prepared
from semantic_context_copy_dual import RankBank,NIL
from semantic_context_multi import MultiIndex
from semantic_context_posterior import Posterior
from semantic_context_literal_mix import score,ppm_probs
from phase83_source_lift import mid
from phase87_frozen_literal import FrozenTable,LiteralModel
from phase84_rectangle_model import Rectangle
from phase79_context_fit import disp,parse_base
def run():
 raw=Path('phase79_pg244_fit.raw').read_bytes();base=Path('phase79_pg244_ppm_copy.bin').read_bytes();cp=Path('phase84_preliminary_selected.bin').read_bytes();q=Rectangle.read(cp);d,cap,K,a,b=parse_base(base);_,_,_,ga,gb=parse_base(q.base)
 hist=json.load(open('phase79_pg244_ppm_result.json'));budget=hist['full_seconds'];mem=hist['AS_cap'];t=time.monotonic();remain=lambda:max(0.,budget-(time.monotonic()-t));lib='./libsemantic_context_literal_mix.so'
 P=Prepared(lib,raw,d,cap,K,a,b,mem,remain());R=RankBank(P,lib,1,mem,remain());X0=R.context(1,mem,remain());W=np.empty(len(raw),np.uint32);W[0]=NIL;W[1:]=np.frombuffer(raw,dtype=np.uint8)[:-1]
 Q=np.where(np.isin(W,np.array(q.query,np.uint32)),1,NIL);D=np.where(np.isin(W,np.array(q.donor,np.uint32)),1,NIL);X1=R.context_dual(list(map(int,D)),list(map(int,Q)),mem,remain());M=MultiIndex([X0,X1])
 post=Posterior(M,(q.old_ticket,q.ticket),ga,gb,mem,remain());E=post.export(mem,remain(),literal=True);rho=mid(E.literal);p0=mid(ppm_probs(P));assert (p0>0).all()
 ref=disp(post.plan['relative_original']);ref=[x-8*(len(cp)-len(base))for x in ref]
 # Keep exact full reference; expected-log numerical proposal never acceptance.
 E.close();post.close();prop=json.load(open('phase87_literal_proposal.json'));rows=[]
 for tab in prop['tables']:
  code=Path(f"phase87_table_{tab['index']}.bin").read_bytes();A=FrozenTable.read(code);n,den=A.probs(raw);x=n/den/p0;z=x-1
  def der(t):return float(np.sum(rho*z/(1+t*z)))
  def Q(t):return float(np.sum(rho*np.log2(1+t*z)))
  if der(0)<=0:tstar=0.
  elif der(1)>=0:tstar=1.
  else:
   l=0.;h=1.
   while True:
    m=(l+h)/2
    if m==l or m==h:break
    if der(m)>0:l=m
    else:h=m
   tstar=(l+h)/2
  kmax=max(1,math.ceil(math.log2(max(float(x.max()),float(1/x.min())))))
  menu={Fraction(1),Fraction(1,2)}
  for k in range(1,kmax+1):
   m=1<<k;menu|={Fraction(1,m),Fraction(m-1,m)}
   v=Fraction(tstar).limit_denominator(m)
   if v>0:menu.add(v)
  bysize={}
  for v in menu:
   aa=v.denominator-v.numerator;bb=v.numerator;w=LiteralModel(cp,code,aa,bb).wire();r={'a':aa,'b':bb,'code_bytes':len(w),'aux_gain':Q(float(v)),'aux_paid':Q(float(v))-8*(len(w)-len(cp)),'wire_sha':hashlib.sha256(w).hexdigest()}
   if len(w)not in bysize or r['aux_gain']>bysize[len(w)]['aux_gain']:bysize[len(w)]=r
  chosen=list(bysize.values())
  offers=[((q.old_ticket,q.ticket),ga,gb,x['a'],x['b'],x['code_bytes']-len(base))for x in chosen]
  Z,S=score(M,offers,n,den,mem,remain())
  for v,s in zip(chosen,Z):
   g=disp(s['relative_paid']);v['paid_gain']=g;v['gain_vs_old']=[g[0]-ref[1],g[1]-ref[0]];v['exact']=s['relative_paid']
  rows.append({'table':tab,'optimal_aux_t':tstar,'proposal_ratio_scale':kmax,'derivative_at_zero':der(0),'candidate_count':len(chosen),'offers':chosen,'stats':S})
  print(tab['name'],'tstar',tstar,'best',max(x['gain_vs_old'][0]for x in chosen),flush=True)
 best=max((x|{'table_index':r['table']['index']}for r in rows for x in r['offers']),key=lambda x:x['gain_vs_old'][0])
 if best['gain_vs_old'][0]>0:
  table=Path(f"phase87_table_{best['table_index']}.bin").read_bytes();Path('phase87_literal_selected.bin').write_bytes(LiteralModel(cp,table,best['a'],best['b']).wire())
 out={'scope':'FIT only persistent source-trained categorical tables, no test adaptation or test access; exact full raw mixture scores, actual code fee; finite auxiliary menu not global','reference':ref,'rows':rows,'best':best,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase87_literal_fit_result.json').write_text(json.dumps(out,indent=2));print(best['gain_vs_old'],out['seconds'])
 X1.close();X0.close();R.close();P.close()
if __name__=='__main__':run()
