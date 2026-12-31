"""Whole-source data-driven direct transducer cell acquisition, one actual replay.
Exact support/Doob upper and directed raw replay. Numerical finite WIS surrogate
only orders actual code proposals, never claims proof or global optimum."""
from pathlib import Path
from fractions import Fraction as F
import json,time,hashlib,math,resource
import numpy as np
from scipy.optimize import brentq
from phase111_transducer import *
from phase79_context_fit import disp
def val(s):return math.ldexp(float(s.m),int(s.e)) if s.m else 0.
def epkey(s):return (int(bool(s.m)),int(s.e),int(s.m)) if s.m else (0,0,0)
def vals(q,name,side):
    z=q[name][side];return np.ldexp(z['m'].astype(np.float64),z['e'])
def wis(weights,nxt):
    d=np.zeros(len(weights)+1,np.float64)
    for i in range(len(weights)-1,-1,-1):d[i]=max(d[i+1],weights[i]+d[nxt[i]])
    return float(d[0])
def wis_int(weights,nxt):
    d=[0]*(len(weights)+1)
    for i in range(len(weights)-1,-1,-1):d[i]=max(d[i+1],int(weights[i])+d[int(nxt[i])])
    return d[0]
def actual_rates(root):
    if not math.isfinite(root)or root<=0:return []
    x=F(root);Umax=(1<<64)-1;out=set()
    # Candidate rational approximations by every actual ULEB width; when
    # root<1/L the nearest nonzero boundary is offered as well.
    for k in range(1,11):
        lim=min(Umax,(1<<(7*k))-1)
        q=x.limit_denominator(lim)
        if q<=0:q=F(1,lim)
        if q.numerator>lim:
            z=(1/x).limit_denominator(lim);q=1/z if z else F(lim,1)
        if q.numerator<=Umax and q.denominator<=Umax:out.add(q)
    return sorted(out)
def fit():
 t=perf_counter();inc=Path('phase109_root_direct_candidate.bin').read_bytes();base,*_=fields(inc);m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];budget=300.;P=NativeTransducer('./libtransducer.so',inc,raw,m['offsets'],mem,budget);prep=perf_counter()-t
 minfee=8*(len(trans_wire(inc,0,1,1,1))-len(inc));unsupported=deferred=excluded=processed=0;rows=[];unresolved=[]
 # Candidate ordering uses an optimistic neutral derivative per actual
 # support, not hidden target IDs. No unsupported positive candidate claim.
 candidates=[]
 for a in range(256):
  for b in range(256):
   if a==b:continue
   k=a*256+b
   if not P.count[k]:unsupported+=1;continue
   if epkey(P.D[k].lo)<=epkey(P.debit[a].E.hi):deferred+=1;continue
   candidates.append((val(P.D[k].lo)-val(P.debit[a].E.hi),a,b))
 candidates.sort(reverse=True)
 for _,a,b in candidates:
  if perf_counter()-t>budget:
   unresolved.append([a,b,'source proposal time']);continue
  terms=P.terms(a,b);start=terms['start'];end=terms['end'];nxt=np.searchsorted(start,end,side='left')
  q=terms['doob']['hi'];ceil=q['e']+63+(q['m']!=(1<<63));upper=wis_int(np.maximum(0,ceil),nxt)
  if upper<=minfee:excluded+=1;continue
  p=vals(terms,'probability','lo');r=vals(terms,'ratio','lo');M=val(P.debit[a].M.hi);E=val(P.debit[a].E.hi)
  if M<=0 or E<=0 or not np.all(np.isfinite(p))or not np.all(np.isfinite(r))or np.any(r<=0):
   unresolved.append([a,b,'numeric proposal']);continue
  inv=1/r;bb=M/E
  def h(l):return float(np.dot(p,(l+bb)/(l+inv)))-M
  if h(0)<=0:deferred+=1;continue
  hi=1.
  while h(hi)>0 and hi<(1<<64):hi*=2
  if h(hi)>0:unresolved.append([a,b,'finite rate cap']);continue
  root=brentq(h,0.,hi,xtol=np.finfo(np.float64).tiny,rtol=4*np.finfo(np.float64).eps)
  best=None
  for tau in actual_rates(root):
   cp=trans_wire(inc,a,b,tau.numerator,tau.denominator);fee=8*(len(cp)-len(inc));lam=float(tau);pen=M*math.log2(1+lam*E/M)
   weights=p*np.log1p(lam*r)/math.log(2);lower=wis(weights,nxt)-pen-fee;optimistic=float(weights.sum())-pen-fee
   row={'a':a,'b':b,'rate':str(tau),'source_terms':len(terms),'all_odds_raw_upper_bits':upper,'numeric_disjoint_paid_lower_proposal':lower,'numeric_unconstrained_paid_proposal':optimistic,'code_bytes':len(cp)}
   if best is None or (lower,optimistic)> (best[0]['numeric_disjoint_paid_lower_proposal'],best[0]['numeric_unconstrained_paid_proposal']):best=(row,cp)
  if best:rows.append(best);processed+=1
 P.close()
 if not rows:raise Unresolved('no positive derivative candidate with actual rate proposal')
 rows.sort(key=lambda r:(r[0]['numeric_disjoint_paid_lower_proposal'],r[0]['numeric_unconstrained_paid_proposal']),reverse=True)
 row,cp=rows[0]
 if row['numeric_disjoint_paid_lower_proposal']<=0:
  row,cp=max(rows,key=lambda r:r[0]['numeric_unconstrained_paid_proposal'])
  if row['numeric_unconstrained_paid_proposal']<=0:raise Unresolved('no potentially paid numeric source proposal')
 name='phase111_root_transducer_candidate.bin';Path(name).write_bytes(cp);old,a,b,n,d=trans_read(cp)
 s=score('./libtransducer.so',old,a,b,n,d,raw,m['offsets'],mem,budget-(perf_counter()-t),fee=len(cp)-len(base))
 out={'scope':'FIT-only all-use shared direct cell edit. Exact support and all-rate integer upper; numerical finite/WIS proposal, whole exact directed source replay, no global code optimum or test','source_sha':m['sha'],'incumbent_sha':hashlib.sha256(inc).hexdigest(),'prepare':P.stats,'prepare_s':prep,'unsupported_excluded':unsupported,'nonpositive_derivative_deferred_not_excluded':deferred,'all_odds_upper_excluded':excluded,'processed_positive_candidates':processed,'unresolved_count':len(unresolved),'selected':row,'cp_sha':hashlib.sha256(cp).hexdigest(),'actual_raw_gain':disp(s['relative']),'actual_paid_gain':disp(s['paid']),'native':s,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase111_transducer_fit_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='native'},flush=True)
 # Keep candidate ordering privately for followup; no raw or source terms.
 Path('phase111_transducer_fit_menu.json').write_text(json.dumps([r[0]for r in rows],indent=2))
if __name__=='__main__':fit()
