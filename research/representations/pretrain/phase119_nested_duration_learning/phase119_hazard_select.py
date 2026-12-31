"""Exact sparse reverse-hazard proposal on directed stop/pass intervals.

Nested [1,L] alternatives: h_d=t_d/T_d; P(d|L)=h_d prod_{k>d} (1-h_k).
Uniform h_d=1/d. All-use Q is separable in each h_d, no gradient descent.
Finite actual physical ULEB menu + hard complete-model cap; no raw or test.
"""
from pathlib import Path
from fractions import Fraction as F
import json,hashlib,time
from memory_read_birth import fast_log_lo,fast_log_hi
from neutral_lift_em import root_neighbor,width_caps
from phase118_prefix_provider import prefix_read,field,readfield,put,get

def hazard_wire(inc,rows):
 prefix_read(inc);rows=tuple(sorted(rows.items()));assert rows and all(d>=2 and 0<=h<=1 and h!=F(1,d) for d,h in rows)
 return b'HPX1'+field(inc)+put(len(rows))+b''.join(put(d)+put(h.numerator)+put(h.denominator) for d,h in rows)
def hazard_read(cp):
 assert cp[:4]==b'HPX1';inc,p=readfield(cp,4);n,p=get(cp,p);rows={}
 for _ in range(n):
  d,p=get(cp,p);a,p=get(cp,p);b,p=get(cp,p);assert d not in rows;rows[d]=F(a,b)
 assert p==len(cp)and hazard_wire(inc,rows)==cp
 return inc,rows

def lg(x,p,upper):
 if x==1:return F(0)
 if x>1:return (fast_log_hi if upper else fast_log_lo)(x,p)
 return -(fast_log_lo if upper else fast_log_hi)(1/x,p)
def qbound(d,h,v,p,upper=False):
 j0,j1,c0,c1=v;h0=F(1,d)
 if h==h0:return F(0)
 if (h>h0)==upper:j,c=j1,c0
 else:j,c=j0,c1
 # h>=h0: j positive, c negative; h<=h0 vice versa.
 if h==0:
  if j:return None
  return c*lg(1/(1-h0),p,upper)
 if h==1:
  if c:return None
  return j*lg(1/h0,p,upper)
 return j*lg(h/h0,p,upper)+c*lg((1-h)/(1-h0),p,upper)
def peak(d,v,upper):
 j0,j1,c0,c1=v;h0=F(1,d)
 # Piecewise exact robust upper/lower maximizers.
 j,c=(j0,c1) if upper else (j1,c0);left=min(h0,j/(j+c)) if j+c else h0
 j,c=(j1,c0) if upper else (j0,c1);right=max(h0,j/(j+c)) if j+c else h0
 return left,right

def select(rows,inc,cap):
 t=time.monotonic();header0=4+len(field(inc))-len(inc);max_extra=cap-len(inc);caps=width_caps();choices={};coarse=upper_prune=distinct=0
 for d,v in sorted(rows.items()):
  j0,j1,c0,c1=v;minfee=len(put(d))+2
  if max_extra<header0+1+minfee:continue
  upper=j1*(d-1).bit_length()+2*c1/F(d-1)
  if upper<=8*minfee:coarse+=1;continue
  # Precision from actual source posterior count scale; all decisions
  # certified by directed exact log inequalities, not float proximity.
  scale=(j1+c1).__ceil__();p=max(1,(scale+1).bit_length())
  pp=peak(d,v,True);bounds=[qbound(d,h,v,p,True)for h in pp]
  if max((x for x in bounds if x is not None),default=F(0))<=8*minfee:
   upper_prune+=1;continue
  cand=set()
  for h in peak(d,v,False):
   if h in (0,1):cand.add(h);continue
   if h==F(1,d):continue
   for i,A in enumerate(caps):
    for B in caps[:i+1]:
     for q in root_neighbor(h,A,B):
      if 0<q<1 and q!=F(1,d):cand.add(q)
  # Endpoints only if exact posterior exclusion permits finite lower.
  if j1==0:cand.add(F(0))
  if c1==0:cand.add(F(1))
  distinct+=len(cand);best={}
  for h in cand:
   fee=len(put(d))+len(put(h.numerator))+len(put(h.denominator));q=qbound(d,h,v,p,False)
   if q is None or q<=8*fee or fee+header0+1>max_extra:continue
   net=q-8*fee
   if fee not in best or net>best[fee][0]:best[fee]=(net,h,q)
  # Dominance by lower fee and greater certified net gain.
  pareto=[];b=F(0)
  for fee,(net,h,q) in sorted(best.items()):
   if net>b:pareto.append((fee,net,h,q));b=net
  if pareto:choices[d]=pareto
 # exact finite count*byte DP over admitted Pareto row menu
 dp={(0,0):(F(0),())}
 for d,opts in choices.items():
  nxt=dict(dp)
  for (used,num),(old,selected) in dp.items():
   for fee,net,h,q in opts:
    k=(used+fee,num+1)
    if k[0]+header0+len(put(k[1]))>max_extra:continue
    val=old+net
    if k not in nxt or val>nxt[k][0]:nxt[k]=(val,selected+((d,h,q),))
  dp=nxt
 best=(F(0),())
 for (used,num),(v,r) in dp.items():
  if num:
   val=v-8*(header0+len(put(num)))
   if val>best[0]:best=(val,r)
 selected={d:h for d,h,q in best[1]};q=sum((x[2]for x in best[1]),F(0));cp=hazard_wire(inc,selected)if selected else inc;assert len(cp)<=cap and q-8*(len(cp)-len(inc))==best[0]
 return cp,{'hazard_rows':len(rows),'coarse_upper_pruned':coarse,'directed_upper_pruned':upper_prune,'distinct_offers':distinct,'beneficial_rows':len(choices),'dp_states':len(dp),'selected_rows':[[d,h.numerator,h.denominator]for d,h in selected.items()],'selected_count':len(selected),'inc_bytes':len(inc),'candidate_bytes':len(cp),'aux_lower_bits':float(q),'aux_paid_lower_bits':float(best[0]),'all_in_seconds':time.monotonic()-t}
def main():
 x=json.load(open('phase119_hazard_posterior_result.json'));inc=Path('phase118_prefix_candidate.bin').read_bytes();assert x['cp_sha']==hashlib.sha256(inc).hexdigest()
 rows={int(d):tuple(F(int(v[0],16),int(v[1],16))for v in q)for d,q in x['rows'].items()}
 cp,report=select(rows,inc,108377);report.update(scope='directed conservative separable reverse-hazard Q proposal, exact finite admitted menu, actual cap; not joint raw optimum',source_sha=x['source_sha'],candidate_sha=hashlib.sha256(cp).hexdigest())
 Path('phase119_hazard_proposal.bin').write_bytes(cp);Path('phase119_hazard_proposal_result.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
