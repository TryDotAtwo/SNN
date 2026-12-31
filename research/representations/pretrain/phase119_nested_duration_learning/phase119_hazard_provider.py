from phase118_prefix_provider import *
from phase119_hazard_select import hazard_wire,hazard_read
class Hazard(C.Structure):_fields_=[('d',U),('num',U),('den',U)]
class HStats(C.Structure):_fields_=[('relative',R),('paid',R)]+[(k,U)for k in ('docs','events','span_events','offered_lengths','matched_lengths','strict_lengths','run_builds','run_terms','named')]+[('seconds',C.c_double)]
def run_hazard(lib,cp,raw,offsets,memory,seconds,fee=0):
 t=perf_counter();apr,H=hazard_read(cp);inc,pn,pd=prefix_read(apr);writer,dn,dd=direct_read(inc);base,wd,pr=provider_read(writer);k,wn=next(iter(pr.items()));M=NativeFrozen(lib,base,memory,seconds)
 for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd,pn,pd,len(H),*(x for d,h in H.items()for x in (d,h.numerator,h.denominator))):uint64(x)
 if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
 hs=(Hazard*len(H))(*(Hazard(d,h.numerator,h.denominator)for d,h in sorted(H.items())));s=HStats();off=(U*len(offsets))(*offsets);f=M.lib.hazard_provider_run;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,U,U,Z,U,I,U,C.c_double,Z]
 rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,pn,pd,hs,len(H),fee,memory-M.preparation['named'],seconds-(perf_counter()-t),C.byref(s));M.close()
 if rc:raise Unresolved(('hazard',rc))
 return structure(s)
def length_law(L,H):
 p={};s=F(1)
 for d in range(L,0,-1):
  h=H.get(d,F(1,d));p[d]=s*h;s*=1-h
 assert sum(p.values())==1 and s==0
 return p
def exact_hazard(cp,raw,offsets):
 apr,H=hazard_read(cp);inc,pn,pd=prefix_read(apr)
 writer,dn,dd=direct_read(inc);base,wd,programs=provider_read(writer);k,wn=next(iter(programs.items()));B=ExactFrozen(base);dictionary=set(B.contexts);prefixes={c[:i]for c in dictionary for i in range(len(c)+1)};beta=F(wn,wd);lam=F(dn,dd);theta=F(pn,pd)
 def pr(h,w):
  p=F(1)
  for y in w:p*=B.probability(B.leaf(h),y);h+=bytes([y])
  return p
 def ratio(h,w,tail):
  if tail.startswith(w):return 1/pr(h,w)
  if w.startswith(tail):return 1/pr(h,tail)
  return F(0)
 total=F(1)
 for a,b in zip(offsets,offsets[1:]):
  x=raw[a:b];L=len(x);last={};spans=[];dictwords=[]
  for i in range(L):
   h=x[:i];keys=prefixes if k==0 else dictionary;q=next(h[-d:]if d else b''for d in range(min(len(h),B.D),-1,-1)if(h[-d:]if d else b'')in keys);j=last.get(q);last[q]=i
   w=x[j:i]if j is not None else b'';spans.append(w);dictwords.append(max((v for v in dictionary if v and w.startswith(v)),key=len,default=b''))
  f=[F(0)]*(L+1);f[L]=F(1)
  for i in range(L-1,-1,-1):
   h=x[:i];tail=x[i:];w=dictwords[i];z=f[i+1];den=F(1)
   if w:
    p=pr(h,w);den+=beta*p+lam;z+=(beta*p+lam)*ratio(h,w,tail)*f[min(L,i+len(w))]
   span=spans[i]
   if span:
    den+=theta;z+=theta*sum((p*ratio(h,span[:d],tail)*f[min(L,i+d)]for d,p in length_law(len(span),H).items()),F(0))
   f[i]=z/den
  total*=f[0]
 return total
def check():
 from phase88_frozen_context import wire as fw
 from phase89_smoothing import cpwire
 from phase100_neutral_lift_check import ep
 base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
 for prog in ({0:2},{1:7}):
  apr=prefix_wire(direct_wire(provider_wire(base,3,prog),1,5),2,7)
  for H in ({2:F(2,3),4:F(0),6:F(1)},{2:F(0),3:F(1),5:F(4,7)}):
   cp=hazard_wire(apr,H);assert hazard_read(cp)==(apr,H)
   for raw in (b'',b'ababababa',b'baabaaabab',b'aaaaaaaaaa',b'abaabbabaa',b'abbabababbbbaba'):
    z=exact_hazard(cp,raw,(0,len(raw)));q=run_hazard('./libhazard_provider.so',cp,raw,(0,len(raw)),2**28,60);a,b=map(ep,q['relative']);assert a<=z<=b;n+=1
 print('Exact sparse hazard endpoint/strict tests',n)
if __name__=='__main__':check()
