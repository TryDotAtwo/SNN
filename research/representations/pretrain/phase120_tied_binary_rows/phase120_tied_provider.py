from phase118_prefix_provider import *
from phase120_tied_rows import wire,read
from phase119_hazard_provider import exact_hazard
from phase119_hazard_select import hazard_wire
class Group(C.Structure):_fields_=[('lo',U),('hi',U),('num',U),('den',U)]
class HStats(C.Structure):_fields_=[('relative',R),('paid',R)]+[(k,U)for k in ('docs','events','span_events','offered_lengths','matched_lengths','strict_lengths','run_builds','run_terms','cache_hits','cache_bytes','named')]+[('seconds',C.c_double)]
def run_tied(lib,cp,raw,offsets,memory,seconds,fee=0):
 t=perf_counter();apr,H=read(cp);inc,pn,pd=prefix_read(apr);writer,dn,dd=direct_read(inc);base,wd,pr=provider_read(writer);k,wn=next(iter(pr.items()));M=NativeFrozen(lib,base,memory,seconds)
 for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd,pn,pd,len(H),*(x for a,b,h in H for x in (a,b,h.numerator,h.denominator))):uint64(x)
 if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
 hs=(Group*len(H))(*(Group(a,b,h.numerator,h.denominator)for a,b,h in H));s=HStats();off=(U*len(offsets))(*offsets);f=M.lib.tied_provider_run;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,U,U,Z,U,I,U,C.c_double,Z]
 rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,pn,pd,hs,len(H),fee,memory-M.preparation['named'],seconds-(perf_counter()-t),C.byref(s));M.close()
 if rc:raise Unresolved(('tied',rc))
 return structure(s)
def exact_tied(cp,raw,offsets):
 apr,H=read(cp);n=max(b-a for a,b in zip(offsets,offsets[1:]));rows={d:h for a,b,h in H for d in range(a,min(b,n)+1) if h!=F(1,d)}
 if not rows:
  from phase118_prefix_provider import exact
  inc,pn,pd=prefix_read(apr);return exact(inc,pn,pd,raw,offsets)
 return exact_hazard(hazard_wire(apr,rows),raw,offsets)
def check():
 from phase88_frozen_context import wire as fw
 from phase89_smoothing import cpwire
 from phase100_neutral_lift_check import ep
 base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
 for k in (0,1):
  apr=prefix_wire(direct_wire(provider_wire(base,3,{k:2}),1,5),2,7)
  for H in (((2,3,F(2,3)),(4,5,F(0)),(6,10,F(1))),((2,4,F(1,7)),(7,30,F(1,23)))):
   cp=wire(apr,H);assert read(cp)==(apr,H)
   for raw in (b'',b'ababababa',b'baabaaabab',b'aaaaaaaaaa',b'abaabbabaa',b'abbabababbbbaba'):
    z=exact_tied(cp,raw,(0,len(raw)));q=run_tied('./libtied_provider.so',cp,raw,(0,len(raw)),2**28,60);a,b=map(ep,q['relative']);assert a<=z<=b;n+=1
 print('Exact shared interval geometric/censor controls',n)
if __name__=='__main__':check()
