"""Exact directed uniform posterior, arbitrary-length range reduction."""
from phase118_prefix_provider import *
from phase100_neutral_lift_check import ep
def run_posterior(lib,cp,raw,offsets,memory,seconds):
 t=perf_counter();inc,pn,pd=prefix_read(cp);writer,dn,dd=direct_read(inc);base,wd,programs=provider_read(writer);k,wn=next(iter(programs.items()));M=NativeFrozen(lib,base,memory,seconds)
 K=max(b-a for a,b in zip(offsets,offsets[1:]))+2
 for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd,pn,pd,K):uint64(x)
 if not offsets or offsets[0] or offsets[-1]!=len(raw) or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
 class P(C.Structure):_fields_=[('relative',R)]+[(z,U)for z in ('docs','events','span_events','named','strict_ranges')]+[('seconds',C.c_double)]
 s=P();J=(R*K)();M0=(R*K)();S=(R*K)();E=(R*K)();off=(U*len(offsets))(*offsets);f=M.lib.prefix_posterior_run;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,U,U,U,Z,Z,Z,Z,U,C.c_double,Z]
 rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,pn,pd,K,J,M0,S,E,memory-M.preparation['named'],seconds-(perf_counter()-t),C.byref(s));M.close()
 if rc:raise Unresolved(('hazard posterior',rc))
 def pair(v):return ep((v.lo.m,v.lo.e)),ep((v.hi.m,v.hi.e))
 # preserve rigorous interval ranges; all start/end terms nonnegative.
 jl=[];ml=[];lo=hi=F(0)
 for d in range(K):
  a,b=pair(S[d]);c,e=pair(E[d]);lo+=a-e;hi+=b-c
  j0,j1=pair(J[d]);jl.append((max(F(0),lo+j0),max(F(0),hi+j1)));ml.append(pair(M0[d]))
 # Stop credit J[d], pass credit = tail of launch length minus tail stops.
 sslo=sshi=mmlo=mmhi=F(0);rows={}
 for d in range(K-1,0,-1):
  sslo+=jl[d][0];sshi+=jl[d][1];mmlo+=ml[d][0];mmhi+=ml[d][1]
  c0=max(F(0),mmlo-sshi);c1=max(F(0),mmhi-sslo)
  if d>=2 and (jl[d][1] or c1):rows[d]=(jl[d][0],jl[d][1],c0,c1)
 assert sslo<=mmhi and mmlo<=sshi
 return structure(s),rows,{'stop_total':[float(sslo),float(sshi)],'launch_total':[float(mmlo),float(mmhi)],'rows':len(rows),'max_length':K-2}
