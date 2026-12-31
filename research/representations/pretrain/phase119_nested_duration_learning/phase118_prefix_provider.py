"""Arbitrary causal donor prefix mixture, exact native score + rational reference."""
from phase109_direct_provider import *
class PStats(C.Structure):
 _fields_=[('relative',R),('paid',R)]+[(k,U) for k in ('docs','events','span_events','offered_lengths','matched_lengths','strict_lengths','named')]+[('seconds',C.c_double)]
def prefix_wire(inc,pn,pd):
 direct_read(inc);assert pn>0 and pd>0
 return b'APR1'+field(inc)+put(pn)+put(pd)
def prefix_read(cp):
 assert cp[:4]==b'APR1';inc,p=readfield(cp,4);n,p=get(cp,p);d,p=get(cp,p);assert p==len(cp) and prefix_wire(inc,n,d)==cp
 return inc,n,d
def run(lib,inc,pn,pd,raw,offsets,memory,seconds,fee=0):
 t=perf_counter();writer,dn,dd=direct_read(inc);base,wd,programs=provider_read(writer);k,wn=next(iter(programs.items()));M=NativeFrozen(lib,base,memory,seconds)
 for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd,pn,pd):uint64(x)
 if not offsets or offsets[0] or offsets[-1]!=len(raw) or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
 s=PStats();off=(U*len(offsets))(*offsets);f=M.lib.prefix_provider_run;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,U,U,I,U,C.c_double,Z]
 rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,pn,pd,fee,memory-M.preparation['named'],seconds-(perf_counter()-t),C.byref(s));M.close()
 if rc:raise Unresolved(('prefix provider',rc))
 return structure(s)
def exact(inc,pn,pd,raw,offsets):
 writer,dn,dd=direct_read(inc);base,wd,programs=provider_read(writer);k,wn=next(iter(programs.items()));B=ExactFrozen(base);dictionary=set(B.contexts);prefixes={c[:i] for c in dictionary for i in range(len(c)+1)};beta=F(wn,wd);lam=F(dn,dd);theta=F(pn,pd)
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
   h=x[:i];keys=prefixes if k==0 else dictionary;q=next(h[-d:] if d else b'' for d in range(min(len(h),B.D),-1,-1) if (h[-d:] if d else b'') in keys);j=last.get(q);last[q]=i
   w=x[j:i] if j is not None else b'';spans.append(w);dictwords.append(max((v for v in dictionary if v and w.startswith(v)),key=len,default=b''))
  f=[F(0)]*(L+1);f[L]=F(1)
  for i in range(L-1,-1,-1):
   h=x[:i];tail=x[i:];w=dictwords[i];z=f[i+1];den=F(1)
   if w:
    p=pr(h,w);den+=beta*p+lam;co=ratio(h,w,tail);z+=(beta*p+lam)*co*f[min(L,i+len(w))]
   span=spans[i]
   if span and theta:
    den+=theta;z+=theta*sum((ratio(h,span[:d],tail)*f[min(L,i+d)] for d in range(1,len(span)+1)),F(0))/len(span)
   f[i]=z/den
  total*=f[0]
 return total
def check():
 from phase88_frozen_context import wire as fw
 from phase89_smoothing import cpwire
 from phase100_neutral_lift_check import ep
 from itertools import product
 base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
 for prog in ({0:2},{1:7}):
  inc=direct_wire(provider_wire(base,3,prog),1,5);cp=prefix_wire(inc,2,7);assert prefix_read(cp)==(inc,2,7)
  for k in range(8):
   for seq in product(b'ab',repeat=k):
    raw=bytes(seq);off=(0,k)
    for pn,pd in ((0,1),(2,7)):
     true=exact(inc,pn,pd,raw,off);s=run('./libprefix_provider.so',inc,pn,pd,raw,off,2**28,60.);a,b=map(ep,s['relative']);assert a<=true<=b,(raw,prog,pn,a,true,b);n+=1
 print('Exact arbitrary-prefix checks',n)
if __name__=='__main__':check()
