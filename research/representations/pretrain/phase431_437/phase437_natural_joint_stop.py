"""Joint physical field-start STOP and learned raw suffix STOP code.
Start is an actual causal frame field boundary, not a hand-labeled
word or magic target length. All nonempty observed raw targets imply
h_start=0 monotone for any fixed proper donor head; force-end preserved.
Compare actual full code to start-only and suffix-only. Exact source
first-byte MAP certificates, not full answer generation.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from causal_native_package import Reader
from phase402_raw_observer_panel import blob
from recovered_source_base import u
from directed_source_score import ticks
from fractions import Fraction as F
from collections import Counter
import pickle,json,time,resource
def main():
 t=time.monotonic();I=fields();Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);r=Reader(Path('phase436_natural_hazard_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSH1';key=r.blob();a,b=r.uint(),r.uint();assert key and r.i==len(r.z);h1=F(a,b);h=F(1000,20519);alpha=F(999,1000);S=1<<24
 def enc(start,row):return b'RHV1'+bytes((start,))+ (u(0)+u(1)if start else b'')+u(int(row))+(blob(key)+u(h1.numerator)+u(h1.denominator)if row else b'')
 variants=[]
 for start,row in ((1,0),(0,1),(1,1)):
  wire=enc(start,row);fee=8*len(blob(wire));lo=hi=0;empty_not=target_not=0;empty_margin=None
  for i,f in enumerate(I):
   w=f[-1];assert w;prior=f[:-1];p,q,_,_,U=Y[-1][i];n=sum(len(x)+1 for x in prior);K=len(prior);B0=(1-alpha)*p+alpha*U;B1=(1-alpha)*q+alpha*U
   A0=B0c=0
   for x in prior:
    k=x.find(w)
    while k>=0:
     B0c+=k+len(w)==len(x);A0+=k+len(w)<len(x);k=x.find(w,k+1)
   assert U==(1-h)**len(w)*(h*A0+B0c)/n
   v=1/(1-h)if start else F(1)
   if row:
    nc=sum(w[:k].endswith(key)for k in range(len(w)));ns=w.endswith(key)
    v*=((1-h1)/(1-h))**nc
    if ns:v*=F(h1*A0+B0c,h*A0+B0c)
   D=U*v;qlo=(1-alpha)*p+alpha*D;qhi=(1-alpha)*q+alpha*D;d=alpha*(D-U);a,b=min(d/B0,d/B1),max(d/B0,d/B1);lo+=ticks(1+a,24)[0];hi+=ticks(1+b,24)[1]
   hist=Counter(y for x in prior for y in x);term=Counter(x[-1]for x in prior if x);hs=F(0)if start else h;E=(hs*(n-K)+K)/n
   M=[]
   for c,Nc in hist.items():
    hnext=h1 if row and bytes((c,)).endswith(key)else h
    C=(1-hs)*(hnext*(Nc-term[c])+term[c])/n
    M.append((C,c))
   best=max((C for C,c in M),default=F(0))
   gap=alpha*best-((1-alpha)+alpha*E);empty_not+=gap>0;empty_margin=gap if empty_margin is None else min(gap,empty_margin)
   competitor=max((C for C,c in M if w!=bytes((c,))),default=F(0));target_not+=alpha*competitor>qhi
  R=dict(start_zero=bool(start),suffix=bool(row),code_bytes=len(wire),full_fee_bits=fee,raw_gain=[lo/S,hi/S],paid_gain=[lo/S-fee,hi/S-fee],empty_not_MAP_certified=empty_not,actual_target_not_MAP_certified=target_not,worst_empty_nonempty_first_byte_margin=float(empty_margin));variants.append((R,wire))
 best=max(variants,key=lambda q:q[0]['paid_gain'][0]);R=dict(scope='actual natural TRAIN proper learned joint start and suffix STOP operation, exact full all-use raw target score and causal first-byte MAP certificates; no full free decoded answer accuracy or heldout',frames=len(I),variants=[q[0]for q in variants],best=best[0],accepted=best[0]['paid_gain'][0]>0,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase437_natural_joint_stop.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
 if R['accepted']:Path('phase437_natural_joint_stop.cp.private.bin').write_bytes(best[1])
if __name__=='__main__':main()
