"""Complete all-rate certificate for the most promising neutral direction when
there is no true context-target marked count: suppression is pointwise
monotone and t=0 gives exact extremal upper (even if zero is not allowed).
No other family/rate excluded. Positive chunk scan includes all spans.
"""
import pickle,json,time,math
from pathlib import Path
from functools import lru_cache
from fractions import Fraction as F
from raw_context_type_tree import read,type_of
from raw_context_type_projection import read_overrides
from phase429_natural_raw_ppm import fields
from phase461_joint_boundary_panel import fl,ce
from causal_native_package import Reader

def main():
 st=time.monotonic();I=fields();S,P=pickle.loads(Path('phase472_matched_bank_packet.private.bin').read_bytes());S2,M=pickle.load(open('phase500_content_count_moments.private.bin','rb'));S3,D=pickle.load(open('phase501_content_count_directions.private.bin','rb'));assert S==S2==S3
 alpha,beta,_,_,_,j,fee,sign,g=D[0];assert alpha is None and j==0 and sign==-1
 T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes()); O=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes());r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint()
 @lru_cache(None)
 def flag(w):return O.get(w,type_of(T,w))!=beta
 z0=(0,0);one=(S,S)
 def add(a,b):return (a[0]+b[0],a[1]+b[1])
 def rate(a,p,q):return (a[0]*p//q,(a[1]*p+q-1)//q)
 def hit_total(c,r):
  n=len(c);H=r['hazards']; hs=tuple((x.numerator,x.denominator)for x in H);chunks=[];a=0
  for j,v in enumerate(c):
   if v==d:chunks.append((a,j));a=j+1
  chunks.append((a,n)); total=z0
  for cmp in r['components']:
   co=cmp['coefficient'];A=tuple((fl(l*co[0]),ce(h*co[1]))for l,h in cmp['starts']);B=cmp['end_weights'];incoming=z0
   for a,b in chunks:
    nx=z0
    for s in range(a,b+1):
     if not A[s][1]:continue
     v=A[s]
     if s==n and B[n]and flag(b''):total=add(total,v)
     for e in range(s+1,b+1):
      if e==n:stop=v
      else:
       p,q=hs[e];stop=rate(v,p,q);v=rate(v,q-p,q)
      if B[e]and flag(c[s:e]):total=add(total,stop)
     if b<n and flag(c[s:b]):nx=add(nx,v)
    v=incoming
    for e in range(a,b+1):
     if e==n:stop=v
     else:
      p,q=hs[e];stop=rate(v,p,q);v=rate(v,q-p,q)
     if B[e]and flag(c[a:e]):total=add(total,stop)
    if b<n and flag(c[a:b]):nx=add(nx,v)
    incoming=nx
  return total
 # use exact directed log function already audited for source scoring.
 from directed_source_score import ticks
 vals=[];lo=hi=0;zero_den=0;K=1<<24
 for i,(xyz,r,m) in enumerate(zip(I,P,M,strict=True)):
  c,q,y=xyz;U=hit_total(c,r);C=m['context_mass'];Z=(max(0,S-C[1]+U[0]),min(S,S-C[0]+U[1]));D=m['raw'];P0=m['direct'];V=m['fixed'];w=m['raw_weight'];assert m['context_target'][1]==0 or dict(m['target_counts']).get(beta,0)==0
  rawlo=max(D[0],min(F(1),D[0]*S/Z[1])) if Z[1] else D[0]
  if Z[0]==0:rawhi=F(1);zero_den+=1
  else:rawhi=min(F(1),D[1]*S/Z[0])
  p=(V[0]+w*rawlo,V[1]+w*rawhi); lo+=max(0,ticks(p[0]/P0[1],24)[0]);hi+=max(0,ticks(p[1]/P0[0],24)[1]);vals.append(Z)
  if (i+1)%100==0:print(i+1,lo/K,hi/K,round(time.monotonic()-st,2),flush=True)
 out=dict(scope='actual complete prior, strongest signed neutral global content-count suppression with no marked target; t=0 upper handles all t in (0,1], t>=1 no gain. t=0 can be limiting only; exact code fee minimum by numerator/denominator physical extent.',beta=beta,frames=len(vals),zero_den_lower=zero_den,raw_gain=[lo/K,hi/K],positive_rational_min_fee_bits=fee,paid_upper=max(0,hi/K-fee),seconds=time.monotonic()-st)
 Path('phase502_content_count_zero.json').write_text(json.dumps(out,indent=2)); print(out)
if __name__=='__main__':main()
