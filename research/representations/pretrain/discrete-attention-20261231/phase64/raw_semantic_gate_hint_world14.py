"""Literal-only separated-onset likelihood gives concave gate proposal
for the full shared renewal score. No COPY optimality claim."""
import struct,math,json,sys,subprocess
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
def terms(p):
 z=Path(p).read_bytes();assert z[:4]==b'NSL1';N=struct.unpack_from('<Q',z,4)[0];i=12;R=[]
 for _ in range(N):
  t,k=struct.unpack_from('<QI',z,i);i+=12;A=[]
  for _ in range(k):
   l,c,m,e,n,f=struct.unpack_from('<IBQqQq',z,i);i+=37;A.append((l,c,math.ldexp(float(m),e)))
  R.append((t,A))
 assert i==len(z);return R
def main(raw,out,*paths):
 t=perf_counter();M=json.load(open('graphlog_rule14_raw_ppm_result.json'));d=M['base']['depth'];cap=M['base']['capacity'];P=terms(paths[0]);need=set()
 for i,A in P:
  assert len(A)==1 and not A[0][1];need.update(range(i,i+A[0][0]))
 # All onset spans disjoint => exact factorization for plain PPM.
 assert all(i+A[0][0]<=j for ((i,A),(j,B))in zip(P,P[1:]))
 proc=subprocess.Popen(['./ppm_target_rational',raw,str(d),str(cap)],stdout=subprocess.PIPE,text=True);Q={}
 for i,line in enumerate(proc.stdout):
  if i in need:
   a,b=map(int,line.split());Q[i]=a/b
 assert proc.wait()==0 and len(Q)==len(need)
 O={}
 for p in paths:
  A=terms(p);r=[]
  assert [(i,[(k,c)for k,c,m in v])for i,v in A]==[(i,[(k,c)for k,c,m in v])for i,v in P]
  for i,[(k,c,q)] in A:r.append(q/math.prod(Q[j]for j in range(i,i+k)))
  def der(g):return sum((x-1)/(1+g*(x-1))for x in r)
  lo=0.;hi=1.
  if der(0)<=0:hi=0
  elif der(1)>=0:lo=1
  else:
   while hi-lo>2**-40:
    m=(lo+hi)/2
    if der(m)>0:lo=m
    else:hi=m
  g=(lo+hi)/2;v=sum(math.log2(1+g*(x-1))for x in r);O[p]=dict(gate=g,literal_only_gain=v,derivative0=der(0),derivative1=der(1),scope='FP proposal, plain PPM only; actual COPY native score authoritative')
 Path(out).write_text(json.dumps(dict(scope='input-derived disjoint onset factorization, no COPY optimum claim',seconds=perf_counter()-t,arms=O),indent=2));print({p:(round(x['gate'],6),round(x['literal_only_gain'],2))for p,x in O.items()})
if __name__=='__main__':main(*sys.argv[1:])
