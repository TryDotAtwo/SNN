from semantic_online_barrier import *
from phase78_tracker import BarrierExactFilter
from raw_lexical_odds import put
from time import perf_counter
import random,json

def exact(z):m,e=z;return F(m)*(F(2)**e)
def inside(x,z):return exact(z[0])<=x<=exact(z[1])
def mk(d,cap,K,a,b):z=b'PPM2'+put(d)+put(cap);return b'AIPC'+put(len(z))+z+put(K)+put(a)+put(b)
def main():
 t=perf_counter();n=cert=hit_count=0
 for d,cap,K,a,b,mark in [(2,1200,4,3,1,b'a'),(2,60,5,3,2,b'ab'),(0,1200,7,1,4,b'')]:
  B=mk(d,cap,K,a,b);G=(3,5);rng=random.Random(8+d+K);raw=bytes(rng.choice(b'abxyz')for _ in range(36));X=OnlineBarrier('./libsemantic_online_barrier.so',B,G,len(raw)+1,1<<26);E=BarrierExactFilter(B,G,1<<26,30)
  for i,c in enumerate(raw):
   L=((b'ab',F(1,3)),(b'aba',F(1,3)),(b'x',F(1,3)))if i and raw[i-1]in b'ab'else ((b'y',F(1,2)),(b'zxyz',F(1,2)))if i%3==0 else ();X.launch(L);E.launch(L);Z=X.weights();V=E.weights();assert all(inside(v,z)for v,z in zip(V,Z));n+=256;g=X.greedy();m=max(V)
   if g>=0:assert V[g]==m and sum(v==m for v in V)==1;cert+=1
   hit=bool(mark and raw[:i+1].endswith(mark));hit_count+=hit;p=X.observe(c,hit);q=E.observe(c,hit);assert inside(q,p);a,z=X.mass();assert inside(E.A,a)and inside(E.T,z);n+=3
   if hit:assert not E.copy
  S=X.stats();assert S['ppm_used']==E.ppm.used and S['ppm_dropped']==E.ppm.dropped;X.close()
 # General complete-word certificate on a proper high gate, no external gold.
 B=mk(2,1200,4,1,1);G=(1,9);E=BarrierExactFilter(B,G,1<<26,30);E.launch(((b'xy\n\n',F(1)),));w=b'xy\n\n';assert E.A/E.T*F(G[1],sum(G))>F(1,2)
 for i,c in enumerate(w):
  Z=E.weights();assert Z[c]>max(v for j,v in enumerate(Z)if j!=c);E.observe(c,c==10);E.launch(())
 print(json.dumps(dict(status='PASS',exact_enclosures=n,certified_greedy=cert,actual_hits=hit_count,whole_word_certificate_bytes=len(w),seconds=perf_counter()-t)))
if __name__=='__main__':main()
