from semantic_online_generation import *
from raw_lexical_odds import put
from time import perf_counter
import random,json

def exact(z):m,e=z;return F(m)*(F(2)**e)
def inside(x,z):return exact(z[0])<=x<=exact(z[1])
def mk(d,cap,K,a,b):z=b'PPM2'+put(d)+put(cap);return b'AIPC'+put(len(z))+z+put(K)+put(a)+put(b)
def main():
 t=perf_counter();n=0;cert=0;width=F(0);N=0
 for d,cap,K,a,b in [(2,1200,4,3,1),(2,60,5,3,2),(0,1200,7,1,4)]:
  B=mk(d,cap,K,a,b);G=(3,5);rng=random.Random(8+d+K);raw=bytes(rng.choice(b'abxyz')for _ in range(36));X=OnlineGen('./libsemantic_online_generation.so',B,G,len(raw)+1,1<<26);E=ExactFilter(B,G,1<<26,30)
  for i,c in enumerate(raw):
   # Arbitrary positive native words, some strict prefixes of others, overlapping
   # onsets and divergent continuations. Causal rule uses only previous raw byte.
   L=((b'ab',F(1,3)),(b'aba',F(1,3)),(b'x',F(1,3)))if i and raw[i-1]in b'ab'else ((b'y',F(1,2)),(b'zxyz',F(1,2)))if i%3==0 else ();X.launch(L);E.launch(L);Z=X.weights();V=E.weights();assert all(inside(v,z)for v,z in zip(V,Z));n+=256;g=X.greedy();m=max(V)
   if g>=0:assert V[g]==m and sum(v==m for v in V)==1;cert+=1
   p=X.observe(c);q=E.observe(c);assert inside(q,p);a,z=X.mass();assert inside(E.A,a)and inside(E.T,z);n+=3;N+=1
  S=X.stats();assert S['ppm_used']==E.ppm.used and S['ppm_dropped']==E.ppm.dropped;X.close()
 print(json.dumps(dict(status='PASS',exact_enclosures=n,certified_greedy=cert,bytes_observed=N,seconds=perf_counter()-t)))
if __name__=='__main__':main()
