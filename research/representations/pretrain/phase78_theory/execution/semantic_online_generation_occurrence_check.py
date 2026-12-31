"""Constructed full online same-law reference/legacy/occurrence control."""
from semantic_online_generation_occurrence import OccurrenceGen
from semantic_online_generation import ExactFilter,F,Counter,Unresolved
from raw_lexical_odds import put
from time import perf_counter
import random,json,resource,sys,ctypes as CT

def exact(z):m,e=z;return F(m)*F(2)**e
def inside(x,z):return exact(z[0])<=x<=exact(z[1])
def overlap(a,b):
 def cmp(x,y):
  m,e=x;n,f=y
  if not m or not n:return (bool(m)>bool(n))-(bool(m)<bool(n))
  return (e>f)-(e<f) if e!=f else (m>n)-(m<n)
 return cmp(a[0],b[1])<=0 and cmp(b[0],a[1])<=0
def mk(d,cap,K,a,b):
 z=b'PPM2'+put(d)+put(cap);return b'AIPC'+put(len(z))+z+put(K)+put(a)+put(b)
def law(hist):
 if hist and hist[-1]in b'ab':return ((b'ab',F(1,3)),(b'aba',F(1,3)),(b'x',F(1,3)))
 if len(hist)%3==0:return ((b'y',F(1,2)),(b'zxyz',F(1,2)))
 return ()
def barrier(hist,c):
 p=hist+bytes([c])
 return p.endswith(b'ab')or p.endswith(b'xyz'),p.endswith(b'ya')
def direct(hist,age,c,K):
 t=len(hist);m=t-age;d=age+1
 if age>=K or age>t:return 0,0
 w=(hist[t-age:]if age else b'')+bytes([c]);n=z=0
 for p in range(max(0,m-d+1)):
  if hist[p:p+d]==w:n+=1;z+=min(K,m-p)-age
 return n,z
class BarrierExact(ExactFilter):
 def observe(self,c,copy_barrier=False,native_barrier=False):
  self.check();l,P,W=self.branches();z=self.ppm.vec(self.raw)[c]*l;a=t0=z;t=len(self.raw);Q={};N=Counter();q=bytes([c])
  for age,v in P.items():
   p=(bytes(self.raw[t-age:])if age else b'')+q;x,y=self.counts(p,t-age)
   if copy_barrier:x=y
   a+=v*x;t0+=v*y
   if y>x:Q[age+1]=v
  for w,v in W.items():
   if w[0]!=c:continue
   t0+=v
   if native_barrier or len(w)==1:a+=v
   else:N[w[1:]]+=v
  assert 0<a<=t0;prob=t0/self.T;self.A=a;self.T=t0;self.copy=Q;self.pending=N;self.ppm.update(self.raw,c);self.raw.append(c)
  for n in range(1,min(len(self.raw),self.K)+1):
   w=bytes(self.raw[-n:]);v=self.pos.get(w)
   if v is None:
    v=([],[0]);self.pos[w]=v;self.named+=sys.getsizeof(w)+sys.getsizeof(v[0])+sys.getsizeof(v[1])
   e,s=v;e.append(t);s.append(s[-1]+t);self.named+=2*sys.getsizeof(t)+2*CT.sizeof(CT.c_void_p)
  self.fresh=();return prob

def run(lib):
 t0=perf_counter();n=0;dc=0;gcert=0
 # Small independent exact law and all-age integer donor controls,
 # including logical original PPM cap/drop and K=1 aggregate-only case.
 for d,cap,K,w in [(2,60,5,b'ababxyzabyaababbxyzab'),(0,1200,1,b'abaaabxyab')]:
  B=mk(d,cap,K,3,2);G=(3,5);X=OccurrenceGen(lib,B,G,len(w)+1,1<<26,'occurrence');E=BarrierExact(B,G,1<<26,30)
  for i,c in enumerate(w):
   hist=w[:i];L=law(hist);cb,nb=barrier(hist,c)
   for age in range(min(K,i+1)):
    for y in b'abxyz':
     assert X.donor_counts(age,y)==direct(hist,age,y,K);dc+=1
   X.launch(L);E.launch(L);Z=X.weights();V=E.weights();assert all(inside(v,z)for v,z in zip(V,Z));n+=256
   g=X.greedy();m=max(V)
   if g>=0:assert V[g]==m and sum(v==m for v in V)==1;gcert+=1
   p=X.observe(c,cb,nb);q=E.observe(c,cb,nb);assert inside(q,p)
   a,z=X.mass();assert inside(E.A,a)and inside(E.T,z);n+=3
  S=X.stats();assert S['ppm_used']==E.ppm.used and S['ppm_dropped']==E.ppm.dropped;X.close()
 # One matched substantive native occurrence vs original recent-delta
 # full byte law and commit on identical constructed 512-byte tape.
 rng=random.Random(717);prefix=b'abacaba xyz abya\n'*24;w=prefix+bytes(rng.choice(b'abxyz ')for _ in range(512-len(prefix)))
 assert len(w)>256
 K=124;d=5;cap=12*(2+len(w)*(3*d+1));B=mk(d,cap,K,7,1);G=(3,5);mem=1<<28
 t=perf_counter();A=OccurrenceGen(lib,B,G,len(w)+1,mem,'legacy');pa=perf_counter()-t
 t=perf_counter();C=OccurrenceGen(lib,B,G,len(w)+1,mem,'occurrence');pc=perf_counter()-t
 ta=tc=0.;checks=0
 for i,c in enumerate(w):
  hist=w[:i];L=law(hist);cb,nb=barrier(hist,c)
  t=perf_counter();A.launch(L);za=A.weights();p=A.observe(c,cb,nb);ma=A.mass();ta+=perf_counter()-t
  t=perf_counter();C.launch(L);zc=C.weights();q=C.observe(c,cb,nb);mc=C.mass();tc+=perf_counter()-t
  assert all(overlap(a,b)for a,b in zip(za,zc)) and overlap(p,q) and all(overlap(a,b)for a,b in zip(ma,mc));checks+=259
 aa,cc=A.stats(),C.stats();oo=C.occurrence_stats()
 assert aa['S_nodes']==cc['S_nodes'] and aa['ppm_used']==cc['ppm_used'] and aa['ppm_dropped']==cc['ppm_dropped']
 assert aa['S_scan_queries']==cc['S_scan_queries']==0 and oo['route']==2 and oo['insertions']>0 and oo['expirations']>0
 A.close();C.close()
 return dict(status='PASS',exact_enclosures=n,exact_donor_queries=dc,certified_greedy=gcert,matched_bytes=len(w),K=K,matched_interval_overlaps=checks,
   legacy_prepare=pa,occurrence_prepare=pc,legacy_online=ta,occurrence_online=tc,legacy_useful=pa+ta,occurrence_useful=pc+tc,
   legacy_stats=aa,occurrence_stats=cc,occurrence_detail=oo,total_s=perf_counter()-t0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_online_generation_occurrence.so')))
