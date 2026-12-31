"""Independent exact controls comparing unknown-family law against normalized extrema and frozen syntax emulator."""
import random,itertools,json
from fractions import Fraction as F
from tz_offers import Sources
from tape_test import role,wire
from missing_law import MissingLaw,envelope,nofetch_factor
def check():
 n=0
 for m in range(2,5):
  for freq in itertools.product(range(1,4),repeat=m):
   for mask in range(1<<m):
    for j in (0,1,100,255):
     u,D,r=envelope(freq,j,mask);T=sum(freq);laws=[[F(f,T) for f in freq]]
     for c in range(m):
      if mask>>c&1:laws.append([F((256-j)*f+(j*T if y==c else 0),256*T) for y,f in enumerate(freq)])
     env=[max(p[y] for p in laws) for y in range(m)]
     assert sum(env)==r and [x/r for x in env]==[F(v,D) for v in u];n+=1
 rng=random.Random(9);Q=0;true=0;tight=0;maxR=0;both=0
 for mode in (1,2):
  for d in (1,2):
   opts=[(k,m) for k in (0,1) for m in (None,b'\0',b'\1',b'\2',b'\3',b'\0\0',b'\2\2')]
   for t in range(16):
    a=rng.choice(opts);w=wire({0,1},d,{r:9 for r in opts},a,{r:187 for r in opts},mode)
    s=Sources(w);raw=bytearray();g=MissingLaw(w,raw);whole=F(1);cap=None
    pieces=[rng.choice(([b'\2',b'\3',b'\2\2',b'\3\3\2',b'\2\3\2'],[b'\0',b'\1',b'\0\0',b'\1\1\0',b'\0\1\0'])[(i+t)%2]) for i in range(96)]
    for y in b''.join(pieces):
     first=(s.kind is None or int(y in s.S)!=s.kind);c,rate=s.offers()[1];j,S,r=g.ambiguity()
     freq=tuple(rng.randint(1,7) for _ in range(4));T=sum(freq)
     # Fix T for continuing-bound proof; these fixtures intentionally vary T, so use IID uniform for run cap below.
     if c is not None:assert j==round(256*rate) and S>>c&1 and r>0;true+=1
     u,D,z=envelope(freq,j,S);pp=F(freq[y],T) if c is None else F((256-j)*freq[y]+(j*T if y==c else 0),256*T)
     assert pp/F(u[y],D)<=z
     b=(1,1,1,1);v,V,_=envelope(b,j,S);p=F(1,4) if c is None else F((256-j)+(4*j if y==c else 0),1024)
     whole*=p/F(v[y],V)
     if first:
      if cap is not None:assert whole<=cap;both+=1
      whole=F(1);cap=None
     raw.append(y);s.observe(y);g.observe(y)
     if first:
      jj,MM,rr=g.ambiguity();cap=nofetch_factor(b,jj,MM,rr)
     Q+=1;maxR=max(maxR,r);tight+=z==1
    if cap is not None:assert whole<=cap
 return dict(enumerated_families=n,causal_raw_prefixes=Q,true_nonempty_donors=true,actual_exact_silences=tight,checked_complete_run_bounds=both,max_remaining=maxR)
if __name__=='__main__':print(check())
