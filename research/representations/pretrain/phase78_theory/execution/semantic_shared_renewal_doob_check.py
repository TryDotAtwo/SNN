"""Constructed exact SIO sparse cone controls, no corpus."""
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import tempfile,subprocess,struct,json,sys,resource
from semantic_shared_renewal_io import Prepared,Unresolved
from semantic_shared_renewal_doob import DoobPrepared,decision,ONE

def ep(x,up):
 x=F(x)
 if not x:return (0,0)
 n,d=x.numerator,x.denominator;e=n.bit_length()-d.bit_length()
 if (n<d<<e if e>=0 else n<<(-e)<d):e-=1
 s=63-e;a,b=(n<<s,d)if s>=0 else(n,d<<(-s));m,r=divmod(a,b)
 if up and r:m+=1
 if m>>64:m>>=1;s-=1
 return m,-s
def val(z):
 m,e=z;return F(m)*F(2)**e
def enclosed(x,z):assert val(z[0])<=x<=val(z[1]),(x,z)
def launch(w,sites,law):
 A={}
 for i in sites:
  D=defaultdict(F)
  for s,p in law:
   k=min(len(s),len(w)-i)
   if s[:k]==w[i:i+k]:D[k,len(s)>k]+=p
  A[i]=dict(D)
 return A
def wire(A):
 z=bytearray(b'NSL1'+struct.pack('<Q',len(A)))
 for i,T in sorted(A.items()):
  z+=struct.pack('<QI',i,len(T))
  for (l,c),p in sorted(T.items()):z+=struct.pack('<IBQqQq',l,int(c),*ep(p,False),*ep(p,True))
 return bytes(z)
def score(w,P,K,a,b,A,g):
 n=len(w);B=[F(1)]+[F(0)]*n;tail=F(0)
 for i in range(n):
  q=g if i in A else F(0);v=B[i]
  B[i+1]+=v*(1-q)*(F(a,a+b)if i else F(1))
  D=defaultdict(F)
  S=[w[p:p+l]for p in range(i)for l in range(1,min(K,i-p)+1)]
  for s in S:
   l=min(len(s),n-i)
   if s[:l]==w[i:i+l]:D[l,len(s)>l]+=F(1,len(S))
  E=[(x,(1-q)*F(b,a+b)*p)for x,p in D.items()]
  E+=list((x,q*p)for x,p in A.get(i,{}).items())
  for (l,c),p in E:
   z=v*p
   for j in range(i,i+l):z/=P[j]
   if c:tail+=z
   else:B[i+l]+=z
 return B[n]+tail

def run(lib):
 t=perf_counter();w=b'abbaaababcabcabaaaa';K=4;d=2;cap=12*(2+len(w)*(3*d+1));a,b=7,1
 ref=launch(w,[0,2,4,9,len(w)-1],[(b'a',F(1,3)),(b'ab',F(1,3)),(w[:10],F(1,3))])
 # Identical outward NSL endpoints do NOT imply equal underlying law.
 # Tiny exact change stays strictly inside the same 63-bit bin; virtual
 # lower/upper model normalization must still enclose both exact laws.
 close={i:dict(T)for i,T in ref.items()}
 key=(1,False);assert key in close[4];close[4][key]+=F(1,1<<110)
 # At 4 only 'a' matches; residual comes from nonmatching word with
 # compensating mass. The emitted raw event table remains valid.
 assert wire(close)==wire(ref) and close!=ref
 x={i:dict(T)for i,T in ref.items()};del x[2];x[4]={};x[1]=launch(w,[1],[(b'b',F(1,4)),(b'baaababc',F(3,4))])[1]
 y=launch(w,[1,5,6,10,len(w)-2],[(b'b',F(1,3)),(b'aaaa',F(2,3))])
 cases=[(ref,5,3,0),(close,5,3,0),(x,5,3,1),(y,1,7,0),
        ({3:{},11:{}},1,1,0),(ref,0,1,-2),(ref,1,0,0)]
 with tempfile.TemporaryDirectory()as tmp:
  p=Path(tmp)/'raw';p.write_bytes(w)
  P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d),str(cap)],text=True).splitlines()]
 base=score(w,P,K,a,b,{},F(0));D=Prepared(lib,w,d,cap,K,a,b,1<<22,30)
 Q=DoobPrepared(lib,D,wire(ref),5,3,1<<22,30)
 enclosed(score(w,P,K,a,b,ref,F(3,8)),Q.plan['raw'])
 checks=0;stats=[]
 for A,ga,gb,fee in cases:
  want=score(w,P,K,a,b,A,F(gb,ga+gb));paid=want/base/F(2)**(8*fee)
  c=[]
  for mode in (0,1):
   z=Q.score(wire(A),ga,gb,fee,1<<22,30,mode)
   enclosed(want,z['raw']);enclosed(paid,z['relative_paid']);c.append(z);checks+=1
  s=Q.screen(wire(A),ga,gb,fee,1<<22,30,fallback=True)
  enclosed(want,s['raw']);enclosed(paid,s['relative_paid'])
  if s['decision']=="strict_improvement":assert paid>1
  if s['decision']=="non_improving":assert paid<=1
  stats.append(dict(mode0=c[0],mode1=c[1],decision=s['decision'],stages=len(s['stages'])))
 assert stats[0]['mode0']['changed']==stats[1]['mode0']['changed']==0
 assert stats[2]['mode0']['changed']>0
 try:Q.score(wire(ref),5,3,0,Q.named,30);raise AssertionError("named cap")
 except Unresolved:pass
 Q.close()
 try:DoobPrepared(lib,D,wire(ref),0,1,1<<22,30);raise AssertionError("positive reserve")
 except ValueError:pass
 D.close()
 return dict(status="PASS",exact_sparse_routes=checks,reference=Q.plan,candidates=stats,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_shared_renewal_doob.so')))
