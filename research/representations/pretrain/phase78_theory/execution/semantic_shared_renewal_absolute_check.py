"""Constructed exact SIO sparse cone controls, no corpus."""
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import tempfile,subprocess,struct,json,sys,resource
from semantic_shared_renewal_io import Prepared,Unresolved
from semantic_shared_renewal_batch import BatchPrepared
from semantic_shared_renewal_absolute import AbsoluteBatch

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
 return B[n],tail

def run(lib):
 t=perf_counter();w=b'abacaba'*8+b'xy'+b'abacaba'*4;K=16;d=2;cap=12*(2+len(w)*(3*d+1));a,b=7,1
 H=[launch(w,[0,2,4,9,37,len(w)-1],[(b'a',F(1,3)),(b'ab',F(1,3)),(w[:27],F(1,3))]),
    launch(w,[1,5,6,10,39,len(w)-2],[(b'b',F(1,3)),(b'aaaa',F(2,3))]),
    {3:{},11:{},51:{}}]
 C=[(0,127,1,0),(0,1,1,1),(0,0,1,2),(1,1,3,0),(1,1,0,0),(2,1,1,-1)]
 with tempfile.TemporaryDirectory()as tmp:
  p=Path(tmp)/'raw';p.write_bytes(w)
  P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d),str(cap)],text=True).splitlines()]
 base=sum(score(w,P,K,a,b,{},F(0)));p0=perf_counter()
 D=BatchPrepared(lib,w,d,cap,K,a,b,1<<25,30);p1=perf_counter();A=AbsoluteBatch(D,lib)
 want=[score(w,P,K,a,b,H[h],F(gb,ga+gb))for h,ga,gb,fee in C]
 def verify(Q):
  for z,(complete,tail),(_,ga,gb,fee)in zip(Q,want,C):
   enclosed(complete,z['complete']);enclosed(tail,z['censor']);enclosed(complete+tail,z['raw'])
   enclosed((complete+tail)/base/F(2)**(8*fee),z['relative_paid'])
 heads=[wire(h)for h in H];r={}
 q,s=D.batch(heads,C,1<<23,30);verify(q);r['existing_auto']=s
 checks=len(C)
 for route in ('direct_runs','range','auto'):
  q,s=A.batch(heads,C,1<<23,30,route);verify(q);r[route]=s;checks+=len(C)
 assert r['range']['range_runs']>0 and r['range']['actual_pushes']>0
 assert r['direct_runs']['runs']<r['direct_runs']['copy_records']
 try:A.batch(heads,C,1,30);raise AssertionError("memory cap")
 except Unresolved:pass
 D.close()
 return dict(status="PASS",exact_candidate_routes=checks,N=len(w),K=K,base_prepare_seconds=p1-p0,stats=r,total_s=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':print(json.dumps(run(sys.argv[1]if len(sys.argv)>1 else './libsemantic_shared_renewal_absolute.so')))
