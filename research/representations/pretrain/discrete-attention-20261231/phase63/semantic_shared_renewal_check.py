"""Constructed exact shared renewal NSL1 control; no FIT/test access."""
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
import tempfile,subprocess,struct,json,sys

def ep(x,up):
 x=F(x)
 if not x:return (0,0)
 n,d=x.numerator,x.denominator;e=n.bit_length()-d.bit_length()
 if (n<d<<e if e>=0 else n<<(-e)<d):e-=1
 s=63-e;a,b=(n<<s,d)if s>=0 else(n,d<<(-s));m,r=divmod(a,b)
 if up and r:m+=1
 if m>>64:m>>=1;s-=1
 return m,-s
def value(z):
 m,e=z;return F(m)*F(2)**e
def enclosed(x,z):
 assert value(z[0])<=x<=value(z[1]),(x,z)
def launch(w,law):
 A={}
 for i in range(len(w)):
  if i and w[i-1]!=97:continue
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
def copyevents(w,K,i):
 if not i:return []
 S=[w[p:p+l]for p in range(i)for l in range(1,min(K,i-p)+1)]
 D=defaultdict(F)
 for s in S:
  l=min(len(s),len(w)-i)
  if s[:l]==w[i:i+l]:D[l,len(s)>l]+=F(1,len(S))
 return list(D.items())
def score(w,P,K,a,b,A,g):
 n=len(w);B=[F(1)]+[F(0)]*n;tail=F(0)
 for i in range(n):
  q=g if i in A else F(0);v=B[i]
  B[i+1]+=v*(1-q)*(F(a,a+b)if i else F(1))
  E=[(x,(1-q)*F(b,a+b)*p)for x,p in copyevents(w,K,i)]
  E+=list((x,q*p)for x,p in A.get(i,{}).items())
  for (l,c),p in E:
   z=v*p
   for j in range(i,i+l):z/=P[j]
   if c:tail+=z
   else:B[i+l]+=z
 return B[n]+tail
def oracle(w,P,K,a,b,A):
 n=len(w);D=[F(0)]*n+[F(1)]
 for i in range(n-1,-1,-1):
  def event(l,c):
   z=F(1)if c else D[i+l]
   for j in range(i,i+l):z/=P[j]
   return z
  old=D[i+1]*(F(a,a+b)if i else 1)+sum(F(b,a+b)*p*event(*x)for x,p in copyevents(w,K,i))
  D[i]=max(old,max((event(*x)for x in A[i]),default=F(0)))if i in A else old
 return D[0]
N=0
with tempfile.TemporaryDirectory()as t:
 t=Path(t)
 for ix,w in enumerate((b'abbaaab',b'aaaaaa',b'abcabcab',b'ba')):
  R=t/'raw';R.write_bytes(w);K=min(4,len(w));d=ix%3;cap=12*(2+len(w)*(3*d+1))
  laws=(((b'a',F(1,4)),(b'ab',F(1,4)),(b'aaaa',F(1,2))),((b'b',F(1,3)),(b'abc',F(2,3))))
  H=[launch(w,q)for q in laws];S=defaultdict(dict)
  for A in H:
   for i,D in A.items():S[i].update(D)
  P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(R),str(d),str(cap)],text=True).splitlines()]
  base=score(w,P,K,7,1,{},F(0));upper=oracle(w,P,K,7,1,S)
  paths=[]
  for j,A in enumerate(H):
   q=t/f'h{j}.nsl';q.write_bytes(wire(A));paths.extend([str(q),'0'])
  nz=sum(sum(not c for l,c in dict(copyevents(w,K,i)))for i in range(len(w)))
  levels=(K-1).bit_length()+1;mem=len(w)*4*(levels+7)+(len(w)+1)*8+len(w)*8+nz*4
  # Actual compact-route and dense-route control from declared payload.
  for m in ((1<<20)if ix%2==0 else mem,):
   B=['./semantic_shared_renewal',str(R),str(d),str(cap),str(K),'7','1','30',str(m),'0',*paths,'--gates','127:1','1:1','0:1']
   A=[json.loads(s)for s in subprocess.check_output(B,text=True).splitlines()]
   assert A[-1]['status']=='complete'
   for z in A:
    if z['kind']=='baseline':enclosed(base,z['ratio']);N+=1
    elif z['kind']=='arbitrary_gate_oracle':assert upper/base<=value(z['relative_paid_upper']);N+=1
    elif z['kind']=='candidate':
     g=F(z['b'],z['a']+z['b']);v=score(w,P,K,7,1,H[z['head']],g)/base
     enclosed(v,z['relative_paid']);N+=1
  # Active sites even no semantic match: arbitrary gate can switch OFF,
  # oracle equals old law; positive mandatory fee must exclude.
  q=t/'empty.nsl';q.write_bytes(wire({i:{}for i in H[0]}))
  B=['./semantic_shared_renewal',str(R),str(d),str(cap),str(K),'7','1','30',str(1<<20),'1',str(q),'1','--gates','1:1']
  A=[json.loads(s)for s in subprocess.check_output(B,text=True).splitlines()]
  assert A[-1]['oracle_excluded']==1 and A[-1]['completed_candidates']==0;N+=1
print(json.dumps(dict(status='PASS',scope='constructed exact PPM/COPY/shared semantic complete+censor multihead and oracle',exact_checks=N)))

