from fractions import Fraction as F
import base64,hashlib,struct,json,time
P=2147483647
def rankmod(A,p=P):
 a=[list(map(lambda x:x%p,r)) for r in A];n=len(a);m=len(a[0]);i=0;cols=[];s=1;det=1
 for j in range(m):
  h=next((h for h in range(i,n) if a[h][j]),None)
  if h is None:continue
  if h!=i:a[i],a[h]=a[h],a[i];s=-s
  v=a[i][j];det=det*v%p;inv=pow(v,-1,p);a[i]=[x*inv%p for x in a[i]]
  for h in range(i+1,n):
   v=a[h][j]
   if v:a[h]=[(x-v*y)%p for x,y in zip(a[h],a[i])]
  cols.append(j);i+=1
  if i==n:break
 return i,cols,det*s%p
def rankq(A):
 a=[list(map(F,r)) for r in A];n=len(a);m=len(a[0]);i=0;cols=[]
 for j in range(m):
  h=next((h for h in range(i,n) if a[h][j]),None)
  if h is None:continue
  a[i],a[h]=a[h],a[i];v=a[i][j];a[i]=[x/v for x in a[i]]
  for h in range(i+1,n):
   v=a[h][j]
   if v:a[h]=[x-v*y for x,y in zip(a[h],a[i])]
  cols.append(j);i+=1
  if i==n:break
 return i,cols
def emit(cp):
 tag=cp[:4];a=struct.unpack_from('<H',cp,4)[0];S,C=struct.unpack_from('<HH',cp,6+a);K=a+(a<256);pos=10+a;E=[]
 if tag==b'SLM1':
  z=cp[pos:pos+(S*K+1)//2];q=[v for x in z for v in (x&15,x>>4)][:S*K]
  E=[[1<<v for v in q[i*K:(i+1)*K]] for i in range(S)]
 elif tag==b'SLSP':
  body=cp[pos:];bits=int.from_bytes(body,'little');p=0
  def read(n):
   nonlocal p
   z=(bits>>p)&((1<<n)-1);p+=n;return z
  for i in range(S):
   q=[0]*K;cnt=read(K.bit_length());last=-1;assert cnt<=K
   for _ in range(cnt):
    j=read((K-1).bit_length());z=read(4);assert last<j<K and 0<z<=15;q[j]=z;last=j
   E.append([1<<v for v in q])
 else:raise ValueError
 return dict(tag=tag.decode(),states=S,categories=K,operators=C),E
def one(item):
 cp=base64.b64decode(item['base64']);assert len(cp)==item['bytes'] and hashlib.sha256(cp).hexdigest()==item['sha256']
 M,A=emit(cp);t=time.perf_counter();r,c,d=rankmod(A)
 out=M|dict(sha=item['sha256'],wire=len(cp),prime=P,rank_mod=r,pivot_columns=c,det_mod=d if r==len(A) else None,mod_sec=time.perf_counter()-t)
 if r<len(A):
  t=time.perf_counter();q,c=rankq(A);out.update(exact_rank=q,exact_pivots=c,exact_sec=time.perf_counter()-t)
 else:out['exact_rank']=r
 return out

from heapq import heappush,heappop
class SpanMod:
 def __init__(self,p):self.p=p;self.basis=[];self.words=[];self.pivots=[]
 def add(self,w,v):
  p=self.p;a=list(v)
  for i,r in self.basis:
   s=a[i]
   if s:a=[(x-s*y)%p for x,y in zip(a,r)]
  i=next((i for i,x in enumerate(a)if x),None)
  if i is None:return False
  c=a[i];a=[x*pow(c,-1,p)%p for x in a]
  self.basis.append((i,tuple(a)));self.words.append(w);self.pivots.append(c)
  return True

def sparse_rows(cp):
 assert cp[:4]==b'SLSP'
 a=struct.unpack_from('<H',cp,4)[0];S,C=struct.unpack_from('<HH',cp,6+a);K=a+(a<256);body=cp[10+a:];bits=int.from_bytes(body,'little');offset=0
 def read(n):
  nonlocal offset
  z=(bits>>offset)&((1<<n)-1);offset+=n;return z
 def row(k):
  cnt=read(k.bit_length());last=-1;r=[];assert cnt<=k
  for _ in range(cnt):
   j=read((k-1).bit_length());z=read(4);assert last<j<k and 0<z<=15;r.append((j,(1<<z)-1));last=j
  d=k+sum(x for j,x in r);return d,tuple(r)
 E=[row(K)for i in range(S)];G=[row(C)for y in range(K)];T=[[row(S)for i in range(S)]for o in range(C)];pi=row(S)
 assert (offset+7)//8==len(body) and bits>>offset==0
 return S,C,K,E,G,T,pi

def sparse_extend(item,p=P):
 cp=base64.b64decode(item['base64']);assert hashlib.sha256(cp).hexdigest()==item['sha256'];S,C,K,E,G,T,pi=sparse_rows(cp)
 # Rational rows denominators strictly positive modulo p. The source
 # actual T_y(s,s') = E_s(y) * sum_o G_y(o) T_o(s,s').
 def normalize(R):
  d,r=R;assert d%p;return pow(d,-1,p),r
 Es=[]
 for d,r in E:
  iv=pow(d,-1,p);v=[iv]*K
  for j,z in r:v[j]=(iv*(1+z))%p
  Es.append(v)
 G=[normalize(r)for r in G];T=[[normalize(r)for r in R]for R in T]
 def stage(v):
  A=sum(v)%p
  F=[tuple((iv*(A+sum(z*v[j]for j,z in r)))%p for iv,r in R)for R in T]
  all_=tuple(sum(F[o][i]for o in range(C))%p for i in range(S))
  return F,all_
 def output(y,pre):
  F,all_=pre;iv,r=G[y]
  return tuple((Es[i][y]*iv*(all_[i]+sum(z*F[o][i]for o,z in r)))%p for i in range(S))
 st=time.perf_counter();B=SpanMod(p);heap=[(0,(),(1,)*S)];seen=0;bylen={}
 # Skip expansion except after accepting a basis column, and stop full rank.
 # Heap stores actual candidate columns; memory cost tracked.
 pending_peak=1
 while heap and len(B.words)<S:
  _,w,v=heappop(heap);seen+=1
  if not B.add(w,v):continue
  bylen[len(w)]=bylen.get(len(w),0)+1
  if len(B.words)==S:break
  z=stage(v)
  for y in range(K):heappush(heap,(len(w)+1,(y,)+w,output(y,z)))
  pending_peak=max(pending_peak,len(heap))
 return dict(states=S,operators=C,categories=K,prime=p,mod_rank=len(B.words),full_rational_rank_certified=len(B.words)==S,accepted_by_word_length=bylen,
  accepted_words=B.words,pivot_values=B.pivots,columns_checked=seen,pending_peak=pending_peak,seconds=time.perf_counter()-st)

from collections import defaultdict
def duplicate_screen(item):
 cp=base64.b64decode(item['base64']);S,C,K,E,G,T,pi=sparse_rows(cp)
 def canon(r,k):
  d,V=r;u=[1]*k
  for j,z in V:u[j]+=z
  import math
  g=math.gcd(*u)
  return tuple(x//g for x in u)
 H=defaultdict(list)
 for i in range(S):
  z=(canon(E[i],K),tuple(canon(T[o][i],S)for o in range(C)))
  H[z].append(i)
 return dict(unique_exact_literal_rows=len(H),duplicate_groups=[v for v in H.values()if len(v)>1])

if __name__=='__main__':
 import sys
 for path,name in zip(sys.argv[1::2],sys.argv[2::2]):
  z=json.load(open(path));z=z['items'] if isinstance(z,dict) else z
  item=next(x for x in z if x['name']==name)
  data=one(item)
  if data['tag']=='SLSP' and data['exact_rank']<data['states']:
   data['extension']=sparse_extend(item)
   data['duplicate_upper']=duplicate_screen(item)
  print(json.dumps(data))
