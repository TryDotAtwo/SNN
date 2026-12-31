"""Exact learned affine rebase on generic numeric token families.
No semantic name/position labels or fixed coefficient search bound.
"""
import re,heapq,time
from collections import defaultdict
from nominal_slice import uv
def numeric(t):
 # Last decimal run, optional preceding minus, exact canonical spelling.
 m=re.search(r'(-?[0-9]+)([^0-9]*)$',t)
 if not m:return None
 s=m.group(1);n=int(s)
 prefix=t[:m.start(1)]
 if str(n)!=s or prefix[-1:] in tuple('0123456789-'):return None
 return (prefix,m.group(2)),n
def spelling(f,n):return f[0]+str(n)+f[1]
def encstr(s):
 q=s.encode('utf8');return uv(len(q))+q
def zig(n):return 2*n if n>=0 else -2*n-1
def atomcode(a):
 if a[0]==0:return b'\0'+encstr(a[1])
 _,c,rev,ab,ak,bb,bk,M=a
 return b'\1'+uv(c)+bytes([rev|(ab<<1)|(bb<<2)])+uv(ak)+uv(bk)+uv(len(M))+b''.join(encstr(f[0])+encstr(f[1])+uv(zig(k))for f,k in M)
def gamma(n):
 b=format(n+1,'b');return '0'*(len(b)-1)+b
def strbits(s):
 b=s.encode('utf8');return gamma(len(b))+''.join(format(q,'08b')for q in b)
def bitcode(a):
 if a[0]==0:return '10'+strbits(a[1])
 _,c,rev,ab,ak,bb,bk,M=a
 return '11'+gamma(c)+str(rev)+str(ab)+str(bb)+gamma(ak)+gamma(bk)+gamma(len(M))+''.join(strbits(f[0])+strbits(f[1])+gamma(zig(k))for f,k in M)
def wire(T,encoding):
 if encoding=='bytes':return b'AA1'+b''.join(map(atomcode,T))+b'\2'
 bits=''.join(map(bitcode,T))+'0';pad=bits+'0'*(-len(bits)%8)
 return b'AAB1'+uv(len(bits))+bytes(int(pad[i:i+8],2)for i in range(0,len(pad),8))
def raw_slice(a,x):
 _,c,rev,ab,ak,bb,bk,*_=a;n=len(x)
 P=lambda b,k:max(0,n-k)if b else min(n,k)
 z=x[P(ab,ak):P(bb,bk)]
 return tuple(reversed(z))if rev else z
def shift(z,d,M):
 M=dict(M);out=[]
 for t in z:
  q=numeric(t)
  out.append(t if q is None or q[0]not in M else spelling(q[0],q[1]+M[q[0]]*d))
 return tuple(out)
def emit(a,C,origins):
 if a[0]==0:return (a[1],)
 return shift(raw_slice(a,C[a[1]]),origins[a[1]],a[7])
def execute(T,C,origins):return tuple(t for a in T for t in emit(a,C,origins))
def constraints(z,y,d):
 """All finite partial maps for a slice to match SOME target interval."""
 if not z:return ((),)
 M=set()
 for i in range(len(y)-len(z)+1):
  D={};ok=True
  for a,b in zip(z,y[i:i+len(z)]):
   x=numeric(a);q=numeric(b)
   if x is None:
    if a!=b:ok=False;break
    continue
   if q is None or x[0]!=q[0]:ok=False;break
   diff=q[1]-x[1]
   if d==0:
    if diff:ok=False;break
    continue
   if diff%d:ok=False;break
   k=diff//d;f=x[0]
   if f in D and D[f]!=k:ok=False;break
   D[f]=k
  if ok:M.add(tuple(sorted(D.items())))
 return tuple(sorted(M))
def join(A,B):
 R=set()
 for a in A:
  D=dict(a)
  for b in B:
   if any(f in D and D[f]!=k for f,k in b):continue
   R.add(tuple(sorted((D|dict(b)).items())))
 return tuple(sorted(R))
def solve(instances,deadline=None,state_cap=None,encoding='gamma'):
 code=bitcode if encoding=='gamma' else atomcode
 X=tuple((tuple(y),tuple(tuple(c)for c in C),tuple(o))for y,C,o in instances)
 assert X and all(len(C)==len(o)==len(X[0][1])for y,C,o in X)
 k=len(X[0][1]);A={};offered=0;maps_considered=0;complete=True
 for c in range(k):
  m=max(len(C[c])for y,C,o in X);ep=[(b,j)for b in range(2)for j in range(m+1)]
  for ab,ak in ep:
   for bb,bk in ep:
    for rev in (0,1):
     if deadline is not None and time.perf_counter()>=deadline:return dict(status='unresolved',offered=offered,maps_considered=maps_considered)
     a=(1,c,rev,ab,ak,bb,bk);offered+=1;zs=[raw_slice(a,C[c])for y,C,o in X]
     if not any(zs):continue
     maps=((),)
     for z,(y,C,o)in zip(zs,X):
      q=constraints(z,y,o[c])
      if not q:maps=();break
      maps=join(maps,q)
      if not maps:break
     for M in maps:
      # Zero constraints have already participated in joins; omit zero
      # coefficients from physical code. Unconstrained families use zero.
      N=tuple((f,v)for f,v in M if v);a0=a+(N,);E=tuple(shift(z,o[c],N)for z,(_,C,o)in zip(zs,X))
      maps_considered+=1;w=code(a0);old=A.get(E)
      if old is None or (len(w),w)<(len(code(old)),code(old)):A[E]=a0
 atoms=tuple(A.items());start=(0,)*len(X);goal=tuple(len(y)for y,C,o in X);D={start:0};P={start:()};H=[(0,start)]
 while H:
  d,p=heapq.heappop(H)
  if d!=D[p]:continue
  if deadline is not None and time.perf_counter()>=deadline:return dict(status='unresolved',offered=offered,maps_considered=maps_considered,states=len(D))
  if p==goal:
   T=P[p];assert all(execute(T,C,o)==y for y,C,o in X)
   return dict(status='optimal'if complete else'unresolved',template=T,bytes=len(wire(T,encoding)),payload_units=d,encoding=encoding,offered=offered,maps_considered=maps_considered,emission_classes=len(A),states=len(D))
  choices=list(atoms)
  if all(i<len(y)for i,(y,C,o) in zip(p,X)):
   q=X[0][0][p[0]]
   if all(y[i]==q for i,(y,C,o) in zip(p,X)):choices.append((((q,),)*len(X),(0,q)))
  for E,a in choices:
   if any(y[i:i+len(z)]!=z for i,z,(y,C,o) in zip(p,E,X)):continue
   q=tuple(i+len(z)for i,z in zip(p,E));assert q!=p;nd=d+len(code(a));path=P[p]+(a,)
   if q not in D and state_cap is not None and len(D)>=state_cap:complete=False;continue
   if q not in D or (nd,tuple(map(code,path)))<(D[q],tuple(map(code,P[q]))):
    D[q]=nd;P[q]=path;heapq.heappush(H,(nd,q))
 return dict(status='infeasible'if complete else'unresolved',offered=offered,maps_considered=maps_considered,states=len(D))
def selftest():
 assert numeric('a-12!')==(('a','!'),-12)
 assert numeric('z01') is None
 # Opaque two-family simultaneous rebasing, reverse+reuse.
 X=[]
 for d,C in [(3,(('p1','xyz','q4','p2'),('q7','p0'))),(5,(('p3','xyz','q9','p5'),('q15','p1'))),(-2,(('p9','xyz','q1','p8'),('q5','p4')))]:
  M=((('p',''),1),(('q',''),-2))
  y=shift(tuple(reversed(C[0])),d,M)+shift(C[1],2*d,M)+shift(C[0][:1],d,M)
  X.append((y,C,(d,2*d)))
 byte_result=solve(X,encoding='bytes');q=solve(X);assert q['status']=='optimal'and byte_result['status']=='optimal';T=q['template']
 d=7;C=(('p10','xyz','q8','p11','p2'),('q21','p6'));expected=shift(tuple(reversed(C[0])),d,M)+shift(C[1],2*d,M)+shift(C[0][:1],d,M)
 transfer=execute(T,C,(d,2*d))==expected;transfer_bytes=execute(byte_result['template'],C,(d,2*d))==expected
 # Generic finite ratio constraints vs exhaustive small coefficient control.
 import random
 rng=random.Random(7);checks=0
 for _ in range(100):
  d=rng.choice((-3,-2,-1,1,2,3));z=(f'a{rng.randrange(5)}',f'b{rng.randrange(5)}','opaque');k1,k2=rng.randrange(-3,4),rng.randrange(-3,4)
  y=('head',)+shift(z,d,((('a',''),k1),(('b',''),k2)))+('tail',)
  A=constraints(z,y,d)
  for a in range(-3,4):
   for b in range(-3,4):
    E=shift(z,d,((('a',''),a),(('b',''),b)));valid=any(y[j:j+len(E)]==E for j in range(len(y)-len(E)+1))
    assert valid==(tuple(sorted(((('a',''),a),(('b',''),b))))in A);checks+=1
 # Zero origin leaves an unconstrained map; illustrates nonidentification.
 assert constraints(('p1',),('p1',),0)==((),)
 return dict(compilation_gamma=q,compilation_bytes=byte_result,transfer=transfer,byte_transfer=transfer_bytes,exact_alignment_checks=checks,zero_origin_alias=True)
if __name__=='__main__':print(selftest())

# Portable exact reader for both physical address template encodings.
def readuv(data,i):
 n=k=0
 while i<len(data):
  b=data[i];i+=1;n|=(b&127)<<k
  if not b&128:return n,i
  k+=7
 raise ValueError('truncated varint')
def readstr(data,i):
 n,j=readuv(data,i);return data[j:j+n].decode('utf8'),j+n
def unzig(n):return n//2 if not n&1 else -(n+1)//2
def read_wire(data):
 if data[:3]==b'AA1':
  i=3;T=[]
  while i<len(data):
   t=data[i];i+=1
   if t==2:
    assert i==len(data);r=tuple(T);assert wire(r,'bytes')==data;return r,'bytes'
   if t==0:
    s,i=readstr(data,i);T.append((0,s));continue
   assert t==1;c,i=readuv(data,i);m=data[i];i+=1;assert m<8
   a,i=readuv(data,i);b,i=readuv(data,i);n,i=readuv(data,i);D=[]
   for _ in range(n):
    p,i=readstr(data,i);s,i=readstr(data,i);k,i=readuv(data,i);D.append(((p,s),unzig(k)))
   T.append((1,c,m&1,(m>>1)&1,a,(m>>2)&1,b,tuple(D)))
  raise ValueError('missing stop')
 assert data[:4]==b'AAB1';n,i=readuv(data,4);bits=''.join(format(z,'08b')for z in data[i:])[:n];p=0;T=[]
 def g():
  nonlocal p
  k=0
  while bits[p]=='0':p+=1;k+=1
  q=int(bits[p:p+k+1],2)-1;p+=k+1;return q
 def sb():
  nonlocal p
  n=g();b=bytes(int(bits[p+i:p+i+8],2)for i in range(0,8*n,8));p+=8*n;return b.decode('utf8')
 while p<len(bits):
  tag=bits[p];p+=1
  if tag=='0':
   assert p==len(bits);r=tuple(T);assert wire(r,'gamma')==data;return r,'gamma'
  t=bits[p];p+=1
  if t=='0':T.append((0,sb()));continue
  c=g();rev,ab,bb=map(int,bits[p:p+3]);p+=3;a=g();b=g();n=g();D=[]
  for _ in range(n):D.append(((sb(),sb()),unzig(g())))
  T.append((1,c,rev,ab,a,bb,b,tuple(D)))
 raise ValueError('missing stop')
