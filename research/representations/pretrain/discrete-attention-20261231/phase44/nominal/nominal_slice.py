"""Native nominal names + exact slice operator induction over raw strings."""
from collections import defaultdict,Counter
from dataclasses import dataclass
import heapq,time
from shared_symbol_template import uv

def mobile_candidates(pairs):
 """Data-derived support condition. This proposes a representation, not proof of equivariance."""
 observed=set();bad=set()
 for x,y in pairs:
  X=set(x);Y=set(y);observed.update(Y&X);bad.update(Y-X)
 return frozenset(observed-bad)
class Orbit:
 def __init__(self,base,mobile):
  self.base=base;self.mobile=frozenset(mobile);assert all(0<=t<base for t in mobile)
 def input(self,x,local=False):
  tab={};names=[];z=[]
  for t in x:
   move=t>=self.base if local else t in self.mobile
   if move:
    if t not in tab:tab[t]=self.base+len(names);names.append(t)
    z.append(tab[t])
   else:z.append(t)
  return tuple(z),tuple(names),tab
 def output(self,y,tab,local=False):
  z=[]
  for t in y:
   move=t>=self.base if local else t in self.mobile
   if move and t not in tab:raise ValueError('unbound mobile name')
   z.append(tab[t]if move else t)
  return tuple(z)
 def expand(self,y,names):
  return tuple(names[t-self.base] if t>=self.base else t for t in y)
 def pair(self,x,y,local=False):
  X,N,T=self.input(x,local);return X,self.output(y,T,local)
 def dictionary(self,pairs):
  D={}
  for x,y in pairs:
   a,b=self.pair(x,y)
   if a in D and D[a]!=b:return None
   D[a]=b
  return D
 def lookup(self,x,D,local=False,copy=False):
  a,N,T=self.input(x,local)
  if a in D:return self.expand(D[a],N)
  if copy and a and all(t>=self.base for t in a):return tuple(x)
  return None
 def descriptor(self):
  n=(self.base+7)//8;m=bytearray(n)
  for t in self.mobile:m[t//8]|=1<<(t%8)
  bits=b'\0'+bytes(m);seq=b'\1'+uv(len(self.mobile))+b''.join(uv(t)for t in sorted(self.mobile))
  return min((bits,seq),key=lambda z:(len(z),z))
def seq(x):return uv(len(x))+b''.join(uv(t)for t in x)
def dicwire(v,D,orbit=None,copy=False):
 code=b'NOD1'+uv(len(v))+b''.join(uv(len(t.encode()))+t.encode()for t in v)
 code+=bytes([int(orbit is not None),int(copy)])
 if orbit is not None:code+=orbit.descriptor()
 code+=uv(len(D))+b''.join(seq(x)+seq(y)for x,y in sorted(D.items()))
 return code
# Slice atom: (1, child, orientation, start_base, start_offset, end_base, end_offset).
# Endpoint base0=start+k, base1=end-k (k>=0). Empty when left>right.
def atomcode(a):
 if a[0]==0:return b'\0'+uv(a[1])
 k,c,rev,ab,ak,bb,bk=a
 assert k==1 and rev in (0,1) and ab in (0,1) and bb in (0,1)
 return b'\1'+uv(c)+bytes([rev|(ab<<1)|(bb<<2)])+uv(ak)+uv(bk)
def gamma(n):
 assert n>=0;b=format(n+1,'b');return '0'*(len(b)-1)+b
def bitcode(a):
 if a[0]==0:return '10'+gamma(a[1])
 k,c,rev,ab,ak,bb,bk=a
 return '11'+gamma(c)+str(rev)+str(ab)+str(bb)+gamma(ak)+gamma(bk)
def template_wire(T,encoding):
 if encoding=='bytes':return b'SL1'+b''.join(map(atomcode,T))+b'\2'
 assert encoding=='gamma'
 bits=''.join(map(bitcode,T))+'0';padded=bits+'0'*(-len(bits)%8)
 return b'SLB1'+uv(len(bits))+bytes(int(padded[i:i+8],2)for i in range(0,len(padded),8))
def readuv(data,i):
 n=k=0
 while True:
  if i>=len(data):raise ValueError('truncated varint')
  b=data[i];i+=1;n|=(b&127)<<k
  if not b&128:return n,i
  k+=7
def template_read(data):
 if data[:3]==b'SL1':
  i=3;T=[]
  while i<len(data):
   k=data[i];i+=1
   if k==2:
    assert i==len(data);t=tuple(T);assert template_wire(t,'bytes')==data;return t,'bytes'
   assert k in (0,1);c,i=readuv(data,i)
   if k==0:T.append((0,c));continue
   m=data[i];i+=1;assert m<8
   a,i=readuv(data,i);b,i=readuv(data,i)
   T.append((1,c,m&1,(m>>1)&1,a,(m>>2)&1,b))
  raise ValueError('missing stop')
 assert data[:4]==b'SLB1';n,i=readuv(data,4);bits=''.join(format(b,'08b')for b in data[i:])[:n]
 p=0;T=[]
 def g():
  nonlocal p
  k=0
  while bits[p]=='0':p+=1;k+=1
  v=int(bits[p:p+k+1],2)-1;p+=k+1;return v
 while p<len(bits):
  tag=bits[p];p+=1
  if tag=='0':
   assert p==len(bits);t=tuple(T);assert template_wire(t,'gamma')==data;return t,'gamma'
  k=bits[p];p+=1;c=g()
  if k=='0':T.append((0,c));continue
  rev,ab,bb=map(int,bits[p:p+3]);p+=3;a=g();b=g();T.append((1,c,rev,ab,a,bb,b))
 raise ValueError('missing stop')
def emit(a,C):
 if a[0]==0:return (a[1],)
 k,c,rev,ab,ak,bb,bk=a;X=C[c];n=len(X)
 P=lambda b,k:max(0,n-k) if b else min(n,k)
 l,r=P(ab,ak),P(bb,bk);s=X[l:r]
 return tuple(reversed(s)) if rev else s
def execute(T,C):return tuple(t for a in T for t in emit(a,C))
def inside(x,y):
 if not x:return True
 return any(y[i:i+len(x)]==x for i in range(len(y)-len(x)+1))
class StopResource(Exception):pass
def shortest_slices(instances,deadline=None,atom_cap=None,state_cap=None,wire_cap=None,encoding="bytes"):
 """Shortest actual finite template over observed representative atom menu.
 Every endpoint outside observed length M clamps identically on these rows.
 Retains minimum encoded representative for equal emitted vector only.
 """
 X=tuple((tuple(y),tuple(tuple(c)for c in C))for y,C in instances);assert X
 k=len(X[0][1]);assert all(len(c)==k for y,c in X)
 goals=tuple(len(y)for y,c in X);st=(0,)*len(X)
 code=atomcode if encoding=='bytes' else bitcode
 def wire_size(d):return 4+d if encoding=='bytes' else 4+len(uv(d+1))+(d+8)//8
 if wire_cap is not None and wire_size(0)>wire_cap:return dict(status='infeasible',template=None,bytes=None)
 A={};offered=elided=0;global_complete=True
 def guard(n,lim):
  if deadline is not None and time.perf_counter()>=deadline or lim is not None and n>=lim:raise StopResource()
 try:
  for c in range(k):
   M=max(len(C[c])for y,C in X)
   endpoints=tuple((b,j)for b in range(2)for j in range(M+1))
   for ab,ak in endpoints:
    for bb,bk in endpoints:
     for rev in (0,1):
      guard(offered,atom_cap);offered+=1;a=(1,c,rev,ab,ak,bb,bk)
      E=[];valid=True
      for y,C in X:
       z=emit(a,C)
       if not inside(z,y):valid=False;break
       E.append(z)
      if not valid or not any(E):elided+=1;continue
      E=tuple(E)
      w=code(a);old=A.get(E)
      if old is None or (len(w),w)<(len(code(old)),code(old)):A[E]=a
 except StopResource:global_complete=False
 # Even incomplete atom generation may yield a verified incumbent, never an optimality claim.
 atoms=tuple(A.items());D={st:0};P={st:()};H=[(0,st)];complete=False
 while H:
  d,p=heapq.heappop(H)
  if d!=D[p]:continue
  if deadline is not None and time.perf_counter()>=deadline:global_complete=False;break
  if p==goals:complete=True;break
  options=list(atoms)
  if all(j<len(y)for j,(y,C)in zip(p,X)):
   a=X[0][0][p[0]]
   if all(y[j]==a for j,(y,C)in zip(p,X)):options.append((((a,),)*len(X),(0,a)))
  for E,a in options:
   q=tuple(j+len(z)for j,z in zip(p,E));assert q!=p
   if any(y[j:j+len(z)]!=z for j,z,(y,C)in zip(p,E,X)):continue
   nd=d+len(code(a))
   if wire_cap is not None and wire_size(nd)>wire_cap:continue
   if q not in D and state_cap is not None and len(D)>=state_cap:
    global_complete=False;continue
   T=P[p]+(a,);cost=(nd,tuple(map(code,T)))
   if q not in D or cost<(D[q],tuple(map(code,P[q]))):
    D[q]=nd;P[q]=T;heapq.heappush(H,(nd,q))
 T=P.get(goals);assert T is None or all(execute(T,C)==y for y,C in X)
 status='optimal' if complete and global_complete else 'infeasible' if not H and global_complete and T is None else 'unresolved'
 if T is not None:assert len(template_wire(T,encoding))==wire_size(D[goals])
 return dict(status=status,template=T,bytes=None if T is None else len(template_wire(T,encoding)),payload_units=None if T is None else D[goals],encoding=encoding,offered=offered,excluded_or_zero_progress=elided,observed_emission_classes=len(A),states=len(D),scope='observed endpoint-equivalence representatives, not global equivalence')
def selftest():
 # Arbitrary renaming, equality orbit and nested local rebasing.
 raw=[((0,3,4,3),(4,3,3)),((0,5,6,5),(6,5,5))]
 M=mobile_candidates(raw);assert M=={3,4,5,6};O=Orbit(7,M);D=O.dictionary(raw);assert len(D)==1
 assert O.lookup((0,6,3,6),D)==(3,6,6)
 # Parent-scoped child order is not global name ID order.
 x=(0,7,8,7,9);child=x[2:];a,N,T=O.input(child,True);assert a==(7,8,9) and N==(8,7,9)
 assert O.expand((9,7,8),N)==(9,8,7)
 # Independent opaque child strings: reverse first, interior second, repeat first endpoint.
 ex=[(((4,3,2,1,7,8,1),((1,2,3,4),(6,7,8,9)))),(((12,11,10,15,16,17,10),((10,11,12),(14,15,16,17,18))))]
 r=shortest_slices(ex)
 assert r['status']=='optimal' and all(execute(r['template'],C)==y for y,C in ex)
 # Transfer is just a constructed mechanism; many training-equivalent templates may differ.
 fresh=((21,22,23,24,25),(30,31,32,33,34,35))
 expected=(25,24,23,22,21,31,32,33,34,21)
 result_bytes=execute(r['template'],fresh)==expected
 q=shortest_slices(ex,encoding='gamma');assert q['status']=='optimal'
 for z in [r,q]:assert template_read(template_wire(z['template'],z['encoding']))==(z['template'],z['encoding'])
 result_gamma=execute(q['template'],fresh)==expected
 # Cap status never false infeasible.
 assert shortest_slices(ex,atom_cap=1)['status']=='unresolved'
 return dict(mobile=sorted(M),raw_pairs=len(raw),orbits=len(D),slice_bytes=r,slice_gamma=q,constructed_transfer_bytes=result_bytes,constructed_transfer_gamma=result_gamma)
if __name__=='__main__':print(selftest())
