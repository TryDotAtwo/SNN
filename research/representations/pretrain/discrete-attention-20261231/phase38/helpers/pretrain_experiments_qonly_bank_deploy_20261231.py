"""Portable Q-only ordered native plan bank with proper raw STOP base.
No target-driven activation. Learned component gates are raw Q phrase predicates.
"""
from fractions import Fraction as F
from collections import defaultdict
import sys,struct
from pathlib import Path
ROOT=Path('/workspace/scratch/d8164a286e1c');sys.path.insert(0,str(ROOT))
from gsm_raw_arithmetic import LEX,OPS,apply,render
from gsm_question_route import token
from qonly_base import Base,STOP,uv,Cursor
def field(x):x=bytes(x);return uv(len(x))+x
def parse(q):
 return tuple((F(m.group().decode()),m.group())for m in LEX.finditer(q))
def copy_atoms(q):
 return tuple(dict.fromkeys(s for _,s in parse(q)))
def features(q):
 t=token(q);return frozenset((a,)for a in t)|frozenset(zip(t,t[1:]))
def fwire(f):
 if not f:return b'\0'
 assert len(f)in(1,2);return uv(len(f))+b''.join(field(x)for x in f)
def fread(r):
 n=r.u();assert n in(0,1,2)
 return tuple(r.take(r.u())for _ in range(n))
def treewire(t):
 out=bytearray();stack=[t]
 while stack:
  u=stack.pop()
  if u[0]=='L':out+=b'\0'+uv(u[1])
  else:
   _,op,a,b=u;out+=b'\1'+uv(op);stack.extend((b,a))
 return bytes(out)
def tread(r):
 z=r.take(1)[0];i=r.u()
 if z==0:return ('L',i)
 assert z==1 and i<len(OPS);return ('O',i,tread(r),tread(r))
def descriptor(p):
 if p[0]=='P':return b'\0'+treewire(p[1])
 if p[0]=='Q':return b'\1'+uv(len(p[1]))+b''.join(uv(x)for x in p[1])
 assert p[0]=='L' and p[1] and all(p[1]);return b'\2'+uv(len(p[1]))+b''.join(field(x)for x in p[1])
def pread(r):
 x=r.take(1)[0]
 if x==0:return ('P',tread(r))
 if x==1:return ('Q',tuple(r.u()for _ in range(r.u())))
 assert x==2;return ('L',tuple(r.take(r.u())for _ in range(r.u())))
def module(rows):
 b=bytearray(b'QPL1'+struct.pack('<H',256-sum(t for p,f,t in rows))+uv(len(rows)))
 assert sum(t for _,_,t in rows)<256 and all(1<=t<=255 for _,_,t in rows)
 for p,f,t in rows:b+=descriptor(p)+fwire(f)+bytes([t])
 return bytes(b)
def unpack_module(b):
 r=Cursor(b);assert r.take(4)==b'QPL1';t0=int.from_bytes(r.take(2),'little');D=[]
 for _ in range(r.u()):D.append((pread(r),fread(r),r.take(1)[0]))
 assert r.i==len(b) and t0>=1 and t0+sum(t for _,_,t in D)==256 and module(D)==b;return D
def pack(base,rows):
 m=module(rows);return b'QPB1'+struct.pack('<II',len(base),len(m))+base+m
def unpack(b):
 assert b[:4]==b'QPB1';a,m=struct.unpack_from('<II',b,4);assert len(b)==12+a+m
 return Base.unpack(b[12:12+a]),unpack_module(b[12+a:])
def execute(t,L,memo=None):
 if memo is None:memo={}
 if t in memo:return memo[t]
 if t[0]=='L':z=(L[t[1]][0],())if t[1]<len(L)else None
 else:
  _,o,a,b=t;x=execute(a,L,memo);y=execute(b,L,memo);z=None
  if x is not None and y is not None:
   v=apply(OPS[o],x[0],y[0]);s=render(v)if v is not None else None
   if s is not None:z=(v,x[1]+y[1]+(s,))
 memo[t]=z;return z
def source(p,L,Q,memo):
 if p[0]=='P':
  z=execute(p[1],L,memo);return z[1]if z is not None else None
 if p[0]=='Q':return tuple(Q[i]for i in p[1])if all(i<len(Q)for i in p[1])else None
 assert p[0]=='L';return p[1]
def setup(q,rows):
 L=parse(q);Q=tuple(dict.fromkeys(s for _,s in L));F0=features(q);memo={};M=defaultdict(F);M[('P',())]+=256-sum(t for _,_,t in rows)
 for p,f,t in rows:
  s=source(p,L,Q,memo)if not f or f in F0 else None
  M[('P',s if s is not None else())]+=t
 return dict(M)
def greedy(B,rows,q,cap):
 S=setup(q,rows);h=(q+b'\n')[-B.order:];out=bytearray();seen=set();peak=0
 # Exact projective relative state (divide by base observed-byte factor).
 for i in range(cap):
  sig=(h,tuple(sorted(S.items())));peak=max(peak,len(S))
  if sig in seen:return bytes(out),False,'certified repeated greedy state',peak
  seen.add(sig);t=B.p(h,STOP);a=F(0);stop=F(0);V=defaultdict(F)
  for k,m in S.items():
   if k[0]=='P':
    a+=m;s=k[1]
    if s:V[s[0][0]]+=m*t
    else:stop+=m*t
   else:_,s,j,r=k;V[s[j]]+=m
  K=set(V)|{B.maxbyte(h),STOP}
  def prob(x):return stop if x==STOP else a*B.p(h,x)+V.get(x,F(0))
  x=min(K,key=lambda x:(-prob(x),x))
  if x==STOP:return bytes(out),True,'STOP',peak
  b=B.p(h,x);D=defaultdict(F)
  def advance(s,j,r,p):
   if j==len(s):D[('P',r)]+=p
   else:D[('A',s,j,r)]+=p
  for k,m in S.items():
   if k[0]=='P':
    D[k]+=m;s=k[1]
    if s and s[0][0]==x:advance(s[0],1,s[1:],m*t/b)
   else:
    _,s,j,r=k
    if s[j]==x:advance(s,j+1,r,m/b)
  S=dict(D);assert S;out.append(x);h=(h+bytes([x]))[-B.order:]if B.order else b''
 return bytes(out),False,'cap',peak

def selftest():
 from qonly_plan_bank import Stream
 from qonly_stop_launch import Observer
 D=[(b'1 plus 2',b'3'),(b'0 1',b'1'),(b'0',b'0')];B=Base.fit(D,2);bw=B.pack()
 t=('O',0,('L',0),('L',1));rows=[(('P',t),(),3),(('Q',(0,)),(),4),(('L',(b'1',b'2')),(),2)]
 R,M=unpack(pack(bw,rows));assert M==rows
 for q,_ in D:
  S=setup(q,rows);seq=[k[1]for k in S];w=list(S.values())
  A=Stream(seq,w,R.row,q+b'\n');a,ok=A.greedy(20);b,yes,_,_=greedy(R,rows,q,20)
  # A may live in a repeated exact state; shorter prefix is correct failure.
  assert (a==b and ok==yes)or(not ok and not yes and a.startswith(b))
 return {'wire_and_greedy':3}
if __name__=='__main__':print(selftest())
