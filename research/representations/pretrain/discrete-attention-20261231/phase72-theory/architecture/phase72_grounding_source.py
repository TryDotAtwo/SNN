"""Proper lexical operation question source over raw frames.
Learned opaque numeral spelling grammar + typed gap word renewal.
All block boundaries summed; semantic parser is separate input-only
provider. No known operation words or gold segmentation."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import prod
from time import perf_counter
from phase72_common import Meter,Refused,put,get,field,readfield
from phase72_common import norm,row_wire,row_read,ticket_fit,row_terms,ExactCompare
from phase72_renewal import LexicalBank,GateBank,GateTag,Factor,Plan,Birth,build_arcs,Chart,context_plan

def fit_row(t,N,cmp,meter,deadline,positive=False):
 N=tuple(N);q=ticket_fit(N,sum(t),cmp,positive,None,meter,deadline)
 return q if q is not None and cmp(row_terms(q,N),0,row_terms(t,N),0)>0 else t

class NumSource:
 """Proper learned raw numeral spelling law, NOT numeric semantics.
 Any opaque digit alphabet, optional learned sign and point.
 One or more integer digits, optional nonempty fractional digits."""
 def __init__(self,D,sign,point,digits,sign_row=(1,1),end_int=(1,1),point_row=(1,1),end_frac=(1,1)):
  self.D=tuple(D);self.sign=sign;self.point=point;self.digits=tuple(digits);self.rows={'digit':self.digits,'sign':tuple(sign_row)if sign is not None else(1,0),'int':tuple(end_int),'point':tuple(point_row)if point is not None else(1,0),'frac':tuple(end_frac)if point is not None else(0,1)}
  if not self.D or self.D!=tuple(sorted(set(self.D)))or any(not 0<=x<256 for x in self.D)or sign in self.D or point in self.D or(sign is not None and sign==point)or any(x is not None and not 0<=x<256 for x in(sign,point)):raise ValueError('raw numeral alphabet')
  if len(self.digits)!=len(self.D)or any(len(r)!=2 for k,r in self.rows.items()if k!='digit')or any(min(r)<0 or not any(r)or any(not isinstance(x,int)for x in r)for r in self.rows.values())or not self.rows['int'][1]or not self.rows['frac'][1]:raise ValueError('proper numeral tickets')
  self.P={k:norm(r)for k,r in self.rows.items()};self.idx={c:i for i,c in enumerate(self.D)}
 def wire(self):
  z=b'NQS1'+field(bytes(self.D))+field(bytes([self.sign])if self.sign is not None else b'')+field(bytes([self.point])if self.point is not None else b'')+row_wire(self.digits)+row_wire(self.rows['int'])
  if self.sign is not None:z+=row_wire(self.rows['sign'])
  if self.point is not None:z+=row_wire(self.rows['point'])+row_wire(self.rows['frac'])
  return z
 @classmethod
 def read(cls,z):
  assert z[:4]==b'NQS1';D,p=readfield(z,4);s,p=readfield(z,p);q,p=readfield(z,p);assert len(s)<=1 and len(q)<=1
  d,p=row_read(z,p,len(D));e,p=row_read(z,p,2);sr,p=row_read(z,p,2)if s else((1,0),p)
  pr,p=row_read(z,p,2)if q else((1,0),p);fr,p=row_read(z,p,2)if q else((0,1),p)
  M=cls(D,s[0]if s else None,q[0]if q else None,d,sr,e,pr,fr);assert p==len(z)and M.wire()==z;return M
 def _byte(self,s,c):
  P=self.P;d=self.idx.get(c)
  if s==0:
   if self.sign is not None and c==self.sign:return 1,P['sign'][1],(('sign',1),)
   if d is not None:return 2,P['sign'][0]*P['digit'][d],(('sign',0),('digit',d))if self.sign is not None else(('digit',d),)
  if s==1 and d is not None:return 2,P['digit'][d],(('digit',d),)
  if s==2:
   if d is not None:return 2,P['int'][0]*P['digit'][d],(('int',0),('digit',d))
   if self.point is not None and c==self.point:return 3,P['int'][1]*P['point'][1],(('int',1),('point',1))
  if s==3 and d is not None:return 4,P['digit'][d],(('digit',d),)
  if s==4 and d is not None:return 4,P['frac'][0]*P['digit'][d],(('frac',0),('digit',d))
  return -1,F(0),()
 def _stop(self,s):
  if s==2:return self.P['int'][1]*self.P['point'][0],(('int',1),('point',0))if self.point is not None else(('int',1),)
  if s==4:return self.P['frac'][1],(('frac',1),)
  return F(0),()
 def mass(self,w,kind='stop'):
  s=0;p=F(1)
  for c in w:
   s,q,T=self._byte(s,c);p*=q
   if not p:return F(0)
  if kind=='prefix':return p
  if kind=='stop':return p*self._stop(s)[0]
  raise ValueError('event')
 def spans(self,w,i):
  s=0;p=F(1)
  for j in range(i,len(w)):
   s,q,T=self._byte(s,w[j]);p*=q
   if not p:return
   z=p*self._stop(s)[0]
   if z:yield j+1,z
 def credit(self,w):
  s=0;C=Counter()
  for c in w:
   s,p,T=self._byte(s,c);assert p;C.update(T)
  p,T=self._stop(s);assert p;C.update(T);return C
 def fit(self,C,cmp,meter,deadline):
  A={k:fit_row(r,(C[k,i]for i in range(len(r))),cmp,meter,deadline)for k,r in self.rows.items()}
  # Every credited complete numeral has int STOP, and any credited
  # fractional run has frac STOP. Unused proper rows stay unchanged.
  return NumSource(self.D,self.sign,self.point,A['digit'],A['sign'],A['int'],A['point'],A['frac'])

@dataclass
class GapCount:
 lex:Counter
 gate:Counter
 base:Counter
 stop:Counter
 @classmethod
 def empty(cls):return cls(Counter(),Counter(),Counter(),Counter())
 def add(self,C,w):
  for k in('lex','gate','base','stop'):
   A=getattr(self,k)
   for i,x in getattr(C,k).items():A[i]+=w*x

class GapBank:
 """Proper type-specific lexical word renewal on allowed raw gap
 alphabet, common literal source/STOP. No predefined op words.
 Every finite allowed string has positive base path if literal
 gates positive; whole-q common fallback covers unavailable cases."""
 def __init__(self,H,alphabet,base,stop,lex=None,gate=None):
  self.H=int(H);self.alphabet=tuple(alphabet);self.base=tuple(base);self.stop=tuple(stop);self.lex=lex;self.gate=gate
  if H<1 or not self.alphabet or self.alphabet!=tuple(sorted(set(self.alphabet)))or any(not 0<=x<256 for x in self.alphabet)or len(self.base)!=len(self.alphabet)or min(self.base)<=0 or len(stop)!=2 or min(stop)<0 or not stop[1]:raise ValueError('proper gap source')
  if any(not isinstance(x,int)for x in self.base+self.stop):raise ValueError('integer tickets')
  if (lex is None)!=(gate is None)or(lex is not None and(len(lex.rows)!=H or gate.H!=H or gate.rows or any(not set(w)<=set(self.alphabet)for w in lex.atoms))):raise ValueError('lexical type support')
  if len(set(self.base))==1:self.base=(1,)*len(self.base)
  self.B=norm(self.base);self.s=norm(self.stop)[1];self.B256=tuple(dict(zip(self.alphabet,self.B)).get(x,F(0))for x in range(256));self.allowed=set(self.alphabet)
 def wire(self):
  a=b'\0'+field(bytes(self.alphabet));b=b'\1'+field(bytes(x for x in range(256)if x not in self.allowed));z=b'GAP1'+put(self.H)+min((a,b),key=lambda x:(len(x),x))
  # Uniform base exact implicit; otherwise actual positive row tickets.
  z+=b'\0'if len(set(self.base))==1 else b'\1'+row_wire(self.base)
  z+=row_wire(self.stop)
  return z+(b'\0'if self.lex is None else b'\1'+field(self.lex.pack())+field(self.gate.pack()))
 @classmethod
 def read(cls,z):
  assert z[:4]==b'GAP1';H,p=get(z,4);k=z[p];p+=1;assert k in(0,1);A,p=readfield(z,p)
  if k:A=bytes(x for x in range(256)if x not in set(A))
  k=z[p];p+=1;assert k in(0,1);b,p=row_read(z,p,len(A))if k else((1,)*len(A),p);s,p=row_read(z,p,2);k=z[p];p+=1;assert k in(0,1)
  L=G=None
  if k:w,p=readfield(z,p);L=LexicalBank.read(w);w,p=readfield(z,p);G=GateBank.read(w)
  M=cls(H,A,b,s,L,G);assert p==len(z)and M.wire()==z;return M
 def split(self,h):
  return GapBank(self.H+1,self.alphabet,self.base,self.stop,None if self.lex is None else self.lex.split(h),None if self.gate is None else self.gate.split(h))
 def signature(self,h):
  return ()if self.lex is None else(self.lex.P[h],norm(self.gate.base[h]))
 def plan(self):
  if self.lex is None:return Plan(Factor.scalar(self.s),Factor.scalar(1-self.s),(),self.B256)
  return context_plan(self.B256,self.s,((0,F(1)),),self.lex,self.gate)
 def fit(self,C,cmp,meter,deadline):
  # Uniform base code is implicit; fit at its actual decoded total
  # (uniform denominator may be1 per symbol, no fictitious precision).
  b=fit_row(self.base,(C.base[x]for x in self.alphabet),cmp,meter,deadline,True)
  s=fit_row(self.stop,(C.stop[i]for i in range(2)),cmp,meter,deadline)
  L=self.lex.fit(C.lex,cmp,meter,deadline)if self.lex is not None else None;G=self.gate.fit(C.gate,cmp,meter,deadline)if self.gate is not None else None
  return GapBank(self.H,self.alphabet,b,s,L,G)
 def qterms(self,C):
  T=list(row_terms(self.base,tuple(C.base[x]for x in self.alphabet)))+list(row_terms(self.stop,tuple(C.stop[i]for i in range(2))))
  if self.lex is not None:
   T.extend((self.lex.P[h][k],n)for (h,k),n in C.lex.items()if n)
   T.extend((self.gate.prior(k)[h][j],n)for (k,h,j),n in C.gate.items()if n)
  return tuple(T)

class GapRecord:
 """Reuse existing typed renewal, one fixed type axis. Matching
 arcs built once per raw substring; exact identical type rows grouped.
 No new segmentation/renewal internals."""
 def __init__(self,B,w,meter,deadline):
  self.B=B;self.w=w;self.m=meter;self.deadline=deadline;self.mass_cache={};self.credit_cache={};self.rep={}
  d={}
  for h in range(B.H):self.rep[h]=d.setdefault(B.signature(h),h)
  self.A=self.stop=None
  if B.lex is not None and set(w)<=B.allowed:
   v=(Birth(0,0,len(w)+1,tuple(F(1,B.H)for _ in range(B.H))),);P=B.plan();self.A,self.stop,_=build_arcs(w,v,(P,)*(len(w)+1),meter,deadline)
 def _birth(self,h):return (Birth(0,0,len(self.w)+1,tuple(F(i==h)for i in range(self.B.H))),)
 def masses(self,kind):
  if kind in self.mass_cache:return self.mass_cache[kind]
  B=self.B;w=self.w
  if not set(w)<=B.allowed:q=(F(0),)*B.H
  elif B.lex is None:
   v=prod((1-B.s)*B.B256[x]for x in w)
   if kind=='stop':v*=B.s
   elif kind!='prefix':raise ValueError('event')
   q=(F(v),)*B.H
  else:
   C={};mode='stop'if kind=='stop'else'prefix';assert kind in('stop','prefix')
   for h in sorted(set(self.rep.values())):
    self.m.add('gap_type_charts')
    C[h]=Chart(len(w),self._birth(h),self.A,self.stop,mode,False,self.m,self.deadline).Z
   q=tuple(C[self.rep[h]]for h in range(B.H))
  self.mass_cache[kind]=q;return q
 def credit(self,h):
  B=self.B;w=self.w;r=self.rep[h]
  if r not in self.credit_cache:
   A=GapCount.empty()
   if B.lex is None:
    A.base.update(w);A.stop[0]=len(w);A.stop[1]=1
   else:
    self.m.add('gap_credit_charts');C=Chart(len(w),self._birth(r),self.A,self.stop,'stop',True,self.m,self.deadline);Q=C.moments();assert Q
    A.lex.update(Q.lexical.get(B.lex,{}));A.gate.update(Q.gates.get(B.gate,{}));A.stop[0]=sum(Q.arcs);A.stop[1]=1
    for a,n in zip(C.plan.arcs,Q.arcs):
     if a.tag[0]=='literal' or(a.tag[0]=='arm'and isinstance(a.tag[1],GateTag)and a.tag[1].action==0):A.base[w[a.start]]+=n
   self.credit_cache[r]=A
  A=self.credit_cache[r];Z=GapCount.empty();Z.base.update(A.base);Z.stop.update(A.stop)
  for (_,k),n in A.lex.items():Z.lex[h,k]+=n
  for (k,_,j),n in A.gate.items():Z.gate[k,h,j]+=n
  return Z

class GapEngine:
 def __init__(self,meter=None,deadline=float('inf'),cache=True):
  self.m=meter if meter is not None else Meter();self.deadline=deadline;self.cache=cache;self.R={}
 def record(self,B,w):
  k=(B,w)
  if k in self.R:return self.R[k]
  self.m.add('gap_records');v=GapRecord(B,w,self.m,self.deadline)
  if self.cache:self.m.add('gap_cache_entries');self.R[k]=v
  return v
 def mass(self,B,w,kind):return self.record(B,w).masses(kind)

class QuestionSource:
 """Proper concatenation of m+1 lexical gaps and m COMMON numeral
 sources. All actual block segmentations summed. Bank sharing by
 exact physical wire (same current law/tied representation)."""
 def __init__(self,gaps,nums):
  G=tuple(gaps);N=tuple(nums)
  if not G or len(G)!=len(N)+1 or any(g.H!=G[0].H for g in G):raise ValueError('question shape')
  D={};R=[]
  for g in G:R.append(D.setdefault(g.wire(),g))
  self.gaps=tuple(R);D={};R=[]
  for n in N:R.append(D.setdefault(n.wire(),n))
  self.nums=tuple(R);self.H=G[0].H;self.blocks=tuple(x for i,g in enumerate(self.gaps)for x in((g,self.nums[i])if i<len(self.nums)else(g,)))
 def split(self,h):
  D={g:g.split(h)for g in set(self.gaps)};M=QuestionSource(tuple(D[g]for g in self.gaps),self.nums);W={g.wire():g for g in M.gaps}
  return M,{k:W[v.wire()]for k,v in D.items()}
 def wire(self):
  def bank(A):
   W=tuple(sorted(set(x.wire()for x in A)));return put(len(W))+b''.join(field(w)for w in W)+b''.join(put(W.index(x.wire()))for x in A)
  return b'GQS1'+put(len(self.nums))+bank(self.gaps)+bank(self.nums)
 @classmethod
 def read(cls,z):
  assert z[:4]==b'GQS1';m,p=get(z,4)
  def bank(p,K,read):
   n,p=get(z,p);A=[]
   for _ in range(n):w,p=readfield(z,p);A.append(read(w))
   R=[]
   for _ in range(K):i,p=get(z,p);R.append(A[i])
   return tuple(R),p
  G,p=bank(p,m+1,GapBank.read);N,p=bank(p,m,NumSource.read);M=cls(G,N);assert p==len(z)and M.wire()==z;return M

@dataclass(frozen=True)
class BlockArc:
 k:int
 i:int
 j:int
 source:object
 word:bytes
 mass:tuple

class QuestionChart:
 """Finite fixed block convolution over all raw splits, including
 empty gaps and optional sign attachment; no deterministic parse
 used to choose a segmentation. Prefix first-crossing exact."""
 def __init__(self,M,w,engine=None,need_prefix=False,retain=True,meter=None,deadline=float('inf'),route='auto'):
  w=bytes(w);self.M=M;self.w=w;self.H=M.H;self.N=len(w);self.m=meter if meter is not None else Meter();self.deadline=deadline;self.E=engine if engine is not None else GapEngine(self.m,deadline);self.retain=retain
  H=M.H;N=len(w);A=[{0:(F(1),)*H}];P=[F(0)]*H;arcs=[]
  D=set(M.nums[0].D)if M.nums else set();valid=not need_prefix and all(set(g.D)==D for g in M.nums)and all(not(D&g.allowed)for g in M.gaps)
  if route=='auto':route='digit'if valid else'generic'
  if route not in('generic','digit')or route=='digit'and not valid:raise ValueError('question route')
  self.route=route
  if route=='digit':
   count=[0]*(N+1);first=[N]*(N+1)
   for i in range(N-1,-1,-1):count[i]=count[i+1]+int(w[i]in D);first[i]=i if w[i]in D else first[i+1]
  for k,B in enumerate(M.blocks):
   T={};R=[]
   for i,v in A[-1].items():
    if perf_counter()>=deadline:raise Refused('deadline')
    if need_prefix and i<N:
     q=self.E.mass(B,w[i:],'prefix')if isinstance(B,GapBank)else(B.mass(w[i:],'prefix'),)*H
     for h in range(H):P[h]+=v[h]*q[h]
    if isinstance(B,GapBank):
     if route=='digit':
      if k==len(M.blocks)-1:V=(N,)if not count[i]else()
      else:
       d=first[i];V=()
       if d<N and count[i]>=len(M.nums)-k//2:
        V=(d,);s=M.nums[k//2].sign
        if d>i and s is not None and w[d-1]==s:V=(d-1,d)
     else:
      j=i
      while j<N and w[j]in B.allowed:j+=1
      V=range(i,j+1)
     Q=((t,self.E.mass(B,w[i:t],'stop'))for t in V)
    else:
     left=len(M.nums)-(k+1)//2
     Q=((j,(p,)*H)for j,p in B.spans(w,i)if route!='digit'or(count[j]>=left and(left or count[j]==0)))
    for j,q in Q:
     self.m.add('question_block_cells',H);z=tuple(a*b for a,b in zip(v,q))
     if not any(z):continue
     old=T.get(j,(F(0),)*H);T[j]=tuple(a+b for a,b in zip(old,z))
     if retain:R.append(BlockArc(k,i,j,B,w[i:j],q))
   A.append(T);arcs.append(tuple(R))
  self.stop=A[-1].get(N,(F(0),)*H);self.prefix=(F(1),)*H if N==0 else tuple(P)if need_prefix else None
  if self.prefix is not None:assert all(0<=a<=b<=1 for a,b in zip(self.stop,self.prefix))
  self.A=A if retain else None;self.arcs=arcs if retain else None
 def credit(self,gamma,marked_num=False):
  """Outer typed-mode lexical type posterior weights (full raw q+a).
  All block split credits and repeated source word invocations once."""
  if not self.retain:raise ValueError('question trace discarded')
  gamma=tuple(map(F,gamma));assert len(gamma)==self.H and min(gamma)>=0 and all(not g or self.stop[h]>0 for h,g in enumerate(gamma))
  H=self.H;N=self.N;R={N:tuple(g/self.stop[h]if g else F(0)for h,g in enumerate(gamma))};G=Counter();C=defaultdict(Counter)
  for k in range(len(self.arcs)-1,-1,-1):
   T={};total=F(0)
   for a in self.arcs[k]:
    q=R.get(a.j,(F(0),)*H);v=self.A[k][a.i];z=tuple(x*y for x,y in zip(a.mass,q));p=tuple(x*y for x,y in zip(v,z))
    old=T.get(a.i,(F(0),)*H);T[a.i]=tuple(x+y for x,y in zip(old,z));total+=sum(p)
    if isinstance(a.source,GapBank):
     for h,x in enumerate(p):
      if x:G[a.source,a.word,h]+=x
    elif any(p):
     for i,x in a.source.credit(a.word).items():
      if marked_num:
       for h,y in enumerate(p):
        if y:C[a.source,h][i]+=x*y
      else:C[a.source][i]+=x*sum(p)
   assert total==sum(gamma);R=T
  return G,C
