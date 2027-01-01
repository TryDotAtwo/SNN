"""MOP1: compact portable learned event-boundary structured word memory.
Exact native deterministic cursor and expansion to actual MTX1 typed
transactions. No supplied token/answer boundary; no raw data in source.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import (u,blob,Reader as Code,finish,index,Program,Node,Definition,
 FNG,LAW,NAT,BOOL,BYTES,open_reader as open_native)
from predictive_state_operations import Model as PST
from pst_memory_bridge import (Guard,Gate,Event,Prefix,FIELDS,PHASE_FIELDS,OWNER,
 EventView,event_definition,event_registry,EffectPolicy,Transaction,Instruction,Signature,Schema,Opt,option,
 CoverEngine,CoverUnit,ARG,ATOM,REG,APPLY,GET as TXGET,SET,PUT,WHEN,PREFIX_TYPES,EVENT_TYPES)
ABI=b'MOP1-v1';MOP_KIND=41
CUR=0;PREV=1;GET=2;CAT=3;KEYTYPE='MOP1.key';CURSORT='MOP1.cursor'
INVALID=(0,);ABSENT=object()

@dataclass(frozen=True)
class Expr:
 tag:int
 children:tuple=()
 def __post_init__(self):
  index(self.tag,4);C=tuple(self.children)
  if len(C)!=(0,0,1,2)[self.tag]or any(not isinstance(x,Expr)for x in C):raise ValueError('typed word expression')
  object.__setattr__(self,'children',C)
 def wire(self):return bytes((self.tag,))+b''.join(x.wire()for x in self.children)
 @property
 def uses_get(self):return self.tag==GET or any(x.uses_get for x in self.children)
 @property
 def simple(self):return self.tag in(CUR,PREV)or self.tag==GET and self.children[0].tag in(CUR,PREV)
 @classmethod
 def read(cls,w):
  R=Code(w)
  def parse():
   k=R.raw(1)[0];index(k,4);return cls(k,tuple(parse()for _ in range((0,0,1,2)[k])))
  X=parse();finish(R,X.wire());return X
 def run(self,current,previous,lookup,cat=lambda a,b:a+b):
  if self.tag==CUR:return current
  if self.tag==PREV:return previous
  if self.tag==GET:
   x=self.children[0].run(current,previous,lookup,cat);return None if x is None else lookup(x)
  a,b=(x.run(current,previous,lookup,cat)for x in self.children)
  return None if a is None or b is None else cat(a,b)

@dataclass(frozen=True)
class KeySpec:
 content:bool
 fields:tuple=()
 def __post_init__(self):
  if type(self.content)is not bool:raise ValueError('content flag')
  T=tuple(sorted(self.fields))
  if len(set(T))!=len(T)or any(type(x)is not int or not 0<=x<len(FIELDS)for x in T):raise ValueError('event field projection')
  object.__setattr__(self,'fields',T)
 def key(self,w,e):
  if w is None:return INVALID
  if type(w)is not bytes or not w:raise ValueError('actual nonempty captured word')
  return(1,tuple(getattr(e,FIELDS[i])for i in self.fields),w if self.content else None)
 def wire(self):return bytes((self.content,))+u(len(self.fields))+bytes(self.fields)
 @classmethod
 def read(cls,R):
  k=R.raw(1)[0]
  if k not in(0,1):raise ValueError('content flag')
  return cls(bool(k),tuple(R.raw(R.uint())))
def guard_wire(g):return b'\0'if g is None else b'\1'+g.wire()
def guard_read(w):
 if w==b'\0':return None
 if not w.startswith(b'\1'):raise ValueError('boundary guard')
 return Guard.read(w[1:])
def boundary(g,e):return g is None or g.matches(e)
def event(M,s,leaf,c):
 g=M.owner(M.key(leaf,c));a=M.dispatch.get(g,M.default)
 return Event(leaf,s,None,c,g,a,M.ops[a][s],None)
def key_validate(k):
 if k==INVALID:return k
 if type(k)is not tuple or len(k)!=3 or k[0]!=1 or type(k[1])is not tuple or k[2] is not None and(type(k[2])is not bytes or not k[2]):raise ValueError('actual exact key')
 if any(x is not None and type(x)not in(int,bytes)for x in k[1]):raise ValueError('actual event key component')
 return k
def cursor_validate(c):
 if type(c)is not tuple or len(c)!=2 or type(c[0])is not bytes or type(c[1])is not int or not 0<=c[1]<len(c[0]):raise ValueError('cursor')
 return c
def start_cursor(w):return None if w is None else(w,0)
def advance_cursor(c,y):
 if c is None:return None
 w,i=c
 return(w,i+1)if y==w[i]and i+1<len(w)else None
def maybe(x):return Opt(False)if x is None else Opt(True,x)
def unpack(x):return x.value if x.present else None
def unwrap_event(a):
 return Event(a[0],a[1],unpack(a[2]),a[3],a[4],a[5],a[6],unpack(a[7]))

@dataclass(frozen=True)
class Body:
 guard:object
 expr:Expr
 key:object
 writer:object
 gate:Gate
 def __post_init__(self):
  if self.guard is not None and not isinstance(self.guard,Guard)or not isinstance(self.expr,Expr)or not isinstance(self.gate,Gate)or not self.gate.a:raise ValueError('actual active model body')
  if self.expr.uses_get:
   if not isinstance(self.key,KeySpec)or type(self.writer)is not int or not 0<=self.writer<4:raise ValueError('actual writer two-slot relation')
  elif self.key is not None or self.writer is not None:raise ValueError('no unused memory code')
 def structural(self):
  z=blob(guard_wire(self.guard))+blob(self.expr.wire())
  if self.expr.uses_get:z+=self.key.wire()+bytes((self.writer,))
  return z
 def wire(self):return self.structural()+self.gate.wire()
 @classmethod
 def read(cls,w):
  R=Code(w);g=guard_read(R.blob());e=Expr.read(R.blob());k=KeySpec.read(R)if e.uses_get else None;d=R.raw(1)[0]if e.uses_get else None
  X=cls(g,e,k,d,Gate(R.uint(),R.uint()));finish(R,X.wire());return X
 def with_gate(self,g):return Body(self.guard,self.expr,self.key,self.writer,g)

class Model:
 def __init__(self,old_cp,body):
  if type(old_cp)is not bytes or not isinstance(body,Body):raise ValueError('actual native base and body')
  M=PST.read(old_cp)
  if M.wire()!=old_cp:raise ValueError('canonical actual old PST CP')
  self.old_cp=old_cp;self.M=M;self.body=body
 def structural(self):return b'MOP1'+blob(self.old_cp)+self.body.structural()
 def wire(self):return self.structural()+self.body.gate.wire()
 @classmethod
 def read(cls,w):
  R=Code(w)
  if R.raw(4)!=b'MOP1':raise ValueError('MOP1')
  p=R.blob();X=cls(p,Body.read(R.raw(len(R.z)-R.i)));finish(R,X.wire());return X
 def reader(self):return Online(self)
 def graph(self):
  # Exact expanded typed-program route, actual shared FNG/base defs.
  D=(Definition(FNG,(self.M.base,)),event_definition(self.M),Definition(MOP_KIND,(self.body.wire(),)))
  return Program(D,(Node(0),Node(1,(),((0,0),(0,1))),Node(2,(),((1,0),(1,1)))),(2,0),ABI)

class Online:
 """Exact compact native reference. A failed mutation makes this
 reader explicitly unusable until reset/replay; graph pure-state
 transaction route retains old state on resource refusal."""
 def __init__(self,M):self.model=M;self.B=M.body;self.old=M.M.reader();self.reset()
 def reset(self):
  self.old.reset();self.cap=bytearray();self.prev=None;self.prevkey=INVALID;self.cursor=None;self.D={};self.failed=False
 def check(self):
  if self.failed:raise RuntimeError('reader invalid after refused advance; reset/replay or pure graph route')
 def law(self):
  self.check();P=self.old.law()+(F(0),)
  if self.cursor is None:return P
  a=self.B.gate.rate;y=self.cursor[0][self.cursor[1]]
  return tuple((1-a)*p+a*int(c==y)for c,p in enumerate(P))
 def greedy(self):
  L=self.law();return min(range(256),key=lambda c:(-L[c],c))
 def observe(self,c):
  self.check();index(c,256)
  M=self.model.M;E=event(M,self.old.s,self.old.B.leaf(self.old.h),c);C=self.cursor
  try:
   p=self.old.observe(c)
   if C is not None:
    a=self.B.gate.rate;p=(1-a)*p+a*int(C[0][C[1]]==c)
   self.cursor=advance_cursor(C,c);self.cap.append(c)
   if boundary(self.B.guard,E):
    w=bytes(self.cap);prev=self.prev
    if self.B.expr.uses_get:
     k=self.B.key.key(w,E);K=(k,self.prevkey)[self.B.writer>>1];v=(w,prev)[self.B.writer&1]
     if K!=INVALID and v is not None:self.D[K]=v
     def look(x):return self.D.get(self.B.key.key(x,E))
     self.prevkey=k
    else:look=lambda x:None
    self.cursor=start_cursor(self.B.expr.run(w,prev,look));self.prev=w;self.cap.clear()
   return p
  except BaseException:
   self.failed=True;raise

# Deterministic expansion of actual portable body to the audited
# generic typed transaction ABI. No additional learned parameters.
class RefAccess:
 """Simple pure immutable exact StateAccess-compatible fallback.
 Actual optimized backend may use persistent maps/patch compiler."""
 def __init__(self,s):self.D=dict(s)
 def __call__(self,k):return self.D.get(k,ABSENT)
 def set(self,k,v):self.D[k]=v
 def delete(self,k):self.D.pop(k,None)
 def charge(self,n):pass
 def finish(self):return frozenset(self.D.items())
class Builder:
 def __init__(self,n=0):self.I=[];self.n=n
 def value(self,k,*a):
  j=self.n;self.n+=1;self.I.append(Instruction(k,a));return j
 def effect(self,k,*a):self.I.append(Instruction(k,a))
 def when(self,cond,b):self.I.append(Instruction(WHEN,(cond,),Transaction(b.I)))
 def tx(self,out=()):return Transaction(self.I,out)

def expand(B):
 O=[];F0={}
 def op(inp,out,f):
  i=len(O);O.append(Signature(tuple(inp),out));F0[i]=f;return i
 OW=option(BYTES);OC=option(CURSORT);OL=option(LAW)
 append=op((BYTES,NAT),BYTES,lambda a,p:a[0]+bytes((a[1],)))
 some=op((BYTES,),OW,lambda a,p:maybe(a[0]))
 adv=op((OC,NAT),OC,lambda a,p:maybe(advance_cursor(unpack(a[0]),a[1])))
 start=op((OW,),OC,lambda a,p:maybe(start_cursor(unpack(a[0]))))
 def head(a,p):
  from causal_native_package import Law
  z=unpack(a[0])
  if z is None:return Opt(False)
  y=z[0][z[1]];return Opt(True,Law(lambda i:F(i==y)))
 output=op((OC,),OL,head)
 match=op(EVENT_TYPES,BOOL,lambda a,p:boundary(p(('model','guard')),unwrap_event(a)))
 def concat(a,p):
  x,y=map(unpack,a);return Opt(False)if x is None or y is None else Opt(True,x+y)
 cat=op((OW,OW),OW,concat)
 if B.expr.uses_get:
  key=op((OW,)+EVENT_TYPES,KEYTYPE,lambda a,p:p(('model','key')).key(unpack(a[0]),unwrap_event(a[1:])))
  valid=op((KEYTYPE,OW),BOOL,lambda a,p:a[0]!=INVALID and a[1].present)
 spaces=((KEYTYPE,BYTES),)if B.expr.uses_get else()
 reg=(BYTES,OW,KEYTYPE,OC)
 V={KEYTYPE:key_validate,CURSORT:cursor_validate}
 E=Schema(EVENT_TYPES,(BYTES,),reg,spaces,O,V);P=Schema(PREFIX_TYPES,(BYTES,),reg,spaces,O,V)

 A=Builder();args=tuple(A.value(ARG,i)for i in range(len(EVENT_TYPES)))
 x=A.value(REG,0);w=A.value(APPLY,append,x,args[3]);A.effect(SET,0,w)
 c=A.value(REG,3);c=A.value(APPLY,adv,c,args[3]);A.effect(SET,3,c)
 g=A.value(APPLY,match,*args);Q=Builder(A.n)
 w=Q.value(REG,0);cur=Q.value(APPLY,some,w);prev=Q.value(REG,1)
 if B.expr.uses_get:
  k=Q.value(APPLY,key,cur,*args);k0=Q.value(REG,2)
  K=(k,k0)[B.writer>>1];v=(cur,prev)[B.writer&1];b=Q.value(APPLY,valid,K,v)
  H=Builder(Q.n);H.effect(PUT,0,K,v);Q.when(b,H)
 def expr(e):
  if e.tag==CUR:return cur
  if e.tag==PREV:return prev
  if e.tag==GET:
   a=expr(e.children[0]);b=Q.value(APPLY,key,a,*args);return Q.value(TXGET,0,b)
  a,b=tuple(expr(x)for x in e.children);return Q.value(APPLY,cat,a,b)
 r=expr(B.expr);r=Q.value(APPLY,start,r);Q.effect(SET,3,r);Q.effect(SET,1,cur)
 if B.expr.uses_get:Q.effect(SET,2,k)
 emp=Q.value(ATOM,0);Q.effect(SET,0,emp);A.when(g,Q);T=A.tx()
 R=Builder();c=R.value(REG,3);c=R.value(APPLY,output,c);H=R.tx((c,))
 T.validate(E);H.validate(P,True)
 C=CoverEngine(P,E,ABSENT)
 D={('bridge','gate'):B.gate,('bridge','readout'):H,('bridge','policy'):EffectPolicy(1),('effect',1):T,
    ('atom',0):b'',('model','guard'):B.guard,('model','key'):B.key}
 D.update({('op',i):f for i,f in F0.items()})
 def init():return frozenset(((('register',i),v)for i,v in enumerate((b'',Opt(False),INVALID,Opt(False)))))
 return C,init,D.__getitem__
class TypedMop(CoverUnit):
 def __init__(self,p,l):
  if len(p)!=1 or l!='default':raise ValueError('MOP typed body')
  C,init,param=expand(Body.read(p[0]));super().__init__(C,init,RefAccess,param)
def open_reader(cp):
 if cp.startswith(b'MOP1'):return Model.read(cp).reader()
 if cp.startswith(b'NCP1'):
  P=Program.read(cp)
  if P.abi==ABI:
   D,V=event_registry();D[MOP_KIND]=TypedMop
   return P.compile(D,validators=V,abi=ABI).reader()
 return open_native(cp)

