"""PST -> factorized causal operations + structured memory. Source design.
No raw data or learned operation bank in this module. Reuses actual PST/NCP
and existing dynamic StateAccess patch semantics. No standalone model claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from numbers import Rational
from math import gcd
from causal_native_package import (u,blob,Reader,writeints,readints,finish,index,Definition,Unit,
 Pst,pst_definition,LAW,NAT,BOOL,BYTES,POSLAW,Q,Law,PST_FACTOR)
from predictive_state_operations import ticks

ABI=b'MBR1-v1';EVENT='MBR1.transition-view';PST_EVENT=40
@dataclass(frozen=True)
class Prefix:
 leaf:int
 state:int
 phase:object
@dataclass(frozen=True)
class Event:
 leaf:int
 state:int
 phase:object
 byte:int
 owner:bytes
 map_id:int
 next_state:int
 next_phase:object
FIELDS=('leaf','state','phase','byte','owner','map_id','next_state','next_phase')
PHASE_FIELDS=(2,7);OWNER=4;BYTE=3
@dataclass(frozen=True)
class EventView:
 """Prepared read-only semantic action reference from the SAME actual
 PST parameter definition, not duplicate guard/map CP. Resolve after
 actual observed byte; do not expose it as target-conditioned prepare."""
 base:Pst
 state:object
 leaf:int
 def prefix(self):
  x=self.base.original(self.state);P=self.base.F
  return Prefix(self.leaf,x,None if P is None else P.P[0][x])
 def resolve(self,c):
  index(c,256);p=self.prefix();M=self.base.M
  g=M.owner(M.key(self.leaf,c));a=M.dispatch.get(g,M.default);t=M.ops[a][p.state]
  return Event(p.leaf,p.state,p.phase,c,g,a,t,None if self.base.F is None else self.base.F.P[0][t])
def event_validator(x):
 if not isinstance(x,EventView):raise ValueError('actual PST event view')
 return x
class EventPST(Unit):
 """Exact extra public port on existing native PST graph adapter.
 No changed old action/emission. Future memory block can read the
 actual event after byte and compute its own independent effect."""
 ready_in=(LAW,NAT);ready_out=(LAW,EVENT)
 def __init__(self,p,l):
  if not p or p[0]not in(b'\0',b'\1'):raise ValueError('PST event adapter')
  self.P=Pst(p[1:],l,p[0]==b'\1');self.early_out=self.P.early_out
 def init(self):return self.P.init()
 def early(self,s):return self.P.early(s)
 def prepare(self,s,o,r):return self.P.prepare(s,o,r)+(EventView(self.P,s,r[1]),)
 def advance(self,s,c,o,r,v):return self.P.advance(s,c,o,r,v[:1])
def event_definition(M,F0=None,factored=False):
 d=pst_definition(M,F0,factored)
 return Definition(PST_EVENT,(bytes((d.kind==PST_FACTOR,)),)+d.payloads)
def event_registry():return {PST_EVENT:EventPST},{EVENT:event_validator}

# A finite offered guard grammar of actual event fields, not linguistic
# roles. It is extensible by actual typed predicate operations.
def exact_field(i,x):
 index(i,len(FIELDS))
 if i==OWNER:
  if type(x)is not bytes:raise ValueError('actual guard owner bytes')
 elif i in PHASE_FIELDS:
  if x is not None and(type(x)is not int or x<0):raise ValueError('optional phase')
 elif type(x)is not int or x<0 or i==BYTE and x>=256:raise ValueError('event index')
 return x
def field_wire(i,x):
 exact_field(i,x)
 return blob(x)if i==OWNER else u(0 if x is None else x+1)if i in PHASE_FIELDS else u(x)
def field_read(R,i):
 index(i,len(FIELDS))
 if i==OWNER:x=R.blob()
 elif i in PHASE_FIELDS:
  n=R.uint();x=None if not n else n-1
 else:x=R.uint()
 return exact_field(i,x)
@dataclass(frozen=True)
class Guard:
 pairs:tuple
 def __post_init__(self):
  A=tuple(sorted(tuple(self.pairs),key=lambda x:x[0]))
  if not A or len({i for i,x in A})!=len(A):raise ValueError('nonempty event conjunction')
  for i,x in A:exact_field(i,x)
  object.__setattr__(self,'pairs',A)
 def matches(self,e):return all(getattr(e,FIELDS[i])==x for i,x in self.pairs)
 def wire(self):return u(len(self.pairs))+b''.join(bytes((i,))+field_wire(i,x)for i,x in self.pairs)
 @classmethod
 def read(cls,w):
  R=Reader(w);A=[]
  for _ in range(R.uint()):
   i=R.raw(1)[0];A.append((i,field_read(R,i)))
  X=cls(A);finish(R,X.wire());return X
class EffectPolicy:
 """Independent tied effect IDs. Full semantic action=(mapID,effectID).
 The old map ID is never overwritten by this policy. Different
 effects can share the same map; same effect can serve different
 maps. Guard precedence is actual largest conjunction then wire."""
 def __init__(self,default=0,guards=()):
  if type(default)is not int or default<0:raise ValueError('effect ID')
  A=tuple(guards);self.default=default;self.D=dict(A)
  if len(A)!=len(self.D)or any(not isinstance(g,Guard)or type(i)is not int or i<0 for g,i in A):raise ValueError('effect guard')
  self.order=tuple(sorted(self.D,key=lambda g:(-len(g.pairs),g.wire())))
 def action(self,e):
  g=next((g for g in self.order if g.matches(e)),None)
  return e.map_id,self.default if g is None else self.D[g]
 def wire(self):
  return b'MEP1'+u(self.default)+u(len(self.D))+b''.join(blob(g.wire())+u(i)for g,i in sorted(self.D.items(),key=lambda z:z[0].wire()))
 @classmethod
 def read(cls,w):
  R=Reader(w)
  if R.raw(4)!=b'MEP1':raise ValueError('effect policy')
  d=R.uint();A=tuple((Guard.read(R.blob()),R.uint())for _ in range(R.uint()));X=cls(d,A);finish(R,X.wire());return X

# Typed pure terms and staged effects, arbitrary semantic operations
# provided by an actual decoded learned bank (TNC/OLB/LVM/etc).
# This is an instruction/ABI codec, not a full model/operation-bank CP.
def option(t):return('option',t)
@dataclass(frozen=True)
class Opt:
 present:bool
 value:object=None
 def __post_init__(self):
  if type(self.present)is not bool or not self.present and self.value is not None:raise ValueError('explicit absence')
@dataclass(frozen=True)
class Signature:
 inputs:tuple
 output:object
 def __post_init__(self):object.__setattr__(self,'inputs',tuple(self.inputs))
class Schema:
 """Existing actual learned type and op-bank declarations, not
 inferred target fields. Exact validators must return canonical
 immutable values; key types need exact equality/hash contract."""
 def __init__(self,args,atoms,registers,spaces,ops,validators=None):
  self.args=tuple(args);self.atoms=tuple(atoms);self.reg=tuple(registers)
  self.spaces=tuple(map(tuple,spaces));self.ops=tuple(ops);self.validators=validators or{}
  if any(len(z)!=2 for z in self.spaces)or any(not isinstance(s,Signature)for s in self.ops):raise ValueError('typed declaration')
 def check(self,t,x):
  if t==NAT and type(x)is int and x>=0:return x
  if t==BYTES and type(x)is bytes:return x
  if t==BOOL and type(x)is bool:return x
  if t==Q and isinstance(x,Rational)and not isinstance(x,bool):return F(x)
  if t==LAW and isinstance(x,Law):return x # trusted proper primitive
  if type(t)is tuple and len(t)==2 and t[0]=='option':
   if not isinstance(x,Opt):raise ValueError('explicit Option value')
   return Opt(True,self.check(t[1],x.value))if x.present else x
  if t not in (NAT,BYTES,BOOL,Q,LAW)and t in self.validators:return self.validators[t](x)
  raise ValueError('actual typed value')
ARG=0;ATOM=1;REG=2;APPLY=3;GET=4;SET=5;PUT=6;WHEN=7
@dataclass(frozen=True)
class Instruction:
 tag:int
 args:tuple
 child:object=None
 def __post_init__(self):
  index(self.tag,8);A=tuple(self.args)
  if any(type(i)is not int or i<0 for i in A):raise ValueError('uint operand')
  if (self.tag==WHEN)!=(self.child is not None):raise ValueError('guarded block')
  object.__setattr__(self,'args',A)
class Transaction:
 """Finite typed straight-line value DAG and staged read/write effects.
 Values indexed in actual instruction creation order; nested WHEN
 inherits earlier refs, local values do not escape, effects staged.
 Read after write sees staged value. Resource refusal not semantic
 absent. Pure readout may return refs but cannot write.
 """
 def __init__(self,instructions,outputs=()):
  self.I=tuple(instructions);self.O=tuple(outputs)
  if any(not isinstance(i,Instruction)or i.tag==WHEN and not isinstance(i.child,Transaction)for i in self.I)or any(type(i)is not int or i<0 for i in self.O):raise ValueError('transaction')
 def wire(self):
  z=b'MTX1'+u(len(self.I))
  for i in self.I:
   z+=bytes((i.tag,))+writeints(i.args)
   if i.tag==WHEN:z+=blob(i.child.wire())
  return z+writeints(self.O)
 @classmethod
 def read(cls,w):
  R=Reader(w)
  if R.raw(4)!=b'MTX1':raise ValueError('transaction')
  A=[]
  for _ in range(R.uint()):
   k=R.raw(1)[0];a=readints(R);A.append(Instruction(k,a,cls.read(R.blob())if k==WHEN else None))
  X=cls(A,readints(R));finish(R,X.wire());return X
 def validate(self,S,read_only=False,initial=()):
  V=list(initial)
  def ref(i):return V[index(i,len(V))]
  def count(a,k):
   if len(a)!=k:raise ValueError('operand arity')
  for e in self.I:
   k=e.tag;a=e.args
   if k in(ARG,ATOM,REG):
    count(a,1);D=S.args if k==ARG else S.atoms if k==ATOM else S.reg;V.append(D[index(a[0],len(D))])
   elif k==APPLY:
    if not a:raise ValueError('operation ID')
    f=S.ops[index(a[0],len(S.ops))]
    if tuple(ref(i)for i in a[1:])!=f.inputs:raise ValueError('typed op signature')
    V.append(f.output)
   elif k==GET:
    count(a,2);t,v=S.spaces[index(a[0],len(S.spaces))]
    if ref(a[1])!=t:raise ValueError('typed key')
    V.append(option(v))
   elif k==SET:
    count(a,2)
    if read_only or ref(a[1])!=S.reg[index(a[0],len(S.reg))]:raise ValueError('typed effect')
   elif k==PUT:
    count(a,3);t,v=S.spaces[index(a[0],len(S.spaces))]
    if read_only or ref(a[1])!=t or ref(a[2])!=option(v):raise ValueError('typed effect')
   elif k==WHEN:
    count(a,1)
    if ref(a[0])!=BOOL or e.child.O:raise ValueError('guarded effects block')
    e.child.validate(S,read_only,tuple(V))
  return tuple(ref(i)for i in self.O)

 def run(self,S,args,state_access,param_accessor,ABSENT,read_only=False):
  """Trusted initialized typed register/state store. StateAccess(k)
  reads actual current staged value; .set/.delete stage writes.
  Getter param_accessor(('op',id)) returns a PURE callable
  f(tuple actual inputs,param_accessor), all parameter reads explicit.
  Getter ('atom',id) actual canonical value. No hidden mutable effects.
  Caller commits state_access.finish only after entire semantic step.
  Type validation/source compile can cache immutable program identity.
  """
  self.validate(S,read_only)
  args=tuple(args)
  if len(args)!=len(S.args):raise ValueError('actual input arity')
  args=tuple(S.check(t,x)for t,x in zip(S.args,args));A=state_access
  def run(P,V,T):
   V=list(V);T=list(T)
   for e in P.I:
    k=e.tag;a=e.args;A.charge(1)
    if k in(ARG,ATOM,REG):
     i=a[0]
     if k==ARG:t=S.args[i];x=args[i]
     elif k==ATOM:t=S.atoms[i];x=param_accessor(('atom',i))
     else:
      t=S.reg[i];x=A(('register',i))
      if x is ABSENT:raise ValueError('uninitialized register')
     V.append(S.check(t,x));T.append(t)
    elif k==APPLY:
     i=a[0];f=param_accessor(('op',i));t=S.ops[i].output
     V.append(S.check(t,f(tuple(V[j]for j in a[1:]),param_accessor)));T.append(t)
    elif k==GET:
     i,j=a;key=V[j];hash(key);t=option(S.spaces[i][1]);x=A(('cell',i,key))
     V.append(S.check(t,Opt(False)if x is ABSENT else Opt(True,x)));T.append(t)
    elif k==SET:A.set(('register',a[0]),V[a[1]])
    elif k==PUT:
     i,j,k=a;key=V[j];hash(key);v=V[k];K=('cell',i,key)
     if v.present:A.set(K,v.value)
     else:A.delete(K)
    elif k==WHEN:
     if V[a[0]]:run(e.child,V,T)
   return tuple(V[i]for i in P.O)
  return run(self,(),())

@dataclass(frozen=True)
class Gate:
 """Pure byte-level mixture over already causal prefix states.
 Unavailable native law means exactly base; no probability loss.
 """
 b:int
 a:int
 def __post_init__(self):
  if type(self.b)is not int or type(self.a)is not int or self.b<=0 or self.a<0:raise ValueError('positive reserve tickets')
  d=gcd(self.b,self.a);object.__setattr__(self,'b',self.b//d);object.__setattr__(self,'a',self.a//d)
 @property
 def rate(self):return F(self.a,self.a+self.b)
 def law(self,B,Q0):
  if Q0 is None or not self.a:return B
  t=self.rate
  return Law(lambda c:(1-t)*B.prob(c)+t*Q0.prob(c),positive=B.positive)
 def wire(self):return u(self.b)+u(self.a)
 @classmethod
 def read(cls,w):
  R=Reader(w);X=cls(R.uint(),R.uint());finish(R,X.wire());return X

PREFIX_TYPES=(NAT,NAT,option(NAT))
EVENT_TYPES=(NAT,NAT,option(NAT),NAT,BYTES,NAT,NAT,option(NAT))
def opt_nat(x):return Opt(False)if x is None else Opt(True,x)
def prefix_args(p):return p.leaf,p.state,opt_nat(p.phase)
def event_args(e):return e.leaf,e.state,opt_nat(e.phase),e.byte,e.owner,e.map_id,e.next_state,opt_nat(e.next_phase)

class CoverEngine:
 """Pure fixed-projection edit/observer ABI. Parameters actually read
 through stable semantic definition cells; StateAccess records actual
 read/write dependencies. The readout cannot see current event byte.
 No new likelihood model assumed before supplied actual program bank.
 """
 def __init__(self,prefix_schema,event_schema,ABSENT,continuous=True):
  self.P=prefix_schema;self.E=event_schema;self.ABSENT=ABSENT;self.continuous=bool(continuous)
  if self.P.args!=PREFIX_TYPES or self.E.args!=EVENT_TYPES:raise ValueError('strict causal inputs')
  if (self.P.atoms,self.P.reg,self.P.spaces,self.P.ops)!=(self.E.atoms,self.E.reg,self.E.spaces,self.E.ops):raise ValueError('same typed memory and operation definition bank')
  if self.P.validators!=self.E.validators:raise ValueError('same semantic type canonicalizers')
 def native_offer(self,A,param,P,B):
  # Training evaluates actual dormant readout too; gate0 deployment
  # does not need to compute it. No current observed byte passed.
  T=param(('bridge','readout'))
  if not isinstance(T,Transaction)or T.validate(self.P,True)!=(option(LAW),):raise ValueError('proper optional readout')
  (v,)=T.run(self.P,prefix_args(P),A,param,self.ABSENT,True)
  if self.continuous and (B.prob(256)or v.present and v.value.prob(256)):raise ValueError('continuous raw tape has no STOP')
  return v.value if v.present else None
 def prediction(self,A,param,P,B):
  gate=param(('bridge','gate'))
  if not isinstance(gate,Gate):raise ValueError('actual learned gate')
  if self.continuous and B.prob(256):raise ValueError('continuous raw tape has no STOP')
  if not gate.a:return B
  return gate.law(B,self.native_offer(A,param,P,B))
 def advance(self,A,param,e):
  policy=param(('bridge','policy'))
  if not isinstance(policy,EffectPolicy):raise ValueError('actual learned effect policy')
  f,i=policy.action(e)
  if f!=e.map_id:raise AssertionError('old projection unchanged at neutral cover')
  if i:
   T=param(('effect',i))
   if not isinstance(T,Transaction)or T.O:raise ValueError('typed state transaction')
   T.run(self.E,event_args(e),A,param,self.ABSENT)
  # Caller commits access once; no partial semantic writes on refusal.

class CoverUnit(Unit):
 """NCP raw-law extension adapter for a real decoded typed transaction
 bank. Factory/parameter registry are trusted installed ABI and carry
 actual physical code; not arbitrary callable from the checkpoint.
 """
 ready_in=(LAW,EVENT);ready_out=(LAW,)
 def __init__(self,engine,initial,access_factory,param):
  self.C=engine;self._init=initial;self.access=access_factory;self.param=param
 def init(self):return self._init()
 def prepare(self,s,o,r):
  B,E=r;A=self.access(s)
  return(self.C.prediction(A,self.param,E.prefix(),B),)
 def advance(self,s,c,o,r,v):
  A=self.access(s);self.C.advance(A,self.param,r[1].resolve(c));return A.finish()

def rat(x):
 if isinstance(x,bool)or not isinstance(x,Rational):raise ValueError('exact rational')
 return F(x)
def exact_ratio(p,q,rate):
 p=rat(p);t=rat(rate)
 if not 0<p<=1 or not 0<=t<1:raise ValueError('actual base/positive reserve')
 if q is None:return F(1)
 q=rat(q)
 if not 0<=q<=1:raise ValueError('actual proper head target')
 return 1+t*(q/p-1)
def derivative_at_zero(records):
 """Actual fixed deterministic cover trajectory; groups are
 (positive old target p, actual Q target or None unavailable, count).
 Not valid for gate-dependent hidden transition/effect law."""
 d=F(0)
 for p,q,n in records:
  if type(n)is not int or n<0:raise ValueError('actual occurrence count')
  p=rat(p)
  if not 0<p<=1:raise ValueError('actual base')
  if q is None:continue
  q=rat(q)
  if not 0<=q<=1:raise ValueError('actual probability')
  d+=n*(q/p-1)
 return d
def paid_ticks(records,gate,old_cp,new_cp,bits):
 """Exact directed source gain interval; caller supplies actual
 whole candidate decoded CP and all-use trajectory groups."""
 if type(old_cp)is not bytes or type(new_cp)is not bytes or type(bits)is not int or bits<0:raise ValueError('actual whole CP/directed tick scale')
 lo=hi=0
 for p,q,n in records:
  if type(n)is not int or n<0:raise ValueError('actual occurrence count')
  a,b=ticks(exact_ratio(p,q,gate.rate),bits);lo+=n*a;hi+=n*b
 fee=8*(len(new_cp)-len(old_cp))*(1<<bits)
 return lo-fee,hi-fee
def support_upper(groups,rate_upper,min_extra_bytes,bits):
 """Safe fixed-cover possible availability union upper. groups
 contain actual old target p and count for EVERY possibly active
 readout site. Unknown correlations ignored only optimistically.
 NOT a bound for arbitrary edits to old finite projection/renewal.
 """
 r=rat(rate_upper)
 if not 0<=r<=1 or type(min_extra_bytes)is not int or type(bits)is not int or bits<0:raise ValueError('declared bound')
 U=0
 for p,n in groups:
  p=rat(p)
  if type(n)is not int or n<0 or not 0<p<=1:raise ValueError('actual old target/count')
  U+=n*ticks(1+r*(1/p-1),bits)[1]
 return U-8*min_extra_bytes*(1<<bits)


class TouchedCandidateCell(RuntimeError):
 """Gate-line shortcut not certified; retain ordinary exact replay."""
def without_candidate_cells(param,cells):
 """Use this accessor on actual dormant native_offer and shadow
 effects (including lazy target materialization) during source
 gate-line proposal, NOT on final mixture gate itself. All actual
 parameter/structure/absence accesses must be instrumented and
 cells must include EVERY value changed by candidate gating.
 If a complete deterministic trace succeeds without such reads,
 the same state and native-offer trace holds for every candidate
 differing only in those cells: first differing read impossible.
 If touched, no statement about likelihood; exact dynamic fallback.
 """
 C=frozenset(cells)
 def read(k):
  if k in C:raise TouchedCandidateCell(k)
  return param(k)
 return read

