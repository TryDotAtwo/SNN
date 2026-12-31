"""Additive multi-channel exact native donor score and ticket box upper."""
import ctypes as C
from semantic_context_copy_dual import U,I,Z,S,Score,BatchStats,Upper,structure,Unresolved,u64,fee,gate,cap

class Offer(C.Structure):
 _fields_=[("a",U),("b",U),("fee",I)]
class Bound(C.Structure):
 _fields_=[("lo",U),("hi",U),("infinite",U)]
assert C.sizeof(Offer)==C.sizeof(Bound)==24

class MultiIndex:
 def __init__(self,indices):
  self.indices=tuple(indices)
  if not self.indices:raise ValueError("nonempty equality feature bank; OFF uses zero tickets")
  self.bank=self.indices[0].bank;self.lib=self.bank.lib;self.R=len(self.indices)
  if any(x.bank is not self.bank for x in self.indices):raise ValueError("one immutable rank/source bank")
  for k,a in [("sio_context_multi_score",[Z,U,Z,Z,U,U,C.c_double,Z,Z]),("sio_context_multi_upper",[Z,U,Z,U,U,I,U,C.c_double,Z]),
              ("sio_context_wide_sum",[Z,Z,U,Z])]:
   f=getattr(self.lib,k);f.restype=C.c_int;f.argtypes=a
 def ready(self,memory):
  if not self.bank.h or not self.bank.prepared.h or any(not x.h for x in self.indices):raise Unresolved("closed multi bank")
  n=cap(memory)-self.bank.plan["named"]-self.bank.index_named-getattr(self.bank,"aux_named",0)
  if n<=0:raise Unresolved("combined native multi cap")
  return (Z*self.R)(*(x.h for x in self.indices)),n
 def score(self,offers,memory,seconds):
  ix,available=self.ready(memory);rows=[];tickets=[]
  for u,a,b,f in offers:
   u=tuple(u)
   if len(u)!=self.R:raise ValueError("ticket vector")
   tickets.extend(map(u64,u));rows.append(Offer(*gate(a,b),fee(f)))
  if not rows:raise ValueError("nonempty candidate menu")
  T=(U*len(tickets))(*tickets);A=(Offer*len(rows))(*rows);Q=(Score*len(rows))();s=BatchStats()
  rc=self.lib.sio_context_multi_score(ix,self.R,T,A,len(rows),available,seconds,Q,C.byref(s))
  if rc:raise Unresolved(("multi exact score",rc))
  return tuple(structure(x)for x in Q),structure(s)
 def upper(self,bounds,a,b,minfee,memory,seconds):
  """Adaptive whole-row box upper over globally tied ticket vectors.
  Coupled code/menu constraints relaxed; minfee actual feasible lower.
  """
  ix,available=self.ready(memory);box=[]
  for lo,hi in bounds:
   u64(lo)
   if hi is not None and u64(hi)<lo:raise ValueError("ticket interval")
   box.append(Bound(lo,0 if hi is None else hi,int(hi is None)))
  if len(box)!=self.R:raise ValueError("ticket box width")
  B=(Bound*len(box))(*box);q=Upper()
  rc=self.lib.sio_context_multi_upper(ix,self.R,B,*gate(a,b),fee(minfee),available,seconds,C.byref(q))
  if rc:raise Unresolved(("multi box upper",rc))
  return structure(q)
 def wide_sum(self,a,b):
  a=tuple(map(u64,a));b=tuple(map(u64,b))
  if len(a)!=len(b):raise ValueError("integer dot")
  A=(U*len(a))(*a);B=(U*len(b))(*b);z=(S*2)()
  if self.lib.sio_context_wide_sum(A,B,len(a),z):raise Unresolved("wide integer sum")
  return tuple(x.pair()for x in z)
