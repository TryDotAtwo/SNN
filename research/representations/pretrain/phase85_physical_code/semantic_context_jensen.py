"""Group-additive certified expected log likelihood gain under a frozen posterior."""
import ctypes as C
from array import array
from semantic_context_copy_dual import U,I,UI,Z,R,gate,u64,structure,Unresolved
from semantic_context_multi import Offer

class Word(C.Structure):
 _fields_=[("lo",U),("hi",I)]
 def integer(self):return (int(self.hi)<<64)|int(self.lo)
class Bound(C.Structure):
 _fields_=[("lower",Word),("upper",Word),("finite",U)]
 def pair(self):
  return (self.lower.integer(),self.upper.integer())if self.finite else None
class Stats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","groups","offers","channels","runs","terms","row_lanes","products","logs","cache_hits","wide_ratios","named")]+[("seconds",C.c_double)]
assert C.sizeof(Word)==16 and C.sizeof(Bound)==40 and C.sizeof(Stats)==104

def evaluate(P,multi,offers,profile,groups,tick_bits,cache_entries,memory,seconds):
 """offers: sequence (tickets,a,b). Each lane applies its whole row at
 all source positions, returned Q gain grouped by exact profile ID.
 Select different lane per group for exact additive expected-log Q
 of that rowwise combination. A None cell is Q=-infinity. The upper
 endpoint is *only* an expected-log upper, not a marginal score upper.
 Actual whole checkpoint fee is external (need not be additive).
 """
 if not P.h or multi.bank is not P.bank:raise Unresolved("frozen posterior/source mismatch")
 ix,available=multi.ready(memory);N=P.plan["bytes"];G=u64(groups);cache=u64(cache_entries)
 if not G or type(tick_bits)is not int or not 1<=tick_bits<=55:raise ValueError("Jensen groups/precision")
 if len(profile)!=N:raise ValueError("profile row count")
 rows=[];v=[]
 for u,a,b in offers:
  u=tuple(map(u64,u))
  if len(u)!=multi.R:raise ValueError("candidate ticket width")
  v.extend(u);rows.append(Offer(*gate(a,b),0))
 B=len(rows)
 if not B:raise ValueError("nonempty Jensen menu")
 # Conservative exact native named preflight runs again before its
 # internal allocations. First refuse even these external arrays.
 ext=4*N+8*multi.R*B+24*B+40*B*(G+1)+24*cache
 if ext>available:raise Unresolved("Jensen external payload")
 # Input array can be reused without copy for ctypes uint32.
 if isinstance(profile,C.Array) and profile._type_==UI:Q=profile
 else:
  raw=array("I",profile)
  if raw.itemsize!=4:raise ValueError("native uint32")
  Q=(UI*N).from_buffer(raw)
 T=(U*len(v))(*v);A=(Offer*B)(*rows);out=(Bound*(G*B))();total=(Bound*B)();s=Stats()
 f=P.lib.sio_context_jensen;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,Z,U,Z,U,U,C.c_uint,U,U,C.c_double,Z,Z,Z]
 rc=f(P.h,ix,multi.R,T,A,B,Q,N,G,tick_bits,cache,available,seconds,out,total,C.byref(s))
 if rc:raise Unresolved(("grouped Jensen",rc))
 return tuple(tuple(out[j*B+k].pair()for k in range(B))for j in range(G)),tuple(x.pair()for x in total),dict(structure(s),tick_bits=tick_bits)

def log_bounds(lib,values,tick_bits):
 """Control-oriented scalar exact R32 endpoint logs."""
 a=tuple(values);X=(R*len(a))(*a);Y=(Bound*len(a))()
 f=lib.sio_context_jensen_log;f.restype=C.c_int;f.argtypes=[Z,U,C.c_uint,Z]
 if f(X,len(a),tick_bits,Y):raise Unresolved("directed log")
 return tuple(x.pair()for x in Y)
