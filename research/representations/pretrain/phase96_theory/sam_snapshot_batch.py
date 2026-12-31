"""Exact one-prefix snapshot batch, independent of SAM implementation.
Caller supplies actual immutable suffix-link Euler bounds and endpoint ranks.
"""
import ctypes as C
from pathlib import Path
from time import perf_counter
U=C.c_uint64;UI=C.c_uint32;Z=C.c_void_p
class Unresolved(RuntimeError):pass
class State(C.Structure):_fields_=[("open",U),("close",U),("total",U)]
class Query(C.Structure):_fields_=[("state",UI),("m",UI),("r",U)]
class Out(C.Structure):_fields_=[("count",U),("total",U)]
class Stats(C.Structure):
 _fields_=[(k,U)for k in ("route","bytes","recent","states","queries","levels","sort_comparisons","sort_moves","binary_queries",
 "direct_visits","slice_visits","wavelet_updates","wavelet_queries","named_peak","proxy_direct","proxy_sorted","proxy_wavelet")]+[(k,C.c_double)for k in ("prepare_seconds","query_seconds","total_seconds")]
assert tuple(map(C.sizeof,(State,Query,Out,Stats)))==(24,16,16,160)
def ui(x):
 if type(x)is not int or not 0<=x<1<<32:raise ValueError("u32")
 return x
def u(x):
 if type(x)is not int or not 0<=x<1<<64:raise ValueError("u64")
 return x
class SnapshotBatch:
 def __init__(self,lib):
  self.lib=C.CDLL(str(Path(lib).resolve()));self.f=self.lib.sam_snapshot_batch
  self.f.restype=C.c_int;self.f.argtypes=[U,U,Z,U,Z,U,Z,U,U,C.c_double,C.c_int,Z,Z]
 def run(self,t,K,recent,states,queries,memory,seconds,route="auto"):
  """recent iterable (exclusive_end, Euler terminal rank), every end
  e>max(0,t-K) exactly once. states unique by caller state identity,
  actual (open_rank, close_rank, total_end_count). queries (state index,
  m, virtual length r). No mutation until return. Refusal unresolved.
  """
  start=perf_counter();ui(t);u(K);u(memory)
  if not K or not memory or seconds<=0:raise ValueError("resources")
  n=min(t,K);V=len(states);Q=len(queries)
  if 8*n+24*V+32*Q>memory:raise Unresolved("snapshot packet cap")
  R=(U*n)();seen=bytearray(n)
  for e,r in recent:
   age=t-ui(e)
   if not 0<=age<n or seen[age]:raise ValueError("recent endpoint chronology")
   R[age]=u(r);seen[age]=1
  if not all(seen):raise ValueError("recent endpoint coverage")
  # Exact caller-owned ordinal packet; distinct ranks should hold.
  # Sorted native route independently checks this invariant.
  A=(State*V)(*(State(u(a),u(b),u(c))for a,b,c in states))
  B=(Query*Q)(*(Query(ui(v),ui(m),u(r))for v,m,r in queries))
  P=(Out*Q)();s=Stats();route={"auto":0,"direct":1,"sorted":2,"wavelet":3}[route]
  prep=perf_counter()-start
  if prep>=seconds:raise Unresolved("snapshot packet prep deadline")
  rc=self.f(t,K,R,n,A,V,B,Q,memory,seconds-prep,route,P,C.byref(s))
  if rc:raise Unresolved(("snapshot native",rc))
  result=tuple((int(x.count),int(x.total))for x in P);st={k:getattr(s,k)for k,v in s._fields_}
  st.update(python_packet_seconds=prep,full_seconds=perf_counter()-start)
  return result,st
 def sam(self,S,t,K,requests,memory,seconds,route="auto"):
  """Duck-typed exact SuffixSAM reference adapter. Request (v,m,r);
  S.bound(v) and S.recent_ranks() must describe THIS committed prefix.
  """
  start=perf_counter();D={};bounds=[];queries=[]
  for v,m,r in requests:
   if not v:raise ValueError("nonempty SAM substring state")
   if v not in D:
    D[v]=len(bounds);a,b,c=S.bound(v);bounds.append((a,b+1,c)) # reference exit inclusive; native half-open
   queries.append((D[v],m,r))
  recent=S.recent_ranks();prep=perf_counter()-start
  if prep>=seconds:raise Unresolved("SAM packet prep deadline")
  q,st=self.run(t,K,recent,bounds,queries,memory,seconds-prep,route)
  st.update(sam_packet_seconds=prep,full_seconds=perf_counter()-start)
  return q,st
