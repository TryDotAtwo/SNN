"""Actual DGR directed selected-set/cross-moment stream, same observer.
Immutable source and causal schedule provenance are caller contracts.
All costs and partial outputs explicit. No raw file loader.
"""
import ctypes as C,resource,sys,math
from dataclasses import dataclass
from time import perf_counter
from semantic_shared_renewal_io import U,Z,R,structure,Unresolved
from frozen_context_native import u
from dgr_online import NativeDGRReplay
from dgr_target_ledger import LedgerStats,_hard_cap,_head,_remain,_frames,Refused

class Mask(C.Structure):_fields_=[("a",U*4)]
class Plan(C.Structure):_fields_=[(k,U)for k in ("first","n","mfirst","mn","emit")]
class Moment(C.Structure):_fields_=[(k,U)for k in ("a","b","joint","slot","weight")]
class Range(C.Structure):_fields_=[(k,U)for k in ("begin","end","plan")]
class Word(C.Structure):
 _fields_=[("lo",U),("hi",U)]
 def integer(self):return int(self.lo)+(int(self.hi)<<64)
class Acc(C.Structure):
 _fields_=[(k,R)for k in ("pA","pB","pAB","pApB","oApB","oBpA")]+[(k,Word)for k in ("mass","oA","oB","oAB")]+[("updates",U)]
class Stats(C.Structure):
 _fields_=[("old",LedgerStats)]+[(k,U)for k in ("ranges","plans","features","moments","slots",
 "requested_events","requested_queries","events_done","queries_done","moment_updates","selected_target_rows",
 "direct_events","shared_events","route_probes","base_set_evals","byte_queries",
 "local_weight_scans","local_weight_searches","shared_sums","route_direct_units","route_shared_units","scratch_bytes",
 "full_targets","selected_targets","queries_delivered","selected_delivered","events_delivered","chunks","streamed")]+[(k,C.c_double)for k in ("prepare_seconds","query_seconds","moment_seconds","observe_seconds")]
assert [C.sizeof(q)for q in(Mask,Plan,Moment,Range,Acc,Stats)]==[32,40,40,24,264,440]
Sink=C.CFUNCTYPE(C.c_int,Z,U,U,U,U,Z,U,Z)
ALL=(1<<256)-1
def byte_set(values):
 z=0
 for y in values:
  if type(y)is not int or not 0<=y<256:raise ValueError("actual byte set")
  z|=1<<y
 return z
def _mask(n):
 if type(n)is not int or not 0<=n<=ALL:raise ValueError("actual 256-bit membership mask")
 return n
def floor_r32(pair,M):
 """Certified integer floor of M*p, not a midpoint. Ambiguous
 endpoints require an actual exact replay or explicit refusal."""
 if type(M)is not int or M<0:raise ValueError("actual nonnegative residual scale")
 def f(z):
  m,e=z
  if not m:return 0
  a=int(m)*M
  return (a<<e)if e>=0 else 0 if -e>=a.bit_length() else a>>(-e)
 lo,hi=map(f,pair)
 if lo!=hi:raise Unresolved("quantized base floor not certified by directed interval")
 return lo
@dataclass(frozen=True)
class Pair:
 A:int;B:int;slot:int;weight:int=1
@dataclass(frozen=True)
class Query:
 # Pair recipes add A,B,A&B to plan. emit exports all distinct
 # masks in canonical local GLOBAL ID order, see plan_masks.
 masks:tuple=();pairs:tuple=();emit:bool=True

class Schedule:
 """Packed arbitrary sorted disjoint ranges [begin,end).
 One range covers all bytes for one fixed query. Any singleton range
 is a sparse event. Same plan reused across docs. Actual causal
 schedule (or FIT-only proposal) external, no inferred task labels.
 """
 def __init__(self,raw,offsets,plans,ranges,memory,seconds,*,physical=None,physical_limit=None):
  t=perf_counter();end=t+seconds
  if type(memory)is not int or memory<=0 or not math.isfinite(seconds)or seconds<=0:raise ValueError("actual schedule resources")
  self.raw=raw;self.offsets=_frames(raw,offsets);self.N=len(raw)
  cap=_hard_cap(physical_limit,physical);_,start_as=_head(cap,physical)
  F=[];ids={};refs=[];P=[];M=[];G=[];self.slots=self.events=self.queries=self.updates=self.max_emit=0
  def bound(extra=0):
   z=32*len(F)+8*len(refs)+40*len(P)+40*len(M)+24*len(G)+extra
   if z>memory or z>sys.maxsize:raise Unresolved("actual selected packed schedule cap")
   _remain(end);return z
  def intern(f):
   if f not in ids:bound(32);ids[f]=len(F);F.append(f)
   return ids[f]
  # Actual Python construction scratch under hard AS, packed exact
  # payload separately admitted. No full dense 256*N law.
  for q in plans:
   if not isinstance(q,Query)or type(q.emit)is not bool:raise ValueError("actual query plan")
   masks=set();pm=[];seen=set()
   for z in q.masks:masks.add(_mask(z));_remain(end)
   for z in q.pairs:
    if not isinstance(z,Pair)or type(z.slot)is not int or z.slot<0 or type(z.weight)is not int or not 1<=z.weight<1<<64 or z.slot in seen:raise ValueError("unique moment destination per event")
    a,b=_mask(z.A),_mask(z.B);seen.add(z.slot);masks.update((a,b,a&b));pm.append(z);self.slots=max(self.slots,z.slot+1);u(self.slots);_remain(end)
   if not masks or not q.emit and not pm:raise ValueError("actual nonempty plan")
   local=sorted(intern(f)for f in sorted(masks));lookup={v:j for j,v in enumerate(local)}
   bound(40+8*len(local)+40*len(pm));P.append((len(refs),len(local),len(M),len(pm),int(q.emit)));refs.extend(local)
   for z in sorted(pm,key=lambda m:m.slot):M.append((lookup[ids[z.A]],lookup[ids[z.B]],lookup[ids[z.A&z.B]],z.slot,z.weight))
  last=0
  for a,b,j in ranges:
   if any(type(v)is not int for v in(a,b,j))or not 0<=last<=a<b<=self.N or not 0<=j<len(P):raise ValueError("actual sorted disjoint ranges")
   H=b-a;m=P[j][1]*P[j][4];self.events+=H;self.queries+=H*m;self.updates+=H*P[j][3];self.max_emit=max(self.max_emit,m);last=b
   for v in(self.events,self.queries,self.updates):u(v)
   bound(24);G.append((a,b,j))
  payload=bound();_head(cap,physical,payload)
  self._F=(Mask*len(F))(*(Mask((U*4)(*((z>>(64*j))&((1<<64)-1)for j in range(4))))for z in F))
  self._refs=(U*len(refs))(*refs);self._P=(Plan*len(P))(*(Plan(*z)for z in P))
  self._M=(Moment*len(M))(*(Moment(*z)for z in M));self._G=(Range*len(G))(*(Range(*z)for z in G))
  self.nbytes=sum(C.sizeof(z)for z in(self._F,self._refs,self._P,self._M,self._G))
  self.scratch_bytes=72*len(P)+32*max((p[1]for p in P),default=0)+264*max((p[3]for p in P),default=0)+32*256
  if self.nbytes!=payload:raise ArithmeticError("actual packed schedule extent")
  _,finish_as=_head(cap,physical);self.prepare_seconds=perf_counter()-t;_remain(end)
  self.receipt=dict(events=self.events,queries=self.queries,moment_updates=self.updates,slots=self.slots,
   ranges=len(G),plans=len(P),masks=len(F),moment_recipes=len(M),max_emit=self.max_emit,packet_bytes=payload,native_scratch_bytes=self.scratch_bytes,
   full_seconds=self.prepare_seconds,seconds_contract=seconds,actual_as_start=start_as,actual_as_end=finish_as,
   physical_as_limit=cap,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 def bind(self,raw,O):
  if raw is not self.raw or tuple(O)!=self.offsets:raise ValueError("nonidentical selected source/framing")
  return self
 def plan_masks(self,j):
  if type(j)is not int or not 0<=j<len(self._P):raise IndexError("actual plan")
  p=self._P[j]
  return tuple(sum(int(v)<<(64*k)for k,v in enumerate(self._F[self._refs[p.first+i]].a))for i in range(p.n))
 def positions(self,limit=None):
  remaining=self.events if limit is None else limit
  if type(remaining)is not int or not 0<=remaining<=self.events:raise ValueError("actual selected event extent")
  for g in self._G:
   k=min(remaining,g.end-g.begin)
   for i in range(g.begin,g.begin+k):yield i,int(g.plan)
   remaining-=k
   if not remaining:break
 def extent(self,full,qcapacity,scapacity,bits):
  N=self.N
  return N+8*len(self.offsets)+self.nbytes+32*(qcapacity+scapacity+int(full)*N)+(8*(N+1)if bits else 0)+264*self.slots+C.sizeof(Stats)

def _view(A,n):
 return memoryview(b"")if A is None else memoryview(A).cast("B")[:n].toreadonly()
class Result:
 def __init__(self,cp,S,full,selected,bits):
  self.cp=cp;self.schedule=S;self.raw=S.raw;self.offsets=S.offsets;self.N=S.N
  self.full_requested=full;self.selected_requested=selected;self.bits=bits;self.streamed=False
  self._Q=self._S=self._T=self._P=self._A=None
  self.events_done=self.queries_done=self.target_rows=self.selected_rows=self.prefix_rows=0
  self.acc_valid=self.prefix_initialized=self.complete=False;self.receipt={}
 @property
 def queries(self):return _view(self._Q,32*self.queries_done)
 @property
 def selected_targets(self):return _view(self._S,32*self.selected_rows)
 @property
 def targets(self):return _view(self._T,32*self.target_rows if self.full_requested else 0)
 @property
 def upper_prefix(self):return _view(self._P,8*(self.prefix_rows+1)if self.prefix_initialized else 0).cast("Q")
 @property
 def accumulators(self):return _view(self._A,264*self.schedule.slots if self.acc_valid else 0)
 @property
 def nbytes(self):return 32*self.target_rows if self.full_requested and self._T is not None else 0
 @property
 def targets_complete(self):return self.full_requested and self.complete
 @property
 def prefix_complete(self):return bool(self.bits and self.complete)
 def flat(self,i):
  (m,e),(n,f)=self.pair(i);return m,e,n,f
 def pair(self,i):
  if type(i)is not int or not 0<=i<self.target_rows or self._T is None:raise IndexError("valid full actual target")
  return self._T[i].pair()
 def selected_pair(self,i):
  if type(i)is not int or not 0<=i<self.selected_rows or self._S is None:raise IndexError("valid selected actual target")
  return self._S[i].pair()
 def query_pair(self,i):
  if type(i)is not int or not 0<=i<self.queries_done or self._Q is None:raise IndexError("valid selected set query")
  return self._Q[i].pair()
 def moment(self,i):
  if not self.acc_valid or type(i)is not int or not 0<=i<self.schedule.slots:raise IndexError("valid directed moment slot")
  a=self._A[i]
  return dict(**{k:getattr(a,k).pair()for k in("pA","pB","pAB","pApB","oApB","oBpA")},
   **{k:getattr(a,k).integer()for k in("mass","oA","oB","oAB")},updates=int(a.updates))
 def events(self):
  if self.streamed:raise Unresolved("streamed per-event output was consumed synchronously, not retained")
  at=0
  for e,(i,j)in enumerate(self.schedule.positions(self.events_done)):
   p=self.schedule._P[j];n=p.n*p.emit
   yield i,j,self.selected_pair(e)if self.selected_requested else (self.pair(i)if self.full_requested else None),at,n
   at+=n
  if at!=self.queries_done:raise ArithmeticError("valid event query extent")
 def bind(self,cp,raw,O):
  if cp!=self.cp:raise ValueError("actual old DGR CP mismatch")
  self.schedule.bind(raw,O);return self
 def upper(self,d,a,b):
  if any(type(x)is not int for x in(d,a,b))or not 0<=d<len(self.offsets)-1 or not 0<=a<=b<=self.offsets[d+1]-self.offsets[d]:raise ValueError("actual doc interval")
  x=self.offsets[d]+a;y=self.offsets[d]+b
  if not self.prefix_initialized or y>self.prefix_rows:raise Unresolved("valid directed prefix unavailable")
  return int(self._P[y])-int(self._P[x])
 @property
 def raw_upper(self):
  if not self.prefix_initialized or self.prefix_rows!=self.N or not self.complete:raise Unresolved("complete selected prefix unavailable")
  return int(self._P[self.N])
 def require_complete(self,prefix=None):
  if not self.complete or prefix and (not self.full_requested or not self.bits):raise Unresolved(("DGR selected ledger incomplete",self.receipt))
  return self
 def close(self):
  # External views pin actual storage until their own lifetime ends.
  self._Q=self._S=self._T=self._P=self._A=None
  self.events_done=self.queries_done=self.target_rows=self.selected_rows=self.prefix_rows=0
  self.acc_valid=self.prefix_initialized=self.complete=False

def export(lib,cp,raw,offsets,schedule,memory,seconds,*,full_targets=False,selected_targets=True,prefix_bits=None,
           cache_bytes=0,physical=None,physical_limit=None,route="auto",sink=None,stream_bytes=None):
 """One actual DGR interval source pass. full_targets+prefix_bits
 fuses initial ledger when query plan known. Already-exported target
 p alone cannot reconstruct arbitrary other bytes (pending state);
 new schedule needs one pass, no silent stale reconstruction.

 sink(event_start,event_count,query_start,query_count,query_view,
      selected_target_view) consumes one borrowed read-only packed
 chunk synchronously, returns None/True on success. Views are valid
 ONLY during that callback; retention requires caller-charged copies.
 An explicit actual stream_bytes budget determines maximum capacity
 from actual widest emitted event. Failed callback => partial; no
 replay or redraw. Caller's sink work included in wall and hard AS.
 """
 t=perf_counter();end=t+seconds;bits=0 if prefix_bits is None else prefix_bits
 if type(cp)is not bytes or not cp.startswith((b"DGR1",b"DPR1"))or not isinstance(schedule,Schedule)or type(memory)is not int or memory<=0 or not math.isfinite(seconds)or seconds<=0 or type(cache_bytes)is not int or cache_bytes<0 or type(bits)is not int or bits not in(0,)and not 2<=bits<=55 or type(full_targets)is not bool or type(selected_targets)is not bool:raise ValueError("actual DGR selected export contract")
 if sys.byteorder!="little":raise Unresolved("actual little endian R32 ABI")
 rt={"auto":0,"direct":1,"shared":2}.get(route)
 if rt is None:raise ValueError("actual selected route")
 S=schedule.bind(raw,offsets);N=S.N;docs=len(S.offsets)-1;out=Result(cp,S,full_targets,selected_targets,bits)
 obs=None;native=None;preparation=None;failure=None;as_snap={};times={};observer_cap=observer_initial_cap=total_named=ext=0
 sink_failure=False;sink_seconds=0.;sink_calls=0;chunk_fallback=False;out.streamed=sink is not None
 qcap=S.queries;scap=S.events if selected_targets else 0
 if sink is not None:
  if not callable(sink)or type(stream_bytes)is not int or stream_bytes<=0:raise ValueError("actual bounded synchronous stream contract")
  maxevent=S.max_emit+int(selected_targets)
  if not maxevent or not(qcap+scap):raise ValueError("no requested emitted records to stream")
  event_capacity=stream_bytes//(32*maxevent)
  if not event_capacity:raise Unresolved("stream cap smaller than one actual widest event")
  qcap=min(qcap,S.max_emit*event_capacity);scap=min(scap,event_capacity)
 elif stream_bytes is not None:raise ValueError("stream bytes requires actual sink")
 @Sink
 def deliver(ctx,e0,en,q0,qn,qp,sn,sp):
  nonlocal sink_failure,sink_seconds,sink_calls
  try:
   start=perf_counter();sink_calls+=1
   # Borrowed native-owned output buffers; no hidden full copy.
   Q=_view((R*qn).from_address(qp),32*qn)if qn else memoryview(b"")
   T=_view((R*sn).from_address(sp),32*sn)if sn else memoryview(b"")
   answer=sink(int(e0),int(en),int(q0),int(qn),Q,T)
   if answer is not None and answer is not True:
    sink_failure=True;return 1
   # Telemetry/consumer failure is itself unacknowledged delivery.
   # Never let Python allocation exceptions escape a ctypes callback.
   sink_seconds+=perf_counter()-start;return 0
  except BaseException:
   sink_failure=True;return 1
 try:
  cap=_hard_cap(physical_limit,physical);head,as_snap["initial"]=_head(cap,physical)
  already=N+S.nbytes;total_named=min(u(memory),head+already)
  # Streaming: reserve only one widest event initially, prepare the
  # actual observer once, then size the output chunk from its actual
  # resident named payload and remaining physical/declared headroom.
  # The explicit stream_bytes is an upper cap, not an invented split.
  if out.streamed:
   minbytes=32*(min(S.queries,S.max_emit)+int(bool(scap)))
   fixed=S.extent(full_targets,0,0,bits);ext=fixed
   needed=fixed-already+minbytes+S.scratch_bytes
  else:
   ext=S.extent(full_targets,qcap,scap,bits);needed=ext-already+S.scratch_bytes
  if already+needed>=total_named or ext>sys.maxsize or needed>head:raise Unresolved("actual selected output/combined packet cap")
  _head(cap,physical,needed);q=perf_counter()
  O=(U*len(S.offsets))(*S.offsets);out._T=(R*N)()if full_targets else None
  out._P=(U*(N+1))()if bits else None;out._A=(Acc*S.slots)()
  if not out.streamed:out._Q=(R*qcap)();out._S=(R*scap)()if selected_targets else None
  times["allocation_seconds"]=perf_counter()-q
  head,as_snap["after_fixed_buffers"]=_head(cap,physical)
  reserve=minbytes if out.streamed else 0
  observer_initial_cap=min(total_named-ext-reserve,head-reserve)
  if observer_initial_cap<=S.scratch_bytes:raise Unresolved("actual selected observer/scratch headroom")
  q=perf_counter();obs=NativeDGRReplay(lib,cp,observer_initial_cap,_remain(end),horizon=N,cache_bytes=cache_bytes,route="interval")
  times["observer_prepare_seconds"]=perf_counter()-q;preparation=obs.preparation
  head,as_snap["after_observer_prepare"]=_head(cap,physical)
  resident=preparation["named"]+preparation["base_named"]
  if out.streamed:
   # Largest bounded event-capacity permitted by the actual current
   # fixed resident and the consumer's declared maximum chunk.
   avail=min(stream_bytes,total_named-fixed-resident-S.scratch_bytes,head-S.scratch_bytes)
   event_capacity=avail//(32*maxevent)
   if event_capacity<1:raise Unresolved("actual remaining chunk capacity after observer preparation")
   qcap=min(S.queries,S.max_emit*event_capacity);scap=min(S.events,event_capacity)if selected_targets else 0
   q=perf_counter()
   def allocate_chunk(qc,sc):
    z=S.extent(full_targets,qc,sc,bits)
    _head(cap,physical,32*(qc+sc)+S.scratch_bytes)
    out._Q=(R*qc)();out._S=(R*sc)()if selected_targets else None
    h,where=_head(cap,physical)
    bound=min(observer_initial_cap,total_named-z,resident+h)
    if resident+S.scratch_bytes>bound:raise Unresolved("actual chunk resident plus complete native scratch")
    return z,h,where
   try:ext,head,as_snap["after_chunk_buffers"]=allocate_chunk(qcap,scap)
   except (Unresolved,Refused,MemoryError):
    # Actual large-buffer admission failed BEFORE any observation.
    # Exact minimum one-widest-event fallback, same prepared observer;
    # no arbitrary shrink factor, raw replay or lost candidate law.
    out._Q=out._S=None
    smallest=(min(S.queries,S.max_emit),int(selected_targets and S.events>0))
    if (qcap,scap)==smallest:raise
    qcap,scap=smallest;chunk_fallback=True
    _remain(end);ext,head,as_snap["after_chunk_buffers"]=allocate_chunk(qcap,scap)
   times["chunk_allocation_seconds"]=perf_counter()-q
  observer_cap=min(observer_initial_cap,total_named-ext,resident+head)
  if resident+S.scratch_bytes>observer_cap:raise Unresolved("actual resident plus complete native scratch")
  _remain(end)
  f=obs.lib.dgr_selected_ledger;f.restype=C.c_int
  f.argtypes=[Z,Z,U,Z,U,Z,U,Z,U,Z,U,Z,U,Z,U,Z,U,Z,U,Z,U,Z,U,C.c_uint,Z,U,Sink,Z,U,C.c_double,C.c_uint,Z]
  z=Stats();q=perf_counter()
  rc=f(obs.h,C.c_char_p(raw),N,O,docs,S._F,len(S._F),S._refs,len(S._refs),S._P,len(S._P),S._M,len(S._M),S._G,len(S._G),
       out._Q,qcap,out._S,scap,out._T,N if full_targets else 0,
       out._P,N+1 if bits else 0,bits,out._A,S.slots,deliver if sink is not None else Sink(),None,ext+observer_cap,_remain(end),rt,C.byref(z))
  times["native_export_seconds"]=perf_counter()-q
  if rc:raise Unresolved(("DGR selected ABI refusal",rc))
  a=z.old;native=dict(old=structure(a),**{k:getattr(z,k)for k,T in z._fields_[1:]})
  npacket=N if full_targets else 0;spacket=S.events if selected_targets else 0
  if (a.requested,a.capacity,a.docs_requested,a.prefix_bits)!=(N,npacket,docs,bits)or not 0<=a.targets_written<=a.committed<=N or not 0<=a.docs_done<=docs or not 0<=a.prefix_rows<=a.targets_written:raise ArithmeticError("actual selected old receipt")
  if a.reason!=1:
   if (z.requested_events,z.requested_queries)!=(S.events,S.queries)or not 0<=z.events_done<=S.events or not 0<=z.queries_done<=S.queries or not 0<=z.moment_updates<=S.updates or not 0<=z.selected_target_rows<=spacket or selected_targets and z.selected_target_rows!=z.events_done:raise ArithmeticError("actual event/moment receipt")
   if not 0<=z.events_delivered<=z.events_done or not 0<=z.queries_delivered<=z.queries_done or not 0<=z.selected_delivered<=z.selected_target_rows or bool(z.streamed)!=out.streamed:raise ArithmeticError("actual delivered chunk extent")
   if a.external_bytes!=ext or a.named_limit!=ext+observer_cap or max(a.resident_start+a.base_named_start,a.resident_end+a.base_named_end)+ext+z.scratch_bytes>a.named_limit:raise ArithmeticError("actual combined named receipt")
   if not a.reason and (a.targets_written,a.committed,a.docs_done,z.events_done,z.queries_done,z.moment_updates,z.selected_target_rows)!=(N,N,docs,S.events,S.queries,S.updates,spacket):raise ArithmeticError("incomplete selected receipt marked complete")
   if not a.reason and (z.events_delivered,z.queries_delivered,z.selected_delivered)!=(S.events,S.queries,spacket):raise ArithmeticError("incomplete delivered chunks marked complete")
   if bits and not a.prefix_reason and a.prefix_rows!=N:raise ArithmeticError("incomplete prefix marked complete")
   out.events_done=int(z.events_done);out.queries_done=int(z.queries_done);out.target_rows=int(a.targets_written)
   out.selected_rows=int(z.selected_target_rows);out.prefix_rows=int(a.prefix_rows);out.acc_valid=True;out.prefix_initialized=bool(bits)
  _,as_snap["after_export"]=_head(cap,physical)
  if a.reason:failure=("native_preflight"if a.reason==1 else "native_endpoint_invalid"if a.reason==3 else "native_partial_refusal")
  if sink_failure:failure='selected sink or callback resource refusal'
  if bits and a.prefix_reason:failure=failure or ("native_prefix_refused_"+str(a.prefix_reason))
 except (Unresolved,Refused,MemoryError,OSError,AttributeError)as e:failure=str(e)or type(e).__name__
 finally:
  q=perf_counter()
  if obs is not None:
   try:obs.close()
   except (Unresolved,Refused,MemoryError,OSError)as e:failure=failure or ("native close refused: "+str(e))
  times["observer_close_seconds"]=perf_counter()-q
 if not out.acc_valid:out.close()
 if out.streamed:out._Q=out._S=None # consumed; no retained per-event packet
 try:
  if "initial"in as_snap:_,as_snap["after_close"]=_head(cap,physical)
 except (Unresolved,Refused)as e:failure=failure or str(e)
 wall=perf_counter()-t
 if wall>seconds:failure=failure or "actual complete wall deadline exceeded"
 out.complete=bool(native is not None and not native["old"]["reason"] and not native["old"]["prefix_reason"] and not failure)
 out.receipt=dict(scope="actual fixed-source DGR set/moment intervals",complete=out.complete,failure=failure,requested=N,docs=docs,
  events_done=out.events_done,queries_done=out.queries_done,validated_target_rows=out.target_rows,
  valid_full_target_bytes=0 if not full_targets else 32*out.target_rows,valid_selected_target_bytes=0 if out.streamed else 32*out.selected_rows,
  valid_query_bytes=0 if out.streamed else 32*out.queries_done,
  streamed=out.streamed,query_capacity=qcap,selected_capacity=scap,sink_seconds=sink_seconds,sink_calls=sink_calls,chunk_minimum_fallback=chunk_fallback,valid_accumulator_bytes=264*S.slots if out.acc_valid else 0,
  valid_prefix_bytes=8*(out.prefix_rows+1)if out.prefix_initialized else 0,caller_packet_bytes=ext,
  combined_named_limit=ext+observer_cap if observer_cap else total_named,observer_named_cap=observer_cap,observer_initial_named_cap=observer_initial_cap,
  source_schedule=S.receipt,physical_as_limit=None if "initial"not in as_snap else cap,actual_as_snapshots=as_snap,
  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,seconds_contract=seconds,full_seconds=wall,
  full_new_schedule_plus_export_seconds=wall+S.prepare_seconds,timing=times,native=native,requested_route=route,preparation=preparation,
  cap_scope="native packet/scratch capacities + installed AS; soft deadline, hard wall external watchdog")
 return out
