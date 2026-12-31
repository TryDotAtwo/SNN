"""Native PST1 same-law observer and generic reset-separated replay.
The actual portable code is decoded/verified by Model.read, then an
adaptive packed runtime layout is selected. Exact arbitrary-integer
reference fallback, no raw/test reads by constructor or module.
"""
import ctypes as C
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from time import perf_counter
import random
from predictive_state_operations import Model,Row
from reward_transducer_search import Reader as Codec,uv
from frozen_context_native import NativeFrozen,SessionStats,ExactFrozen,u
from semantic_shared_renewal_io import U,Z,R,structure,Unresolved

UI=C.c_uint32;NONE=(1<<32)-1;M64=(1<<64)-1
class InRow(C.Structure):_fields_=[(k,U)for k in ("base","off","n")]
class InWeight(C.Structure):_fields_=[(k,U)for k in ("byte","ticket")]
class InMap(C.Structure):_fields_=[(k,U)for k in ("tag","off","n","arg","aux")]
class InGuard(C.Structure):_fields_=[(k,U)for k in ("off","n","op")]
class Plan(C.Structure):
 _fields_=[(k,U)for k in ("states","weights","maps","map_bytes","composition_maps","guards","guard_nodes","guard_edges","state_width","op_width","route","prefix_rows","dense_bytes","own_named","base_named","peak_named","horizon","direct_query_proxy","prefix_query_proxy","dense_query_proxy","optional_refused")]+[("seconds",C.c_double)]
class Stats(C.Structure):
 _fields_=[("base",SessionStats)]+[(k,U)for k in ("queries","observed","warm","guard_queries","guard_comparisons","prefix_reads","dense_reads","map_steps","map_comparisons","interval_map","exact_word_map","big_map","unresolved_map","samples","own_named","base_named","ac","private_state","route")]
class View(C.Structure):_fields_=[(k,U)for k in ("begin","score","end","split")]+[("primary",UI),("secondary",UI)]
class Replay(C.Structure):_fields_=[(k,U)for k in ("views","views_done","requested","observed","scored","warm","reason","named_external")]+[("seconds",C.c_double)]
class Generation(C.Structure):_fields_=[(k,U)for k in ("requested","bytes","attempted","resolved","reason","mode","named_external")]+[("seconds",C.c_double)]
assert tuple(map(C.sizeof,(InRow,InWeight,InMap,InGuard,Plan,Stats,View,Replay,Generation)))==(24,16,40,24,176,216,40,72,64)
def byte(c):
 if type(c)is not int or not 0<=c<256:raise ValueError("raw byte")
 return c
def remain(end):
 q=end-perf_counter()
 if not q>0:raise Unresolved("PST consumer deadline")
 return q
def word_width(K):
 if not 0<K<=NONE:raise Unresolved("PST native uint32 count; exact reference")
 return 1 if K<=256 else 2 if K<=65536 else 4
def ui(x):
 if type(x)is not int or not 0<=x<1<<32:raise ValueError("native uint32")
 return x

@dataclass(frozen=True)
class MapPlan:
 tag:int
 n:int
 arg:int
 aux:int
 bytes:int
 work:int
def flat_plan(f,K,w):
 # A sparse constant default beats the dense array only if a strict
 # majority destination occurs. Boyer-Moore + exact recount avoids
 # arbitrary large dictionary while considering every useful constant.
 m=None;vote=0;dif=0
 for i,x in enumerate(f):
  dif+=x!=i
  if not vote:m=x;vote=1
  elif x==m:vote+=1
  else:vote-=1
 if not dif:return MapPlan(0,0,0,0,0,1)
 count=sum(x==m for x in f)
 if count==K:return MapPlan(1,0,m,0,0,1)
 q=MapPlan(4,K,0,0,w*K,1)
 for tag,n,arg in ((2,dif,0),(3,K-count,m)):
  if n and 2*w*n<q.bytes:q=MapPlan(tag,n,arg,0,2*w*n,1+n.bit_length()+1)
 return q
def original_map_words(cp):
 if cp[:4]!=b"PST1":return ()
 R=Codec(cp);R.raw(4);R.word();R.raw(1);K=R.uint()
 for _ in range(K):Row.read(R)
 return tuple(R.word()for _ in range(R.uint()))
def map_plans(cp,M,end):
 w=word_width(M.K);word_width(len(M.ops));flat=[];compact=[];original=original_map_words(cp)
 for i,f in enumerate(M.ops):
  remain(end);q=flat_plan(f,M.K,w);flat.append(q);z=q
  # Preserve actual earlier-map composition only as a smaller memory
  # fallback; no speculative semantic equivalence search. Work proxy
  # expands actual dependency tree and is reported, native deadline.
  if q.bytes and original and original[i][:1]==b"\3":
   R=Codec(original[i]);R.raw(1);a,b=R.uint(),R.uint()
   if a>=i or b>=i or R.i!=len(R.b):raise ValueError("actual canonical prior map composition")
   z=MapPlan(5,0,a,b,0,1+compact[a].work+compact[b].work)
  compact.append(z)
 return tuple(flat),tuple(compact),w
def map_packet(M,plans,w,end):
 A=[];buf=bytearray()
 for f,q in zip(M.ops,plans):
  remain(end);off=len(buf);A.append(InMap(q.tag,off,q.n,q.arg,q.aux))
  if q.tag==4:
   for x in f:buf.extend(x.to_bytes(w,"little"))
  elif q.tag in (2,3):
   for i,x in enumerate(f):
    if x!=(i if q.tag==2 else q.arg):buf.extend(i.to_bytes(w,"little"))
   for i,x in enumerate(f):
    if x!=(i if q.tag==2 else q.arg):buf.extend(x.to_bytes(w,"little"))
  if len(buf)-off!=q.bytes:raise AssertionError("actual runtime map packet")
 return (InMap*len(A))(*A),bytes(buf)

class NativePST:
 """Word-native proper causal law; explicit refusal on native integer or
 resource limits. Native handle owns execution layout, base retained and
 pinned; no concurrent calls or external mutation of base.
 """
 def __init__(self,lib,cp,memory,seconds,horizon=0,guard_route="auto",memo_entries=0,seed=0,model=None):
  t=perf_counter();end=t+seconds;self.cp=bytes(cp);self.h=None;self.base=None;self.pinned=False;self.sample_failed=False;self.memory=u(memory)
  M=Model.read(self.cp)if model is None else model
  # Optional decoded object is trusted INTERNAL result of Model.read on
  # this exact immutable CP, to avoid a duplicate expensive map decode.
  # External callers omit model.
  self.M=M;word_width(M.K);word_width(len(M.ops));u(horizon);u(seed)
  route={"auto":0,"trie":1,"prefix":2,"dense":3}[guard_route]
  A=[];W=[]
  for r in M.rows:
   remain(end);A.append(InRow(u(r.base),len(W),len(r.extra)))
   for c,x in r.extra:W.append(InWeight(byte(c),u(x)))
  rows=(InRow*len(A))(*A);weights=(InWeight*len(W))(*W);del A,W
  try:
   self.base=NativeFrozen(lib,M.base,memory,remain(end),memo_entries=u(memo_entries));self.lib=self.base.lib
   maxkey=len(uv(len(self.base.contexts)))+1
   G=[];arena=bytearray()
   for g,j in sorted(M.dispatch.items()):
    remain(end)
    # Exact unobservable-length exclusion: native possible key is a
    # canonical ULEB leaf ID plus one byte, never exceeds maxkey.
    if len(g)>maxkey:continue
    G.append(InGuard(len(arena),len(g),u(j)));arena.extend(g)
   guards=(InGuard*len(G))(*G);gdata=bytes(arena);del arena,G
   flat,compact,width=map_plans(self.cp,M,end)
   common=C.sizeof(rows)+C.sizeof(weights)+C.sizeof(guards)+len(gdata)+C.sizeof(InMap)*len(M.ops)
   base_named=self.base.plan()["named"];qflat=sum(x.bytes for x in flat);qcompact=sum(x.bytes for x in compact)
   # Actual input packet is retained concurrently with decoded native
   # arrays. Preselect compact only if flat packet cannot even fit; else
   # try flat and retry smaller actual composition when useful.
   order=[("flat",flat),("composition",compact)]if qcompact<qflat else[("flat",flat)]
   if common+qflat+base_named>memory and qcompact<qflat:order=order[1:]
   for name,ret,args in (
    ("pst_new",Z,[Z,U,Z,U,Z,U,Z,U,Z,U,Z,U,Z,U,U,C.c_int,U,U,C.c_int,U,C.c_double,Z,Z]),
    ("pst_free",None,[Z]),("pst_reset",C.c_int,[Z]),
    ("pst_probability",C.c_int,[Z,C.c_uint,Z]),("pst_weights",C.c_int,[Z,Z]),
    ("pst_observe",C.c_int,[Z,C.c_uint,C.c_double,Z]),("pst_advance",C.c_int,[Z,C.c_uint,C.c_double]),
    ("pst_greedy",C.c_int,[Z,U,C.c_double,Z]),("pst_sample",C.c_int,[Z,C.c_double,Z]),
    ("pst_suffix",C.c_int,[Z,Z,U,Z,C.c_double]),("pst_stats",C.c_int,[Z,Z]),
    ("pst_generate",C.c_int,[Z,Z,U,C.c_int,U,C.c_double,Z]),
    ("pst_replay",C.c_int,[Z,Z,U,Z,U,U,Z,Z,C.c_double,Z])):
    f=getattr(self.lib,name);f.restype=ret;f.argtypes=args
   attempts=[]
   try:
    for layout,plans in order:
     remain(end);start=perf_counter();packet=common+sum(x.bytes for x in plans)
     if packet+base_named>memory:
      attempts.append({"layout":layout,"status":"input packet cap","packet_bytes":packet});continue
     try:A,arena=map_packet(M,plans,width,end)
     except MemoryError:
      attempts.append({"layout":layout,"status":"Python packet allocation refused"});continue
     Plan0=Plan();rc=C.c_int();self.h=self.lib.pst_new(self.base.h,u(M.K),rows,len(rows),weights,len(weights),A,len(A),C.c_char_p(arena),len(arena),guards,len(guards),C.c_char_p(gdata),len(gdata),u(M.default),M.mode,u(horizon),u(memory),route,u(seed),remain(end),C.byref(Plan0),C.byref(rc))
     del A,arena
     attempts.append({"layout":layout,"packet_bytes":packet,"seconds":perf_counter()-start,"status":"ready"if self.h else"native admission refused"})
     if self.h:
      self.base.sessions+=1;self.pinned=True
      self.preparation=dict(structure(Plan0),python_layout=layout,portable_bytes=len(self.cp),portable_guards=len(M.dispatch),unobservable_long_guards=len(M.dispatch)-len(guards),map_execution_proxy_max=max(x.work for x in plans),attempts=attempts,base_preparation=self.base.preparation,base_plan=self.base.plan(),full_seconds=perf_counter()-t)
      break
    if not self.h:raise Unresolved(("PST native preparation",attempts))
   except Exception:
    self.close();raise
   # Default exact MAP bit bound comes from the actual current native
   # base denominator and residual row, no extra base decode.
  except Exception:
   self.close();raise
 def call(self,k,*args):
  if not self.h:raise Unresolved("closed PST observer")
  rc=getattr(self.lib,k)(self.h,*args)
  if rc:raise Unresolved((k,rc))
 def reset(self):self.call("pst_reset")
 def probability(self,c):
  q=R();self.call("pst_probability",byte(c),C.byref(q));return q.pair()
 def weights(self):
  A=(R*256)();self.call("pst_weights",A);return tuple(x.pair()for x in A)
 def observe(self,c,seconds):
  q=R();self.call("pst_observe",byte(c),seconds,C.byref(q));return q.pair()
 def advance(self,c,seconds):self.call("pst_advance",byte(c),seconds)
 def greedy(self,seconds,bit_cap=None):
  if bit_cap is not None and (type(bit_cap)is not int or bit_cap<1):raise ValueError("positive explicit exact limb cap")
  q=C.c_int();self.call("pst_greedy",u(0 if bit_cap is None else bit_cap),seconds,C.byref(q));return None if q.value<0 else q.value
 def sample(self,seconds):
  # Failure may have consumed random bits; do not redraw as a hidden
  # approximation to a conditional successful sample.
  if self.sample_failed:raise Unresolved("failed random request; no hidden redraw")
  q=C.c_uint()
  try:self.call("pst_sample",seconds,C.byref(q))
  except Unresolved:self.sample_failed=True;raise
  return q.value
 def stats(self):
  q=Stats();self.call("pst_stats",C.byref(q));return dict(base=structure(q.base),**{k:getattr(q,k)for k,T in q._fields_[1:]})
 def public_state(self,seconds):
  t=perf_counter();end=t+seconds;S=self.stats();n=U()
  self.call("pst_suffix",None,0,C.byref(n),remain(end))
  A=(C.c_uint8*n.value)()
  if n.value:self.call("pst_suffix",A,len(A),C.byref(n),remain(end))
  return bytes(A),S["private_state"]
 def generate(self,max_bytes,seconds,mode="greedy",bit_cap=None):
  t=perf_counter();end=t+seconds;n=u(max_bytes)
  if mode not in ("greedy","sample")or bit_cap is not None and (type(bit_cap)is not int or bit_cap<1):raise ValueError("PST generation contract")
  if mode=="sample"and self.sample_failed:raise Unresolved("failed random request; no redraw")
  if n>self.memory:raise Unresolved("generation output cap")
  A=(C.c_uint8*n)();r=Generation();self.call("pst_generate",A,n,int(mode=="sample"),u(0 if bit_cap is None else bit_cap),remain(end),C.byref(r))
  if mode=="sample"and r.reason:self.sample_failed=True
  return bytes(A[:r.bytes]),dict(structure(r),full_seconds=perf_counter()-t,complete=r.reason==0 and r.bytes==n)
 def replay(self,raw,views,lanes,seconds):
  """Generic independent reset-separated views. Each tuple is
  (begin,score_start,end,secondary_cut,primary_lane,secondary_lane|None).
  Every scored byte contributes to primary, also optional secondary
  at i>=cut; warm prefill changes state without unnecessary law query.
  Full actual raw/view/out packet charged; partial counters explicit.
  """
  t=perf_counter();end=t+seconds;raw=bytes(raw);V,Q=checked_views(len(raw),views,lanes);A=(View*len(V))(*(View(*v)for v in V));P=(R*lanes)();N=(U*lanes)();s=Replay()
  self.call("pst_replay",C.c_char_p(raw),len(raw),A,len(A),u(lanes),P,N,remain(end),C.byref(s))
  z=structure(s);z.update(products=tuple(x.pair()for x in P),counts=tuple(int(x)for x in N),full_seconds=perf_counter()-t,complete=s.reason==0 and s.observed==Q["requested"] and tuple(N)==Q["counts"])
  return z
 def close(self):
  if self.h:self.lib.pst_free(self.h);self.h=None
  if self.base is not None:
   if self.pinned:self.base.sessions-=1;self.pinned=False
   self.base.close();self.base=None
 def __del__(self):
  try:self.close()
  except Exception:pass

def checked_views(n,views,lanes):
 if type(lanes)is not int or not 0<lanes<NONE:raise ValueError("native score lane count")
 A=[];N=[0]*lanes;req=warm=0
 for v in views:
  a,s,b,t,p,q=v;q=NONE if q is None else ui(q)
  if any(type(x)is not int for x in (a,s,b,t,p))or not 0<=a<=s<=t<=b<=n or not 0<=p<lanes or q!=NONE and (q>=lanes or q==p):raise ValueError("replay view")
  A.append((a,s,b,t,p,q));req+=b-a;warm+=s-a;N[p]+=b-s
  if q!=NONE:N[q]+=b-t
 u(req)
 return tuple(A),dict(requested=req,warm=warm,counts=tuple(N))

# Exact positive dyadic export; reference arbitrary integer weights.
def endpoint(q,up):
 q=F(q);n,d=q.numerator,q.denominator
 if not 0<=n<=d:raise ValueError("proper exact target law")
 if not n:return 0,0
 k=n.bit_length()-d.bit_length()
 if (n<d<<k if k>=0 else n<<(-k)<d):k-=1
 s=63-k;m,r=divmod(n<<s,d);m+=int(up and bool(r))
 if m>M64:m=(m+1)//2;s-=1
 return m,-s
def interval(q):return endpoint(q,False),endpoint(q,True)
def mul_pair(a,b,up):
 m,e=a;n,f=b
 if not m or not n:return 0,0
 v=m*n;s=max(0,v.bit_length()-64);z=v>>s
 if up and v!=z<<s:z+=1
 if z>M64:z=(z+1)//2;s+=1
 return z,e+f+s
def product_pair(a,b):return mul_pair(a[0],b[0],False),mul_pair(a[1],b[1],True)
class Reference:
 """Same-law arbitrary-int, no original full history needed when a
 native public AC representative plus private state is exported.
 Named cap applies to view packet only; Python actual AS/limbs/time.
 """
 def __init__(self,M,seed=0,memory=None,state=None):
  self.M=M;self.B=ExactFrozen(M.base);self.memory=memory;self.rng=random.Random(seed);self.reset()
  if state is not None:self.h,self.s=state
  self.n=0
 def reset(self):self.h=b"";self.s=0
 def public_state(self,seconds):return self.h,self.s
 def exact(self,c,end=None,bit_cap=None):
  c=byte(c);l=self.B.leaf(self.h);p=self.B.probability(l,c,bit_cap,end);q=self.M.rows[self.s].prob(p,c)
  if bit_cap is not None and max(q.numerator.bit_length(),q.denominator.bit_length())>bit_cap:raise Unresolved("exact PST row limb cap")
  return q
 def probability(self,c):return interval(self.exact(c))
 def weights(self):return tuple(self.probability(c)for c in range(256))
 def _next(self,c):
  l=self.B.leaf(self.h);s=self.M.action(self.M.key(l,c))[self.s];D=self.B.D;h=(self.h+bytes((c,)))[-D:]if D else b"";return h,s
 def advance(self,c,seconds):
  end=perf_counter()+seconds;remain(end);q=self._next(byte(c));n=self.n+1;remain(end);self.h,self.s=q;self.n=n
 def observe(self,c,seconds):
  end=perf_counter()+seconds;remain(end);q=interval(self.exact(c,end));n=self._next(c);nn=self.n+1;remain(end);self.h,self.s=n;self.n=nn;return q
 def greedy(self,seconds,bit_cap=None):
  end=perf_counter()+seconds;best=-1;v=F(-1)
  for c in range(256):
   remain(end);q=self.exact(c,end,bit_cap)
   if q>v:v=q;best=c
  return best
 def sample(self,seconds):
  end=perf_counter()+seconds;remain(end)
  def draw(n):
   k=(n-1).bit_length()
   while True:
    remain(end);x=self.rng.getrandbits(k)
    if x<n:return x
  r=self.M.rows[self.s];z=draw(r.total)
  if z>=r.base:
   z-=r.base
   for c,v in r.extra:
    if z<v:return c
    z-=v
   raise AssertionError("proper PST residual row")
  l=self.B.leaf(self.h)
  while l:
   row,a,d=self.B.rows[l];z=draw(d)
   if z<a:l=self.B.parent[l];continue
   z-=a
   for c,v in sorted(row.items()):
    if z<v:return c
    z-=v
   raise AssertionError("proper base row")
  return draw(256)
 def generate(self,max_bytes,seconds,mode="greedy",bit_cap=None):
  t=perf_counter();end=t+seconds;n=u(max_bytes);B=bytearray();attempted=resolved=reason=0
  if mode not in ("greedy","sample")or self.memory is not None and n>self.memory:raise ValueError("reference generation contract")
  try:
   for _ in range(n):
    remain(end);attempted+=1;c=self.sample(remain(end))if mode=="sample"else self.greedy(remain(end),bit_cap);resolved+=1
    q=self._next(c);nn=self.n+1;remain(end);B.append(c);self.h,self.s=q;self.n=nn
  except (Unresolved,MemoryError):reason=2
  return bytes(B),dict(requested=n,bytes=len(B),attempted=attempted,resolved=resolved,reason=reason,mode=mode,complete=reason==0 and len(B)==n,full_seconds=perf_counter()-t)
 def stats(self):return {"route":"arbitrary_integer_reference","observed":self.n,"private_state":self.s,"public_suffix_bytes":len(self.h)}
 def close(self):pass
 def replay(self,raw,views,lanes,seconds):
  t=perf_counter();end=t+seconds;V,Q=checked_views(len(raw),views,lanes)
  if self.memory is not None and len(raw)+40*len(V)+40*lanes>self.memory:raise Unresolved("reference external replay packet cap")
  P=[((1,0),(1,0))for _ in range(lanes)];N=[0]*lanes;obs=score=warm=done=0;reason=0
  try:
   for a,s,b,k,p,q in V:
    remain(end);self.reset();next_done=done+1
    for i in range(a,b):
     remain(end);c=raw[i]
     if i<s:
      nw,no=warm+1,obs+1;self.advance(c,remain(end));warm,obs=nw,no;continue
     # No state commitment before score/product work is admitted.
     v=interval(self.exact(c,end));d=self._next(c);P0=product_pair(P[p],v);second=q!=NONE and i>=k
     Q0=product_pair(P[q],v)if second else None;remain(end)
     n0=N[p]+1;n1=N[q]+1 if second else 0;nn,no,ns=self.n+1,obs+1,score+1
     P[p]=P0;N[p]=n0
     if second:P[q]=Q0;N[q]=n1
     self.h,self.s=d;self.n=nn;obs=no;score=ns
    done=next_done
  except (Unresolved,MemoryError):reason=2
  return dict(products=tuple(P),counts=tuple(N),views=len(V),views_done=done,requested=Q["requested"],observed=obs,scored=score,warm=warm,reason=reason,complete=reason==0 and obs==Q["requested"]and tuple(N)==Q["counts"],full_seconds=perf_counter()-t,route="reference")

class AdaptivePST:
 """Public selector. Native preparation refusal falls back to the exact
 reference. Transactional native observe/advance/MAP failure may switch
 at the same causal state via AC spelling, without reread, within actual
 remaining time. No silent fallback/redraw of failed random sample.
 Replay partial is returned as such, never restart/repair its scores.
 """
 def __init__(self,lib,cp,memory,seconds,horizon=0,guard_route="auto",memo_entries=0,seed=0):
  t=perf_counter();end=t+seconds;self.M=Model.read(cp);self.seed=seed;self.memory=memory;self.route="native";self.sunk=[];self.sampling_valid=True
  try:self.X=NativePST(lib,cp,memory,remain(end),horizon,guard_route,memo_entries,seed,self.M);self.preparation=self.X.preparation
  except (Unresolved,MemoryError,OSError,AttributeError)as e:
   self.sunk.append({"status":"native initial refusal","error":str(e),"seconds":perf_counter()-t});remain(end);self.X=Reference(self.M,seed,memory);self.route="reference";self.preparation={"route":self.route,"attempts":self.sunk,"full_seconds":perf_counter()-t}
 def switch(self,end,why):
  if self.route!="native":raise Unresolved("reference path refused")
  t=perf_counter();S=self.X.public_state(remain(end));A=self.X.stats()
  if A["samples"]or self.X.sample_failed:self.sampling_valid=False
  # No raw prefix reconstruction; an AC state spelling is a right
  # congruence representative for future selected FNG suffix leaves.
  old=self.X;self.X=None;old.close()
  self.route="reference_refused"
  self.X=Reference(self.M,self.seed,self.memory,S);self.route="reference"
  self.sunk.append({"status":"native continuation transferred","why":str(why),"native_stats":A,"seconds":perf_counter()-t})
 def reset(self):self.X.reset()
 def observe(self,c,seconds):
  end=perf_counter()+seconds
  try:return self.X.observe(c,remain(end))
  except Unresolved as e:
   self.switch(end,e);return self.X.observe(c,remain(end))
 def advance(self,c,seconds):
  end=perf_counter()+seconds
  try:self.X.advance(c,remain(end))
  except Unresolved as e:self.switch(end,e);self.X.advance(c,remain(end))
 def greedy(self,seconds,bit_cap=None):
  end=perf_counter()+seconds
  try:q=self.X.greedy(remain(end),bit_cap)
  except Unresolved as e:
   self.switch(end,e);return self.X.greedy(remain(end),bit_cap)
  if q is None and self.route=="native":
   self.switch(end,"native MAP unresolved");return self.X.greedy(remain(end),bit_cap)
  return q
 def probability(self,c,seconds=None):
  if seconds is None:return self.X.probability(c) # no deadline for continuation export
  end=perf_counter()+seconds
  try:
   remain(end);q=self.X.probability(c);remain(end);return q
  except Unresolved as e:
   self.switch(end,e);return interval(self.X.exact(c,end))
 def weights(self,seconds=None):
  if seconds is None:return self.X.weights()
  end=perf_counter()+seconds
  try:
   remain(end);q=self.X.weights();remain(end);return q
  except Unresolved as e:
   self.switch(end,e);return tuple(interval(self.X.exact(c,end))for c in range(256))
 def sample(self,seconds):
  if not self.sampling_valid:raise Unresolved("native RNG cannot be reset across used continuation; new independent session required")
  try:return self.X.sample(seconds)
  except (Unresolved,MemoryError):self.sampling_valid=False;raise
 def generate(self,max_bytes,seconds,mode="greedy",bit_cap=None):
  if mode=="sample"and not self.sampling_valid:raise Unresolved("sample continuation invalid")
  try:B,R=self.X.generate(max_bytes,seconds,mode,bit_cap)
  except (Unresolved,MemoryError):
   if mode=="sample":self.sampling_valid=False
   raise
  if mode=="sample"and R["reason"]:self.sampling_valid=False
  return B,R
 def replay(self,raw,views,lanes,seconds):return self.X.replay(raw,views,lanes,seconds)
 def stats(self):return dict(route=self.route,current=None if self.X is None else self.X.stats(),switches=self.sunk,sampling_valid=self.sampling_valid)
 def close(self):
  if self.X is not None:self.X.close();self.X=None

def rawlm_views(offsets,C):
 """Actual common assay geometry; separate helper, not hardwired in C++.
 Caller passes proper document offsets and previously frozen C.
 """
 O=tuple(offsets)
 if type(C)is not int or C<1 or len(O)<2 or O[0]!=0 or any(type(x)is not int for x in O)or any(a>b for a,b in zip(O,O[1:])):raise ValueError("declared complete docs/C")
 A=[(a,a,b,min(b,a+2*C),0,1)for a,b in zip(O,O[1:])]
 for a,b in zip(O,O[1:]):
  for s in range(a+2*C,b,C):
   e=min(s+C,b);A.append((s-C,s,e,e,2,None))
 return tuple(A)

