"""Native immutable FNG1/FNG2 conditional law and exact reference fallback.
No learning, no count update, no corpus access by constructor.
"""
import ctypes as C
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from semantic_shared_renewal_io import R,U,I,Z,structure,Unresolved
from phase89_smoothing import cpread,lam
UI=C.c_uint32
class InRow(C.Structure):_fields_=[(k,U)for k in ("co","cl","wo","wn","lambda")]
class Weight(C.Structure):_fields_=[("byte",U),("ticket",U)]
class Word(C.Structure):
 _fields_=[("lo",U),("hi",U)]
 def integer(self):return int(self.lo)+(int(self.hi)<<64)
class Plan(C.Structure):
 _fields_=[(k,U)for k in ("rows","nodes","edges","weights","maxdepth","maxchain","word_rows","wide_rows","named","peak_named","memo","log_cache","dense_bytes")]+[("seconds",C.c_double)]
class Score(C.Structure):
 _fields_=[(k,Word)for k in ("raw_lo","raw_hi","paid_lo","paid_hi")]+[(k,U)for k in ("ticks","events","docs","pairs","route","chunks","goto_dense","lookups","failures","exact_word","wide_interval","memo_hits","log_calls","log_hits","named_scratch")]+[(k,C.c_double)for k in ("prepare","scan","score","total")]
class SessionStats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","lookups","failures","exact_word","wide_interval","memo_hits","map_exact_words","map_big")]
assert tuple(map(C.sizeof,(InRow,Weight,Word,Plan,Score,SessionStats)))==(40,16,16,112,216,64)
def u(x):
 if type(x)is not int or not 0<=x<1<<64:raise Unresolved("native uint64 ABI; use exact reference")
 return x
def ui(x):
 if type(x)is not int or not 0<=x<1<<32:raise ValueError("uint32")
 return x
def score_dict(s):
 d={k:(v.integer()if isinstance(v,Word)else v)for k,t in s._fields_ for v in (getattr(s,k),)}
 d.update(raw_ticks=(d.pop("raw_lo"),d.pop("raw_hi")),paid_ticks=(d.pop("paid_lo"),d.pop("paid_hi")))
 return d

class ExactFrozen:
 """Arbitrary integer weights/eta exact rational reference; explicit
 caller resource/time bound for large chain or auxiliary output.
 IDs 0=uniform, 1..R in canonical (context length,bytes) order.
 """
 def __init__(self,cp):
  self.cp=bytes(cp);eta,rows=cpread(self.cp);self.eta=eta;self.contexts=tuple(sorted(rows,key=lambda c:(len(c),c)))
  self.ids={c:j+1 for j,c in enumerate(self.contexts)};self.D=max(map(len,self.contexts),default=0)
  self.rows=[None];self.parent=[0]
  for c in self.contexts:
   r=dict(rows[c]);a=lam(len(r),eta);self.rows.append((r,a,sum(r.values())+a))
   self.parent.append(next((self.ids[c[-d:]if d else b""]for d in range(len(c)-1,-1,-1)if (c[-d:]if d else b"")in self.ids),0))
 def leaf(self,history):
  return next((self.ids[history[-d:]if d else b""]for d in range(min(self.D,len(history)),-1,-1)if (history[-d:]if d else b"")in self.ids),0)
 def probability(self,leaf,c,bitcap=None,deadline=None):
  if not 0<=leaf<len(self.rows)or not 0<=c<256:raise ValueError("leaf/byte")
  path=[]
  while leaf:path.append(leaf);leaf=self.parent[leaf]
  q=F(1,256)
  for j in reversed(path):
   if deadline is not None and perf_counter()>deadline:raise Unresolved("exact reference time")
   r,a,d=self.rows[j];q=(a*q+r.get(c,0))/d
   if bitcap is not None and max(q.numerator.bit_length(),q.denominator.bit_length())>bitcap:raise Unresolved("exact reference limb cap")
  return q
 def weights(self,leaf,bitcap=None,deadline=None):return tuple(self.probability(leaf,c,bitcap,deadline)for c in range(256))
 def greedy(self,leaf,bitcap=None,deadline=None):
  # Strong exact fallback; only model probabilities, not future observations.
  q=self.weights(leaf,bitcap,deadline);return min(range(256),key=lambda c:(-q[c],c))
 def targets(self,raw,offsets=None,bitcap=None,seconds=None):
  raw=bytes(raw);offsets=(0,len(raw))if offsets is None else tuple(offsets)
  if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError("document offsets")
  d=None if seconds is None else perf_counter()+seconds
  for a,b in zip(offsets,offsets[1:]):
   for i in range(a,b):
    if d is not None and perf_counter()>d:raise Unresolved("exact reference deadline")
    l=self.leaf(raw[max(a,i-self.D):i]);yield l,self.probability(l,raw[i],bitcap,d)

class Result:
 def __init__(self,model,stats,targets,leaves,held):
  self.model=model;self.stats=stats;self.targets=targets;self.leaves=leaves;self.held=held
  model.aux_named+=held
 def close(self):
  """Release external NumPy/ctypes views BEFORE close."""
  if self.held:self.model.aux_named-=self.held;self.held=0
  self.targets=self.leaves=None
 def __del__(self):
  try:self.close()
  except Exception:pass

class NativeFrozen:
 def __init__(self,lib,cp,memory,seconds,memo_entries=0,log_entries=0):
  start=perf_counter();self.cp=bytes(cp);self.memory=u(memory);self.h=None;self.sessions=0;self.aux_named=0
  self.lib=C.CDLL(str(Path(lib).resolve()))
  for k,r,a in [
   ("fng_new",Z,[Z,U,Z,U,Z,U,U,U,U,C.c_double,Z,Z]),("fng_free",None,[Z]),("fng_plan",C.c_int,[Z,Z]),
   ("fng_score",C.c_int,[Z,Z,U,Z,U,Z,Z,Z,U,C.c_uint,U,C.c_double,C.c_int,C.c_int,Z]),
   ("fng_session",Z,[Z,U]),("fng_session_free",None,[Z]),("fng_session_reset",C.c_int,[Z]),
   ("fng_session_leaf",C.c_int,[Z,Z]),("fng_session_probability",C.c_int,[Z,C.c_uint,Z]),
   ("fng_session_weights",C.c_int,[Z,Z]),("fng_session_greedy",C.c_int,[Z,U,C.c_double,Z]),("fng_session_sample",C.c_int,[Z,Z]),
   ("fng_session_observe",C.c_int,[Z,C.c_uint,Z]),("fng_session_stats",C.c_int,[Z,Z]),
   ("fng_leaf_probability",C.c_int,[Z,UI,C.c_uint,Z]),("fng_leaf_exact_word",C.c_int,[Z,UI,C.c_uint,Z])]:
   f=getattr(self.lib,k);f.restype=r;f.argtypes=a
  eta,rows=cpread(self.cp);self.contexts=tuple(sorted(rows,key=lambda c:(len(c),c)))
  Ctx=[];Rr=[];W=[];co=0
  for c in self.contexts:
   rr=tuple(sorted(rows[c]));a=u(lam(len(rr),eta));Rr.append(InRow(co,len(c),len(W),len(rr),a));co+=len(c);Ctx.append(c)
   for y,w in rr:W.append(Weight(u(y),u(w)))
  arena=b"".join(Ctx);packet=len(arena)+40*len(Rr)+16*len(W)
  if packet>memory:raise Unresolved("frozen row packet cap")
  a=(InRow*len(Rr))(*Rr);b=(Weight*len(W))(*W);p=Plan();rc=C.c_int()
  spent=perf_counter()-start
  if spent>=seconds:raise Unresolved("frozen CP decode deadline")
  # Native setup charges the input row packet concurrently; after
  # release its capacity is available for immutable score/stream state.
  self.h=self.lib.fng_new(C.c_char_p(arena),len(arena),a,len(a),b,len(b),memory,u(memo_entries),u(log_entries),seconds-spent,C.byref(p),C.byref(rc))
  if not self.h:raise Unresolved(("frozen native prepare",rc.value))
  self.preparation=dict(structure(p),python_packet_bytes=packet,python_decode_seconds=spent,full_seconds=perf_counter()-start)
 def call(self,k,*a):
  if not self.h:raise Unresolved("frozen model closed")
  rc=getattr(self.lib,k)(self.h,*a)
  if rc:raise Unresolved((k,rc))
 def plan(self):
  p=Plan();self.call("fng_plan",C.byref(p));return structure(p)
 def score(self,raw,seconds,tick_bits,offsets=None,memory=None,route="auto",goto="auto",targets=False,leaves=False,leaf_ids=None,fee_bytes=None):
  """Immutable scoring. leaf_ids optional caller causal leaf selection;
  fixed law same, no context adaptation. Actual code fee default len(cp).
  """
  if self.sessions:raise ValueError("close streaming session before whole score")
  start=perf_counter();raw=bytes(raw);N=len(raw);off=(0,N)if offsets is None else tuple(map(u,offsets))
  if len(off)<2 or off[0]or off[-1]!=N or any(a>b for a,b in zip(off,off[1:])):raise ValueError("document offsets")
  if type(tick_bits)is not int or not 1<=tick_bits<=55:raise ValueError("tick precision")
  memory=self.memory if memory is None else u(memory)
  if memory>self.memory or self.aux_named>=memory:raise Unresolved("frozen combined live payload")
  cap=memory-self.aux_named;outbytes=N*(32*int(targets)+4*int(leaves));ext=N+8*len(off)+outbytes+4*N*int(leaf_ids is not None)
  if self.plan()["named"]+ext>cap:raise Unresolved("frozen score packet cap")
  q=(U*len(off))(*off);I0=None
  if leaf_ids is not None:
   if len(leaf_ids)!=N:raise ValueError("external leaf count")
   I0=leaf_ids if isinstance(leaf_ids,C.Array)and leaf_ids._type_==UI else (UI*N)(*map(ui,leaf_ids))
  L=(UI*N)()if leaves else None;P=(R*N)()if targets else None;s=Score()
  elapsed=perf_counter()-start
  if elapsed>=seconds:raise Unresolved("frozen score packet deadline")
  self.call("fng_score",C.c_char_p(raw),N,q,len(off)-1,I0,L,P,len(self.cp)if fee_bytes is None else u(fee_bytes),tick_bits,cap,seconds-elapsed,
   {"auto":0,"dense":1,"sort":2,"stream":3}[route],{"auto":0,"sparse":1,"dense":2}[goto],C.byref(s))
  return Result(self,dict(score_dict(s),python_packet_seconds=elapsed,full_seconds=perf_counter()-start),P,L,outbytes)
 def probability(self,leaf,c):
  if type(c)is not int or not 0<=c<256:raise ValueError("byte")
  z=R();self.call("fng_leaf_probability",ui(leaf),c,C.byref(z));return z.pair()
 def exact_word(self,leaf,c):
  z=(Word*2)();self.call("fng_leaf_exact_word",ui(leaf),c,z);return F(z[0].integer(),z[1].integer())
 def session(self,seed=0):
  if self.sessions or self.aux_named:raise ValueError("one streaming session; release score outputs first")
  return Session(self,seed)
 def close(self):
  if self.sessions or self.aux_named:raise ValueError("close sessions and release score outputs first")
  if self.h:self.lib.fng_free(self.h);self.h=None
 def __del__(self):
  try:self.close()
  except Exception:pass

class Session:
 def __init__(self,M,seed):
  self.M=M;self.h=M.lib.fng_session(M.h,u(seed))
  if not self.h:raise Unresolved("frozen session prepare")
  M.sessions+=1
 def call(self,k,*a):
  if not self.h:raise Unresolved("closed frozen session")
  if getattr(self.M.lib,k)(self.h,*a):raise Unresolved(k)
 def reset(self):self.call("fng_session_reset")
 def leaf(self):z=UI();self.call("fng_session_leaf",C.byref(z));return z.value
 def probability(self,c):
  if type(c)is not int or not 0<=c<256:raise ValueError("byte")
  z=R();self.call("fng_session_probability",c,C.byref(z));return z.pair()
 def weights(self):
  z=(R*256)();self.call("fng_session_weights",z);return tuple(x.pair()for x in z)
 def greedy(self,bitcap,seconds):
  z=C.c_int();self.call("fng_session_greedy",u(bitcap),seconds,C.byref(z));return z.value # -1 explicit unresolved
 def sample(self):
  z=C.c_uint();self.call("fng_session_sample",C.byref(z));return z.value
 def observe(self,c):
  if type(c)is not int or not 0<=c<256:raise ValueError("byte")
  z=R();self.call("fng_session_observe",c,C.byref(z));return z.pair()
 def stats(self):
  z=SessionStats();self.call("fng_session_stats",C.byref(z));return structure(z)
 def close(self):
  if self.h:self.M.lib.fng_session_free(self.h);self.h=None;self.M.sessions-=1
 def __del__(self):
  try:self.close()
  except Exception:pass
