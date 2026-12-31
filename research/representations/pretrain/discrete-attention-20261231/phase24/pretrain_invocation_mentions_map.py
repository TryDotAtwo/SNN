"""Exact aggregate-output MAP for a finite native spelling source with exact joint byte/end cylinder oracle.
No beam-drop can masquerade as proof. Bounds are on *individual completed strings* not result denotations.
Deterministic tie: lexicographically least raw bytes."""
import heapq
from fractions import Fraction as F
class Budget:
 def __init__(self,calls=None,queue=None,payload=None):
  if any(x is not None and (not isinstance(x,int) or x<0) for x in (calls,queue,payload)):raise ValueError('budget')
  self.calls=calls;self.queue=queue;self.payload=payload
def _size(s,m):
 return len(s)+max(1,(m.numerator.bit_length()+7)//8)+max(1,(m.denominator.bit_length()+7)//8)
def map_strings(vector,seed=None,budget=None):
 b=budget or Budget();Q=[];live_bytes=calls=expanded=pruned=omitted=peak_entries=peak_bytes=0
 winner=None;L=F(0);lost=F(0);lost_min=None;complete_visited=0
 def can(m,s):return m>0 and (winner is None or m>L or m==L and s<winner)
 def offer(s,m):
  nonlocal L,winner
  if m>0 and (winner is None or m>L or m==L and s<winner):winner=s;L=m
 def add(s,m):
  nonlocal live_bytes,lost,lost_min,omitted,pruned,peak_entries,peak_bytes
  if not can(m,s):pruned+=int(m>0);return
  z=_size(s,m)
  if (b.queue is not None and len(Q)>=b.queue) or (b.payload is not None and live_bytes+z>b.payload):
   omitted+=1
   if m>lost or (m==lost and (lost_min is None or s<lost_min)):lost=m;lost_min=s
   return
  heapq.heappush(Q,(-m,s,z));live_bytes+=z;peak_bytes=max(peak_bytes,live_bytes);peak_entries=max(peak_entries,len(Q))
 def vec(s):
  nonlocal calls
  r=vector(s);calls+=1
  if r is None:raise ValueError('no active native source')
  t,e,v=r[:3]
  if len(v)!=256 or e<0 or any(x<0 for x in v) or sum(v)+e!=t:raise ValueError('not joint prefix/end masses')
  return t,e,v
 if seed is not None and (b.calls is None or calls<b.calls):
  t,e,v=vec(seed);offer(seed,e);complete_visited+=int(e>0)
 add(b'',F(1))
 while Q:
  neg,s,z=Q[0];m=-neg
  if not can(m,s) or (b.calls is not None and calls>=b.calls):break
  heapq.heappop(Q);live_bytes-=z;t,e,v=vec(s);expanded+=1
  if t!=m:raise ValueError('oracle inconsistency across prefixes/root M(empty) must equal 1')
  if e>0:offer(s,e);complete_visited+=1
  for j,x in sorted(((j,x) for j,x in enumerate(v) if x),key=lambda p:(-p[1],p[0])):
   add(s+bytes([j]),x)
 max_live=-Q[0][0] if Q else F(0);live_min=Q[0][1] if Q else b''
 done=(winner is not None and not can(max_live,live_min) and (lost_min is None or not can(lost,lost_min)))
 return dict(string=winner,lower=L,upper=max(L,lost,max_live),certified=done,
             pending_max=max_live,omitted_max=lost,calls=calls,expanded=expanded,pruned=pruned,omitted=omitted,
             peak_entries=peak_entries,peak_logical_payload_bytes=peak_bytes,positive_terminal_visits=complete_visited)
def from_model(model,I,cut,seed=None,budget=None,buffer_bytes=0):
 from mention_vector import model_vector
 # Inactive is not a model whose most likely spelling is empty.
 t=cut.t;tr=model.trigger
 if not cut.n or t<len(tr) or memoryview(I.raw)[t-len(tr):t]!=tr:return None
 return map_strings(lambda s:model_vector(model,I,cut,s,buffer_bytes),seed,budget)
