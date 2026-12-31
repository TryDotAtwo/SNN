"""Exact shared front-key selection via prefix trie; omniscient TRAIN upper, no new fit."""
import math,hashlib,json,time,sys
from event_support import *
from event_fit import WB,keybytes,front,ve
class Node:
 __slots__=('kids','terminal','best')
 def __init__(self):self.kids={};self.terminal=(-math.inf,-1);self.best=(-math.inf,-1)
def frontbits(depth,n):return 8*(len(ve(depth))+len(ve(n-depth))+n-depth)
def choose_trie(values,header=96):
 """values: mapping of distinct encoded key bytes to score before key wire.
 Return optimal objective incl fixed nonempty header, selected keys.
 Exact arithmetic if values exact; here ordinary double logs.
 """
 es=sorted(values.items());root=Node();dp=[];prev=[];visits=0;t=time.monotonic()
 # dp[i] best nonempty path ending at key i, before one common header.
 for i,(k,v) in enumerate(es):
  best=v-frontbits(0,len(k));pred=-1;node=root
  for depth,x in enumerate(k):
   # Prior keys that end here or diverge at the next byte have LCP exactly depth.
   z=node.terminal
   for b,ch in node.kids.items():
    visits+=1
    if b!=x and ch.best>z:z=ch.best
   if z[1]>=0:
    q=z[0]+v-frontbits(depth,len(k))
    if q>best:best=q;pred=z[1]
   nxt=node.kids.get(x)
   if nxt is None:break
   node=nxt
  else:
   # With sorted distinct keys, no earlier key is a strict extension of the current key.
   assert node.best[1]<0
  dp.append(best);prev.append(pred)
  z=(best,i);node=root
  if z>node.best:node.best=z
  for x in k:
   ch=node.kids.get(x)
   if ch is None:ch=Node();node.kids[x]=ch
   node=ch
   if z>node.best:node.best=z
  node.terminal=z
 if not dp or max(dp)<=header:return 0.,[],visits,time.monotonic()-t
 j=max(range(len(dp)),key=lambda i:dp[i]);obj=dp[j]-header;selected=[]
 while j>=0:selected.append(es[j][0]);j=prev[j]
 selected.reverse()
 actual=sum(values[k] for k in selected)-header-8*sum(len(front(a,b)) for a,b in zip([b'']+selected,selected))
 assert abs(actual-obj)<1e-7*(1+abs(obj)),(actual,obj)
 return obj,selected,visits,time.monotonic()-t
def choose_quad(values,header=96):
 es=sorted(values.items());dp=[];t=time.monotonic()
 for i,(k,v) in enumerate(es):
  best=v-8*len(front(b'',k))
  for j in range(i):best=max(best,dp[j]+v-8*len(front(es[j][0],k)))
  dp.append(best)
 return (max(0.,max(dp,default=0)-header),time.monotonic()-t)
def measure(values):
 v,r,vis,sec=choose_trie(values);flat=sum(max(0.,x-8*len(k)) for k,x in values.items())
 return dict(keys=len(values),total_unpriced_bits=sum(values.values()),front_optimistic_net_bits=v,
    flat_optimistic_net_bits=max(0.,flat-96),front_selected_keys=len(r),front_selected_hash=hashlib.sha256(b''.join(ve(len(k))+k for k in r)).hexdigest(),
    front_key_bytes=sum(len(front(a,b)) for a,b in zip([b'']+r,r)),trie_sibling_visits=vis,trie_sec=sec)
def run(path,model):
 st=time.monotonic();fit,_=source(path);sys.set_int_max_str_digits(max(4300,max(map(len,fit))))
 allg,eligible,stats=prepare(fit);bg=WB.unpack(open(model+'.wb','rb').read());base,lp=bg.line_losses(fit)
 # Omniscient relaxed emitters, arbitrary output at zero body+gate cost.
 U={keybytes(k):sum(lp[r.doc][r.line+1] for r in rr) for k,rr in allg.items()}
 # Numeric scalar atoms necessarily include a digit. Any final incomplete event could
 # be a prefix before the atom value; include it conservatively.
 V={keybytes(k):sum(lp[r.doc][r.line+1] for r in rr if PAT.search(r.y) or not r.complete()) for k,rr in allg.items()}
 W={keybytes(k):U[keybytes(k)] for k in eligible}
 a,b=choose_quad(W);c,_,_,d=choose_trie(W);assert abs(a-c)<1e-7*(1+abs(a))
 out=dict(base_loss_bits=base,all_groups_any_perfect_event=measure(U),all_groups_numeric_perfect_event=measure(V),
  previously_eligible_groups_any_perfect_event=measure(W),
  actual_same_input_662key_quad_vs_trie={'quad_net':a,'trie_net':c,'quad_sec':b,'trie_sec':d},
  full_sec=time.monotonic()-st,
  interpretation='Upper only: zero body/renderer/gate cost, perfect raw event predictions (including arbitrary history-dependent function). Positive does not supply executable arithmetic.')
 print(json.dumps(out,sort_keys=True))
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
