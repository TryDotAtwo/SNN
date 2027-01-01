"""Cheap raw-only relative predictive operator preflight.
No probability query in main. Actual prior learned dictionary fixes
the finite offered test bank, causal trie exhaustion fixes nonoverlap
blocks. A complete support pattern is needed before any zero claim.
Private plan only; no raw or selected target output persisted.
"""
from time import perf_counter
START=perf_counter()
import argparse,json,math,resource,sys
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass
from hashlib import sha256
from fractions import Fraction as F
import numpy as np
from predictive_state_operations_cli import load_source,atomic_json,nowusage
from dgr_target_ledger import _hard_cap,_head,_remain
from semantic_shared_renewal_io import Unresolved
from stochastic_pst import Refused,ticks
from phase109_direct_provider import direct_read
from phase102_causal_provider import provider_read
from frozen_context_native import ExactFrozen
from dgr_innovation_source_driver import Control
from dgr_innovation_readout import powers,limited
from dgr_innovation_discovery import box_extremum

class Budget:
 def __init__(self,end,cap):self.end=end;self.cap=cap
 def check(self,extra=0):_remain(self.end);return _head(self.cap,None,int(extra))[0]

class Trie:
 def __init__(self,old,W):
  writer=direct_read(old)[0]if old.startswith(b"DGR1")else old
  base,_,_=provider_read(writer);B=ExactFrozen(base)
  self.words=(b"",)+tuple(w for w in B.contexts if w);self.R=len(self.words);self.depth=max(map(len,self.words))
  if 257*self.R*self.R>1<<64:raise Refused("actual packed support index width")
  self.n=[{}];self.term=[0]
  for i,w in enumerate(self.words[1:],1):
   j=0
   for y in w:
    u=self.n[j].get(y)
    if u is None:u=len(self.n);self.n[j][y]=u;self.n.append({});self.term.append(-1)
    j=u
   self.term[j]=i
   _remain(W.end)
  self.payload=sum(map(len,self.words))+sum(len(x)for x in self.n)*3
 def advance(self,j,y,end,D):
  if j<0:return -1
  k=self.n[j].get(y,-1)
  if k<0:return -1
  v=self.term[k]
  if v>0:D.append((v,end))
  return k if self.n[k]else -1
 def blocks(self,raw,O,W):
  """Actual observed nonoverlap stopping time. At each start core
  tests v and shifted tests a v for ALL actual first-byte actions
  use the same trie (no 256-fold expansion). Stop only after both
  traversals have decided every possible offered prefix event.
  Past instrument = longest core test of PREVIOUS completed block.
  Eligibility known under external doc length framing."""
  L=self.depth+1
  for a,b in zip(O,O[1:]):
   t=a;row=0
   while t+L<=b:
    _remain(W.end);start=t;y=raw[t];t+=1;D=[];E=[]
    q=self.advance(0,y,t,D);s=0 if self.n[0]else -1
    while q>=0 or s>=0:
     if t>=b:raise ArithmeticError("complete eligible trie stopping bound")
     x=raw[t];t+=1;q=self.advance(q,x,t,D);s=self.advance(s,x,t,E)
    # Empty core and a*empty are accounted separately.
    yield start,t,row,y,D,E
    row=D[-1][0]if D else 0

@dataclass
class Count:
 keys:object;counts:object;R:int;blocks:int;used:int;max_depth:int;seconds:float;records:int
 def get(self,k):
  j=int(np.searchsorted(self.keys,np.uint64(k)));return int(self.counts[j])if j<len(self.keys)and int(self.keys[j])==k else 0
 def many(self,k):
  j=np.searchsorted(self.keys,k);inside=j<len(self.keys);out=np.zeros(k.shape,dtype=np.int64);i=np.flatnonzero(inside)
  if len(i):
   a=i[self.keys[j[i]]==k[i]];out[a]=self.counts[j[a]]
  return out
 def core(self):
  j=int(np.searchsorted(self.keys,np.uint64(self.R*self.R)));return self.keys[:j],self.counts[:j]

def support(T,raw,O,W):
 """At most 4 uint64 records per consumed byte: at most two
 terminal test matches per consumed byte plus the two empty tests
 per block. No Python per-event record retained."""
 t=perf_counter();N=len(raw);R=T.R;W.check(32*N);A=np.empty(4*N,dtype=np.uint64);n=B=used=0
 for a,b,r,y,D,E in T.blocks(raw,O,W):
  if n+2+len(D)+len(E)>len(A):raise ArithmeticError("packed raw support forecast")
  c=r*R;k=(y+1)*R*R+c;A[n]=c;A[n+1]=k;n+=2
  for v,j in D:A[n]=c+v;n+=1
  for v,j in E:A[n]=k+v;n+=1
  B+=1;used+=b-a
 scan=perf_counter()-t;W.check(32*n+8)
 if not n:return Count(A[:0],np.empty(0,dtype=np.int64),R,B,used,T.depth,scan,0)
 # Sort only initialized extent; exact integer run counts.
 a=A[:n];a.sort();flag=np.empty(n,dtype=np.bool_);flag[0]=True;flag[1:]=a[1:]!=a[:-1]
 j=np.flatnonzero(flag);keys=a[j].copy();counts=np.diff(np.r_[j,n]).astype(np.int64);del A,a,flag,j
 W.check();return Count(keys,counts,R,B,used,T.depth,scan,n)

def rank_gate(C,W):
 """Exact rank <=1 exclusion for one-hot instrument support;
 more general rank upper min(number active rows,columns).
 The maximum matching bound can tighten if actually needed."""
 K,V=C.core();R=C.R;W.check(32*len(K))
 if not len(K):return 0,0,0
 a=len(np.unique(K//R));b=len(np.unique(K%R))
 return min(a,b),a,b

@dataclass(frozen=True)
class Witness:
 rows:tuple;tests:tuple;actions:tuple;path:tuple;support:tuple;core_counts:tuple;action_counts:tuple;bottleneck:int
 def descriptor(self):return dict(rows=self.rows,tests=self.tests,actions=self.actions,path=self.path,
  action_support_masks=self.support,core_counts=self.core_counts,action_counts=self.action_counts,min_actual_witness_path_count=self.bottleneck)

def boolprod(m,n):
 return sum(1<<(2*i+j)for i in range(2)for j in range(2)if any(m&(1<<(2*i+k))and n&(1<<(2*k+j))for k in range(2)))

def action_witness(C,r,s,u,v):
 """For positive diagonal H, shifted empirical T_a=H^-1 H_a
 has exactly positive support of H_a. If Boolean products differ,
 commutator nonzero for every positive baseline hit weighting.
 Choose strongest actual supported witness path, not likelihood."""
 R=C.R;q=np.array([r*R+u,r*R+v,s*R+u,s*R+v],dtype=np.uint64)
 K=((np.arange(1,257,dtype=np.uint64)[:,None]*np.uint64(R*R))+q).reshape(-1)
 N=C.many(K).reshape(256,4);masks=(N>0).astype(np.uint8)@np.array([1,2,4,8],dtype=np.uint8)
 # Actual action with greatest positive count for each cell and
 # exact support mask. This suffices to maximize bottleneck path.
 G={}
 for a in range(256):
  m=int(masks[a])
  if not m:continue
  if m not in G:G[m]=[None]*4
  for j,z in enumerate(N[a]):
   if z and (G[m][j]is None or int(z)>G[m][j][0]):G[m][j]=(int(z),a)
 d=(C.get(r*R+u),C.get(s*R+v));best=None
 for m,A in G.items():
  for n,B in G.items():
   D=boolprod(m,n)&~boolprod(n,m)
   for i in range(2):
    for j in range(2):
     if not D&(1<<(2*i+j)):continue
     for k in range(2):
      p=A[2*i+k];q=B[2*k+j]
      if p is not None and q is not None:
       z=min(*d,p[0],q[0])
       if best is None or z>best.bottleneck:best=Witness((r,s),(u,v),(p[1],q[1]),(i,k,j),(m,n),d,tuple(tuple(tuple(int(x)for x in row)for row in N[a].reshape(2,2))for a in (p[1],q[1])),z)
 return best

def discover(C,W):
 """Complete finite rank-two induced-diagonal support search when
 budget allows. Rank2 is minimal noncommutativity witness. Sort
 actual support counts; a pair's core minimum upper-bounds its
 joint witness bottleneck, so later lower-count pairs can be
 excluded after an incumbent. Cap refusal != no joint operation."""
 K,V=C.core();R=C.R;W.check(80*len(K));keep=np.flatnonzero(K%R!=0)
 order=keep[np.argsort(-V[keep],kind="stable")];rr=K[order]//R;cc=K[order]%R;best=None;examined=diag=0;complete=False
 # Reserve one measured actual raw scan for schedule reconstruction,
 # only a time forecast; hard caller deadline remains authoritative.
 end=W.end-C.seconds
 try:
  for h,j in enumerate(order):
   _remain(end);p=int(V[j])
   if best and p<=best.bottleneck:complete=True;break
   s,v=divmod(int(K[j]),R)
   # Exact vector support skip for all preceding edges. The two
   # cross cells must both be absent in the COMPLETE support graph.
   # No per-pair Python binary search for dense incompatible rows.
   r0=rr[:h];u0=cc[:h]
   good=(r0!=s)&(u0!=v)&(C.many(r0*R+v)==0)&(C.many(np.uint64(s*R)+u0)==0)
   examined+=h
   for z in np.flatnonzero(good):
    _remain(end);r,u=int(r0[z]),int(u0[z]);diag+=1;x=action_witness(C,r,s,u,v)
    if x is not None and(best is None or x.bottleneck>best.bottleneck):best=x
    if best and p<=best.bottleneck:break

  else:complete=True
 except (Refused,Unresolved,MemoryError):pass
 return best,dict(pairs_examined=examined,actual_induced_diagonals=diag,maximum_bottleneck_search_complete=complete,offered="rank-two diagonal empirical support witness; all other bases unresolved")

def match_plan(T,raw,O,X,W):
 """Reconstruct the SAME full-bank trie stopping rule used for
 support, not a changed selected-word trie. Only matched selected
 tests need old probabilities. Yield a disjoint native query
 range and its exact matrix endpoint marks."""
 rows={r:i for i,r in enumerate(X.rows)};cols={v:j for j,v in enumerate(X.tests)};actions={a:j+1 for j,a in enumerate(X.actions)}
 for a,b,r,y,D,E in T.blocks(raw,O,W):
  if r not in rows:continue
  i=rows[r];M=[]
  for v,t in D:
   if v in cols:M.append((t,0,i,cols[v]))
  if y in actions:
   for v,t in E:
    if v in cols:M.append((t,actions[y],i,cols[v]))
  if M:yield a,max(t for t,k,i,j in M),tuple(sorted(M))

def coverage(T,raw,O,X,W):
 n=b=r=0;mx=0
 for a,z,M in match_plan(T,raw,O,X,W):
  b+=z-a;n+=len(M);r+=1;mx=max(mx,z-a)
 return dict(matched_query_ranges=r,matched_query_bytes=b,matched_test_events=n,max_range_bytes=mx)

def positive_count_offer(X,exposure,bits):
 """An explicit general positive action proposal, not a fitted
 likelihood: M_a=I+diag(core observed counts)^-1 H_a(raw counts).
 Adding I preserves noncommutation; every row sum>=1. For any
 nonnegative normalized state, w_a=z M_a 1 lies between row sums;
 other bytes w=1, full Z>=1. Thus all-use raw gain <= sum actual
 action counts * log2(max row sum), without baseline probabilities.
 Actual portable CP and downstream state price by operation owner."""
 mats=[];U=0
 for k,a in enumerate(X.actions):
  M=tuple(tuple(F(X.action_counts[k][i][j],X.core_counts[i])+int(i==j)for j in range(2))for i in range(2))
  g=max(sum(row)for row in M);U+=int(exposure[k])*ticks(g,bits)[1]
  mats.append(tuple(tuple((v.numerator,v.denominator)for v in row)for row in M))
 return dict(actions=X.actions,matrices=mats,actual_action_counts=exposure,raw_upper_ticks=U,bits=bits,
  scope="raw count integer/rational proposal only; no relative population estimate or paid CP acceptance")

def dyadic(pair,limb):
 def f(a):
  m,e=a
  if type(m)is not int or type(e)is not int or m<0:raise ValueError("actual directed target endpoint")
  if not m:return F(0)
  if limb is not None and (m.bit_length()+max(0,e)>limb or 1+max(0,-e)>limb):raise Refused("actual endpoint exact limb")
  return F(m<<e)if e>=0 else F(m,1<<(-e))
 a,b=map(f,pair)
 if not 0<=a<=b<=1:raise ValueError("actual normalized target enclosure")
 return a,b

def corrected_pair(C,y,target,outputs,limb=None):
 """ACTUAL frozen static ICP1 base law, not selected DGR p alone.
 Given actual selected target and two/sparse static output queries
 at this matched source position, exact proper denominator extrema."""
 if not isinstance(C,Control)or C.order!=0:raise ValueError("actual phase126 static corrected base required")
 w=powers(C.rate,dict(zip(C.O,dict(C.rows).get(0,(0,)*len(C.O)))),limb)
 z=[];l=[];h=[]
 for c,v in w.items():
  a,b=dyadic(outputs[c],limb);z.append(v);l.append(a);h.append(b)
 if len(w)<256:z.append(F(1));l.append(max(F(0),1-sum(h)));h.append(min(F(1),1-sum(l[:-1])))
 a,b=box_extremum(z,l,h)
 if a<=0:raise ArithmeticError("actual proper corrected base")
 x,t=dyadic(target,limb);g=w.get(y,F(1))
 return limited(x*g/b,limb),min(F(1),limited(t*g/a,limb))

class Relative:
 """Optional exact interval moment consumer; NO traversal itself.
 Caller passes actual independent corrected-target pairs at sorted
 matched plan positions from existing native selected ledger.
 Unmatched test zero, no denominator read; no midpoint."""
 def __init__(self,plan,limb=None):
  self.P=iter(plan);self.current=None;self.limb=limb
  self.lo=[[[F(0)]*2 for _ in range(2)]for _ in range(3)];self.hi=[[[F(0)]*2 for _ in range(2)]for _ in range(3)]
  self.events=self.positions=self.ranges=0;self.next()
 def next(self):
  self.current=next(self.P,None);self.at=None;self.m=0;self.a=self.b=F(1)
  if self.current is not None:self.at=self.current[0]
 def feed(self,pos,pair):
  if pos!=self.at or self.current is None:raise ValueError("actual ordered matched corrected target")
  a,b=pair
  if not isinstance(a,F)or not isinstance(b,F)or not 0<a<=b<=1:raise Refused("unresolved positive corrected target endpoint")
  self.a=limited(self.a*a,self.limb);self.b=limited(self.b*b,self.limb);self.at+=1;self.positions+=1
  _,end,M=self.current
  while self.m<len(M)and M[self.m][0]==self.at:
   t,k,i,j=M[self.m];self.lo[k][i][j]=limited(self.lo[k][i][j]+1/self.b,self.limb)
   self.hi[k][i][j]=limited(self.hi[k][i][j]+1/self.a,self.limb);self.m+=1;self.events+=1
  if self.at==end:
   if self.m!=len(M):raise ArithmeticError("actual matched test end")
   self.ranges+=1;self.next()
 def result(self):
  if self.current is not None:raise Refused("incomplete matched relative moments")
  if any(self.lo[0][i][i]<=0 for i in range(2))or any(self.hi[0][i][1-i]for i in range(2)):raise ArithmeticError("actual diagonal support binding")
  A=tuple(tuple(tuple((self.lo[k][i][j]/self.hi[0][i][i],self.hi[k][i][j]/self.lo[0][i][i])for j in range(2))for i in range(2))for k in (1,2))
  return A,dict(actual_events=self.events,actual_positions=self.positions,actual_ranges=self.ranges,scope="empirical relative ratio matrices only; not proper learned population operator")

def main():
 p=argparse.ArgumentParser();p.add_argument("--base",required=True);p.add_argument("--raw",required=True);p.add_argument("--meta","--metadata",dest="meta",required=True)
 p.add_argument("--report",required=True);p.add_argument("--plan",required=True);p.add_argument("--seconds",type=float,required=True);p.add_argument("--memory",type=int,required=True)
 p.add_argument("--prior-report",required=True) # actual phase126 cost receipt
 a=p.parse_args();cap=_hard_cap(a.memory,None);W=Budget(START+a.seconds,cap)
 cp=Path(a.base).read_bytes();M=Control.read(cp)
 if M.order!=0 or not math.isfinite(a.seconds)or a.seconds<=0:raise ValueError("actual static incumbent and resources")
 raw,O,source=load_source(SimpleNamespace(raw=a.raw,metadata=a.meta));source["offsets_sha256"]=sha256(b"".join(int(x).to_bytes(8,"little")for x in O)).hexdigest()
 x=sha256(cp).hexdigest();old=sha256(M.base).hexdigest();prior=json.loads(Path(a.prior_report).read_text());S=prior.get("source")or {}
 if prior.get("cp_sha256")!=x or prior.get("old_cp_sha256")!=old or any(S.get(k)!=source[k]for k in ("sha256","bytes","docs","offsets_sha256")):raise ValueError("actual same corrected CP/source receipt")
 # Actual prior source cost reference only. No automatic native query.
 P=prior.get("selected_ledger")or {};report=dict(source=source,corrected_cp_sha256=x,old_cp_sha256=old,actual_as_limit=cap,seconds_contract=a.seconds,
  prior_selected_pass_seconds=P.get("full_seconds"),scope="raw-only finite empirical relative-operator support; no probability, no likelihood/effect estimate")
 atomic_json(a.plan,dict(source=source,corrected_cp_sha256=x,old_cp_sha256=old,plan=None))
 try:
  T=Trie(M.base,W);t=perf_counter();C=support(T,raw,O,W);U,r,c=rank_gate(C,W);report.update(dictionary_tests=T.R,actual_trie_depth=T.depth,actual_trie_nodes=len(T.n),support_records=C.records,distinct_support_keys=len(C.keys),actual_blocks=C.blocks,consumed_bytes=C.used,skipped_external_tail=len(raw)-C.used,scan_seconds=C.seconds,raw_support_full_seconds=perf_counter()-t,structural_rank_upper=U,active_rows=r,active_tests=c)
  if U<2:report["decision"]="exclude rank-two empirical basis on this complete offered packet"
  else:
   X,q=discover(C,W);report["support_search"]=q
   if X is None:report["decision"]="no diagonal joint support witness found; other bases/operations unresolved"
   else:
    report["witness_aggregate"]=dict(bottleneck=X.bottleneck,core_counts=X.core_counts);report["decision"]="empirical projected 2D support witness only; higher rank commuting/nonlinear alternatives and new paid likelihood remain unknown, no automatic query"
    try:
     z=coverage(T,raw,O,X,W);exposure=tuple(raw.count(bytes([a]))for a in X.actions)
     proposal=positive_count_offer(X,exposure,35);report["matched_plan"]=z;report["explicit_count_offer_upper"]=dict(numerator_only_raw_gain_upper_ticks=proposal["raw_upper_ticks"],bits=35,scope="only I+raw-count T relative action boost model; actual full CP fee and state resources still required")
     native=P.get("native")or {};priorq=float(native.get("query_seconds",0)or 0);priorobs=float(native.get("observe_seconds",0)or 0)
     report["new_query_cost_proxy"]=dict(observe_seconds=priorobs,query_seconds=priorq*z["matched_query_bytes"]/max(1,len(raw)),coverage_bytes=z["matched_query_bytes"],scope="same static-channel selected sparse pass, prior measured query scaling proxy; actual prep/target/sink/remaining work extra, no guaranteed wall")
     atomic_json(a.plan,dict(source=source,corrected_cp_sha256=x,old_cp_sha256=old,witness=X.descriptor(),plan=z,positive_count_offer=proposal,scope="private learned-dictionary IDs and actual causal stopping recipe; no raw values or probabilities"))
    except (Refused,Unresolved,MemoryError)as e:report["matched_plan_unresolved"]=str(e)or type(e).__name__
 except (Refused,Unresolved,MemoryError)as e:report["decision"]="partial resource refusal; no absence/zero claim";report["refused"]=str(e)or type(e).__name__
 report.update(full_seconds_before_finalization=perf_counter()-START,**nowusage());atomic_json(a.report,report)
if __name__=="__main__":main()
