"""Exact alternative source one-hole template support miner.
Sparse middle-incidence join over canonical output contexts. The
candidate SET equals the exhausted direct Miner; order may change.
No learned/source gold labels or language-specific affixes.
"""
from array import array
from collections import defaultdict,Counter
from time import perf_counter
import numpy as np
from lemma_capture_candidates import Miner,Candidate,raw
from capture_rewrite import Template
from reward_transducer_search import Refuse

MAX32=(1<<32)-1
class JoinMiner(Miner):
 def preflight_join(self):
  # Named scalar-record envelope, not Python/NumPy allocator RSS.
  # One key + three uint32 fields per posting; pessimistic occurrence
  # bound from actual AC output-chain maximum. Build and sort phases
  # have different live payloads. Sorting implementation scratch is
  # separate from this named array bound.
  total=sum(map(len,self.W));longest=max(map(len,self.W),default=0)
  P=total*self.A.maxout;refs=sum(map(len,self.refs.values()));schemas=len(self.schemas);maxmem=max((len(S.members)for S in self.schemas),default=0)
  return dict(postings_upper=P,build_records=self.retained+2*total+4*P+2*(longest+1),
              sort_group_records=self.retained+6*P+refs+5*schemas+3*maxmem,
              uint32_safe=len(self.W)<=MAX32 and len(self.patterns)<=MAX32 and total<=MAX32 and longest<=MAX32)
 def _postings(self):
  C=self.C;K=array('Q');A=array('I')
  if K.itemsize!=8 or A.itemsize!=4:raise Refuse("physical array widths")
  # Intern path transitions, not hash fingerprints. Equality of
  # resulting IDs iff actual complete symbol prefix/suffix equality.
  F={};G={};prev=-1;P=S=();scratch=0
  def step(D,k,other):
   if k not in D:
    if len(D)>=MAX32:raise Refuse("actual context ID width")
    C.charge(0,self.retained+len(D)+len(other)+1+4*len(K)+scratch)
    D[k]=len(D)+1
   return D[k]
  for m,w,p in self.A.scan(self.W,C):
   if w!=prev:
    x=self.W[w];scratch=2*(len(x)+1)
    C.charge(0,self.retained+len(F)+len(G)+4*len(K)+scratch)
    P=[0]*(len(x)+1);S=[0]*(len(x)+1)
    for j,a in enumerate(x):C.charge();P[j+1]=step(F,(P[j],a),G)
    for j in reversed(range(len(x))):C.charge();S[j]=step(G,(S[j+1],x[j]),F)
    prev=w
   e=p+len(self.patterns[m])
   if not 0<=p<e<=len(self.W[w])or max(m,w,p)>MAX32:raise RuntimeError("actual occurrence ID/extent")
   C.charge(1,self.retained+len(F)+len(G)+4*(len(K)+1)+scratch)
   K.append((P[p]<<32)|S[e]);A.extend((m,w,p))
  self.stats["join_prefix_nodes"]=len(F)+1;self.stats["join_suffix_nodes"]=len(G)+1
  self.stats["join_postings"]=len(K);self.stats["join_posting_arrays_bytes"]=len(K)*8+len(A)*4
  # F/G and current word arrays leave scope before sort/consumer.
  return K,A
 def _joined(self,K,A):
  C=self.C;n=len(K);named=self.retained+6*n;C.charge(n,named)
  T=perf_counter();order=np.argsort(np.frombuffer(K,dtype=np.uint64),kind="stable")
  self.stats["join_sort_seconds"]=perf_counter()-T;self.stats["join_order_bytes"]=order.nbytes;C.charge(0,named)
  # At most one empty middle in each injective input schema. We never
  # enumerate empty-pattern occurrences: only query q+t in output
  # vocabulary for contexts touched by >=1 nonempty witness.
  empty={}
  for j,S in enumerate(self.schemas):
   for l,m in S.members:
    C.charge()
    if not m:
     if j in empty:raise RuntimeError("noninjective empty middle")
     C.charge(0,named+len(empty)+1);empty[j]=l
  named+=len(empty);C.charge(0,named)
  i=0
  while i<n:
   k=int(K[int(order[i])]);r=int(order[i]);m,w,p=A[3*r:3*r+3]
   q=self.W[w][:p];t=self.W[w][p+len(self.patterns[m]):];qb,tb=raw(q),raw(t);literal=len(qb)+len(tb)
   D={};rows=0;end=i
   while end<n and int(K[int(order[end])])==k:
    r=int(order[end]);m,w,p=A[3*r:3*r+3]
    for j,l in self.refs[m]:
     C.charge();self.stats["join_witness_terms"]+=1
     if self.schemas[j].literal_bytes+literal+10>self.cap:continue
     H=D.get(j)
     if H is None:C.charge(0,named+len(D)+1+rows);H={};D[j]=H
     if l not in H:rows+=1;C.charge(0,named+len(D)+rows);H[l]=w
     elif H[l]!=w:raise RuntimeError("same projected context/input gives different word")
     self.stats["join_eligible_terms"]+=1
    end+=1
   self.stats["join_contexts"]+=1;self.stats["join_schema_context_rows"]+=len(D);self.stats["join_peak_context_pairs"]=max(self.stats["join_peak_context_pairs"],rows)
   z=self.wid.get(q+t) # empty middle candidate output, if nonempty
   C.charge(0,named+3*len(D)+rows)
   for j,H in sorted(D.items()):
    C.charge();S=self.schemas[j]
    if z is not None and j in empty:
     l=empty[j]
     if l in H:raise RuntimeError("empty middle also nonempty")
     rows+=1;C.charge(0,named+3*len(D)+rows);H[l]=z
    if len(H)<2:continue
    T=Template((raw(S.prefix),raw(S.suffix)),((0,qb),(1,0),(0,tb)))
    if len(T.wire())>self.cap:continue
    # Actual available IDs form output support independent of observed
    # membership. Empty output is unavailable, exactly as old actual().
    C.charge(len(S.members),named+3*len(D)+rows+len(S.members)+2*len(H))
    avail=tuple(l for l,m in S.members if q or t or m)
    R=tuple(sorted(H.items()))
    if len({w for l,w in R})!=len(R):raise RuntimeError("one-hole output injectivity")
    self.stats["join_member_exports"]+=len(S.members)
    self.status["candidates"]+=1
    yield Candidate(T,j,R,avail,sum(self.counts[w]for l,w in R))
   i=end
 def offer(self,route="auto"):
  if route in ("stream","store"):
   yield from super().offer(route);return
  if route not in ("auto","join"):raise ValueError("route")
  self.status=dict(complete=False,reason="not started",candidates=0)
  C=self.C;start=perf_counter()
  try:
   if not self.ready:self.prepare()
   plan=self.preflight_join()
   # Robust no-probe default if worst named storage does not fit.
   # Explicit join can be requested after measured direct generator
   # bottleneck; actual posting cap still checked, refusal charged.
   use=plan["uint32_safe"] and (route=="join" or max(plan["build_records"],plan["sort_group_records"])<=C.records)
   if not use:
    self.stats["join_preflight_declined"]+=1
    yield from super().offer("stream")
    self.status["join_plan"]=plan;return
   self.status.update(route="join",join_plan=plan)
   try:K,A=self._postings()
   except Refuse:
    # No candidates emitted. Drop failed optional prep before exact
    # direct route, if remaining same budget permits; no free retry.
    self.stats["join_preparation_refused"]+=1
    yield from super().offer("stream")
    self.status["join_plan"]=plan;self.status["failed_join_preparation"]=True;return
   self.stats["join_prepare_seconds"]=perf_counter()-start
   try:yield from self._joined(K,A)
   except Refuse:
    if self.status["candidates"]:raise
    del K,A;self.stats["join_before_emit_refused"]+=1
    yield from super().offer("stream")
    self.status["join_plan"]=plan;self.status["failed_join_before_emit"]=True;return
   self.status.update(complete=True,reason="exhausted same finite physical one-hole >=2 support candidate set; different enumeration order")
  except Refuse:self.status["reason"]="named refusal; unresolved candidate space"
  self.status.update(work=C.work,peak_named=C.peak,stats=dict(self.stats),seconds=perf_counter()-start)
