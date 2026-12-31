"""Exact finite-state frozen CTM1/CTP1 route compiler. Longest
chronological suffix patterns (incl BOS terminal sentinel), phase
outputs, no raw prefix tape or maxdepth-bit rolling integer state."""
from ctw_mdl import Model,kt_prob,F,Z,O,Refuse
from array import array
from time import perf_counter
class Compiled:
 def __init__(self,M,payload_cap=None):
  self.M=M;start=perf_counter();self.ch=[array("i"),array("i"),array("i")];self.out=array("i");self.rows={};self.limit=payload_cap;self.pattern_bits=0;self.new()
  def mark(p,phase,row,c):
   self.rows[row]=c;k=0
   for b in p:
    self.pattern_bits+=1;v=self.ch[b][k]
    if v<0:v=self.new();self.ch[b][k]=v
    k=v
   old=self.out[k*8+phase]
   if old>=0 and old!=row:raise AssertionError("duplicate pattern")
   self.out[k*8+phase]=row
  def seq(h,l):return tuple(h>>i&1 for i in range(l-1,-1,-1))
  for phase,root in enumerate(M.roots):
   mark((),phase,2*M.ids[id(root)],root.counts);Q=[(root,0,0)]
   while Q:
    z,h,d=Q.pop()
    if z.term is not None:mark((2,)+seq(h,d),phase,2*M.ids[id(z)]+1,z.term)
    for b,key,L,k in z.children:
     mark(seq(h|(b<<d),d+1),phase,2*M.ids[id(k)],k.counts)
     Q.append((k,h|(key<<d),d+L))
  # BFS complete actual automaton; output inheritance picks longest
  # phase-compatible suffix, terminal BOS sentinel appears once/reset.
  fail=array("i",[0])*len(self.ch[0]);Q=array("I")
  for b in range(3):
   v=self.ch[b][0]
   if v<0:self.ch[b][0]=0
   else:Q.append(v)
  j=0
  while j<len(Q):
   u=Q[j];j+=1;f=fail[u]
   for p in range(8):
    if self.out[u*8+p]<0:self.out[u*8+p]=self.out[f*8+p]
   for b in range(3):
    v=self.ch[b][u]
    if v<0:self.ch[b][u]=self.ch[b][f]
    else:fail[v]=self.ch[b][f];Q.append(v)
  self.log=dict(states=len(self.ch[0]),pattern_symbols=self.pattern_bits,packed_runtime_arrays=sum(len(x)*x.itemsize for x in self.ch)+len(self.out)*self.out.itemsize,preparation_arrays=(len(fail)+len(Q))*4,compile_seconds=perf_counter()-start,rows=len(self.rows),context_capacity=2*len(M.ids));self.reset()
 def new(self):
  n=len(self.out)//8
  # actual packed array payload contract, not object/RSS hard cap
  if self.limit is not None and (n+1)*52>self.limit:raise Refuse("compiled automaton payload")
  for x in self.ch:x.append(-1)
  self.out.extend((-1,)*8);return n
 def reset(self):self.state=self.ch[2][0];self.phase=0
 def context(self):
  i=self.out[self.state*8+self.phase];return i,self.rows[i]
 def predict_bit(self,b=1):return kt_prob(self.context()[1],b)
 def prob_n_d(self):
  i,c=self.context();return i,2*c[1]+1,2*(sum(c)+1)
 def observe_bit(self,b):
  self.state=self.ch[b][self.state];self.phase=(self.phase+1)%8
 def observe(self,x):
  for b in range(7,-1,-1):self.observe_bit(x>>b&1)
 def snapshot(self):return self.state,self.phase
 def restore(self,z):self.state,self.phase=z
 def vec(self):
  if self.phase:raise ValueError("phase")
  Q=[(self.state,O)]
  for p in range(8):
   Q=[(self.ch[b][s],w*kt_prob(self.rows[self.out[s*8+p]],b))for s,w in Q for b in(0,1)]
  return tuple(w for s,w in Q)
 def mask_mass(self,mask):
  if self.phase or mask<0 or mask>>256:raise ValueError("mask")
  Q=[(self.state,0,mask,O)];z=Z
  while Q:
   s,p,M,w=Q.pop();n=1<<(8-p)
   if M==(1<<n)-1:z+=w;continue
   if not M:continue
   d=n//2;A=(M&((1<<d)-1),M>>d);c=self.rows[self.out[s*8+p]]
   for b,k in enumerate(A):
    if k:Q.append((self.ch[b][s],p+1,k,w*kt_prob(c,b)))
  return z
def decide(M,N,cap):
 """Full compile+actual source-only matched per-step work comparison.
 Caller declares remaining expected same-law bit observations N.
 Deterministic manufactured probe (all-zero/one and random balanced
 raw history) no corpus. If measured signs differ, preserve direct.
 Not a future wall-time theorem. Actual full cost logged."""
 from random import Random
 t=perf_counter()
 try:A=Compiled(M,cap)
 except Refuse:return M,dict(selected="direct",reason="payload cap",compile_seconds=perf_counter()-t)
 # Probe length derived from actual compiled state count and planned
 # consumer length: at most one pass of state count per regime, enough
 # only as empirical cost measurement, no guessed workload distribution.
 k=min(N,max(1,len(A.ch[0])));R=Random(20261231);patterns=(("constant",0),("random",None));rows=[]
 for name,z in patterns:
  X=tuple(z if z is not None else R.getrandbits(1)for _ in range(k));tt=[]
  for C in (M,A):
   C.reset();s=perf_counter();out=[]
   for b in X:out.append(C.context());C.observe_bit(b)
   tt.append((perf_counter()-s,out))
  if tt[0][1]!=tt[1][1]:raise AssertionError("exact context compiler")
  rows.append(dict(name=name,probe_bits=k,direct_seconds=tt[0][0],compiled_seconds=tt[1][0]))
 M.reset();A.reset();prep=perf_counter()-t;good=bool(k)and all(prep+N*r["compiled_seconds"]/k<N*r["direct_seconds"]/k for r in rows)
 return (A if good else M),dict(selected="compiled"if good else"direct",compiler=A.log,probe=rows,probe_total_seconds=perf_counter()-t)
