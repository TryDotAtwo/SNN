"""Streamed first-return SPX observer with packed rolling belief and
conditional posterior-count moments. No retained per-event graph.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from types import SimpleNamespace
import sys
from stochastic_pst import Model,primitive,Refused,ticks,SourcePolicy,controlled_score
from reciprocal_scaled import Lane,Interval,ZERO,ONE,ceil_log2
from spx_return_graph import I,Z,mul,add,positive,ratio_ticks,maxlane
from spx_compact_source import width

def exponent_bound(S,p,rows):
 # Positive path lower: each emission/base >= alpha, each positive
 # transition >=1 / actual maximum row total. Upper: emission/base
 # <=1/beta. Counts normalize and are at most N. Coarse factor2 per
 # directed arithmetic rounding; includes ratio/division and sums.
 M=S.old;T=1
 for a in range(len(M.inc.ops)):
  for s in range(M.K):T=max(T,sum(w for j,w in M.row(a,s)))
 for A in rows:T=max(T,sum(w for j,w in A))
 N=S.tape.N;A=ceil_log2(1/S.alpha);B=ceil_log2(1/S.beta);C=ceil_log2(F(T))
 # For normalized suffix count recurrence each division by a suffix
 # mass can amplify a pessimistic interval lower bound by O(N)
 # exponent per step. Use the elementary quadratic depth envelope
 # rather than assume exact relative error cancellation in count
 # arithmetic. Exponent CODE width grows only logarithmically.
 E=(N+1)*(N+1)*(2*(A+B+C+M.K+16))+p+(N+1).bit_length()+8
 return E

class Codec:
 def __init__(self,p,E):
  self.p=p;self.E=E;self.m=max(1,(p+7)//8);self.e=max(1,(E.bit_length()+1+7)//8);self.one=self.m+self.e;self.slot=2*self.one
 def write_lane(self,b,i,x):
  if x.d!=1 or x.n.bit_length()>self.p or abs(x.e)>self.E:raise Refused("packed arithmetic certificate")
  j=i+self.m;b[i:j]=x.n.to_bytes(self.m,"little");b[j:j+self.e]=x.e.to_bytes(self.e,"little",signed=True)
 def read_lane(self,b,i):
  j=i+self.m;return Lane(int.from_bytes(b[i:j],"little"),1,int.from_bytes(b[j:j+self.e],"little",signed=True))

class Packed:
 def __init__(self,M,n,C,kind):
  self.C=C;self.n=n;self.B=M.buffer(n*C.slot,kind);self.b=self.B.b
 def get(self,i):
  x=i*self.C.slot;return Interval(self.C.read_lane(self.b,x),self.C.read_lane(self.b,x+self.C.one))
 def put(self,i,q):
  x=i*self.C.slot;self.C.write_lane(self.b,x,q.lo);self.C.write_lane(self.b,x+self.C.one,q.hi)
 def copyrow(self,d,src,s,n):
  w=n*self.C.slot;a=d*w;b=s*w
  self.b[a:a+w]=memoryview(src.b)[b:b+w]
 def close(self):self.b=None;self.B.close()

class Counts:
 """Exact packed integer path counts, or scaled interval counts."""
 def __init__(self,M,K,J,C,hard,N):
  self.K=K;self.J=J;self.hard=hard;self.C=C;self.w=width(N)if hard else C.slot
  if hard:self.B=M.buffer(K*J*self.w,"hard_count_moments");self.b=self.B.b
  else:self.P=Packed(M,K*J,C,"soft_count_moments")
 def get(self,s,j):
  i=s*self.J+j
  if not self.hard:return self.P.get(i)
  a=i*self.w;return int.from_bytes(self.b[a:a+self.w],"little")
 def put(self,s,j,q):
  i=s*self.J+j
  if not self.hard:self.P.put(i,q);return
  a=i*self.w;self.b[a:a+self.w]=q.to_bytes(self.w,"little")
 def copyrow(self,s,B,t):
  if not self.hard:self.P.copyrow(s,B.P,t,self.J);return
  w=self.J*self.w;a=s*w;b=t*w;self.b[a:a+w]=memoryview(B.b)[b:b+w]
 def zero(self,s):
  if self.hard:
   w=self.J*self.w;a=s*w;self.b[a:a+w]=bytes(w)
  else:
   for j in range(self.J):self.put(s,j,Z)
 def close(self):
  if self.hard:self.b=None;self.B.close()
  else:self.P.close()

def clamp_count(x,N,p):
 # Exact conditional count <= number of remaining opportunities <= N.
 # Round the integer upper outward to match packed p-bit ABI.
 top=positive(F(N),p).hi
 if x.hi.cmp(top)>0:return Interval(x.lo,top)
 return x

@dataclass(frozen=True)
class Eval:
 rows:tuple
 lo:int
 hi:int
 identity:object

class Engine:
 """Drop-in acquisition engine: scalar relaxed upper, actual witness
 moments, actual tied-row scores and posterior count replay.
 """
 def __init__(self,D,p,work):
  self.D=D;self.S=D.S;self.M=self.S.old;self.mem=self.S.M;self.W=work;self.p=p;self.K=self.M.K
  self.identity=object();self.closed=False;self.route="compact-stream";self.on_close=None;self.evictions=[]
  self.labels=tuple((g,j)for g,A in enumerate(D.dst)for j in A)
  C=Codec(p,exponent_bound(self.S,p,self.D.old));over=sys.getsizeof(bytearray())+1
  nv=4+(0 if self.S.det else 2);need=nv*(self.K*C.slot+over)+2*(self.K*C.slot+over)
  if self.D.effects.count_bound*self.D.effects.stride+over+need<=self.mem.room():self.D.effects.materialize()
  self.route+=":"+self.D.effects.route
  self.forecast=SimpleNamespace(retained_records=self.S.records+len(self.D.effects)+len(self.labels)+6*self.K)
  self.upper_value=None;self.passes=0;self.batches=0;self.peak_batch=0
  # Actual immutable emission ratios, no per-event cache. Old packed
  # trace reused directly if present. Generic old posterior summed.
 def close(self):
  if not self.closed:
   self.closed=True;self.D.effects.close();self.mem.replace("posterior_count_reserve",0)
   if self.on_close is not None:self.on_close(dict(route=self.route,passes=self.passes,batches=self.batches,peak_batch=self.peak_batch,cache_evictions=tuple(self.evictions)))
 def _ensure(self,n):
  if n<=self.mem.room():return
  if self.D.effects.buffer is not None:
   self.D.effects.close();self.evictions.append("effect-record-cache")
  if n<=self.mem.room():return
  if self.S.drop_action_cache():self.evictions.append("shared-atom-action-cache")
  if n>self.mem.room():raise Refused("rolling physical storage cap")
 def _row(self,a,s,rows):
  g=self.D.ids.get((a,s))
  return (self.M.row(a,s)if rows is None or g is None else rows[g]),g
 def _pterms(self,A,V):
  return tuple((j,mul(positive(q,self.p),V.get(j),self.p))for j,q in primitive(A))
 def _old_deterministic_mass(self,d,start,state):
  S=self.S;D=S.tape.docs[d];v=I;s=state
  for i in range(start,len(D)):
   l,c=D[i];z=S.tape.P[l,c];a=S.action(l,c);r=positive(self.M.inc.rows[s].prob(z,c)/z,self.p);v=mul(v,r,self.p);s=self.M.row(a,s)[0][0]
   self.W.charge(1,kind="spx_stream_old_mass")
  return v
 def _buffers(self,C,batch,hard,oracle,witness):
  M=self.mem;K=self.K;A=[];over=sys.getsizeof(bytearray())+1
  nv=(2 if oracle else 0)+(2 if not oracle or witness else 0)+(0 if self.S.det else 2)
  need=nv*(K*C.slot+over)+(2*(K*batch*(width(self.S.tape.N)if hard else C.slot)+over)if batch else 0)
  self._ensure(need)
  self.W.charge(0,self.forecast.retained_records+2*K*batch,"spx_packed_rolling_admit")
  def pair(kind):
   x=Packed(M,K,C,kind);A.append(x);y=Packed(M,K,C,kind);A.append(y);return [x,y]
  try:
   U=pair("oracle_mass")if oracle else None
   V=pair("witness_mass"if oracle else "actual_mass")if not oracle or witness else None
   O=pair("old_mass")if not self.S.det else None
   H=None
   if batch:
    x=Counts(M,K,batch,C,hard,self.S.tape.N);A.append(x);y=Counts(M,K,batch,C,hard,self.S.tape.N);A.append(y);H=[x,y]
   return A,U,V,O,H
  except BaseException:
   for a in reversed(A):a.close()
   raise
 def _mark(self,g,j,lookup):return lookup.get((g,j))if g is not None else None
 def _counts_update(self,H,s,terms,g,lookup,remaining,hard):
  old,new=H;p=self.p
  if len(terms)==1:
   j,w=terms[0];new.copyrow(s,old,j);m=self._mark(g,j,lookup)
   if m is not None:
    c=new.get(s,m);new.put(s,m,c+1 if hard else clamp_count(add(c,I,p),remaining,p))
   return
  if hard:raise ArithmeticError("hard count requires actual point policy")
  den=Z
  for j,w in terms:den=add(den,w,p)
  for k in range(new.J):
   num=Z
   for j,w in terms:
    c=old.get(j,k)
    if self._mark(g,j,lookup)==k:c=add(c,I,p)
    num=add(num,mul(w,c,p),p)
   new.put(s,k,clamp_count(num.div(den,p)if num.hi.n else Z,remaining,p))
 def _doc(self,d,first,state,rows,oracle,witness,labels,C,U,V,O,H,hard):
  S=self.S;D=S.tape.docs[d];start=first if S.det else 0;s0=state if S.det else 0;p=self.p;K=self.K
  tr=None if S.trace is None else S.trace[d]
  baseline=I if S.det and tr is not None else (self._old_deterministic_mass(d,start,s0)if S.det else None)
  lookup={k:i for i,k in enumerate(labels)}
  for i in range(len(D)-1,start-1,-1):
   l,c=D[i];z=S.tape.P[l,c];a=S.action(l,c);last=i+1==len(D)
   for s in range(K):
    r=positive(self.M.inc.rows[s].prob(z,c)/z,p)
    if S.det and tr is not None and s==int(tr[i]):baseline=mul(r,baseline,p)
    self.W.charge(1,self.forecast.retained_records,"spx_packed_stream_atom")
    if last:
     if U is not None:U[1].put(s,r)
     if V is not None:V[1].put(s,r)
     if O is not None:O[1].put(s,r)
     if H is not None:H[1].zero(s)
     continue
    if O is not None:
     A=self.M.row(a,s);t=self._pterms(A,O[0]);f=Z
     for j,w in t:f=add(f,w,p)
     O[1].put(s,mul(r,f,p));self.W.charge(len(t),kind="spx_stream_old_edges")
    A,g=self._row(a,s,rows)
    chosen=None
    if U is not None:
     if g is None:
      t=self._pterms(A,U[0]);f=Z
      for j,w in t:f=add(f,w,p)
      U[1].put(s,mul(r,f,p))
     else:
      t=tuple((j,U[0].get(j))for j in self.D.dst[g]);best=t[0]
      for q in t[1:]:
       if q[1].lo.cmp(best[1].lo)>0:best=q
      chosen=best[0];f=Interval(best[1].lo,maxlane(w.hi for j,w in t));U[1].put(s,mul(r,f,p))
     self.W.charge(len(t),kind="spx_stream_oracle_edges")
    if V is not None:
     t=((chosen,V[0].get(chosen)),)if chosen is not None else self._pterms(A,V[0]);f=Z
     for j,w in t:f=add(f,w,p)
     V[1].put(s,mul(r,f,p));self.W.charge(len(t),kind="spx_stream_candidate_edges")
     if H is not None:
      self._counts_update(H,s,t,g,lookup,len(D)-i,hard)
      self.W.charge(len(labels)*(len(t)if len(t)>1 else 1),kind="spx_stream_count_coordinates")
   for B in (U,V,O,H):
    if B is not None:B.reverse()
  if O is not None:baseline=O[0].get(s0)
  u=None if U is None else U[0].get(s0);v=None if V is None else V[0].get(s0)
  h=()if H is None else tuple(H[0].get(s0,j)for j in range(len(labels)))
  return u,v,baseline,h
 def _pass(self,rows,oracle,witness,labels):
  P=self.p;K=self.K;S=self.S;C=Codec(P,exponent_bound(S,P,self.D.old if rows is None else rows))
  hard=oracle and S.det;A,U,V,O,H=self._buffers(C,len(labels),hard,oracle,witness)
  lo=hi=ul=uh=0;counts=[0 if hard else Z for k in labels];self.passes+=1
  try:
   for d,first,state in self.D.effects.records():
    u,v,b,h=self._doc(d,first,state,rows,oracle,witness,labels,C,U,V,O,H,hard)
    if u is not None:
     a,z=ratio_ticks(u,b,S.bits);ul+=a;uh+=z
    if v is not None:
     a,z=ratio_ticks(v,b,S.bits);lo+=a;hi+=z
    for j,x in enumerate(h):counts[j]=(counts[j]+x if hard else clamp_count(add(counts[j],x,P),S.tape.N,P))
   if hard:counts=[Interval(Lane(x),Lane(x))for x in counts]
   return (ul,min(uh,self.D.upper)),(lo,min(hi,self.D.upper)),tuple(counts)
  finally:
   for a in reversed(A):a.close()
 def _batch(self,rows,oracle):
  C=Codec(self.p,exponent_bound(self.S,self.p,self.D.old if rows is None else rows));K=self.K
  hard=oracle and self.S.det
  # Actual named scalar buffer bytes, one extra count coordinate must
  # fit. Compare exact current allocation contract, not guessed records.
  nv=(4 if oracle else 2)+(0 if self.S.det else 2)
  overhead=sys.getsizeof(bytearray())+1
  scalar=nv*(K*C.slot+overhead)
  per=2*K*(width(self.S.tape.N)if hard else C.slot)
  if self.labels:self._ensure(scalar+2*overhead+per)
  room=self.mem.room()-scalar-2*overhead
  n=min(len(self.labels),max(0,room//max(1,per)),max(0,(self.W.rc-self.forecast.retained_records)//max(1,2*K)))
  if self.labels and n<1:raise Refused("no feasible packed moment coordinate")
  return n
 def upper(self):
  u,v,C=self._pass(None,True,False,())
  self.upper_value=u[1];return self.upper_value
 def _reserve_count_output(self,rows):
  # Known finite output labels, distinct from per-event storage.
  # Size actual Python scalar objects with the largest permitted
  # fields; reserve two summaries during caller old/new comparison.
  E=exponent_bound(self.S,self.p,self.D.old if rows is None else rows)
  L=Lane((1<<max(self.p,self.S.tape.N.bit_length()))-1,1,E);V=Interval(L,L)
  lane=sys.getsizeof(L)+sys.getsizeof(L.__dict__)+sum(sys.getsizeof(x)for x in (L.n,L.d,L.e))
  val=sys.getsizeof(V)+sys.getsizeof(V.__dict__)+2*lane
  shape=[{j:None for j in A}for A in self.D.dst]
  n=2*(sys.getsizeof(shape)+sum(sys.getsizeof(D)+sum(sys.getsizeof(j)+val for j in D)for D in shape))
  old=self.mem.kinds.get("posterior_count_reserve",0)
  if n>old:self._ensure(n-old)
  self.mem.replace("posterior_count_reserve",max(old,n))
 def _moments(self,rows,oracle):
  self._reserve_count_output(rows)
  J=self._batch(rows,oracle);R=[{}for _ in self.D.keys];lo=None;hi=None
  if not self.labels:return 0,0,tuple(R)
  for i in range(0,len(self.labels),J):
   A=self.labels[i:i+J];self.batches+=1;self.peak_batch=max(self.peak_batch,len(A))
   u,v,C=self._pass(rows,oracle,True,A)
   # Recomputed oracle choices depend on identical mass recurrence and
   # precision, never the count coordinate. Intersect raw endpoints.
   lo=v[0]if lo is None else max(lo,v[0]);hi=v[1]if hi is None else min(hi,v[1])
   for (g,j),x in zip(A,C):
    if x.hi.n:R[g][j]=x
  if lo>hi:raise ArithmeticError("batch raw enclosure")
  return lo,hi,tuple(R)
 def witness(self):
  l,h,C=self._moments(None,True);return l,C
 def evaluate(self,rows):
  rows=self.D.check(rows);u,v,C=self._pass(rows,False,False,())
  if v[0]>v[1]:raise ArithmeticError("actual score enclosure")
  return Eval(rows,v[0],v[1],self.identity)
 def posterior(self,E,rows):
  rows=self.D.check(rows)
  if E.identity is not self.identity or rows!=E.rows:raise ValueError("actual posterior valuation")
  l,h,C=self._moments(rows,False)
  if max(l,E.lo)>min(h,E.hi):raise ArithmeticError("actual posterior score mismatch")
  return C


def exact_scorer(limb,memory):
 """No unbounded distinct-atom cache and no source tuple trace.
 Exact probabilities with preflight mathematical denominator bound,
 directed logs. If exact arithmetic cannot fit, refusal preserves the
 existing scaled score enclosure; no unsafe approximate acceptance.
 """
 import struct
 ptr=struct.calcsize("P");di=sys.int_info.bits_per_digit;ds=sys.int_info.sizeof_digit
 def intbytes(b):return sys.getsizeof(0)+max(0,(b+di-1)//di-1)*ds
 def physical(P):
  return sys.getsizeof(P)+sum(sys.getsizeof(A)+sum(sys.getsizeof(x)+sum(sys.getsizeof(v)for v in x)for x in A)for A in P)
 def score(tape,old,new,bits,work):
  M=(Model.wrap(old),Model.wrap(new))
  if any(A.base!=tape.base for A in M):raise ValueError("same actual base")
  det=tuple(not any(len(A)>1 for A in Q.over.values())for Q in M)
  lo=hi=peak=0
  try:
   for D in tape.docs:
    P=[Q.reset()for Q in M];memory.replace("exact_posterior",physical(P))
    for i,(l,c) in enumerate(D):
     z=tape.P[l,c];a=[]
     for k,Q in enumerate(M):
      A=P[k];act=Q.action_id(l,c)
      if det[k]:
       s=A[0][0];v=Q.inc.rows[s].prob(z,c);P[k]=((Q.row(act,s)[0][0],1),)
       size=max(v.numerator.bit_length(),v.denominator.bit_length())
       if size>limb:raise Refused("exact deterministic emission limb")
       peak=max(peak,size);work.charge(1,kind="spx_stream_exact_point")
      else:
       last=i+1==len(D)
       # Common denominator divides Zbelief * denom(B) *
       # product over active states of emission/transition row sums.
       q=sum(w for s,w in A);B=q.bit_length()+z.denominator.bit_length()
       for s,w in A:
        B+=Q.inc.rows[s].total.bit_length()
        if not last:B+=sum(v for j,v in Q.row(act,s)).bit_length()
       if B>limb:raise Refused("exact posterior denominator bound")
       # Prospective named retained ticket vector, actual Python
       # integer digit layout and tuple/reference widths. Existing
       # old/new beliefs stay charged until replacement. Temporary
       # Fraction products/allocator separately OS governed.
       req=(2*intbytes(B) if last else sys.getsizeof(())+Q.K*(ptr+sys.getsizeof((0,0))+sys.getsizeof(Q.K-1)+intbytes(B)))
       if req>memory.room():raise Refused("exact posterior physical preflight")
       if last:
        v=Q.probability(A,z,c);size=max(v.numerator.bit_length(),v.denominator.bit_length())
        if size>limb:raise Refused("exact last emission limb")
        peak=max(peak,size);work.charge(len(A),kind="spx_stream_exact_last")
       else:
        T=Q.transfer(A,l,c,z,False,work);v=T.prob;P[k]=T.post;peak=max(peak,T.limb)
        if T.limb>limb:raise Refused("exact posterior actual limb")
      memory.replace("exact_posterior",physical(P));a.append(v)
     x,y=ticks(a[1]/a[0],bits);lo+=x;hi+=y
   return lo,hi,peak
  finally:memory.replace("exact_posterior",0)
 return score

