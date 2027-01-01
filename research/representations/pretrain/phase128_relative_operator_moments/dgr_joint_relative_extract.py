"""Actual matched-only relative predictive moments on frozen static ICP1.
One native old DGR traversal of caller source, sparse old probabilities
ONLY at exact matched private plan positions, no full target/dense packet.
No source/model acceptance here: empirical directed moments + candidate
arithmetic/observable structure, all proper full likelihood by owner.
"""
from time import perf_counter
START=perf_counter()
import argparse,json,math,struct,sys
from pathlib import Path
from types import SimpleNamespace
from fractions import Fraction as F
from hashlib import sha256
from predictive_state_operations_cli import load_source,atomic_json,nowusage
from dgr_target_ledger import _head,_hard_cap,_remain
from dgr_selected_ledger import Schedule,Query as SetQuery,export
from semantic_shared_renewal_io import Unresolved
from stochastic_pst import Refused,ticks
from dgr_innovation_source_driver import Control
from dgr_innovation_readout import powers,limited
from dgr_innovation_discovery import box_extremum
from dgr_joint_relative_preflight import Trie,Witness,Budget,match_plan,boolprod,dyadic

def shape(M):
 return type(M)is list and len(M)==2 and all(type(a)is list and len(a)==2 and all(type(x)is int and x>=0 for x in a)for a in M)
def tuplemat(M):return tuple(tuple(a)for a in M)
def witness(j,T):
 x=j["witness"];r=tuple(x["rows"]);v=tuple(x["tests"]);a=tuple(x["actions"]);p=tuple(x["path"]);m=tuple(x["action_support_masks"]);d=tuple(x["core_counts"]);N=x["action_counts"];z=x["min_actual_witness_path_count"]
 if any(len(t)!=2 for t in (r,v,a,m,d))or len(p)!=3 or any(type(k)is not int for t in (r,v,a,m,d,p)for k in t)or type(z)is not int or z<=0:raise ValueError("actual private witness extent")
 if len(set(r))!=2 or len(set(v))!=2 or len(set(a))!=2 or any(not 0<=i<T.R for i in r)or any(not 0<i<T.R for i in v)or any(not 0<=i<256 for i in a)or any(not 0<=i<2 for i in p)or any(i<=0 for i in d):raise ValueError("actual private witness IDs")
 if type(N)is not list or len(N)!=2 or any(not shape(M)for M in N):raise ValueError("actual shifted count matrices")
 N=tuple(tuplemat(M)for M in N)
 m0=tuple(sum(1<<(2*i+k)for i in range(2)for k in range(2)if M[i][k])for M in N)
 i,k,l=p
 if m!=m0 or not boolprod(m[0],m[1])&(1<<(2*i+l)) or boolprod(m[1],m[0])&(1<<(2*i+l))or min(*d,N[0][i][k],N[1][k][l])!=z:raise ValueError("actual empirical commutator support witness")
 return Witness(r,v,a,p,m,d,N,z)

def prepare(cp,raw,O,j,W):
 """Reconstruct only selected witnesses on identical full-bank
 causal trie stops; no full support sort or repeated search."""
 T=Trie(cp,W);X=witness(j,T);J=[];N=[[[0]*2 for _ in range(2)]for _ in range(3)];n=k=mx=0;oldend=0
 P=j["plan"]
 if type(P)is not dict or any(type(P.get(s))is not int or P[s]<0 for s in ("matched_query_ranges","matched_query_bytes","matched_test_events","max_range_bytes")):raise ValueError("actual matched extent plan")
 # Named tuple/range fields, actual AS separately. Bound against
 # trusted witnessed count before appending any extra record.
 W.check(8*(3*P["matched_query_ranges"]+4*P["matched_test_events"]))
 for a,b,M in match_plan(T,raw,O,X,W):
  if not oldend<=a<b<=len(raw)or not M or any(not a<t<=b or not 0<=q<3 or not 0<=i<2 or not 0<=j<2 for t,q,i,j in M):raise ArithmeticError("actual disjoint matched plan")
  if len(J)>=P["matched_query_ranges"]or n+b-a>P["matched_query_bytes"]or k+len(M)>P["matched_test_events"]:raise ValueError("actual matched plan exceeds bound")
  for t,q,i,j in M:N[q][i][j]+=1
  J.append((a,b,M));oldend=b;n+=b-a;k+=len(M);mx=max(mx,b-a)
 Q=dict(matched_query_ranges=len(J),matched_query_bytes=n,matched_test_events=k,max_range_bytes=mx)
 if any(Q[s]!=P[s]for s in Q):raise ValueError("actual reconstructed matched coverage differs")
 if tuplemat(N[0])!=((X.core_counts[0],0),(0,X.core_counts[1]))or tuple(tuplemat(M)for M in N[1:])!=X.action_counts:raise ValueError("actual selected empirical support/count witness differs")
 return X,tuple(J),Q

def ceildiv(a,b):return -((-a)//b)
def fcheck(x,limb):
 if limb is not None and max(x.numerator.bit_length(),x.denominator.bit_length())>limb:raise Refused("actual exact moment rational width")
 return x
def icheck(x,limb):
 if limb is not None and x.bit_length()>limb:raise Refused("actual directed accumulator integer width")
 return x

class Corrector:
 """Frozen ACTUAL ICP1 static odds, exact target correction from
 old selected interval + active static output singleton queries.
 All arithmetic from actual CP; no re-fitting or guessed normalizer."""
 def __init__(self,C,limb):
  self.C=C;self.limb=limb
  if C.order!=0:raise ValueError("actual static corrected base")
  self.w=powers(C.rate,dict(zip(C.O,dict(C.rows).get(0,(0,)*len(C.O)))),limb)
  self.channels=tuple(sorted(self.w))
  if not self.channels:raise ValueError("actual active corrected base required")
  self.values=tuple(self.w[c]for c in self.channels)+(F(1),)
 def pair(self,y,target,outputs):
  if len(outputs)!=len(self.channels):raise ValueError("actual static query extent")
  l=[];h=[]
  for pair in outputs:
   a,b=dyadic(pair,self.limb);l.append(a);h.append(b)
  # All unqueried outputs have unit multiplier; exact simplex
  # extremum includes complement, no independence assumption.
  l.append(max(F(0),1-sum(h)));h.append(min(F(1),1-sum(l[:-1])))
  a,b=box_extremum(self.values,l,h);a=fcheck(a,self.limb);b=fcheck(b,self.limb)
  if not 0<a<=b:raise ArithmeticError("actual proper corrected normalizer")
  x,t=dyadic(target,self.limb);g=self.w.get(y,F(1))
  return fcheck(x*g/b,self.limb),min(F(1),fcheck(t*g/a,self.limb))

class Acc:
 """Exact directed positive reciprocal moments using integer sum
 grid. b=bit_length(actual number of marks) makes each one-sided
 aggregate rounding loss strictly less than one unit contribution
 (every matched reciprocal>=1). No growing common denominator
 across thousands of heterogeneous native rational probabilities."""
 def __init__(self,J,W,limb):
  self.J=J;self.W=W;self.limb=limb;self.bits=sum(len(M)for a,b,M in J).bit_length();self.scale=1<<self.bits
  self.lo=[[[0]*2 for _ in range(2)]for _ in range(3)];self.hi=[[[0]*2 for _ in range(2)]for _ in range(3)];self.count=[[[0]*2 for _ in range(2)]for _ in range(3)]
  self.idx=self.m=self.pos=self.events=0;self.a=self.b=F(1);self.at=J[0][0]if J else None
 def feed(self,pair):
  if self.at is None:raise ValueError("unexpected actual selected position")
  x,y=pair
  if not 0<x<=y<=1:raise Refused("actual corrected target lower is not strictly positive; reciprocal unresolved")
  self.a=fcheck(self.a*x,self.limb);self.b=fcheck(self.b*y,self.limb);self.at+=1;self.pos+=1
  a,b,M=self.J[self.idx]
  while self.m<len(M)and M[self.m][0]==self.at:
   t,k,i,j=M[self.m]
   if self.limb is not None and max(self.a.denominator.bit_length(),self.b.denominator.bit_length())+self.bits>self.limb:raise Refused("actual reciprocal shift width")
   l=(self.b.denominator<<self.bits)//self.b.numerator
   h=ceildiv(self.a.denominator<<self.bits,self.a.numerator)
   if not self.scale<=l<=h:raise ArithmeticError("actual positive reciprocal enclosure")
   self.lo[k][i][j]=icheck(self.lo[k][i][j]+l,self.limb);self.hi[k][i][j]=icheck(self.hi[k][i][j]+h,self.limb);self.count[k][i][j]+=1
   self.events+=1;self.m+=1
  if self.at==b:
   if self.m!=len(M):raise ArithmeticError("actual endpoint marks")
   self.idx+=1;self.m=0;self.a=self.b=F(1);self.at=self.J[self.idx][0]if self.idx<len(self.J)else None
 def result(self):
  if self.at is not None or self.idx!=len(self.J):raise Refused("actual matched moment extent incomplete")
  if any(self.lo[0][i][i]<=0 or self.hi[0][i][1-i]for i in range(2)):raise ArithmeticError("actual empirical diagonal core")
  A=tuple(tuple(tuple((fcheck(F(self.lo[k][i][j],self.hi[0][i][i]),self.limb),
       fcheck(F(self.hi[k][i][j],self.lo[0][i][i]),self.limb))for j in range(2))for i in range(2))for k in(1,2))
  return A

R32=struct.Struct("<QqQq")
def unpack(v,i):
 a,e,b,f=R32.unpack_from(v,32*i);return ((a,e),(b,f))

def acquire(lib,raw,O,C,J,P,W,memory,old_resident,limb):
 """Exactly ONE native DGR source traversal. Select direct retained
 packet if actual sparse packet and prior measured resident fit;
 otherwise bounded synchronous streaming if admitted. No second
 traversal on observer/consumer refusal."""
 t=perf_counter();Q=Corrector(C,limb);S=Q.channels;k=len(S);n=P["matched_query_bytes"]
 W.check(32*(k+1)) # one actual selected event minimum
 A=Acc(J,W,limb)
 sch=Schedule(raw,O,[SetQuery(masks=tuple(1<<c for c in S))],[(a,b,0)for a,b,M in J],memory,_remain(W.end),physical_limit=W.cap)
 if sch.plan_masks(0)!=tuple(1<<c for c in S)or sch.events!=n or sch.queries!=k*n:raise ArithmeticError("actual native selected schedule")
 def consume(e0,en,q0,qn,V,T):
  if e0!=A.pos or q0!=e0*k or qn!=en*k or len(V)!=32*qn or len(T)!=32*en:raise ValueError("actual native selected chunk ordinal")
  for i in range(en):
   _remain(W.end);p=A.at
   if p is None:raise ValueError("actual selected plan exhausted")
   x=unpack(T,i);out=tuple(unpack(V,i*k+j)for j in range(k))
   A.feed(Q.pair(raw[p],x,out))
 head=W.check();packet=32*n*(k+1)
 # Prior actual resident is planning evidence, not hard upper.
 available=min(head,memory)-old_resident-sch.scratch_bytes-sch.nbytes
 direct=packet<=available
 if not direct and available<32*(k+1):raise Refused("actual matched query/observer headroom")
 q=perf_counter()
 res=export(lib,C.base,raw,O,sch,memory,_remain(W.end),full_targets=False,selected_targets=True,prefix_bits=None,
   physical_limit=W.cap,sink=None if direct else consume,stream_bytes=None if direct else available)
 native_seconds=perf_counter()-q
 receipt=res.receipt
 try:
  if not res.complete or res.events_done!=n or res.queries_done!=n*k or res.selected_rows!=n or res.target_rows!=len(raw):raise Refused(("actual matched native traversal incomplete",receipt))
  q=perf_counter()
  if direct:consume(0,n,0,n*k,res.queries,res.selected_targets)
  result=A.result()
  if A.events!=P["matched_test_events"]or A.pos!=n or A.idx!=P["matched_query_ranges"]:raise ArithmeticError("actual complete matched moment consumption")
  actual=dict(native=receipt,native_seconds=native_seconds,consumer_post_seconds=perf_counter()-q,
   direct_retained_packet=direct,actual_matched_packet_bytes=packet if direct else 0,selected_channels=k,
   matched_events=A.events,query_bytes=A.pos,matched_ranges=A.idx,moment_grid_bits=A.bits,
   max_one_sided_sum_rounding= [P["matched_test_events"],A.scale],full_sparse_acquire_seconds=perf_counter()-t)
  return result,A,actual
 finally:res.close()

def enc(x):return (x.numerator,x.denominator)
def intervals(A):return tuple(tuple(tuple(tuple(enc(x)for x in p)for p in r)for r in M)for M in A)
def matrices(A):return tuple(tuple(tuple(enc(x)for x in r)for r in M)for M in A)

def continued_candidate(lo,hi,W,limb):
 """Exact rational INSIDE closed interval using continued-fraction
 descent. A compact proposal, no claim globally min physical CP."""
 if not 0<=lo<=hi:raise ValueError("actual directed coefficient interval")
 a,b=lo,hi;S=[]
 while True:
  _remain(W.end)
  if a==b:x=a;break
  k=ceildiv(a.numerator,a.denominator)
  if F(k)<=b:x=F(k);break
  k=a.numerator//a.denominator;S.append(k);a,b=fcheck(1/(b-k),limb),fcheck(1/(a-k),limb)
 for k in reversed(S):x=fcheck(k+1/x,limb)
 if not lo<=x<=hi:raise ArithmeticError("actual interval rational proposal")
 return x

def dot(a,b):return sum((x*y for x,y in zip(a,b)),F(0))
def mv(A,v):return tuple(dot(a,v)for a in A)
def vm(v,A):return tuple(dot(v,a)for a in zip(*A))
def tensor(v):return tuple(x*y for x in v for y in v)

class Span:
 """Tiny exact reachable/observable basis with ACTUAL word witnesses.
 No inferred population dimension."""
 def __init__(self,W,limb):self.W=W;self.limb=limb;self.E=[];self.values=[]
 def add(self,v,state,word):
  a=list(v)
  for p,b in self.E:
   t=a[p]
   if t:a=[fcheck(x-t*y,self.limb)for x,y in zip(a,b)]
  i=next((i for i,x in enumerate(a)if x),None);_remain(self.W.end)
  if i is None:return False
  self.E.append((i,tuple(fcheck(x/a[i],self.limb)for x in a)));self.values.append((state,word));return True

def observable(M,z,W,limb):
 """Only for explicit positive local proposal I+T, identity action
 on other bytes, e=ones. Relative odds gauge fixed by untouched byte.
 Full raw performance/stronger signed SQA still separate."""
 e=(F(1),F(1));R=Span(W,limb);R.add(z,z,());i=0
 while i<len(R.values):
  v,w=R.values[i];i+=1
  for a,A in enumerate(M):u=vm(v,A);R.add(u,u,w+(a,))
 static=True;sw=None
 w0=tuple(dot(vm(z,A),e)/dot(z,e)for A in M)
 for v,w in R.values:
  for a,A in enumerate(M):
   if dot(vm(v,A),e)!=w0[a]*dot(v,e):static=False;sw=(len(w),a);break
  if not static:break
 C=Span(W,limb);C.add(e,e,());i=0
 while i<len(C.values):
  v,w=C.values[i];i+=1
  for a,A in enumerate(M):u=mv(A,v);C.add(u,u,(a,)+w)
 T=Span(W,limb);T.add(tensor(z),z,());i=0
 while i<len(T.values):
  v,w=T.values[i];i+=1
  for a,A in enumerate(M):u=vm(v,A);T.add(tensor(u),u,w+(a,))
 ow=None
 for v,w in T.values:
  x=vm(vm(v,M[0]),M[1]);y=vm(vm(v,M[1]),M[0])
  for c,u in C.values:
   z0=dot(x,c)*dot(y,e)-dot(y,c)*dot(x,e)
   if z0:ow=(len(w),len(u));break
  if ow is not None:break
 return dict(relative_static=static,static_witness_prefix_length=None if sw is None else sw[0],
    observable_order_swap=ow is not None,order_witness_prefix_suffix_lengths=ow,reachable_rank=len(R.E),
    observable_column_rank=len(C.E),reachable_tensor_rank=len(T.E),
    scope="explicit positive local I+T proposal with actual raw-count reset; relative future odds, not full raw across different reference histories or true population/SQA")

def propose(H,X,raw,W,limb):
 T=tuple(tuple(tuple(continued_candidate(a,b,W,limb)for a,b in r)for r in M)for M in H)
 M=tuple(tuple(tuple(x+int(i==j)for j,x in enumerate(r))for i,r in enumerate(A))for A in T)
 # Reset is a source-count candidate, NOT the unidentified true
 # initial predictive row (selected test basis excludes epsilon).
 z=tuple(F(k,sum(X.core_counts))for k in X.core_counts)
 A=observable(M,z,W,limb);E=tuple(raw.count(bytes([a]))for a in X.actions)
 U=sum(n*ticks(max(sum(r)for r in Z),35)[1]for n,Z in zip(E,M))
 return dict(candidate_matrices=matrices(T),positive_count_or_relative_model_matrices=matrices(M),
    candidate_reset=tuple(enc(x)for x in z),candidate_scope="T entries continued-fraction rational within actual directed empirical interval; positive model I+T, reset raw counts proposal not true BOS state",
    observable=A,raw_numerator_only_gain_upper_ticks=U,bits=35,
    coefficient_max_bits=max(max(x.numerator.bit_length(),x.denominator.bit_length())for Z in M for r in Z for x in r))

def source_binding(cp,raw,O,source,plan,prior):
 old=sha256(cp.base).hexdigest();x=sha256(cp.wire()).hexdigest()
 s=dict(source,offsets_sha256=sha256(b"".join(int(v).to_bytes(8,"little")for v in O)).hexdigest())
 for j in (plan,prior):
  p=j.get("source")or {}
  if any(p.get(k)!=s[k]for k in ("sha256","bytes","docs","offsets_sha256"))or j.get("old_cp_sha256")!=old:raise ValueError("actual source/framing/old DGR binding")
 if plan.get("corrected_cp_sha256")!=x or prior.get("cp_sha256")!=x or not prior.get("accepted"):raise ValueError("actual frozen strongest corrected source CP")
 return s,x,old

def main():
 p=argparse.ArgumentParser()
 for k in ("base","raw","meta","plan","prior-report","lib","out","report"):p.add_argument("--"+k,required=True)
 p.add_argument("--seconds",type=float,required=True);p.add_argument("--memory",type=int,required=True);p.add_argument("--limb-bits",type=int)
 a=p.parse_args();cap=_hard_cap(a.memory,None);W=Budget(START+a.seconds,cap)
 if not math.isfinite(a.seconds)or a.seconds<=0 or a.limb_bits is not None and a.limb_bits<1:raise ValueError("actual resource contract")
 cp=Control.read(Path(a.base).read_bytes());raw,O,source=load_source(SimpleNamespace(raw=a.raw,metadata=a.meta))
 j0=Path(a.plan).read_bytes();plan=json.loads(j0);prior=json.loads(Path(a.prior_report).read_text());source,x,old=source_binding(cp,raw,O,source,plan,prior)
 bind=dict(source=source,corrected_cp_sha256=x,old_cp_sha256=old,plan_sha256=sha256(j0).hexdigest())
 report=dict(**bind,complete=False,scope="matched-only directed empirical relative moment acquisition; no full model/source gain",actual_as_limit=cap)
 out=dict(**bind,complete=False);atomic_json(a.out,out)
 try:
  if cp.order!=0 or not isinstance(plan.get("plan"),dict)or not isinstance(plan.get("witness"),dict):raise ValueError("actual static/private plan required")
  q=perf_counter();X,J,P=prepare(cp.base,raw,O,plan,W);report["matched_plan"]=P;report["prepare_seconds"]=perf_counter()-q
  oldreceipt=prior.get("selected_ledger")or {};native=oldreceipt.get("native")or {};z=native.get("old")or {}
  resident=max(int(z.get("resident_"+k,0))+int(z.get("base_named_"+k,0))for k in ("start","end"))
  # Named maximum individual rational limb from actual remaining
  # physical headroom and simultaneous retained accumulator/row
  # values, not allocator guarantee. Optional stricter caller cap.
  named=3*2*2*3+2*len(cp.O)+P["max_range_bytes"]*2+16;limb=8*max(1,W.check()-resident)//named
  if a.limb_bits is not None:limb=min(limb,a.limb_bits)
  if limb<1:raise Refused("actual moment arithmetic headroom")
  report.update(actual_limb_bits=limb,prior_resident_forecast=resident,prior_selected_pass_seconds=oldreceipt.get("full_seconds"))
  H,A,R=acquire(a.lib,raw,O,cp,J,P,W,a.memory,resident,limb);report["query"]=R
  report["complete"]=True;out.update(complete=True,actions=X.actions,relative_matrices=intervals(H),moment_grid_bits=A.bits,
    moment_bounds_integer=dict(lo=A.lo,hi=A.hi,counts=A.count),scope="private empirical matrices T=H_diag^-1 H_action, exact directed corrected ICP1; no population identification")
  # Verified moments are already useful if optional proposal cost
  # refuses; atomically deliver before proposal work.
  atomic_json(a.out,out)
  try:
   v=propose(H,X,raw,W,limb);out.update(v);report.update(observable=v["observable"],candidate_max_bits=v["coefficient_max_bits"],candidate_raw_upper_ticks=v["raw_numerator_only_gain_upper_ticks"],bits=35)
   atomic_json(a.out,out)
  except (Refused,Unresolved,MemoryError,OverflowError)as e:report["candidate_unresolved"]=str(e)or type(e).__name__
 except (Refused,Unresolved,MemoryError,OverflowError,OSError)as e:report["refused"]=str(e)or type(e).__name__
 report.update(full_seconds_before_finalization=perf_counter()-START,**nowusage(),wall_scope="outer process/watchdog includes final atomic fsync")
 atomic_json(a.report,report)
if __name__=="__main__":main()
