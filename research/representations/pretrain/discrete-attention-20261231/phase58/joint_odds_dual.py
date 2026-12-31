"""Exact finite joint additive-odds architecture selection.
Arbitrary fixed observed causal feature matrix, rational positive base rows,
actual portable wire callback. No corpus. Fenchel and independent-row
relaxations bound all completions; full decoded replay before accept.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict
from math import lcm,prod
from time import perf_counter
import heapq
from certified_log_accumulation import log2_bounds
from gcd_product_compare import compare as integer_compare

@dataclass(frozen=True)
class Row:
 p:F
 c0:int
 c1:int
 a:tuple # sparse ordered (factor index, signed exponent), causal
def group_rows(rows,J):
 H=defaultdict(lambda:[0,0])
 for r in rows:
  p=F(r.p);A=tuple(r.a)
  if not 0<p<1 or type(r.c0)!=int or type(r.c1)!=int or min(r.c0,r.c1)<0:raise ValueError('proper counted row')
  if A!=tuple(sorted(A))or len({j for j,e in A})!=len(A)or any(type(j)!=int or type(e)!=int or not 0<=j<J or not e for j,e in A):raise ValueError('causal sparse coefficients')
  h=H[p,A];h[0]+=r.c0;h[1]+=r.c1
 return tuple(Row(p,c0,c1,a)for (p,a),(c0,c1)in sorted(H.items())if c0+c1)

def form(xs):
 D=defaultdict(F)
 for n,c in xs:
  if type(n)!=int or n<1:raise ValueError('positive integer factor')
  if n!=1:D[n]+=F(c)
 return tuple(sorted((n,c)for n,c in D.items()if c))
def ratlogs(r,c):
 r=F(r);c=F(c)
 if r<=0:raise ValueError('positive rational')
 return ((r.numerator,c),(r.denominator,-c))
def join(*forms):return form(x for a in forms for x in a)
def reverse(a):return tuple((n,-c)for n,c in a)
def term(r,q):
 if not 0<q<1:raise ValueError('strict positive row prediction')
 return form(ratlogs(q/r.p,r.c1)+ratlogs((1-q)/(1-r.p),r.c0))
def fee(w,old):return ((2,F(-8*(w-old))),)
def tilt(p,x):return p*x/(1-p+p*x)
def predictions(rows,v):
 return tuple(tilt(r.p,prod((F(v[j])**e for j,e in r.a),start=F(1)))for r in rows)
def likelihood(rows,Q):
 if len(rows)!=len(Q):raise ValueError('row count')
 return join(*(term(r,q)for r,q in zip(rows,Q)))
def paid(rows,v,w,old):
 Q=predictions(rows,v);return join(likelihood(rows,Q),fee(w,old)),Q
def interval(a,p):
 if p<0:raise ValueError('precision')
 l=u=F(0)
 for n,c in a:
  x,y=log2_bounds(n,p)
  l+=c*(x if c>0 else y);u+=c*(y if c>0 else x)
 return l.numerator//l.denominator,-((-u.numerator)//u.denominator)
def exact_cmp(a,b,deadline=None,p=None):
 R=join(a,reverse(b))
 if not R:return 0
 if deadline is not None and perf_counter()>=deadline:return None
 if p is None:
  # Enough ticks for rounding radius <= one bit, data-dependent.
  c=sum((abs(c)for n,c in R),start=F(0));p=(c.numerator//c.denominator+1).bit_length()
 l,u=interval(R,p)
 if l>0:return 1
 if u<0:return -1
 # Only ambiguous forms clear rational exponents; no expanded giant product.
 D=lcm(*(c.denominator for n,c in R))
 return integer_compare(tuple((n,int(c*D))for n,c in R),(),deadline=deadline)[0]

@dataclass(frozen=True)
class Anchor:
 Q:tuple
 constant:tuple
 R:tuple
def make_anchor(rows,Q,J):
 if len(Q)!=len(rows):raise ValueError('anchor row count')
 R=[F(0)]*J;C=[]
 for r,q in zip(rows,Q):
  q=F(q);N=r.c0+r.c1
  if not 0<=q<=1:raise ValueError('Bernoulli dual')
  if q:C.extend(ratlogs(q/r.p,N*q))
  if q<1:C.extend(ratlogs((1-q)/(1-r.p),N*(1-q)))
  v=r.c1-N*q
  for j,e in r.a:R[j]+=e*v
 return Anchor(tuple(map(F,Q)),form(C),tuple(R))
def anchor_eval(A,v,w,old):
 if len(v)!=len(A.R):raise ValueError('ticket count')
 return join(A.constant,form(x for r,c in zip(v,A.R)for x in ratlogs(r,c)),fee(w,old))
def anchor_bound(A,menus,P,lower,old):
 # P[j] None or actual assigned positive ratio; exact extreme linear oracle.
 v=tuple((S[-1]if c>0 else S[0])if x is None else x for S,x,c in zip(menus,P,A.R))
 return anchor_eval(A,v,lower,old)
def row_box(rows,menus,P,lower,old):
 # Product odds interval exact for each row independently; relax joint
 # coordinate sharing across rows and clip optimum to attainable interval.
 S=[]
 for r in rows:
  a=b=F(1)
  for j,e in r.a:
   if P[j] is not None:
    x=P[j]**e;a*=x;b*=x
   else:
    x,y=menus[j][0]**e,menus[j][-1]**e
    a*=min(x,y);b*=max(x,y)
  q=min(tilt(r.p,b),max(tilt(r.p,a),F(r.c1,r.c0+r.c1)))
  S.append(term(r,q))
 return join(*S,fee(lower,old))
def normalize_menus(menus):
 M=tuple(tuple(sorted(set(map(F,S))))for S in menus)
 if any(not S or S[0]<=0 for S in M):raise ValueError('nonempty positive ticket menu')
 return M
def precision(rows):
 # Each KL term is a log ratio with total coefficient <=2 N; linear
 # terms <=2 N sum|a|. Integer fee logs are exact. Round <1 bit per
 # full bound at derived resolution; exact comparator handles overlap.
 g=2*sum((r.c0+r.c1)*(1+sum(abs(e)for j,e in r.a))for r in rows)
 return max(1,g.bit_length())

def solve(rows,menus,wire,replay,inc_wire,*,byte_cap,node_cap,frontier_cap=None,
          deadline=None,p=None,extra_anchors=(),use_row_box=True,lower_bytes=None):
 """Finite actual-code search: wire(v) valid portable bytes; replay checks
 decoded causal predictions. Optional lower_bytes(P) MUST be a certified
 lower over EVERY completion incl cancellations and codec switches. Default
 0 safe. Fixed observed feature matrix only, not arbitrary unknown topology.
 """
 t=perf_counter();M=normalize_menus(menus);J=len(M);rows=group_rows(rows,J)
 if p is None:p=precision(rows)
 if p<0 or len(inc_wire)>byte_cap or node_cap<0 or frontier_cap is not None and frontier_cap<0:raise ValueError('resources')
 if lower_bytes is None:lower_bytes=lambda P:0
 A=[];seen=set()
 def anchor(Q):
  Q=tuple(map(F,Q))
  if Q not in seen:A.append(make_anchor(rows,Q,J));seen.add(Q)
 anchor(tuple(r.p for r in rows));emp=tuple(F(r.c1,r.c0+r.c1)for r in rows);anchor(emp)
 # Precompute universal unresolved bound (empirical unrestricted raw rows,
 # full incumbent fee refund). Extra anchors in canonical grouped row order.
 E=make_anchor(rows,emp,J)
 universal=interval(anchor_bound(E,M,(None,)*J,0,len(inc_wire)),p)[1]
 for Q in extra_anchors:anchor(Q)
 D=[0]*J
 for r in rows:
  for j,e in r.a:D[j]+=(r.c0+r.c1)*abs(e)
 order=tuple(sorted(range(J),key=lambda j:(-D[j],len(M[j]),j)))
 best_form=();best=(inc_wire,None,tuple(r.p for r in rows));best_iv=(0,0)
 nodes=leaves=pruned=cap_skips=ambiguous=serial=0;dropped=None;unknown=False;Q=[];history=[];upper_calls=0
 def put(P,k):
  nonlocal serial,pruned,cap_skips,dropped,unknown,upper_calls
  if deadline is not None and perf_counter()>=deadline:
   unknown=True;return
  low=lower_bytes(P)
  if type(low)!=int or low<0:raise ValueError('certified byte lower')
  if low>byte_cap:cap_skips+=1;return
  B=None;iv=None
  for a in A:
   x=anchor_bound(a,M,P,low,len(inc_wire));I=interval(x,p);upper_calls+=1
   if iv is None or I[1]<iv[1]:B,iv=x,I
   if iv[1]<=best_iv[0]:pruned+=1;return
  if use_row_box:
   x=row_box(rows,M,P,low,len(inc_wire));I=interval(x,p);upper_calls+=1
   if I[1]<iv[1]:B,iv=x,I
  if iv[1]<=best_iv[0]:pruned+=1;return
  if iv[0]<=best_iv[1]:
   s=exact_cmp(B,best_form,deadline,p)
   if s is not None and s<=0:pruned+=1;return
  if frontier_cap is not None and len(Q)>=frontier_cap:
   dropped=iv[1]if dropped is None else max(dropped,iv[1]);return
  heapq.heappush(Q,(-iv[1],serial,k,P,low));serial+=1
 put((None,)*J,0)
 while Q and nodes<node_cap and (deadline is None or perf_counter()<deadline):
  U,_,k,P,low=heapq.heappop(Q);nodes+=1
  if -U<=best_iv[0]:pruned+=1;continue
  if k==J:
   w=wire(P);leaves+=1
   if not isinstance(w,bytes):raise ValueError('complete wire required')
   if len(w)<low:raise ArithmeticError('claimed code lower false at leaf')
   if len(w)>byte_cap:cap_skips+=1;continue
   f,pred=paid(rows,P,len(w),len(inc_wire));I=interval(f,p)
   if I[0]>best_iv[1]:s=1
   elif I[1]<=best_iv[0]:s=-1
   else:s=exact_cmp(f,best_form,deadline,p)
   if s is None:
    ambiguous+=1;dropped=I[1]if dropped is None else max(dropped,I[1]);continue
   if s>0:
    if not replay(w,P,pred):raise ArithmeticError('portable decoded probability replay')
    best_form=f;best=(w,P,pred);best_iv=I;anchor(pred)
    history.append(dict(wire_bytes=len(w),gain_ticks=I,choice=tuple(map(str,P)),anchors=len(A)))
   continue
  j=order[k]
  # All children offered, using latest valid anchors. Stale parent upper
  # remains safe even when a new anchor improved subsequent bounds.
  for v in M[j]:
   R=P[:j]+(v,)+P[j+1:];put(R,k+1)
 if unknown:dropped=universal if dropped is None else max(dropped,universal)
 U=max([best_iv[1]]+([-Q[0][0]]if Q else [])+([dropped]if dropped is not None else []))
 pending=max([-Q[0][0]if Q else best_iv[0],dropped if dropped is not None else best_iv[0]])
 done=pending<=best_iv[0]or not Q and dropped is None
 return best,dict(status='optimal offered paid value'if done else'unresolved bound',best_ticks=best_iv,upper_tick=U,tick_bits=1<<p,
   exact_form=best_form,nodes=nodes,encoded_leaves=leaves,pruned=pruned,cap_skips=cap_skips,
   unresolved_leaf_sign=ambiguous,queued=len(Q),anchors=len(A),upper_calls=upper_calls,
   history=history,seconds=perf_counter()-t)

@dataclass(frozen=True)
class Arc:
 dst:int
 byte_cost:int
 odds:tuple # sparse (feature index, positive multiplicative rational)
def code_dag_price(A,edges,start,finals,old_bytes,byte_cap,*,record_cap,deadline=None,p=None):
 """Code-grammar support function for a finite convex relaxation.
 Every actual admissible architecture must have at least one accepted
 path with its same total logit vector and path cost <= actual bytes.
 Exact actual grammar paths may encode equivalent representations. This
 is a proof condition, not inferred from arbitrary partial codec sizes.
 Lower-cost relaxations safe for upper; returned path only a proposal.
 """
 t=perf_counter();E=tuple(tuple(x)for x in edges);N=len(E);finals=set(finals)
 if not 0<=start<N or not finals or any(not 0<=x<N for x in finals)or old_bytes<0 or byte_cap<0 or record_cap<1:raise ValueError('DAG resource')
 W=[];gross=[F(0)]*N;degree=[False]*N;degree[start]=True
 for i,row in enumerate(E):
  H=[]
  for e in row:
   if not i<e.dst<N or type(e.byte_cost)!=int or e.byte_cost<0 or any(not 0<=j<len(A.R)or F(r)<=0 for j,r in e.odds):raise ValueError('acyclic priced arc')
   f=join(form(x for j,r in e.odds for x in ratlogs(r,A.R[j])),fee(e.byte_cost,0))
   H.append((e,f))
   if degree[i]:
    degree[e.dst]=True;gross[e.dst]=max(gross[e.dst],gross[i]+1+sum((abs(c)for n,c in f if n!=2),start=F(0)))
  W.append(H)
 # Directed integer tick rounding bound: one per arc plus all non-power2
 # log coefficients; conservative longest path over admitted grammar.
 if p is None:
  g=max((gross[i]for i in finals if degree[i]),default=F(0))+1+sum((abs(c)for n,c in A.constant if n!=2),start=F(0));p=max(1,(g.numerator//g.denominator+1).bit_length())
 if p<0:raise ValueError('precision')
 c0,c1=interval(join(A.constant,fee(0,old_bytes)),p)
 V=[];unrestricted=[None]*N;unrestricted[start]=0
 for i,H in enumerate(W):
  B=[]
  for e,f in H:
   if deadline is not None and perf_counter()>=deadline:return None,dict(status='unresolved arc compiler',upper_tick=None,seconds=perf_counter()-t)
   lo,hi=interval(f,p);B.append((e,lo,hi))
   if unrestricted[i] is not None:
    u=unrestricted[i]+hi;unrestricted[e.dst]=u if unrestricted[e.dst] is None else max(u,unrestricted[e.dst])
  V.append(B)
 U=max((unrestricted[i]for i in finals if unrestricted[i] is not None),default=None)
 if U is None:return None,dict(status='empty grammar',upper_tick=None,seconds=perf_counter()-t)
 # Each record stores best lower and independent maximal upper at exact
 # (DAG node, physical bytes). Best lower path for proposal only.
 D=[{}for _ in V];D[start][0]=(0,0,None);records=1;updates=0;complete=True
 for i,H in enumerate(V):
  if deadline is not None and perf_counter()>=deadline:complete=False;break
  for b,(l,u,prev)in D[i].items():
   for k,(e,lo,hi)in enumerate(H):
    z=b+e.byte_cost
    if z>byte_cap:continue
    a=D[e.dst].get(z)
    if a is None:
     if records>=record_cap:complete=False;break
     records+=1;D[e.dst][z]=(l+lo,u+hi,(i,b,k))
    else:
     D[e.dst][z]=(max(a[0],l+lo),max(a[1],u+hi),a[2]if a[0]>=l+lo else(i,b,k))
    updates+=1
   if not complete:break
  if not complete:break
 S=[(l,b,i,u)for i in sorted(finals)for b,(l,u,prev)in D[i].items()]
 if not S:return None,dict(status='empty code budget'if complete else'unresolved code budget',upper_tick=None if complete else U+c1,
                         tick_bits=1<<p,records=records,updates=updates,seconds=perf_counter()-t)
 l,b,i,_=max(S,key=lambda x:(x[0],-x[1],-x[2]));hi=max(x[3]for x in S)if complete else U
 length=b;path=[]
 while (i,b)!=(start,0):
  back=D[i][b][2]
  if back is None:raise ArithmeticError('unreachable traced state')
  i,b,k=back;path.append((i,k))
 path.reverse();q=[F(1)]*len(A.R)
 for i,k in path:
  for j,r in V[i][k][0].odds:q[j]*=F(r)
 return (tuple(q),length,tuple(path)),dict(status='complete directed support'if complete else'unresolved records with unrestricted upper',
   lower_tick=l+c0,upper_tick=hi+c1,tick_bits=1<<p,records=records,updates=updates,seconds=perf_counter()-t)

def head_code_dag(m,menus):
 """Complete pricing grammar for one standalone RFA1 fixed reachable map.
 State/head ratio menus shape K×8, each phase one feature. Every canonical
 head encoding represented; masks inserted after default, exact byte cost.
 Noncanonical longer paths allowed as lower-quality encodings. OFF explicit.
 NOT coverage of cheaper monolithic adaptive RFG/RFC alternatives.
 """
 import residual_raw as rr
 m=rr.canonical_maps(m);K=m.K
 if len(menus)!=K or any(len(A)!=8 for A in menus):raise ValueError('state phase menus')
 E=[[]]
 def node():E.append([]);return len(E)-1
 def arc(i,j,b,V=()):E[i].append(Arc(j,b,tuple(V)))
 p=node();arc(0,p,len(rr.prefix(m)));off=True
 for s,H in enumerate(menus):
  H=normalize_menus(H)
  # All branch nodes precede the final merge.
  ends=[];R=set().union(*map(set,H));N=F(1)
  if all(N in A for A in H):
   ends.append((p,1,()))
  else:off=False
  for r in sorted(set.intersection(*map(set,H))):
   ends.append((p,1+len(rr.oddsbytes((r.numerator,r.denominator))),tuple((8*s+j,r)for j in range(8))))
  for r in sorted(R|{N}):
   z=node();arc(p,z,2+(0 if r==1 else len(rr.oddsbytes((r.numerator,r.denominator)))))
   for j,P in enumerate(H):
    w=node()
    for b in P:arc(z,w,0 if b==r else len(rr.oddsbytes((b.numerator,b.denominator))),((8*s+j,b),))
    z=w
   ends.append((z,0,()))
  u=node()
  for z,b,V in ends:arc(z,u,b,V)
  p=u
 end=node();arc(p,end,0)
 if off:arc(0,end,0) # all-neutral checkpoint physically OFF
 return tuple(tuple(x)for x in E),0,(end,)

def relax_price_loop(rows,J,edges,start,finals,wire,replay,inc_wire,*,
                     byte_cap,record_cap,round_cap,deadline=None):
 """Fully certified upper, floating conditional-gradient anchor proposals.
 Convex hull of declared (logit vector, code cost) paths is a relaxation,
 never emitted as a checkpoint. The path oracle may use conservative
 representation costs under the stated DAG coverage contract.
 """
 from math import log2,exp2,isfinite
 t=perf_counter();rows=group_rows(rows,J);p=precision(rows)
 if round_cap<0 or len(inc_wire)>byte_cap:raise ValueError('resources')
 x=[0.]*J;cost=float(len(inc_wire));best=(inc_wire,None);best_form=();best_iv=(0,0)
 U=None;log=[];status='unresolved proposal rounds'
 def sigmoid(s):
  if s>=0:return 1/(1+exp2(-s))
  v=exp2(s);return v/(1+v)
 L=[log2(r.p.numerator)-log2(r.p.denominator-r.p.numerator)for r in rows]
 for _ in range(round_cap):
  if deadline is not None and perf_counter()>=deadline:status='unresolved deadline';break
  X=[sum(e*x[j]for j,e in r.a)for r in rows]
  if not all(map(isfinite,X)):status='nonfinite FP proposal';break
  Q=tuple(F.from_float(sigmoid(b+a))for b,a in zip(L,X))
  A=make_anchor(rows,Q,J)
  z,I=code_dag_price(A,edges,start,finals,len(inc_wire),byte_cap,record_cap=record_cap,deadline=deadline)
  upper=I.get('upper_tick')
  if upper is not None:
   u=F(upper,I['tick_bits']);U=u if U is None else min(U,u)
  if z is None:
   if I['status'] in('empty grammar','empty code budget'):status='no admissible code path'
   elif U is not None and U<=F(best_iv[0],1<<p):status='certified offered value'
   else:status=I['status']
   log.append(dict(oracle=I));break
  v,b,path=z;w=wire(v);f=None
  if not isinstance(w,bytes):raise ValueError('portable candidate required')
  if len(w)<=byte_cap:
   f,pred=paid(rows,v,len(w),len(inc_wire));l,h=interval(f,p)
   s=1 if l>best_iv[1]else -1 if h<=best_iv[0]else exact_cmp(f,best_form,deadline,p)
   if s==1:
    if not replay(w,v,pred):raise ArithmeticError('decoded causal replay')
    best=(w,v);best_form=f;best_iv=(l,h)
  log.append(dict(oracle=I,actual_wire_bytes=len(w),candidate=tuple(map(str,v)),best_ticks=best_iv))
  if U is not None and U<=F(best_iv[0],1<<p):status='certified offered value';break
  # Conditional gradient direction in convex logit/cost hull. Exact
  # curvature magnitude <=sum N Δ²/4 in log2 coordinates (ln2<1).
  # Numerical trajectory/proposals never authority for bound or commit.
  y=[log2(vj.numerator)-log2(vj.denominator)for vj in v];delta=[a-b0 for a,b0 in zip(y,x)]
  d=-8*(b-cost);C=0.
  for r,q in zip(rows,Q):
   a=sum(e*delta[j]for j,e in r.a);N=r.c0+r.c1
   d+=float(r.c1-N*q)*a;C+=N*a*a/4
  if not isfinite(d)or not isfinite(C)or d<=0:
   status='no positive FP oracle direction; unresolved';break
  step=min(1.,d/C)if C>0 else 1.
  new=[a+step*b0 for a,b0 in zip(x,delta)];newcost=cost+step*(b-cost)
  log[-1].update(direction_fp=d,curvature_upper_fp=C,step_fp=step)
  if new==x and newcost==cost:status='FP proposal stagnation; unresolved';break
  x=new;cost=newcost
 return best,dict(status=status,best_ticks=best_iv,tick_bits=1<<p,upper_bits=U,
   exact_form=best_form,rounds=log,seconds=perf_counter()-t)

