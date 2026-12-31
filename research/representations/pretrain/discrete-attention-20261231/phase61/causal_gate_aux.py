"""Actual shared context-gate Bernoulli auxiliary fitting. Exact count
statistic when supplied rational posterior, FP native counts proposals only.
No corpus access. Every candidate still needs full causal chart acceptance.
"""
from causal_gate_codec import *
from ctw_quant_row import candidates as q_candidates,neighbors
from bcd_chart_aux import join,negate,cmp,bounds,paid,empirical
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import gcd,lcm,ceil,floor,isfinite
from time import perf_counter
from ctw_mdl import Refuse
from functools import cmp_to_key
from heapq import heappush,heappop

class Stats:
 def __init__(self,E,*,exact=False):
  # E: map actual ctx ID -> (base launches,copy launches). Every observed
  # byte can be launch only when boundary; counts not byte labels.
  V={int(q):tuple(F(x)for x in c[:2])for q,c in E.items()if any(c[:2])}
  if any(min(c)<0 for c in V.values()):raise ValueError('posterior counts')
  self.exact=exact;self.S=lcm(*(x.denominator for c in V.values()for x in c))if exact else 1<<max(0,(max(1,2*len(V)*64)-1).bit_length());self.rounding=F(0);self.C={}
  for q,c in V.items():
   z=tuple(int(x*self.S)if exact else (max(1,round(x*self.S))if x else 0)for x in c);self.C[q]=z;self.rounding+=64*sum(abs(x-F(a,self.S))for x,a in zip(c,z))
  self.N=sum(sum(c)for c in self.C.values());self.log=dict(exact_expected_counts=exact,scale_bits=self.S.bit_length(),nonzero_contexts=len(V),represented_count_rounding_loss_bits=str(self.rounding),scope='positive gate probabilities≥1/U64; FP error not certified')
 def pooled(self,Q):return tuple(sum(self.C.get(q,(0,0))[i]for q in Q)for i in (0,1))
 def bag(self,q,g):return gate_bag(self.C.get(q,(0,0)),g)

def gate_bag(c,g):
 a,b=g;x,y=c
 if type(a)!=int or type(b)!=int or a<=0 or b<0:raise ValueError('gate objective')
 if y and not b:return None
 R=[(a,x),(a+b,-(x+y))]
 if y:R.append((b,y))
 return join(tuple(R))
def score(M,T):return paid(join(*(T.bag(q,M.gate(q))for q in T.C)),T.S,len(M.wire()))
def delta(A,B,T,Q=None):
 if Q is None:Q=tuple(T.C)if A.default!=B.default else tuple(set(A.overrides())|set(B.overrides()))
 x=join(*(T.bag(q,A.gate(q))for q in Q));y=join(*(T.bag(q,B.gate(q))for q in Q))
 if y is None:return None
 if x is None:raise ValueError('positive auxiliary incumbent required')
 return paid(join(y,negate(x)),T.S,len(B.wire())-len(A.wire()))
def assign(M,Z,default=None):
 g=M.default if default is None else odds(default);A={q:('i',v)for q,v in M.inline.items()};A.update((q,('r',M.entries[j]))for q,j in M.refs.items())
 for q,v in Z.items():
  if v is None:A.pop(q,None)
  else:A[q]=v
 A={q:(k,odds(v))for q,(k,v)in A.items()if odds(v)!=g};E=tuple(sorted(set(v for k,v in A.values()if k=='r')));J={v:j for j,v in enumerate(E)}
 X=unpack(pack(M.base,M.K,g,E,{q:v for q,(k,v)in A.items()if k=='i'},{q:J[v]for q,(k,v)in A.items()if k=='r'}),M.base);X.K=M.K;return X

def row_cap(c,S,mult=1,default=False):
 # Positive two-ticket domination: q'_i >= (1−1/D)p_i,
 # excess raw loss <2N/(D−1), strict less than a physical byte price.
 t=F(sum(c),4*S*mult)+1;D=1<<max(1,(floor(t)).bit_length());k=D.bit_length()-1
 # k bits, default original CIC1 writes both positive masses, override
 # actual CTQ dyadic mode+varuint precision index.
 return (2*((k+6)//7)if default else 1+(k+6)//7),k

def best_row(c,S,*,copies=1,default=False,cap=None,deadline=float('inf')):
 f=lambda g:ul(g[0])+ul(g[1])if default else len(gate_wire(g));B,k=row_cap(c,S,copies,default);B=min(B,cap)if cap is not None else B;L=Counter();best=None;complete=True
 def offer(g):
  nonlocal best,complete
  try:g=odds(g)
  except ValueError:complete=False;return
  if f(g)>B:return
  z=gate_bag(c,g)
  if z is None:return
  z=paid(z,S,copies*f(g));L['row_values']+=1
  if best is None or cmp(z,best[0])>0:best=z,g
 offer((1,0));offer((1,1))
 if not c[1]:return ((1,0),dict(L,complete=True,fee_cap=B))
 if default:
  for total in range(2,B+1):
   for i in range(1,total):
    if perf_counter()>=deadline:complete=False;break
    A=(1<<(7*i))-1;D=(1<<(7*(total-i)))-1
    if A+D>U64:complete=False;continue
    for g in neighbors(c,A,D,1,L):offer(g)
 else:
  # Existing independently audited CTQ positive rational/odd/dyadic
  # nearest row search, mode byte charged here.
  for g in q_candidates(c,B-1,L):
   if perf_counter()>=deadline:complete=False;break
   offer(g)
 if best is None:raise Refuse('no positive admitted gate row')
 return best[1],dict(L,complete=complete,fee_cap=B,dyadic_dominating_bits=k)


def merge_same(M,T):
 best=M;G=defaultdict(list)
 for q,v in M.inline.items():G[v].append(q)
 for q,j in M.refs.items():G[M.entries[j]].append(q)
 for v,Q in G.items():
  if len(Q)>1:
   z=assign(best,{q:('r',v)for q in Q});g=delta(best,z,T,Q)
   if cmp(g)>0:best=z
 return best

def eligible(M,T):
 # Exact safe AUXILIARY-only exclusion conditional on fixed default.
 # Any override must pay at least ctx ID+tag even if dictionary shared.
 # Deleting a nonpaying local row reduces code and changes no other Q.
 Z=set(M.overrides());G=[]
 for q,c in T.C.items():
  if q in Z:G.append(q);continue
  a=T.bag(q,M.default)
  if a is None:raise ValueError('auxiliary reference support')
  b=paid(join(empirical(c),negate(a)),T.S,ul(q)+1)
  if cmp(b)>0:G.append(q)
 return tuple(G)

def subset(M,T,g,Q,*,deadline=float('inf'),state_cap=None):
 """Exact fixed decoded gate recruitment from arbitrary contexts.
 New common dictionary value; grouped old physical count/occupancy
 DP, first dictionary prefix shortcut. Actual code, not separate logs.
 """
 g=odds(g)
 if g==M.default:return M,(),dict(complete=True,status='default candidate')
 A={q:('i',v)for q,v in M.inline.items()};A.update((q,('r',M.entries[j]))for q,j in M.refs.items());m=Counter(v for k,v in A.values()if k=='r');d0=m.get(g,0);old=len(M.wire());S=T.S;V=defaultdict(list);log=Counter();best=((),M)
 def local(q,x):return 0 if x is None else ul(q)+(1 if x[0]=='r'else len(gate_wire(x[1])))
 for q in Q:
  x=A.get(q)
  if x==('r',g):continue
  z=T.bag(q,g);a=T.bag(q,M.gate(q))
  if z is None:continue
  if a is None:raise ValueError('positive auxiliary incumbent')
  w=paid(join(z,negate(a)),S,ul(q)+1-local(q,x));k=('d',None)if x is None else(('i',None)if x[0]=='i'else('r',x[1]));V[k].append((q,w))
 def offer(Q):
  nonlocal best
  if not Q:return
  X=assign(M,{q:('r',g)for q in Q});z=delta(M,X,T,Q)
  if cmp(z,best[0])>0:best=z,X
 def sort(G):return sorted(G,key=cmp_to_key(lambda a,b:-cmp(a[1],b[1])or(a[0]>b[0])-(a[0]<b[0])))
 U={k:sort(v)for k,v in V.items()};positive=tuple(q for G in U.values()for q,z in G if cmp(z)>0);offer(positive)
 # Header includes transition from CIC1 or CTQ OFF to CIG1.
 oldH=price(M.base,M.K,M.default,(0,)*len(m),tuple(m.values()),len(A),0)
 gross=join(*(z for G in U.values()for q,z in G if cmp(z)>0),((2,8*S*(oldH+sum(len(gate_wire(v))for v in m))),))
 if not m:
  I=U.get(('i',None),());D=U.get(('d',None),());i0=sum(cmp(z)>0 for q,z in I);i1=max(1,i0)if I else None;gi=join(*(z for q,z in I[:i0]));g1=join(*(z for q,z in I[:i1]))if i1 is not None else None;ans=((),0,0)
  def test(z,n,k):
   nonlocal ans
   h=price(M.base,M.K,M.default,(len(gate_wire(g)),),(n+k,),len(A)+n,0);v=paid(z,S,h-oldH)
   if cmp(v,ans[0])>0:ans=v,n,k
  if i1 is not None:test(g1,0,i1)
  z=()
  for n,(q,w)in enumerate(D,1):
   if perf_counter()>=deadline:return best[1],gross,dict(log,complete=False,status='prefix deadline')
   z=join(z,w);test(join(z,gi),n,i0);log['states']+=1
  if ans[1]+ans[2]:
   Q=tuple(q for q,w in D[:ans[1]])+tuple(q for q,w in I[:ans[2]]);X=assign(M,{q:('r',g)for q in Q});assert cmp(delta(M,X,T,Q),ans[0])==0;offer(Q)
  return best[1],best[0],dict(log,complete=True,status='first gate arbitrary subset exact')
 R={}
 for k,G in U.items():
  z=();Q=();L=[(z,Q)]
  for q,w in G:z=join(z,w);Q=Q+(q,);L.append((z,Q))
  R[k]=L
 H0=tuple(sorted(n for v,n in m.items()if v!=g and ('r',v)not in R));D={(0,0,H0):((),())}
 for (kind,v),prefix in sorted(R.items(),key=lambda z:(z[0][0],z[0][1]or())):
  C={}
  for (a,n,h),(z,Q)in D.items():
   for i,(w,G)in enumerate(prefix):
    if perf_counter()>=deadline or state_cap is not None and log['transitions']>=state_cap:return best[1],gross,dict(log,complete=False,status='occupancy cap')
    log['transitions']+=1;hh=h
    if kind=='r':
     r=m[v]-i
     if r:hh=tuple(sorted(h+(r,)))
     else:w=join(w,((2,8*S*len(gate_wire(v))),))
    s=a+(i if kind=='d'else 0),n+i,hh;u=join(z,w);x=C.get(s)
    if x is None or cmp(u,x[0])>0:C[s]=u,Q+G
  D=C;log['peak_states']=max(log['peak_states'],len(D))
 ans=None
 for (a,n,h),(z,Q)in D.items():
  if not n:continue
  mm=h+(d0+n,);p=price(M.base,M.K,M.default,(0,)*len(mm),mm,len(A)+a,0);d=p-oldH+(0 if d0 else len(gate_wire(g)));u=paid(z,S,d)
  if ans is None or cmp(u,ans[0])>0:ans=u,Q
 if ans:
  X=assign(M,{q:('r',g)for q in ans[1]});assert cmp(delta(M,X,T,ans[1]),ans[0])==0;offer(ans[1])
 return best[1],best[0],dict(log,complete=True,status='fixed gate arbitrary subset exact')


def dyadic_birth(M,T,Q,*,deadline=float('inf'),node_cap=None,max_width=None):
 """Unknown single shared gate value on all dyadic grids covered by
 uniform paid row payload, fixed global default and previously no map.
 Interval bound sums independent continuous clipped Bernoulli gains;
 exact arbitrary subset at singleton. Other rational values unresolved.
 """
 if M.overrides():raise ValueError('first birth only')
 if not M.default[1]:return M,(),dict(complete=False,status='zero default requires support-complete seed')
 S=T.S;B,k=row_cap(T.pooled(Q),S);k=min(63,7*(B-1));k=min(k,max_width)if max_width is not None else k;D=1<<k;old=len(M.wire());best=((),M);log=Counter();pending=[];base={q:T.bag(q,M.default)for q in Q};fee0=len(common(M.base,M.K,M.default,True))+1+1+2+1-old # entry,count,tail,positive min gate fee, active count
 def offer(g):
  nonlocal best
  X,z,L=subset(M,T,g,Q,deadline=deadline);g0=delta(M,X,T)
  if cmp(g0,best[0])>0:best=g0,X
  log['values']+=1
  if not L['complete']:pending.append(z)
 def upper(l,h):
  Z=[]
  for q in Q:
   c=T.C[q];p=F(c[1],sum(c))if sum(c)else F(0);r=min(F(h,D),max(F(l,D),p));g=(r.denominator-r.numerator,r.numerator)
   u=paid(join(gate_bag(c,g),negate(base[q])),S,ul(q)+1)
   if cmp(u)>0:Z.extend(u)
  return paid(join(tuple(Z)),S,fee0)
 if not Q:return M,(),dict(complete=True,status='no auxiliary eligible contexts')
 offer((1,0))
 # If no positive dyadic ticket admitted, only OFF was offered.
 V=[(1,D-1,upper(1,D-1))]if D>=2 else []
 while V:
  if perf_counter()>=deadline or node_cap is not None and log['nodes']>=node_cap:break
  l,h,z=V.pop();log['nodes']+=1
  if cmp(z,best[0])<=0:log['pruned']+=1;continue
  if l==h:offer((D-l,l));continue
  m=(l+h)//2;children=[(l,m,upper(l,m)),(m+1,h,upper(m+1,h))];children.sort(key=cmp_to_key(lambda a,b:cmp(a[2],b[2])));V.extend(children)
 u=best[0]
 for z in pending+[x[2]for x in V]:
  if cmp(z,u)>0:u=z
 return best[1],u,dict(log,complete=cmp(u,best[0])==0,scope='one shared dyadic row + explicit OFF, fixed default, actual context map',grid_width=k,pending=len(V)+len(pending))
