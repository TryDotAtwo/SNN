"""RFG1: proper factorized deterministic register program with reusable
typed finite operations and positive shared odds factors.
Reference exact Fraction consumer; adaptive affected-subsystem forest or
direct replay, no corpus/GPU. All raw blocks externally framed.
"""
from fractions import Fraction as F
from dataclasses import dataclass,replace
from itertools import product
from functools import lru_cache
from collections import defaultdict,Counter
from math import prod,gcd
from time import perf_counter

NEUT=(1,1);NONE=(0,0)
def uv(n):
 if type(n)!=int or n<0:raise ValueError('unsigned integer')
 b=bytearray()
 while n>=128:b.append((n&127)|128);n>>=7
 b.append(n);return bytes(b)
def sv(n):return uv(2*n if n>=0 else -2*n-1)
def rat(r):
 a,b=map(int,r)
 if a<=0 or b<=0:raise ValueError('positive ticket')
 g=gcd(a,b);return a//g,b//g

@dataclass(frozen=True)
class Rule:
 symbol:object  # None = wildcard, else actual completed raw symbol
 tests:tuple   # sorted (register index, old state) conditions
 op:int
@dataclass(frozen=True)
class Reg:
 K:int
 start:int
 default:int
 rules:tuple=()
@dataclass(frozen=True)
class Factor:
 regs:tuple  # sorted selected register indices, possibly empty
 default:tuple # (ticket index, signed exponent), identity (0,0)
 cells:tuple=() # sorted ((phase,prefix or -1,states tuple),ref)
@dataclass(frozen=True)
class Graph:
 P:int   # bits per external completed raw block
 ops:tuple # reusable typed operation maps of length K
 tickets:tuple # positive primitive ratios, index0 identity
 regs:tuple
 factors:tuple

def refcheck(r,M):
 if len(r)!=2 or not 0<=r[0]<len(M.tickets)or type(r[1])!=int:raise ValueError('ticket ref')
 if (r[0]==0 or r[1]==0)and r!=NONE:raise ValueError('identity ref canonical')
def validate(M):
 if not isinstance(M.P,int)or M.P<1:raise ValueError('raw phase width')
 if not M.tickets or M.tickets[0]!=NEUT or any(rat(x)!=x for x in M.tickets):raise ValueError('tickets')
 for op in M.ops:
  if not op or any(type(x)!=int or not 0<=x<len(op)for x in op):raise ValueError('typed map')
 def opcheck(r,i):
  if not 0<=i<len(M.ops)or len(M.ops[i])!=r.K:raise ValueError('typed op reference')
 for r in M.regs:
  if not 1<=r.K or not 0<=r.start<r.K:raise ValueError('register domain')
  opcheck(r,r.default)
  for q in r.rules:
   if q.symbol is not None and (type(q.symbol)!=int or q.symbol<0 or q.symbol.bit_length()>M.P):raise ValueError('raw symbol')
   if tuple(sorted(q.tests))!=q.tests or len({x for x,y in q.tests})!=len(q.tests):raise ValueError('rule conditions')
   if any(not 0<=a<len(M.regs)or not 0<=b<M.regs[a].K for a,b in q.tests):raise ValueError('typed parent tests')
   opcheck(r,q.op)
 for f in M.factors:
  if tuple(sorted(set(f.regs)))!=f.regs or any(not 0<=a<len(M.regs)for a in f.regs):raise ValueError('factor scope')
  refcheck(f.default,M);old=None
  for key,r in f.cells:
   p,x,S=key
   if not 0<=p<M.P or not (x==-1 or type(x)==int and x>=0 and x.bit_length()<=p)or len(S)!=len(f.regs)or any(not 0<=v<M.regs[i].K for i,v in zip(f.regs,S)):raise ValueError('causal readout key')
   if old is not None and key<=old:raise ValueError('sorted unique factor cells')
   old=key;refcheck(r,M)
 return M

def canonical(M):
 """Canonical shared library quotient; preserve rule priority (a default rule
 may shadow later rules), factor multiplicities, state labels, dependency graph.
 Remove unused and dedup exact identical operation/ticket values."""
 validate(M)
 used={r.default for r in M.regs}|{q.op for r in M.regs for q in r.rules}
 O=tuple(sorted({M.ops[i]for i in used},key=lambda x:(len(x),x)));oi={a:i for i,a in enumerate(O)};om={i:oi[M.ops[i]]for i in used}
 usedt={0}|{f.default[0]for f in M.factors}|{r[0]for f in M.factors for _,r in f.cells}
 T=(NEUT,)+tuple(sorted({M.tickets[i]for i in usedt if M.tickets[i]!=NEUT}));ti={a:i for i,a in enumerate(T)}
 def tref(r):
  j=ti[M.tickets[r[0]]];return NONE if j==0 or not r[1]else(j,r[1])
 R=tuple(Reg(r.K,r.start,om[r.default],tuple(Rule(q.symbol,q.tests,om[q.op])for q in r.rules))for r in M.regs)
 H=[]
 for f in M.factors:
  d=tref(f.default);V={key:tref(x)for key,x in f.cells}
  # Exact prefix overrides may shadow wildcard; only remove if equal to the
  # actual fallback at that same key, not merely the global default.
  C=tuple((key,x)for key,x in V.items()if x!=(d if key[1]==-1 else V.get((key[0],-1,key[2]),d)))
  if d==NONE and not C:continue # truly neutral factor
  H.append(Factor(f.regs,d,C))
 return Graph(M.P,O,T,R,tuple(H))

def pack(M):
 # Canonical dictionary quotient does not claim globally smallest CP.
 M=canonical(M)
 if not M.regs and not M.factors:return b'' # proper base route
 w=bytearray(b'RFG1'+uv(M.P)+uv(len(M.ops)))
 for a in M.ops:
  k=len(a);b=max(1,(k-1).bit_length());z=sum(x<<(i*b)for i,x in enumerate(a));w+=uv(k)+z.to_bytes((k*b+7)//8,'little')
 w+=uv(len(M.tickets)-1)
 for a,b in M.tickets[1:]:w+=uv(a)+uv(b)
 w+=uv(len(M.regs))
 for r in M.regs:
  w+=uv(r.K)+uv(r.start)+uv(r.default)+uv(len(r.rules))
  for q in r.rules:
   w+=uv(0 if q.symbol is None else q.symbol+1)+uv(len(q.tests))
   for i,j in q.tests:w+=uv(i)+uv(j)
   w+=uv(q.op)
 def ref(r):return uv(r[0])+sv(r[1])
 w+=uv(len(M.factors))
 for f in M.factors:
  w+=uv(len(f.regs))+b''.join(map(uv,f.regs))+ref(f.default)+uv(len(f.cells))
  for (p,x,S),r in f.cells:w+=uv(p)+uv(x+1)+b''.join(map(uv,S))+ref(r)
 return bytes(w)

def unpack(w,P=8,allocation_cap=None):
 if not w:return Graph(P,(),(NEUT,),(),())
 if not w.startswith(b'RFG1'):raise ValueError('magic')
 i=4
 def take(n):
  nonlocal i
  if n<0 or i+n>len(w):raise ValueError('truncated')
  a=w[i:i+n];i+=n;return a
 def u():
  nonlocal i
  j=i;n=s=0
  while True:
   b=take(1)[0];n|=(b&127)<<s
   if b<128:break
   s+=7
  if w[j:i]!=uv(n):raise ValueError('noncanonical varint')
  return n
 def count():
  n=u()
  if n>len(w):raise ValueError('impossible record count')
  if allocation_cap is not None and n>allocation_cap:raise MemoryError('declared record cap')
  return n
 def ref():
  j=u();e=u();return j,e//2 if e%2==0 else -(e//2)-1
 P=u();O=[]
 for _ in range(count()):
  k=u()
  if not k:raise ValueError('zero domain')
  b=max(1,(k-1).bit_length());q=int.from_bytes(take((k*b+7)//8),'little')
  if q>>(k*b):raise ValueError('padding')
  if allocation_cap is not None and k>allocation_cap:raise MemoryError('domain cap')
  O.append(tuple((q>>(i*b))&((1<<b)-1)for i in range(k)))
 T=(NEUT,)+tuple((u(),u())for _ in range(count()))
 R=[]
 for _ in range(count()):
  K=u();s=u();d=u();Q=[]
  for _ in range(count()):
   a=u();C=tuple((u(),u())for _ in range(count()));j=u();Q.append(Rule(None if a==0 else a-1,C,j))
  R.append(Reg(K,s,d,tuple(Q)))
 H=[]
 for _ in range(count()):
  J=tuple(u()for _ in range(count()));d=ref();C=[]
  for _ in range(count()):
   p,x=u(),u()-1;S=tuple(u()for _ in J);C.append(((p,x,S),ref()))
  H.append(Factor(J,d,tuple(C)))
 if i!=len(w):raise ValueError('tail')
 M=validate(Graph(P,tuple(O),T,tuple(R),tuple(H)))
 if pack(M)!=w:raise ValueError('noncanonical')
 return M
def init(M):return tuple(r.start for r in M.regs)
def operation(M,i,z,x):
 r=M.regs[i]
 for q in r.rules:
  if (q.symbol is None or q.symbol==x)and all(z[a]==b for a,b in q.tests):return q.op
 return r.default
def step(M,z,x):
 return tuple(M.ops[operation(M,i,z,x)][z[i]]for i in range(len(M.regs)))
@lru_cache(None)
def cellmap(f):return dict(f.cells)
def reference(f,z,p,x):
 S=tuple(z[i]for i in f.regs);d=cellmap(f)
 return d.get((p,x,S),d.get((p,-1,S),f.default))
def odds(M,z,p,x,skip=None):
 q=F(1);power=0
 for f in M.factors:
  i,e=reference(f,z,p,x)
  if i==skip:power+=e
  else:q*=F(*M.tickets[i])**e
 return q,power
def prob(M,z,p,x,b):
 b=F(b)
 if not 0<b<1:raise ValueError('strict positive causal base')
 q,_=odds(M,z,p,x);return b*q/(1-b+b*q)
def blockratio(M,z,x,B):
 if len(B)!=M.P or type(x)!=int or x<0 or x.bit_length()>M.P:raise ValueError('framing')
 v=F(1)
 for p,b in enumerate(B):
  b=F(b);q=prob(M,z,p,x>>(M.P-p),b);y=x>>(M.P-1-p)&1
  v*=q/b if y else (1-q)/(1-b)
 return v
@dataclass(frozen=True)
class Doc:
 raw:tuple
 base:tuple # each observed raw block, P exact positive probabilities bit1
def validate_docs(M,docs):
 docs=tuple(docs)
 for d in docs:
  if len(d.raw)!=len(d.base)or any(type(x)!=int or x<0 or x.bit_length()>M.P for x in d.raw)or any(len(b)!=M.P or any(not 0<F(q)<1 for q in b)for b in d.base):raise ValueError('raw observed base ledger')
 return tuple(Doc(tuple(d.raw),tuple(tuple(map(F,b))for b in d.base))for d in docs)
class Decoder:
 def __init__(self,M,base):self.M=validate(M);self.B=base;self.reset()
 def reset(self):self.B.reset();self.z=init(self.M);self.phase=self.x=0
 def predict_bit(self):return prob(self.M,self.z,self.phase,self.x,F(self.B.predict_bit()))
 def observe_bit(self,y):
  if y not in(0,1):raise ValueError('bit')
  self.B.observe_bit(y);self.x=(self.x<<1)|y;self.phase+=1
  if self.phase==self.M.P:self.z=step(self.M,self.z,self.x);self.phase=self.x=0
def trace(M,d,score=True):
 z=init(M);S=[];R=F(1)
 for x,b in zip(d.raw,d.base):
  S.append(z)
  if score:R*=blockratio(M,z,x,b)
  z=step(M,z,x)
 return tuple(S),R
def likelihood(M,docs):
 return prod((trace(M,d)[1]for d in docs),start=F(1))
def paid(M,docs):return likelihood(M,docs)/F(1<<(8*len(pack(M))))

def mutate_op(M,i,s,j):
 o=M.ops[i]
 if not 0<=s<len(o)or not 0<=j<len(o):raise ValueError('operation cell')
 return replace(M,ops=M.ops[:i]+(o[:s]+(j,)+o[s+1:],)+M.ops[i+1:])
def mutate_ticket(M,i,r):
 if not 0<i<len(M.tickets):raise ValueError('nonidentity shared parameter')
 return replace(M,tickets=M.tickets[:i]+(rat(r),)+M.tickets[i+1:])
def affected(M,op):
 A={i for i,r in enumerate(M.regs)if r.default==op or any(q.op==op for q in r.rules)}
 # Arbitrary old-state dependency graph, including cycles.
 while True:
  T=A|{i for i,r in enumerate(M.regs)if any(a in A for q in r.rules for a,b in q.tests)}
  if T==A:return tuple(sorted(A))
  A=T
def group_edit(M,parameters):
 G=defaultdict(list)
 for i,s in parameters:
  if not 0<=i<len(M.ops)or not 0<=s<len(M.ops[i]):raise ValueError('parameter')
  G[affected(M,i)].append((i,s))
 return {a:tuple(sorted(set(v)))for a,v in G.items()}
def embed(full,A,z):
 v=list(full)
 for i,x in zip(A,z):v[i]=x
 return tuple(v)

def direct_group(M,A,parameters,docs,traces,deadline):
 out={};ops=0;maxwidth=0
 for i,s in parameters:
  for j in range(len(M.ops[i])):
   if j==M.ops[i][s]:continue
   if deadline is not None and perf_counter()>=deadline:return out,dict(method='direct affected replay',updates=ops,complete=False,peak_ratio_bits=maxwidth)
   C=mutate_op(M,i,s,j);R=F(1)
   for d,S in zip(docs,traces):
    z=tuple(M.regs[a].start for a in A)
    for t,(x,b)in enumerate(zip(d.raw,d.base)):
     full=embed(S[t],A,z);R*=blockratio(C,full,x,b)
     z=tuple(C.ops[operation(C,a,full,x)][z[k]]for k,a in enumerate(A));ops+=len(A)
     maxwidth=max(maxwidth,R.numerator.bit_length(),R.denominator.bit_length())
   out[i,s,j]=R
 return out,dict(method='direct affected replay',updates=ops,complete=True,peak_ratio_bits=maxwidth)
class Refuse(Exception):pass

def forest_doc(M,A,P,d,baseline,query_cap,deadline):
 K=tuple(M.regs[i].K for i in A);states=tuple(product(*(range(k)for k in K)));S=len(states);J={s:i for i,s in enumerate(states)};N=len(d.raw)
 V=(N+1)*S
 tail=[F(1)]*V;parent=[None]*V;children=[[]for _ in range(V)]
 # Hit map stores actual alternative successors for every parameter used at node.
 hits={};queries=defaultdict(set);nq=0;altcount=0;evals=0;peak=1
 Ps=set(P)
 for t in range(N-1,-1,-1):
  if deadline is not None and perf_counter()>=deadline:raise Refuse('forest preparation deadline')
  x=d.raw[t];B=d.base[t]
  for k,z in enumerate(states):
   u=t*S+k;full=embed(baseline[t],A,z);O=[operation(M,a,full,x)for a in A]
   nextz=[M.ops[o][v]for o,v in zip(O,z)]
   v=(t+1)*S+J[tuple(nextz)];parent[u]=v;children[v].append(u);tail[u]=blockratio(M,full,x,B)*tail[v];evals+=1
   peak=max(peak,tail[u].numerator.bit_length(),tail[u].denominator.bit_length())
   U=defaultdict(list)
   for p,(o,s)in enumerate(zip(O,z)):
    if (o,s)in Ps:U[o,s].append(p) # one parameter may update many regs simultaneously
   row={}
   for theta,places in U.items():
    o,s=theta;Vq={}
    for j in range(len(M.ops[o])):
     if j==M.ops[o][s]:continue
     a=nextz.copy()
     for p in places:a[p]=j
     vj=(t+1)*S+J[tuple(a)];Vq[j]=vj;altcount+=1
     if theta not in queries[vj]:queries[vj].add(theta);nq+=1
     # Logical records cap; all work already incurred counted if refusal.
     if query_cap is not None and nq+altcount>query_cap:raise Refuse('actual hit/query capacity')
    row[theta]=Vq
   if row:hits[u]=row
 # Ancestor query of exact hit type along base path, independent of alternative.
 near={};last={}
 for root in range(N*S,V):
  stack=[(root,False,None)]
  while stack:
   u,exit,old=stack.pop()
   if exit:
    for t,q in old.items():
     if q is None:last.pop(t,None)
     else:last[t]=q
   else:
    old={t:last.get(t)for t in hits.get(u,{})}
    for t in old:last[t]=u
    for t in queries.get(u,()):near[u,t]=last.get(t)
    stack.append((u,True,old))
    stack.extend((v,False,None)for v in children[u])
   if deadline is not None and perf_counter()>=deadline:raise Refuse('forest query deadline')
 D={}
 for u in sorted(hits,reverse=True):
  if deadline is not None and perf_counter()>=deadline:raise Refuse('forest delta deadline')
  v=parent[u]
  for theta,m in hits[u].items():
   for j,vj in m.items():
    h=near[vj,theta];q=tail[vj]/tail[v]
    if h is not None:q*=D[h,theta,j]
    D[u,theta,j]=q;peak=max(peak,q.numerator.bit_length(),q.denominator.bit_length())
 # Actual initial path first hit for every offered parameter.
 out={};seen=set();u=J[tuple(M.regs[i].start for i in A)]
 while u<N*S:
  for theta,m in hits.get(u,{}).items():
   if theta not in seen:
    seen.add(theta)
    for j in m:out[theta[0],theta[1],j]=D[u,theta,j]
  u=parent[u]
 return out,dict(states=S,nodes=V,evals=evals,hits=sum(map(len,hits.values())),queries=nq,alternatives=altcount,peak_ratio_bits=peak)

def all_edits(M,parameters,docs,*,node_cap,query_cap,deadline=None,mode='auto'):
 """Exact raw likelihood all offered shared op edits, with actual affected
 subsystem reduction. No finite cap interpreted as negative result.
 Auto robust structural admission by expensive full reward eval counts,
 logical node/query caps; not claimed runtime-optimal without calibration."""
 t=perf_counter();M=validate(M);docs=validate_docs(M,docs)
 if canonical(M)!=M:raise ValueError('use canonical checkpoint parameter IDs')
 if mode not in('auto','forest','direct')or node_cap<0 or query_cap is not None and query_cap<0:raise ValueError('resource mode')
 G=group_edit(M,parameters)
 full=[trace(M,d)for d in docs];traces=[x[0]for x in full];R=prod((x[1]for x in full),start=F(1))
 Z={};stats=[];N=sum(len(d.raw)for d in docs)
 for A,P in G.items():
  count=sum(len(M.ops[i])-1 for i,s in P);S=prod(M.regs[i].K for i in A);V=sum((len(d.raw)+1)*S for d in docs);Vmax=max(((len(d.raw)+1)*S for d in docs),default=0)
  # No reason to enumerate product states if already >= number of exact
  # direct candidate replays; choose forest only if expensive evaluations
  # potentially fewer, and declared logical capacity admits.
  want=mode=='forest'or mode=='auto'and S<count
  want=want and Vmax<=node_cap
  z0=perf_counter()
  if not A:
   z={(i,s,j):R for i,s in P for j in range(len(M.ops[i]))if j!=M.ops[i][s]};stat=dict(method='unused parameter no raw replay',complete=True)
  elif want:
   try:
    B={};logs=[]
    for d,T in zip(docs,traces):
     C,L=forest_doc(M,A,P,d,T,query_cap,deadline);logs.append(L)
     for k,v in C.items():B[k]=B.get(k,F(1))*v
    z={(i,s,j):R*B.get((i,s,j),F(1))for i,s in P for j in range(len(M.ops[i]))if j!=M.ops[i][s]}
    stat=dict(method='shared affected forest',complete=True,docs=logs)
   except (Refuse,MemoryError)as e:
    spent=perf_counter()-z0
    z,stat=direct_group(M,A,P,docs,traces,deadline)
    stat.update(forest_refusal=str(e),sunk_seconds=spent)
  else:
   z,stat=direct_group(M,A,P,docs,traces,deadline)
   stat['reason']='state product/candidate count or node cap'if mode!='direct'else'declared direct'
  Z.update(z);stats.append(dict(affected=A,parameters=P,states=S,offered=count,nodes_estimate=V,peak_nodes_estimate=Vmax,seconds=perf_counter()-z0,**stat))
  if not stat['complete']:break
 return R,Z,dict(complete=len(Z)==sum(len(M.ops[i])-1 for Ps in G.values()for i,s in Ps),groups=stats,seconds=perf_counter()-t,raw_blocks=N)
def select_ops(M,parameters,docs,*,byte_cap,node_cap,query_cap,deadline=None,mode='auto'):
 R,S,L=all_edits(M,parameters,docs,node_cap=node_cap,query_cap=query_cap,deadline=deadline,mode=mode)
 if len(pack(M))>byte_cap:raise ValueError('incumbent exceeds declared code cap')
 best=(R/F(1<<(8*len(pack(M)))),pack(M),None)
 for (i,s,j),p in S.items():
  cp=pack(mutate_op(M,i,s,j))
  if len(cp)>byte_cap:continue
  q=p/F(1<<(8*len(cp)))
  if q>best[0]or q==best[0]and best[2] is not None and cp<best[1]:best=(q,cp,(i,s,j))
 return best,L

def ticket_groups(M,i,docs):
 # Fixed observed state traces: effective background odds excluding ticket
 # and exact signed multiplicity at EACH tied use; grouping only identical.
 if not 0<i<len(M.tickets):raise ValueError('ticket')
 H=Counter()
 for d in docs:
  Z,_=trace(M,d,False)
  for z,x,b0 in zip(Z,d.raw,d.base):
   for p,b in enumerate(b0):
    y=x>>(M.P-1-p)&1;q,m=odds(M,z,p,x>>(M.P-p),i)
    a=b*q/(1-b)
    H[a,m,y]+=1
 return H
def ticket_product(H,r):
 # Actual target probability, not divided by base; common fixed raw
 # reference across all choices so exact comparative objective.
 v=F(1);q=F(*r)
 for (a,m,y),n in H.items():
  z=a*q**m;v*=(z/(1+z)if y else 1/(1+z))**n
 return v
def best_ticket(M,i,grid,docs,byte_cap,deadline=None):
 start=perf_counter()
 if canonical(M)!=M:raise ValueError('canonical actual shared ticket IDs')
 H=ticket_groups(M,i,validate_docs(M,docs));P=tuple(sorted(set(map(rat,grid))|{M.tickets[i]},key=lambda r:F(*r)))
 # Actual code may be nonmonotonic after dictionary dedup; group equal
 # complete wire price, preserving ordered subsequence concavity.
 G=defaultdict(list);W={}
 for r in P:
  cp=pack(mutate_ticket(M,i,r));W[r]=cp
  if len(cp)<=byte_cap:G[len(cp)].append(r)
 @lru_cache(None)
 def val(r):return ticket_product(H,r)
 best=None;queries=0;complete=True
 for price,R in sorted(G.items()):
  l=0;u=len(R)-1
  while l<u:
   if deadline is not None and perf_counter()>=deadline:complete=False;break
   j=(l+u)//2;queries+=1
   if val(R[j+1])>val(R[j]):l=j+1
   else:u=j
  if not complete:break
  r=R[l]
  if not any(m and n for (a,m,y),n in H.items()):r=min(R,key=lambda x:W[x])
  elif l+1<len(R)and val(R[l+1])==val(r)and W[R[l+1]]<W[r]:r=R[l+1]
  q=val(r)/F(1<<(8*price));candidate=(q,W[r],r)
  if best is None or q>best[0]or q==best[0]and W[r]<best[1]:best=candidate
 return best,dict(complete=complete,queries=queries,distinct_groups=len(H),price_groups=len(G),evaluated=val.cache_info().currsize,seconds=perf_counter()-start)
def from_rfa(m):
 # Exact law conversion from earlier byte-aligned RFA1 model, CP-only.
 O=tuple(sorted(set(m.transition)));J={x:i for i,x in enumerate(O)}
 T=(NEUT,)+tuple(sorted({rat(x)for row in m.readout for x in row if x!=NEUT}));I={q:i for i,q in enumerate(T)}
 ref=lambda q:NONE if q==NEUT else(I[q],1)
 C=tuple(sorted(((p,-1,(s,)),ref(m.readout[s][p]))for s in range(m.K)for p in range(8)if m.readout[s][p]!=NEUT))
 P=[]
 for d in O:
  R=Reg(m.K,0,J[d],tuple(Rule(a,(),J[x])for a,x in enumerate(m.transition)if x!=d))
  q=canonical(Graph(8,O,T,(R,),(Factor((0,),NONE,C),)));P.append((pack(q),q))
 return min(P,key=lambda x:(len(x[0]),x[0]))[1]

def append_register(Mreg,reg,*,ops=(),tickets=(),factors=()):
 """Joint architecture proposal from actual offered raw operation/ticket
 library records. References are to concatenated indices; no supplied target.
 Existing regs unchanged, including any old rule dependencies."""
 C=Graph(Mreg.P,Mreg.ops+tuple(ops),Mreg.tickets+tuple(map(rat,tickets)),Mreg.regs+(reg,),Mreg.factors+tuple(factors))
 return validate(C)
def append_rule(M,r,rule,priority=0):
 R=M.regs[r];Q=R.rules[:priority]+(rule,)+R.rules[priority:]
 return validate(replace(M,regs=M.regs[:r]+(replace(R,rules=Q),)+M.regs[r+1:]))

def select_birth(M,candidates,docs,*,byte_cap,deadline=None):
 """Exact paid finite architecture/menu selection; reuse unchanged register
 trajectories only when source structure proves no old mutation. General
 full replay for arbitrary candidate architecture. Strict paid gain."""
 start=perf_counter()
 if canonical(M)!=M:raise ValueError('canonical incumbent')
 docs=validate_docs(M,docs);old=[trace(M,d)for d in docs];B=prod((z[1]for z in old),start=F(1));cp=pack(M)
 if len(cp)>byte_cap:raise ValueError('incumbent cap')
 best=(B/F(1<<(8*len(cp))),cp,None);stats=[]
 for j,C in enumerate(candidates):
  if deadline is not None and perf_counter()>=deadline:return best,dict(status='unresolved deadline',candidates=stats,seconds=perf_counter()-start)
  C=validate(C);z=pack(C)
  if C.P!=M.P:raise ValueError('same raw framing')
  if len(z)>byte_cap:stats.append(dict(candidate=j,status='code cap'));continue
  t=perf_counter();n=len(M.regs)
  keep=C.regs[:n]==M.regs and C.ops[:len(M.ops)]==M.ops and len(C.regs)>=n
  if keep:
   q=F(1);work=0
   for d,S0 in zip(docs,old):
    extra=tuple(r.start for r in C.regs[n:])
    for t0,(x,b)in enumerate(zip(d.raw,d.base)):
     s=S0[0][t0]+extra;q*=blockratio(C,s,x,b)
     extra=tuple(C.ops[operation(C,k,s,x)][s[k]]for k in range(n,len(C.regs)));work+=len(extra)
  else:q=likelihood(C,docs);work=sum(len(d.raw)*len(C.regs)for d in docs)
  v=q/F(1<<(8*len(z)))
  if v>best[0]:
   # Actual deployed canonical CP fully replays candidate before commit.
   if paid(unpack(z,M.P),docs)!=v:raise ArithmeticError('architecture replay')
   best=(v,z,j)
  stats.append(dict(candidate=j,status='exact',reused_registers=n if keep else 0,transition_updates=work,seconds=perf_counter()-t,bytes=len(z)))
 return best,dict(status='complete',candidates=stats,seconds=perf_counter()-start)

def factor_groups(M,docs,regs,prefix_sensitive=False):
 J=tuple(sorted(set(regs)))
 if J!=tuple(regs)or any(not 0<=s<len(M.regs)for s in J):raise ValueError('factor scope')
 H=defaultdict(Counter)
 for d in docs:
  S,_=trace(M,d,False)
  for z,x,B in zip(S,d.raw,d.base):
   V=tuple(z[i]for i in J)
   for p,b in enumerate(B):
    y=x>>(M.P-1-p)&1;r=x>>(M.P-p);q=prob(M,z,p,r,b)
    H[p,r if prefix_sensitive else -1,V][q,y]+=1
 return H
def gain_group(H,r):
 a=F(*r);v=F(1)
 for (b,y),n in H.items():
  v*=((a if y else 1)/(1-b+b*a))**n
 return v
def build_factor(M,regs,assigned):
 # Candidate cells are pairwise disjoint exact phase/prefix-or-all/state keys;
 # neutral omit, no new factor if every selected ratio identity.
 T=list(M.tickets);I={r:i for i,r in enumerate(T)};C=[]
 for key,r in assigned:
  r=rat(r)
  if r==NEUT:continue
  if r not in I:I[r]=len(T);T.append(r)
  C.append((key,(I[r],1)))
 if not C:return M
 return replace(M,tickets=tuple(T),factors=M.factors+(Factor(tuple(regs),NONE,tuple(sorted(C))),))
def factor_birth(M,docs,regs,grid,*,byte_cap,node_cap,frontier_cap=None,deadline=None,prefix_sensitive=False):
 """Exact shared-ticket/cell-support branch-price for one finite scope.
 All observed disjoint keys; existing tickets + offered grid + identity.
 Complete if search exhausts; pending upper honest. Actual CP monotone as
 nonneutral cells/tickets appended (canonical ordered IDs nondecrease).
 """
 import heapq
 t=perf_counter()
 if canonical(M)!=M:raise ValueError('canonical incumbent')
 docs=validate_docs(M,docs);H=factor_groups(M,docs,regs,prefix_sensitive)
 P=tuple(sorted(set(map(rat,grid))|set(M.tickets)|{NEUT}))
 if node_cap<1 or len(pack(M))>byte_cap:raise ValueError('incumbent/cap')
 base=likelihood(M,docs);old=pack(M);best=(base/F(1<<(8*len(old))),old,())
 rows=[]
 for k,V in H.items():
  if deadline is not None and perf_counter()>=deadline:return best,dict(status='unresolved option compilation',groups=len(H),seconds=perf_counter()-t)
  O=tuple(sorted(((gain_group(V,r),r)for r in P),key=lambda x:(-x[0],x[1])))
  rows.append((k,O,max(q for q,r in O)))
 rows.sort(key=lambda x:(-x[2],x[0]))
 # Exact gross product bound ignoring future additional code; code lower
 # is actual partial candidate because adding cell/ticket cannot shrink.
 tail=[F(1)]*(len(rows)+1)
 for i in range(len(rows)-1,-1,-1):tail[i]=tail[i+1]*rows[i][2]
 Q=[];serial=0;nodes=pruned=0;peak=0;dropped=best[0]
 def put(i,A,R):
  nonlocal serial,peak,pruned,dropped
  cp=pack(build_factor(M,regs,A))
  if len(cp)>byte_cap:pruned+=1;return
  U=base*R*tail[i]/F(1<<(8*len(cp)))
  if U<=best[0]:pruned+=1;return
  if frontier_cap is not None and len(Q)>=frontier_cap:dropped=max(dropped,U);return
  heapq.heappush(Q,(-U,serial,i,A,R,cp));serial+=1;peak=max(peak,len(Q))
 put(0,(),F(1))
 while Q and nodes<node_cap and (deadline is None or perf_counter()<deadline):
  U,_,i,A,R,cp=heapq.heappop(Q);U=-U;nodes+=1
  if U<=best[0]:pruned+=1;continue
  if i==len(rows):
   v=base*R/F(1<<(8*len(cp)))
   if v>best[0]:
    if paid(unpack(cp,M.P),docs)!=v:raise ArithmeticError('factor full replay')
    best=(v,cp,A)
   continue
  key,O,_=rows[i]
  # Same neutral key has no allocation. All shared-ticket combinations kept,
  # no independent per-cell argmax mistaken for jointly cheapest code.
  for q,r in O:
   put(i+1,A+((key,r),),R*q)
 U=max(best[0],dropped,max((-x[0]for x in Q),default=best[0]))
 return best,dict(status='complete'if not Q and dropped<=best[0] else'unresolved frontier',upper=U,nodes=nodes,pruned=pruned,groups=len(rows),ratios=len(P),frontier=len(Q),peak_frontier=peak,seconds=perf_counter()-t)

