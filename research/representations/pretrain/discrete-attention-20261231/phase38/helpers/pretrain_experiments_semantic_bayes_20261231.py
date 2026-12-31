"""Exact finite stopped semantic Bayes consumer.
Compose a proper raw source with an explicitly declared unambiguous total
finite transducer; normalize accepted weighted path law, epsilon closure,
certified complete semantic class mode. Not ordinary raw generation.
"""
from fractions import Fraction as F
from collections import defaultdict,deque,Counter
from heapq import heappush,heappop
import time,re
import pretrain_native_lexical_resolvent_20261231 as R
import pretrain_native_fresh_lexical_20261231 as L

class Limit(Exception):pass
def aggregate(rows):
 out=[]
 for row in rows:
  D=defaultdict(F)
  for w,j,p in row:
   if p:D[j]+=p
  out.append(dict(D))
 return tuple(out)

def normalize(alpha,stop,rows,max_scc=None):
 """Nonnegative weighted graph with finite accepted total mass. Trim before
 exact suffix potential. Caller proves finite mass (unambiguous source).
 """
 A=aggregate(rows);keep=R.reachable(A,alpha)&R.productive(A,stop)
 assert keep;K=sorted(keep);ix={x:i for i,x in enumerate(K)}
 S=tuple({ix[j]:w for j,w in A[i].items()if j in ix and w}for i in K)
 F0=R.Factors(S,max_scc=max_scc);h=F0.suffix(tuple(stop[i]for i in K));assert all(x>0 for x in h)
 Z=sum((alpha[i]*h[q]for q,i in enumerate(K)),F(0));assert Z>0
 a=tuple(alpha[i]*h[q]/Z for q,i in enumerate(K));e=tuple(stop[i]/h[q]for q,i in enumerate(K));D=[]
 for q,i in enumerate(K):
  row=tuple((w,ix[j],p*h[ix[j]]/h[q])for w,j,p in rows[i]if j in ix and p)
  assert sum((p for w,j,p in row),e[q])==1;D.append(row)
 assert sum(a)==1
 return a,e,tuple(D),Z,dict(trimmed_states=len(K),resolvent=F0.stats())

def reverse(S,max_scc=None):
 n=S.n;rows=[[]for _ in range(n)]
 for i,E in enumerate(S.edges):
  for x,j,p in E:
   if p:rows[j].append((bytes([x]),i,p))
 a,e,T,Z,m=normalize(S.stop,S.alpha,rows,max_scc);assert Z==1
 return L.Source(a,e,tuple(tuple((w[0],j,p)for w,j,p in row)for row in T)),m
class Transducer:
 """No epsilon INPUT, each edge emits finite output chunk (possibly empty).
 Multiple starts/nondeterministic choices allowed only with total unique
 accepting run per raw input. Validation ignores output, checks run identity.
 """
 def __init__(self,rows,starts,final):
  self.rows=tuple({x:tuple(sorted(set(E)))for x,E in D.items()if E}for D in rows)
  self.starts=tuple(sorted(set(starts)));self.final=dict(final);n=len(rows)
  assert self.starts and all(0<=i<n for i in self.starts)and all(0<=i<n and isinstance(w,bytes)for i,w in self.final.items())
  assert all(0<=x<256 and 0<=j<n and isinstance(w,bytes)for D in self.rows for x,E in D.items()for j,w in E)
 def validate(self,cap=None):
  n=0;Q=deque((a,b,a!=b)for a in self.starts for b in self.starts);S=set(Q)
  while Q:
   if cap is not None and n>=cap:raise Limit('transducer unambiguity cap')
   a,b,d=Q.popleft();n+=1
   if d and a in self.final and b in self.final:raise ValueError('ambiguous input paths')
   for x in self.rows[a].keys()&self.rows[b].keys():
    for u,s in self.rows[a][x]:
     for v,t in self.rows[b][x]:
      z=(u,v,d or a!=b or (u,s)!=(v,t))
      if z not in S:S.add(z);Q.append(z)
  initial=frozenset(self.starts);Q=deque([initial]);V={initial}
  while Q:
   if cap is not None and n>=cap:raise Limit('transducer totality cap')
   a=Q.popleft();n+=1
   if not a&self.final.keys():raise ValueError('non-total raw observer')
   for x in range(256):
    b=frozenset(j for i in a for j,w in self.rows[i].get(x,()))
    if b not in V:V.add(b);Q.append(b)
  return dict(pair_states=len(S),subset_states=len(V))
def compose(S,T,max_states=None,max_scc=None,validate=True):
 proof=T.validate(max_states)if validate else None
 # Product states: raw native generator and transducer run.
 K={};rows=[];alpha=[];stop=[];todo=deque()
 def state(key):
  if key not in K:
   if max_states is not None and len(K)>=max_states:raise Limit('semantic product state cap')
   K[key]=len(K);rows.append([]);alpha.append(F(0));stop.append(F(0));todo.append(key)
  return K[key]
 sink=state(None);stop[sink]=F(1)
 for i,a in enumerate(S.alpha):
  if a:
   for j in T.starts:alpha[state((i,j))]+=a
 while todo:
  key=todo.popleft()
  if key is None:continue
  i,j=key;q=K[key]
  if S.stop[i] and j in T.final:rows[q].append((T.final[j],sink,S.stop[i]))
  for x,k,p in S.edges[i]:
   if p:
    for l,w in T.rows[j].get(x,()):
     rows[q].append((w,state((k,l)),p))
 a,e,E,Z,stats=normalize(alpha,stop,rows,max_scc);assert Z==1
 return Projected(a,e,E,max_states=max_states,max_scc=max_scc),dict(validation=proof,product_states=len(K),**stats)
class Projected:
 def __init__(self,alpha,stop,rows,max_states=None,max_scc=None):
  self.alpha=list(alpha);self.stop=list(stop);self.edges=[[]for _ in rows]
  # Expand output CHUNKS without extra stochastic choices. Epsilon output
  # edges retained for exact first-return closure.
  for i,D in enumerate(rows):
   for w,j,p in D:
    if not w:self.edges[i].append((None,j,p));continue
    q=i
    for k,x in enumerate(w):
     if k+1==len(w):r=j
     else:
      if max_states is not None and len(self.edges)>=max_states:raise Limit('semantic chunk expansion cap')
      r=len(self.edges);self.edges.append([]);self.alpha.append(F(0));self.stop.append(F(0))
     self.edges[q].append((x,r,p if k==0 else F(1)));q=r
  self.n=len(self.edges);A=[]
  for i,row in enumerate(self.edges):
   assert sum((p for x,j,p in row),self.stop[i])==1
   D=defaultdict(F)
   for x,j,p in row:
    if x is None:D[j]+=p
   A.append(dict(D))
  self.E=R.Factors(tuple(A),max_scc=max_scc);self.alpha=tuple(self.alpha)
 def initial(self):return {i:a for i,a in enumerate(self.alpha)if a}
 def children(self,v):
  u=self.E.visits(tuple(v.get(i,F(0))for i in range(self.n)));s=F(0);D=defaultdict(lambda:defaultdict(F))
  for i,a in enumerate(u):
   if not a:continue
   s+=a*self.stop[i]
   for x,j,p in self.edges[i]:
    if x is not None:D[x][j]+=a*p
  assert s+sum((sum(r.values(),F(0))for r in D.values()),F(0))==sum(v.values(),F(0))
  return s,{x:dict(r)for x,r in D.items()}
 def word(self,w,kind='stop'):
  v=self.initial()
  for x in w:
   _,D=self.children(v);v=D.get(x,{})
   if not v:return F(0)
  if kind=='prefix':return sum(v.values(),F(0))
  assert kind=='stop';return self.children(v)[0]
 def mode(self,*,cap=None,deadline=None,key=lambda w:w):
  H=[];seq=0;heappush(H,(-F(1),b'',seq,self.initial()));best=None;mass=F(0);steps=0;peak=1
  while H:
   ub=-H[0][0]
   if ub<mass:break
   if cap is not None and steps>=cap or deadline is not None and time.perf_counter()>=deadline:
    return dict(status='unresolved semantic mode',word=best,lower=mass,upper=max(mass,ub),expanded=steps,peak_frontier=peak)
   z,w,_,v=heappop(H);p,D=self.children(v);steps+=1
   if p>mass or p==mass and p and (best is None or key(w)<key(best)):best=w;mass=p
   for x,r in D.items():
    a=sum(r.values(),F(0))
    if a>=mass:
     seq+=1;heappush(H,(-a,w+bytes([x]),seq,r))
   peak=max(peak,len(H))
  assert best is not None and mass>0
  return dict(status='certified semantic mode',word=best,lower=mass,upper=mass,expanded=steps,peak_frontier=peak)
def signed_integer_observer():
 """Declared task only: raw ends in a maximal signed ASCII integer token
 with whitespace tail and boundary not digit/decimal/comma/sign. Canonical
 integer value (ignore leading zeros, +, signed zero). Reads REVERSED raw;
 emits REVERSED canonical number, or '?' invalid. Does not implement GSM
 decimal/fraction FINAL regex or ordinary raw LM generation.
 """
 W,D,Z,Z0,S,TAIL=range(6);A=[defaultdict(list)for _ in range(6)];dig=set(b'0123456789');ws=set(b' \t\r\n');forbid=dig|set(b'.,+-')
 # Explicit boundary excludes digits, period, comma, plus, minus.
 forbid=dig|set(b'.,+-')
 def edge(i,x,j,w=b''):A[i][x].append((j,w))
 for x in range(256):
  if x in ws:edge(W,x,W)
  elif x in dig:
   w=bytes([x]);edge(W,x,D,w)
   if x==48:edge(W,x,Z0,b'0')
   else:edge(W,x,Z,w)
  if x in dig:
   w=bytes([x]);edge(D,x,D,w)
   if x!=48:edge(D,x,Z,w)
  for i in(Z,Z0):
   if x==48:edge(i,x,i)
   elif x==45:edge(i,x,S,b'-'if i==Z else b'')
   elif x==43:edge(i,x,S)
   elif x not in forbid:edge(i,x,TAIL)
  if x not in forbid:edge(S,x,TAIL)
  edge(TAIL,x,TAIL)
 final={i:b''for i in(Z,Z0,S,TAIL)}
 # Complement of valid input language: deterministic invalid branch.
 start=frozenset([W]);K={start:len(A)};todo=deque([start]);A.append(defaultdict(list))
 while todo:
  U=todo.popleft();i=K[U]
  if not U&final.keys():final[i]=b'?'
  # The valid-state subset never references complement states.
  for x in range(256):
   V=frozenset(j for q in U for j,w in A[q].get(x,()))
   if V not in K:K[V]=len(A);A.append(defaultdict(list));todo.append(V)
   edge(i,x,K[V])
 return Transducer(A,(W,K[start]),final)

def finite_source(D):
 # Exact proper finite raw string distribution trie.
 assert sum(D.values(),F(0))==1;T=[{}];M=[F(0)];E=[F(0)]
 for w,p in D.items():
  j=0;M[j]+=p
  for x in w:
   if x not in T[j]:T[j][x]=len(T);T.append({});M.append(F(0));E.append(F(0))
   j=T[j][x];M[j]+=p
  E[j]+=p
 return L.Source((F(1),)+(F(0),)*(len(T)-1),tuple(e/m for e,m in zip(E,M)),tuple(tuple((x,j,M[j]/M[i])for x,j in row.items())for i,row in enumerate(T)))
REF=re.compile(rb'(?<![0-9.,+-])[-+]?[0-9]+[ \t\r\n]*$')
def reference(w):
 m=REF.search(w)
 return str(int(m.group().strip())).encode()[::-1]if m else b'?'
def selftest():
 import itertools
 T=signed_integer_observer();M=T.validate();C=Counter()
 D={b'x 3':F(2,5),b'long +002 ':F(3,10),b'y 2\n':F(3,10)}
 S=finite_source(D);V,_=reverse(S);P,meta=compose(V,T)
 expected=defaultdict(F)
 for w,p in D.items():expected[reference(w)]+=p
 for w,p in expected.items():assert P.word(w)==p;C['finite_classes']+=1
 z=P.mode(key=lambda w:w[::-1]);assert z['word']==b'2'and z['lower']==F(3,5);C['semantic_not_raw_mode']=1
 # Finite raw cases include signed zero, leading zeros, invalid grammar.
 words=[b'',b'000',b' 00012 ',b'x -0012',b'x -0',b'x +0',b'x 1.2',b'x 1,2',b'x --2',b'a2',b'x 2e3',b'  ']
 D={w:F(1,len(words))for w in words};V,_=reverse(finite_source(D));P,_=compose(V,T)
 q=defaultdict(F)
 for w,p in D.items():q[reference(w)]+=p
 for w,p in q.items():assert P.word(w)==p;C['integer_canonical_classes']+=1
 assert sum(P.word(w)for w in q)==1
 # Infinite proper source with raw loops; exact prefix partition and
 # independent finite raw truncation bounds on semantic class mass.
 abc=b'01 -';S=L.Source((F(1),),(F(1,3),),(tuple((x,0,F(2,15))for x in abc)+( (ord('+'),0,F(2,15)),),))
 # five symbols incl +; 5*2/15=2/3.
 V,_=reverse(S);P,_=compose(V,T);lower=defaultdict(F);Z=F(0);X=abc+b'+'
 for n in range(4):
  for w in (bytes(a)for a in itertools.product(X,repeat=n)):
   p=S.word(w);Z+=p;lower[reference(w)]+=p
 for w,l in lower.items():assert l<=P.word(w)<=l+1-Z;C['infinite_class_bounds']+=1
 for s in(b'',b'0',b'1',b'01',b'?',b'1-'):
  a=P.word(s,'prefix');z=P.word(s)+sum(P.word(s+bytes([x]),'prefix')for x in b'0123456789-?')
  assert a==z;C['prefix_partitions']+=1
 z=P.mode(cap=1000);assert z['status']=='certified semantic mode';C['infinite_mode']=1
 # Ambiguous input paths rejected even if outputs equal.
 try:
  A=Transducer([{x:((0,b''),)for x in range(256)},{x:((1,b''),)for x in range(256)}],(0,1),{0:b'',1:b''});A.validate();raise AssertionError
 except ValueError:C['ambiguity_reject']=1
 return dict(checks=dict(C),observer_validation=M)
if __name__=='__main__':print(selftest())
