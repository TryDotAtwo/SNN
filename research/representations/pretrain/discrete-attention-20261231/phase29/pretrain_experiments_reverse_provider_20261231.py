"""Exact finite absorbing-source reversal/gauge compiler and streaming graph.
Known Markov reversal; compile actual learned NFTR and compatible tree sources.
Budget rejection is conservative; original source is exact fallback."""
import collections,math,sys,time,json,resource,hashlib
from fractions import Fraction as F
from pathlib import Path
from physical_context import corp,sha
from physical_stream import numeric_factor_sha
from sparse_greedy import j_sparse
def objsize(x,seen=None):
 if seen is None:seen=set()
 if id(x) in seen:return 0
 seen.add(id(x));n=sys.getsizeof(x)
 if isinstance(x,dict):return n+sum(objsize(k,seen)+objsize(v,seen)for k,v in x.items())
 if isinstance(x,(tuple,list,set,frozenset)):return n+sum(objsize(y,seen)for y in x)
 if isinstance(x,F):return n+objsize(x.numerator,seen)+objsize(x.denominator,seen)
 return n
class Budget(Exception):pass
def solve(A):
 # Exact rational dense tail solve, finite reachable positive termination.
 n=len(A)
 for j in range(n):
  p=next(i for i in range(j,n)if A[i][j]);A[j],A[p]=A[p],A[j]
  z=A[j][j];A[j]=[x/z for x in A[j]]
  for i in range(n):
   if i==j or not A[i][j]:continue
   z=A[i][j];A[i]=[x-z*y for x,y in zip(A[i],A[j])]
 return [r[-1]for r in A]
def occupancy(rows,e,D,phase):
 n=len(rows);tail=max(phase);v=[F(0)]*n;v[0]=F(1)
 order=sorted(range(n),key=lambda i:phase[i]);idx={i:j for j,i in enumerate(k for k in order if phase[k]==tail)}
 for i in order:
  if phase[i]==tail:break
  for y,j,p in rows[i]:
   assert phase[j]>phase[i];v[j]+=v[i]*F(p,D)
 S=len(idx);A=[[F(i==j)for j in range(S)]+[F(0)]for i in range(S)]
 for i,k in idx.items():
  A[k][-1]=v[i]
  for y,j,p in rows[i]:
   assert phase[j]==tail;A[idx[j]][k]-=F(p,D)
 u=solve(A)
 for i,k in idx.items():v[i]=u[k]
 return v,S
class Graph:
 def __init__(self,rows,e,D,v,reverse,marker,tail_states):
  self.n=len(rows);self.e=tuple(e);self.D=D;self.reverse=bool(reverse);self.marker=marker;self.tail_states=tail_states
  assert self.n>0 and all(x>0 for x in e)and all(x>0 for x in v)
  for row,z in zip(rows,e):assert z+sum(p for y,j,p in row)==D
  chk=[F(0)]*self.n;chk[0]=F(1)
  for i,row in enumerate(rows):
   for y,j,p in row:chk[j]+=v[i]*F(p,D)
  assert chk==list(v) and sum(x*F(z,D)for x,z in zip(v,e))==1
  den=math.lcm(*(x.denominator for x in v));self.Vden=den;self.V=tuple(int(x*den)for x in v)
  by=collections.defaultdict(list)
  for i,row in enumerate(rows):
   for y,j,p in row:
    assert 0<=y<256 and y!=marker and 0<=j<self.n and p>0
    by[y].append((i,j,p))
  self.by={y:tuple(a)for y,a in by.items()};self.letters=frozenset(by);self.edges=sum(map(len,self.by.values()))
  self.functional=all(len({j for y,j,p in row})==1 for row in rows)
  if self.functional:
   self.dest=tuple(row[0][1]for row in rows)
   self.tickets={y:tuple(next((p for yy,j,p in rows[i]if yy==y),0)for i in range(self.n))for y in self.letters}
   # Functional special form uses native next-state pointer and one integer ticket/phase.
   self.by={}
  else:self.dest=();self.tickets={}
  self.bytes=sys.getsizeof(self)+objsize(self.__dict__)
 def start(self):
  if self.reverse:return self.e,self.D
  return (1,)+(0,)*(self.n-1),1
 def step(self,r,y):
  if y not in self.letters:return (0,)*self.n
  if self.functional:
   t=self.tickets[y]
   if self.reverse:return tuple(t[i]*r[j]for i,j in enumerate(self.dest))
   out=[0]*self.n
   for i,j in enumerate(self.dest):out[j]+=t[i]*r[i]
   return tuple(out)
  z=[0]*self.n
  if self.reverse:
   for i,j,p in self.by[y]:z[i]+=p*r[j]
  else:
   for i,j,p in self.by[y]:z[j]+=p*r[i]
  return tuple(z)
 def mass(self,r,scale,terminal=False):
  if self.reverse:
   if terminal:return F(r[0],scale)
   return F(sum(a*b for a,b in zip(self.V,r)),self.Vden*scale)
  if terminal:return F(sum(a*b for a,b in zip(r,self.e)),scale*self.D)
  return F(sum(r),scale)
class Cursor:
 def __init__(self,g):
  self.g=g;self.p=b'';self.r,self.scale=g.start();self.q=collections.Counter()
  assert g.mass(self.r,self.scale)==1
 def ensure(self,p):
  if p==self.p:self.q['parent_hits']+=1;return
  if not p.startswith(self.p):
   self.p=b'';self.r,self.scale=self.g.start();self.q['rewinds']+=1
  for y in p[len(self.p):]:
   self.r=self.g.step(self.r,y);self.scale*=self.g.D;self.q['state_steps']+=1
  self.p=p
  self.q['max_state_bits']=max(self.q['max_state_bits'],self.scale.bit_length(),max(x.bit_length()for x in self.r))
  self.q['max_dynamic_bytes']=max(self.q['max_dynamic_bytes'],objsize((self.p,self.r,self.scale)))
 def __call__(self,x):
  self.q['calls']+=1
  if not x:return F(1)
  g=self.g;p=x[:-1];y=x[-1]
  if any(u not in g.letters for u in p):return F(0)
  if y!=g.marker and y not in g.letters:return F(0)
  self.ensure(p)
  if y==g.marker:return g.mass(self.r,self.scale,True)
  self.q['candidate_matvecs']+=1
  r=g.step(self.r,y);scale=self.scale*g.D
  self.q['max_candidate_bits']=max(self.q['max_candidate_bits'],scale.bit_length(),max(x.bit_length()for x in r))
  return g.mass(r,scale)
def direct(N,a,b,cap):
 from learned_native_fst import ABC,EOS
 # Hard conservative skip before native-cycle traversal if even phase/row upper
 # in this reference object format would exceed remaining graph-ledger capacity.
 states=max(len(a),len(b))+len(N.cells)+1
 if states*len(ABC)*sys.getsizeof((0,0,0))>cap:raise Budget('direct preflight')
 E,m,l=N._cycle(a,b);n=len(E);D=math.lcm(*(x.denominator for p in E for x in p))
 rows=[];e=[];v=[];sur=F(1)
 for i,p in enumerate(E):
  d=i+1 if i+1<n else m
  rows.append([(y,d,int(q*D))for y,q in zip(ABC,p)if y!=EOS and q]);e.append(int(p[-1]*D));v.append(sur);sur*=1-p[-1]
 rho=math.prod(1-E[i][-1]for i in range(m,n));assert rho<1
 for i in range(m,n):v[i]/=1-rho
 g=Graph(rows,e,D,v,N.orientation&4,N.marker,l)
 if g.bytes>cap:raise Budget('direct static ledger')
 return g
def composition(N,w,tree,cap):
 from learned_composition import Composition
 from learned_native_fst import ABC,EOS
 C=Composition(N,tree,w);K=len(N.cells);n=C.n;A=len(ABC)
 # State/row-output bound, conservative reference-format preflight, no
 # deduction that a more compact implementation cannot fit.
 if n>cap.bit_length():raise Budget('composition size bound')
 ns=(C.L+1)*K*(K+1)**max(0,n-1);nr=A*(K+1)**n
 if ns*nr*sys.getsizeof((0,0,0))>cap:raise Budget('composition preflight')
 states=[(0,C.initial)];idx={states[0]:0};real=[];e=[];phase=[]
 for t,s in states:
  phase.append(t);X=C.symbols(t);d=collections.defaultdict(F);z=F(0)
  for y,u,p in C.step(C.tree,s,X):
   if y==EOS:z+=p;continue
   if not p:continue
   key=(min(t+1,C.L),u)
   if key not in idx:idx[key]=len(states);states.append(key)
   d[(y,idx[key])]+=p
  assert z>0 and z+sum(d.values(),F(0))==1;e.append(z);real.append(d)
  assert len(states)<=ns
 D=math.lcm(*(p.denominator for p in e),*(p.denominator for row in real for p in row.values()))
 rows=[[(y,j,int(p*D))for (y,j),p in row.items()]for row in real];E=[int(x*D)for x in e]
 v,k=occupancy(rows,E,D,phase);g=Graph(rows,E,D,v,N.orientation&4,N.marker,k)
 if g.bytes>cap:raise Budget('composition static ledger')
 return g
class Manager:
 def __init__(self,cap):
  self.cap=cap;self.G={};self.used=0;self.blocked=set();self.stats=collections.Counter();self.graph_info=[]
 def call(self,key,kind,build,old,x):
  if not x:return F(1)
  self.stats['queries']+=1
  if key not in self.G and key not in self.blocked:
   st=time.perf_counter()
   try:
    remain=max(0,self.cap-self.used-objsize(key)-sys.getsizeof({}))
    if not remain:raise Budget('remaining ledger')
    g=build(remain);cur=Cursor(g);price=g.bytes+objsize(key)+sys.getsizeof(cur)+sys.getsizeof(cur.__dict__)
    # Static per-binding ledger, conservatively charging each graph and key.
    # dict capacity and blocked metadata/dynamic cursor vectors reported separately.
    if self.used+price>self.cap:raise Budget('cache ledger')
    self.G[key]=cur;self.used+=price;self.stats['compiled_'+kind]+=1
    self.graph_info.append(dict(kind=kind,states=g.n,edges=g.edges,tail_states=g.tail_states,den_bits=g.D.bit_length(),occupancy_den_bits=g.Vden.bit_length(),bytes=g.bytes,functional=g.functional))
   except Budget as e:self.blocked.add(key);self.stats['reject_'+str(e)]+=1
   self.stats['compile_sec']+=time.perf_counter()-st
  st=time.perf_counter()
  if key in self.G:
   z=self.G[key](x);self.stats['compiled_calls']+=1;self.stats['compiled_query_sec']+=time.perf_counter()-st
  else:
   z=old(x);self.stats['fallback_calls']+=1;self.stats['fallback_query_sec']+=time.perf_counter()-st
  return z
 def result(self):
  C=collections.Counter()
  for c in self.G.values():
   for k,v in c.q.items():
    if k.startswith('max_'):C[k]=max(C[k],v)
    else:C[k]+=v
  dynamic=sum(objsize((c.p,c.r,c.scale))for c in self.G.values())
  return dict(cap=self.cap,static_ledger=self.used,graphs=len(self.G),blocked=len(self.blocked),cache_dict_bytes=sys.getsizeof(self.G),
   blocked_bytes=objsize(self.blocked),dynamic_cursor_bytes=dynamic,stats=dict(self.stats),cursor=dict(C),graph_info=self.graph_info)
def install(M,manager):
 from learned_composition import assoc
 # Preserve exact old method for every rejected/unverified binding.
 for N in (M.F,M.G):
  if N is None:continue
  prior=N.atom_prefix
  def atom(a,b,x,N=N,prior=prior):
   key=('direct',N.wire_sha256,a,b)
   return manager.call(key,'direct',lambda cap:direct(N,a,b,cap),lambda x:prior(a,b,x),x)
  N.atom_prefix=atom
 original=M.op
 def op(w,g):
  if len(w)<=2 or not all(x==M.F.op for x in g):return original(w,g)
  tree=assoc(len(w),bool(M.side));old=original(w,g);key=('composition',M.F.wire_sha256,tree,tuple(w))
  return lambda x:manager.call(key,'composition',lambda cap:composition(M.F,w,tree,cap),old,x)
 M.op=op
def check_atom(g,old,prefixes):
 C=Cursor(g);n=0
 for p in prefixes:
  assert C(p)==old(p);n+=1
  if any(u not in g.letters for u in p):continue
  z=F(0)
  for y in sorted(g.letters|{g.marker}):
   x=p+bytes([y]);v=C(x);assert v==old(x);n+=1;z+=v
  assert z==C(p)
 return n
def controls(M,cap):
 from learned_composition import Composition,assoc
 st=time.perf_counter();cases=[];S=[b'',b'1',b'23',b'.0',b'X']
 for i,N in enumerate((M.F,M.G)):
  a,b=b'12.5',b'4';g=direct(N,a,b,cap);n=check_atom(g,lambda x,N=N:N.atom_prefix(a,b,x),S)
  cases.append(dict(kind='direct_'+str(i),states=g.n,edges=g.edges,tail_states=g.tail_states,bytes=g.bytes,checks=n))
 for side in (False,True):
  w=(b'3',b'7',b'15');t=assoc(len(w),side);old=Composition(M.F,t,w);g=composition(M.F,w,t,cap)
  n=check_atom(g,old.atom_prefix,S);cases.append(dict(kind='composition_'+str(side),states=g.n,edges=g.edges,tail_states=g.tail_states,bytes=g.bytes,checks=n))
 return dict(cases=cases,exact_checks=sum(c['checks']for c in cases),sec=time.perf_counter()-st)
def benchmark(prior_file,physical_file):
 p,b,raw,pos=corp('JCG');sys.path.insert(0,str(p));ROOT=Path('.');cp=(p/'joint.bin').read_bytes()
 import joint_native as J,joint_decode as D
 prior=next(z for z in map(json.loads,open(prior_file))if z['name']=='JCG')
 z=[z for z in map(json.loads,open(physical_file))if z['name']=='JCG'and 'mode'in z]
 cap=next(z['before']['resident_capacity_bytes']for z in z if z['mode']==0)-next(z['before']['resident_capacity_bytes']for z in z if z['mode']==1)
 _,v=J.unpack(cp);C=J.Offers(v,ROOT);ind=controls(C.M,cap)
 st=time.perf_counter()
 for d in J.load_train(p):
  g,s=C.graph(d)
  if g[1]:a,e,*_=g[1][0];prefix=d[:a];break
 select=time.perf_counter()-st;assert sha(prefix)==prior['prefix_sha']and sha(cp)==prior['cp_sha']
 Decoder=j_sparse(J,D,1);st=time.perf_counter();M=Decoder(cp,ROOT);assert M.support is not None;manager=Manager(cap);install(M.P.M,manager);setup=time.perf_counter()-st
 st=time.perf_counter();Q=[M.observe(y)for y in prefix];prefill=time.perf_counter()-st
 st=time.perf_counter();out=[]
 for i in range(prior['output_bytes']):y,q=M.greedy();Q.append(q);out.append(y)
 gen=time.perf_counter()-st;st=time.perf_counter();prob=numeric_factor_sha(Q).hex();outsha=sha(bytes(out));verify=time.perf_counter()-st
 assert outsha==prior['output_sha']and prob==prior['probability_sha'];M.B.close()
 print(json.dumps(dict(name='JCG',cp_sha=sha(cp),prefix_sha=sha(prefix),output_sha=outsha,probability_sha=prob,
  independent=ind,selection_sec=select,setup=setup,prefill=prefill,generate=gen,verify=verify,prior_sparse={k:prior[k]for k in ('setup','prefill','generate','verify_sec')},
  ledger=manager.result(),work=dict(M.work),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':benchmark(sys.argv[1],sys.argv[2])
