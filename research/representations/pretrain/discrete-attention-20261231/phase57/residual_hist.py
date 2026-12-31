"""Exact sufficient-statistic RFA1 readout compiler, separate experimental
backend; no data acquisition, no change to current frozen run.
Requires validated CTE1 constant row ID+phase; direct raw fallback otherwise.
"""
from residual_raw import *
from certified_log_accumulation import canonical as factors_canonical,score as factor_score,precision
from gcd_product_compare import gcd_cancel
from collections import Counter
from functools import lru_cache

class TableStats(C.Structure):
 _fields_=[(x,C.c_uint64)for x in ('rows','contexts','events','index_bytes')]
assert C.sizeof(TableStats)==32
ROW=np.dtype([('n','<u8'),('d','<u8'),('phase','<u4'),('pad','<u4')],align=True)
assert ROW.itemsize==24
class HistNative(Native):
 def __init__(self,path):
  super().__init__(path)
  z=C.c_void_p;u=C.c_uint64;i=C.c_uint32
  for n,arg in {
   'rfa_ctx_prepare':[z,u,i,z,u,z,u,z,C.c_uint,u,z],
   'rfa_ctx_hist':[z,z,u,z,u,z,C.c_uint,u,z,i,z,u],
   'rfa_ctx_gain':[z,z,u,C.c_uint,u,u,z,z],
   'rfa_ctx_deriv':[z,z,u,C.c_uint,u,u,z],
   'rfa_ctx_deriv_interval':[z,z,u,C.c_uint,u,u,u,z],
   'rfa_ctx_relative_sign':[z,z,u,C.c_uint,u,u,u,u,z],
   'rfa_ctx_rewards':[z,z,u,z,u,z,C.c_uint,z,u,i,z,z,z,u,z,u,z],
   'rfa_ctx_moments':[z,z,u,z,u,z,C.c_uint,z,u,u,z,z,u,z,u],
  }.items():
   f=getattr(self.lib,n);f.argtypes=arg;f.restype=C.c_int
class ContextRows:
 def __init__(self,L,materialize=False,memory=None):
  if not hasattr(L.base,'context_cap'):raise ValueError('exact CTE1 row ABI')
  self.L=L;self.C=int(L.base.context_cap);self.rows=np.empty(self.C,dtype=ROW);self.ctx=np.empty(self.C,dtype=np.uint32)
  self.width=2 if self.C<=65536 else 4
  need=self.C*(ROW.itemsize+4)+(L.N*8*self.width if materialize else 0)
  if memory is not None and need>memory:raise RuntimeError('declared context row payload cap')
  self.ids=np.empty(L.N*8,dtype=np.uint16 if self.width==2 else np.uint32)if materialize else None
  s=TableStats();t=perf_counter()
  rc=L.native.lib.rfa_ctx_prepare(C.byref(L.base.abi),L.N,self.C,ptr(self.rows),self.C,ptr(self.ctx),self.C,
   ptr(self.ids)if self.ids is not None else None,self.width,0 if self.ids is None else self.ids.size,C.byref(s))
  if rc!=0:raise RuntimeError(('not stable context row; direct event fallback',rc))
  self.J=int(s.rows);self.rows=self.rows[:self.J];self.stats=dict(stat(s),seconds=perf_counter()-t,logical_bytes=need)
  self.phase=tuple(tuple(int(x)for x in np.flatnonzero(self.rows['phase']==p))for p in range(8))
 def args(self):
  L=self.L;return ptr(L.raw),C.byref(L.base.abi),L.N,ptr(self.ctx),self.C,ptr(self.ids)if self.ids is not None else None,self.width
 def hist(self,m):
  start=perf_counter();z=trace(m,self.L.raw,self.L.off);H=np.empty((m.K,self.J,2),dtype=np.uint64);t=perf_counter()
  self.L.native.call('rfa_ctx_hist',*self.args(),self.J,ptr(z),m.K,ptr(H),H.size)
  if int(H.sum(dtype=np.uint64))!=8*self.L.N:raise ArithmeticError('histogram complete count')
  return H,dict(seconds=perf_counter()-start,hist_kernel_seconds=perf_counter()-t,state_trace_seconds=t-start,bytes=H.nbytes,state_trace_bytes=z.nbytes,active_rows=[int(np.count_nonzero(x.sum(axis=1)))for x in H])
 def reward(self,m):
  L=self.L;o=np.ascontiguousarray(m.readout,dtype=np.uint64)
  if any(max(r)>127 for row in m.readout for r in row):raise RuntimeError('wider odds word re-admission')
  G=np.empty((L.N,m.K,2),dtype=np.int64);T=np.empty((m.K,self.J,2,2),dtype=np.int64);E=C.c_uint64()
  L.native.call('rfa_ctx_rewards',*self.args(),ptr(self.rows),self.J,m.K,ptr(o),C.byref(L.table.a),ptr(G),L.N*m.K,ptr(T),2*m.K*self.J,C.byref(E))
  return G,int(E.value)
 def moments(self,scale):
  L=self.L;P=np.empty((L.N+1,32),dtype=np.int64);T=np.empty((self.J,8),dtype=np.int64)
  L.native.call('rfa_ctx_moments',*self.args(),ptr(self.rows),self.J,scale,C.byref(L.table.a),ptr(P),P.size,ptr(T),T.size)
  return P
 def whole_score(self,m,H=None):
  if H is None:H,_=self.hist(m)
  l=u=0
  for s in range(m.K):
   G=StateRows(self,H[s])
   for p,r in enumerate(m.readout[s]):
    a,b=G.gain(1<<p,r);l+=a;u+=b
  fee=8*len(pack(m))*self.L.Q
  return l-fee,u-fee

def exact_sign(row,deadline):
 R=factors_canonical(row)
 if not R:return 0
 p,_=precision([R],64);p=max(1,p or 64)
 if perf_counter()>=deadline:return None
 l,u=factor_score(R,p)
 if l>0:return 1
 if u<0:return -1
 if perf_counter()>=deadline:return None
 R,_=gcd_cancel(R)
 if not R:return 0 # exact equality
 while perf_counter()<deadline:
  p*=2;l,u=factor_score(R,p)
  if l>0:return 1
  if u<0:return -1
 return None

class StateRows:
 def __init__(self,B,H):
  self.B=B;self.H=np.ascontiguousarray(H,dtype=np.uint64);self.Q=B.L.Q
  if self.H.shape!=(B.J,2):raise ValueError('count row shape')
  self.n=[int(x)for x in B.rows['n']];self.d=[int(x)for x in B.rows['d']]
  self.h0=[int(x)for x in self.H[:,0]];self.h1=[int(x)for x in self.H[:,1]]
  self.phase=B.phase;self.scale=1<<((LIM//(8*B.L.N)).bit_length()-1);self.G={};self.D={};self.O={};self.fallbacks=Counter()
 def active(self,mask):
  # Counts already exact; zero rows ignored.
  for p in range(8):
   if mask>>p&1:
    for j in self.phase[p]:
     a,b=self.h0[j],self.h1[j]
     if a or b:yield j,a,b
 def gain(self,mask,r):
  key=(mask,tuple(r))
  if key not in self.G:
   u,v=ratio(r);z=Gain();B=self.B
   B.L.native.call('rfa_ctx_gain',ptr(B.rows),ptr(self.H),B.J,mask,u,v,C.byref(B.L.table.a),C.byref(z))
   self.G[key]=int(z.l),int(z.u)
  return self.G[key]
 def der_phase(self,p,r):
  key=(p,tuple(r))
  if key not in self.D:
   u,v=ratio(r);z=Gain();B=self.B
   B.L.native.call('rfa_ctx_deriv_interval',ptr(B.rows),ptr(self.H),B.J,1<<p,u,v,self.scale,C.byref(z))
   self.D[key]=(int(z.l),int(z.u))
  return self.D[key]
 def derivative(self,mask,r,deadline):
  q=[self.der_phase(p,r)for p in range(8)if mask>>p&1];l=sum(a for a,b in q);u=sum(b for a,b in q)
  if l>0:return 1
  if u<0:return -1
  if l==u==0:return 0
  # Exact sum sign fallback (rare ambiguity). No rounded root claimed.
  if perf_counter()>=deadline:return None
  self.fallbacks['derivative']+=1;a,b=ratio(r);v=F(0)
  for j,c0,c1 in self.active(mask):
   n,d=self.n[j],self.d[j];v+=c1-F((c0+c1)*a*n,a*n+b*(d-n))
   if perf_counter()>=deadline:return None
  return (v>0)-(v<0)
 def factors(self,mask,r):
  a,b=ratio(r);C=Counter()
  for j,c0,c1 in self.active(mask):
   n,d=self.n[j],self.d[j];N=c0+c1;C[a]+=c1;C[b]+=c0;C[d]+=N;C[a*n+b*(d-n)]-=N
  return factors_canonical(C.items())
 def compare_adj(self,mask,r0,r1,deadline):
  # Natural-log directed normalized ratios; positive => second better.
  a,b=r0;c,d=r1;v=C.c_int();B=self.B
  s=B.L.native.lib.rfa_ctx_relative_sign(ptr(B.rows),ptr(self.H),B.J,mask,a,b,c,d,C.byref(v))
  if s==0 and v.value!=2:return v.value
  if s not in(0,2):raise RuntimeError(('relative comparison',s))
  self.fallbacks['relative']+=1
  return exact_sign(tuple(self.factors(mask,r1))+tuple((n,-e)for n,e in self.factors(mask,r0)),deadline)
 def optimum(self,mask,deadline):
  """Exact maximum of proper raw likelihood on complete finite primitive
  1-byte grid, not paid head code. Joint phases share same ratio."""
  if mask in self.O:return self.O[mask]
  if not any(True for _ in self.active(mask)):
   self.O[mask]=NEUT;return NEUT
  P=grid();l=0;u=len(P)
  # Continuous logit objective strict concave for nonempty positive group.
  while l<u:
   if perf_counter()>=deadline:return None
   i=(l+u)//2;s=self.derivative(mask,P[i],deadline)
   if s is None:return None
   if s>0:l=i+1
   elif s<0:u=i
   else:self.O[mask]=P[i];return P[i]
  if l==0:r=P[0]
  elif l==len(P):r=P[-1]
  else:
   s=self.compare_adj(mask,P[l-1],P[l],deadline)
   if s is None:return None
   r=P[l]if s>0 else P[l-1]if s<0 else min(P[l-1],P[l])
  self.O[mask]=r;return r
 def head_interval(self,R):
  l=u=0
  # Phases sharing actual same odds combined once.
  G={}
  for p,r in enumerate(R):G[r]=G.get(r,0)|(1<<p)
  for r,m in G.items():a,b=self.gain(m,r);l+=a;u+=b
  return l,u
 def head_factors(self,R):
  G={};Fct=Counter()
  for p,r in enumerate(R):G[r]=G.get(r,0)|(1<<p)
  for r,m in G.items():
   for n,c in self.factors(m,r):Fct[n]+=c
  return factors_canonical(Fct.items())
 def head_menu(self,deadline):
  """Complete cheapest-odds head family by sharing subset. For each phase
  best independent ratio; for each nonempty subset exact shared optimum;
  neutral default masks. True optimum per representation class.
  All returned raw intervals; exact paid comparison downstream."""
  I=[self.optimum(1<<p,deadline)for p in range(8)]
  if any(r is None for r in I):return [],dict(status='unresolved independent head',fallbacks=dict(self.fallbacks))
  heads=set()
  # Every neutral fallback/override subset, actual shorter code repack.
  for mask in range(256):
   heads.add(tuple(I[p]if mask>>p&1 else NEUT for p in range(8)))
  done=0
  # Larger sharing first can cheaply admit an actual low-wire candidate.
  for mask in sorted(range(1,256),key=lambda m:(-m.bit_count(),m)):
   if perf_counter()>=deadline:break
   r=self.optimum(mask,deadline)
   if r is None:break
   heads.add(tuple(r if mask>>p&1 else I[p]for p in range(8)));done+=1
  # Conservative interval Pareto per actual row price. Equal price overlap
  # resolved by exact raw factors if remaining budget; no false optimal claim.
  O={}
  for R in sorted(heads):
   if perf_counter()>=deadline:return O,dict(status='unresolved menu comparison',sharing_done=done,rows=len(heads),fallbacks=dict(self.fallbacks))
   l,u=self.head_interval(R);c=len(headpack(R));v=(l,u,R)
   if c not in O:O[c]=v;continue
   a,b,P=O[c]
   if l>b:O[c]=v
   elif u<a:continue
   else:
    x=exact_sign(tuple(self.head_factors(R))+tuple((n,-e)for n,e in self.head_factors(P)),deadline)
    if x is None:return O,dict(status='unresolved row comparator',sharing_done=done,rows=len(heads),fallbacks=dict(self.fallbacks))
    if x>0 or x==0 and headpack(R)<headpack(P):O[c]=v
  return O,dict(status='complete'if done==255 else 'unresolved sharing subsets',sharing_done=done,rows=len(heads),fallbacks=dict(self.fallbacks))

def exact_head_fit(L,B,m,cap,deadline,inc_lower=None):
 """Whole finite one-byte readout optimum for fixed causal transition map,
 if complete. Exact paid comparison over actual code. All ambiguous work
 explicitly unresolved; no model commit based on lower heuristic.
 """
 m=canonical_maps(m);H,hstats=B.hist(m);overhead=len(prefix(m))
 if overhead>cap:return None,dict(status='prefix cap')
 S=[StateRows(B,H[s])for s in range(m.K)];menu=[];stats=[]
 if inc_lower is not None and inc_lower>=0:
  upper=0
  for r in S:
   for p in range(8):
    a=r.optimum(1<<p,deadline)
    if a is None:return None,dict(status='unresolved independent profile',hist=hstats)
    upper+=r.gain(1<<p,a)[1]
  # Every nontrivial fixed-map code must pay its canonical prefix+head tags;
  # OFF is no improvement over nonnegative incumbent.
  if upper-8*(overhead+m.K)*L.Q<=inc_lower:return None,dict(status='certified head family cannot improve paid incumbent',hist=hstats,profile_upper=upper-8*(overhead+m.K)*L.Q)
 for r in S:
  O,z=r.head_menu(deadline);menu.append(O);stats.append(z)
  if z['status']!='complete':return None,dict(status='unresolved head menu',hist=hstats,states=stats)
 @lru_cache(None)
 def factor_state(s,R):return S[s].head_factors(R)
 def f(P,code=0):
  C=Counter()
  for s,R in enumerate(P):
   for n,e in factor_state(s,R):C[n]+=e
  if code:C[2]-=8*code
  return factors_canonical(C.items())
 def cmp(A,B,ca=0,cb=0):
  l,u,P=A;a,b,R=B;fa=8*ca*L.Q;fb=8*cb*L.Q
  if l-fa>b-fb:return 1
  if u-fa<a-fb:return -1
  return exact_sign(tuple(f(P,ca))+tuple((n,-e)for n,e in f(R,cb)),deadline)
 D={0:(0,0,())}
 for O in menu:
  T={}
  for a,(l,u,P)in D.items():
   for c,(x,y,R)in O.items():
    k=a+c
    if overhead+k>cap:continue
    w=(l+x,u+y,P+(R,))
    if k not in T:T[k]=w;continue
    q=cmp(w,T[k])
    if q is None:return None,dict(status='unresolved state DP',hist=hstats,states=stats)
    if q>0 or q==0 and b''.join(map(headpack,w[2]))<b''.join(map(headpack,T[k][2])):T[k]=w
  D=T
 # OFF is exact shared base. Compare actual paid options, not surrogate.
 best=(0,0,tuple((NEUT,)*8 for _ in range(m.K)));fee=0;cp=b''
 for _,A in D.items():
  w=pack(Model(m.K,m.transition,A[2]))
  if len(w)>cap:continue
  q=cmp(A,best,len(w),fee)
  if q is None:return None,dict(status='unresolved full paid head',hist=hstats,states=stats)
  if q>0 or q==0 and w<cp:best=A;fee=len(w);cp=w
 M=unpack(cp);l,u=B.whole_score(M)
 if (l,u)!=(best[0]-8*fee*L.Q,best[1]-8*fee*L.Q):raise ArithmeticError('exact decoded histogram replay')
 return (l,u,cp,M),dict(status='complete exact fixed-map one-byte head',hist=hstats,states=stats)

