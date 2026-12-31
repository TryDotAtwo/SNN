"""RBC1 offer preflight. One declared continuous raw FIT + frozen CTQ ledger.
No new source; no reserve, no operator training. Strict complete offer
upper/lower certificates; optimistic screening never counts as quality.
"""
from time import perf_counter
PROCESS_START=perf_counter()
from collections import Counter,defaultdict
from functools import lru_cache
from fractions import Fraction as F
from hashlib import sha256
from dataclasses import replace
from math import gcd
import sys,os,struct,json,resource
import numpy as np
from ctw_quant_joint import QModel
import raw_bcd_renewal as r
from certified_log_accumulation import log2_bounds

class StopBudget(Exception):pass
class Budget:
 def __init__(self,t,start=None):self.start=perf_counter() if start is None else start;self.deadline=self.start+t;self.events=[]
 def check(self):
  if perf_counter()>=self.deadline:raise StopBudget()
 def stage(self,name,**data):
  q=dict(stage=name,elapsed=perf_counter()-self.start,**data);self.events.append(q);print(json.dumps(q,sort_keys=True),flush=True)

def extract(M):
 # History h low bit = immediately prior raw bit. At phase0, low
 # 8*k bits form the chronological k-byte suffix in big endian.
 A=set();Q=[(M.roots[0],0,0)]
 while Q:
  x,h,d=Q.pop()
  for b,k,n,y in x.children:
   z=h|(k<<d);m=d+n
   for p in range(d//8+1,m//8+1):A.add((z&((1<<(8*p))-1)).to_bytes(p,'big'))
   Q.append((y,z,m))
 return tuple(sorted(A))

def period(w):
 if not w:return 1
 A=[0]*len(w)
 for i in range(1,len(w)):
  q=A[i-1]
  while q and w[i]!=w[q]:q=A[q-1]
  A[i]=q+int(w[i]==w[q])
 return len(w)-A[-1]

def positions(raw,w):
 if not w:return np.arange(len(raw),dtype=np.int64)
 P=[];i=raw.find(w)
 while i>=0:P.append(i);i=raw.find(w,i+1)
 return np.asarray(P,dtype=np.int64)

def ceil(a,b):return -(-a//b)
# Same audited directed positive atanh recurrence, arbitrary Python limbs.
Q63=1<<63
def atanh(lo,hi):
 if not 0<=lo<=hi or 3*hi>Q63+3:raise ValueError('atanh range')
 if not hi:return 0,0
 ll=lo*lo//Q63;hh=ceil(hi*hi,Q63);L=H=0;k=1
 while True:
  L+=2*lo//k;H+=ceil(2*hi,k)
  lo=lo*ll//Q63;hi=ceil(hi*hh,Q63);k+=2
  tail=ceil(2*hi*Q63,k*(Q63-hh))
  if tail<=1:return L,H+tail
LN2=atanh(Q63//3,ceil(Q63,3))
@lru_cache(maxsize=16384)
def logratio(a,b,p):
 if not a>0 or not b>0 or not 0<=p<63:raise ValueError('log ratio')
 if a==b:return 0,0
 if a<b:
  l,h=logratio(b,a,p);return -h,-l
 k=a.bit_length()-b.bit_length();B=b<<k
 if a<B:k-=1;B>>=1
 if not B<=a<2*B:raise ArithmeticError('range reduction')
 Q=1<<p;z=(a-B)*Q63;d=a+B;lo,hi=atanh(z//d,ceil(z,d))
 return k*Q+lo*Q//LN2[1],k*Q+ceil(hi*Q,LN2[0])

def logf(x,p):return logratio(x.numerator,x.denominator,p)
def interval(z,Q):return [z[0]/Q,z[1]/Q]
def sumint(a,b,n=1):return a[0]+n*b[0],a[1]+n*b[1]

def read_inputs(rawpath,cppath,ledgerpath,expect,B):
 raw=open(rawpath,'rb').read();wire=open(cppath,'rb').read();h=sha256(raw).hexdigest();c=sha256(wire).hexdigest()
 if expect and (h,c,len(raw))!=expect[:3]:raise ValueError('FIT / CP provenance')
 B.check();n=len(raw);f=open(ledgerpath,'rb');header=f.read(48)
 if len(header)!=48 or header[:4]!=b'CTE1' or header[16:]!=bytes.fromhex(c):raise ValueError('CTE1 header')
 T,C=struct.unpack('<QI',header[4:16]);buf=f.read();f.close()
 if T!=8*n or len(buf)!=12*T:raise ValueError('CTE1 length')
 A=np.frombuffer(buf,dtype='<u4').reshape(-1,3)
 if np.any(A[:,0]>=C) or np.any(A[:,1]==0) or np.any(A[:,1]>=A[:,2]):raise ValueError('proper observed ledger rows')
 bit=np.unpackbits(np.frombuffer(raw,dtype=np.uint8))
 num=np.where(bit,A[:,1],A[:,2]-A[:,1]);den=A[:,2]
 sig=(num.astype(np.uint64)<<32)|den.astype(np.uint64)
 hh=sha256(header);hh.update(buf);lh=hh.hexdigest()
 if expect and lh!=expect[3]:raise ValueError('FIT ledger provenance')
 B.stage('input',raw_sha256=h,raw_bytes=n,base_sha256=c,base_bytes=len(wire),ledger_sha256=lh,ledger_bytes=48+len(buf),reset_offsets=[0,n],contexts=C)
 B.check()
 # Each bit surprise has directed integer ticks; choose scale to keep
 # even worst possible 32-bit denominators across full document safe.
 # uint32 positive probability >=2^-32. Use signed64 cumulative sums.
 p=min(62,((2**63-1)//(max(1,T)*34)).bit_length()-1)
 # Uncertainty <=2*T/2**p (usual much smaller).
 if p<0:raise ValueError('full prefix width')
 K,I=np.unique(sig,return_inverse=True);L=[];U=[]
 for z in K:
  q,d=divmod(int(z),1<<32);a,b=logratio(d,q,p);L.append(a);U.append(b)
  B.check()
 lower=np.asarray(L,np.int64)[I].reshape(-1,8).sum(axis=1)
 upper=np.asarray(U,np.int64)[I].reshape(-1,8).sum(axis=1)
 # Exact byte ratio equality-profile, not context identity or float grouping.
 # Lex opaque bytes equality, chronology remains the raw eight-bit path.
 J,Z=np.unique(np.ascontiguousarray(sig.reshape(n,8)).view('V64').ravel(),return_inverse=True)
 rows=J.view(np.uint64).reshape(-1,8)
 pre=np.concatenate((np.zeros(1,np.int64),np.cumsum(upper,dtype=np.int64)))
 B.stage('base_support',distinct_observed_bit_probabilities=len(K),distinct_byte_probability_profiles=len(J),tick_bits=p,nll_bracket=[int(lower.sum())/(1<<p),int(upper.sum())/(1<<p)])
 return raw,wire,rows,Z,pre,p

def minwire(S,P,trigger):
 C=len(S);op=r.bc.Model(S,P,(),{},{});lex=tuple((w,tuple(int(i==j)for i in range(C)))for j,w in enumerate(S))
 M=r.RBC(op,lex,r.default_emit(op),1,(),(r.Gate(trigger,r.SUFFIX,2,r.COMPOSE,1,1),))
 W=r.pack(M);assert r.pack(r.unpack(W))==W;return M,W

def support(raw,wire,pre,p,B):
 # All and only observed singleton bytes and CP-exposed phase-zero
 # whole-byte suffixes; the latter are frozen before raw preflight.
 # Trigger nonoverlap is certified on EVERY possible output, not just FIT.
 S=extract(QModel(wire));O=tuple(bytes([x])for x in sorted(set(raw)));A=tuple(sorted(set(S)|set(O)))
 if len(O)<2:raise ValueError('need at least two observed raw atoms')
 pos={}
 for w in A:pos[w]=positions(raw,w);B.check()
 banks={};offers=[];N=len(raw);Q=1<<p
 for w in (b'',)+S:
  B.check();k=period(w)
  if k not in banks:
   C=tuple(v for v in A if len(v)<=k);counts=[len(pos[v])+1 for v in C];Z=sum(counts);P=tuple(F(x,Z)for x in counts)
   # Universal per-boundary relative log upper: positive whole-plan
   # mass ≤1 and each native observed span inverse B <=2^H; native
   # intervals nonoverlap, ordinary term ≤1. Strict final prefix too.
   H=np.zeros(N,np.int64)
   for v in C:
    a=pos[v];n=len(v);H[a]=np.maximum(H[a],pre[a+n]-pre[a])
    for m in range(1,min(n,N+1)):
     if raw.endswith(v[:m]):H[N-m]=max(H[N-m],pre[N]-pre[N-m])
   banks[k]=(C,P,H)
  C,P,H=banks[k]
  a=positions(raw,w)+len(w) if not w else pos[w]+len(w)
  a=a[(a>=len(w)+2)&(a<N)]
  if len(a)>1 and int(np.min(np.diff(a)))<max(map(len,C)):raise ArithmeticError('disjoint trigger support')
  M,W=minwire(C,P,w);fee=8*len(W)
  hi=int(H[a].sum(dtype=np.int64))-fee*Q
  offers.append(dict(trigger=w,site=a,M=M,wire=W,upper=hi,period=k))
 B.stage('offered_support',frozen_context_atoms=len(S),observed_singletons=len(O),offered=len(offers),
   offers=[dict(id=sha256(v['trigger']).hexdigest(),trigger_bytes=len(v['trigger']),period=v['period'],classes=len(v['M'].op.symbols),active=len(v['site']),minwire=len(v['wire']),whole_free_K_paid_upper=v['upper']/Q)for v in offers],
   scope='each fixed one-trigger, source suffix2, 1/2 gate, supplied one-hot spelling bank; arbitrary class laws allowed in coarse bound')
 return offers

def profile(raw,ids,offer,B):
 M=offer['M'];A=offer['site'];G=offer['trigger'];S=M.op.symbols;L=max(map(len,S));C=len(S)
 lookup={w:i for i,w in enumerate(S)};longer=defaultdict(list)
 for i,w in enumerate(S):
  for k in range(1,len(w)):longer[w[:k]].append(i)
 T=Counter();h=len(G)
 for j in A:
  t=int(j);x=raw[t-h-2:t-h];out=raw[t:t+L];m=len(out)
  # all complete matching spells / strictly censored spelling IDs,
  # group only by the exact incoming byte-likelihood signature.
  key=(x,out,tuple(map(int,ids[t:t+m])))
  T[key]+=1
  B.check()
 assert sum(T.values())==len(A)
 return T,lookup,longer

def read_score(raw,rows,ids,offer,B,p):
 M=offer['M'];S=M.op.symbols;P=M.op.base;G=offer['trigger'];A=offer['site'];N=len(A);C=len(S);L=max(map(len,S))
 start=perf_counter();T,D,X=profile(raw,ids,offer,B);profsec=perf_counter()-start
 B.stage('profile',id=sha256(G).hexdigest(),active=N,distinct_profiles=len(T),seconds=profsec)
 # Interval precision derived from actual term count: <=1-bit target
 # uncertainty at usual <=2 ticks/ratio; if width larger report it.
 q=max(1,(8*max(N,1)).bit_length());Q=1<<q
 @lru_cache(None)
 def BP(j):
  z=F(1)
  for v in rows[j]:
   a,b=divmod(int(v),1<<32);z*=F(a,b)
  return z
 @lru_cache(maxsize=16384)
 def SP(z):
  V=[F(1)]
  for j in z:V.append(V[-1]/BP(j))
  return V
 @lru_cache(None)
 def source(x):
  a=D[x[:1]];b=D[x[1:]];c=D.get(x);return a,b,c,4+int(c is not None)
 # 0 PRIOR,1 FIRST,2 LAST,3 MEAN,4 composition all-default BCD;
 # 5 independent-site arbitrary K optimistic oracle.
 total=[(0,0)for _ in range(6)]
 # Per source-pair shared K tangent AM-GM, positive d and directed sums.
 # Includes exactly all matching terminal/censored emit events.
 V=defaultdict(lambda:[0,0,defaultdict(int)]) # count, lower E_pi d, upper per-class d
 for (x,y,z),m in T.items():
  B.check();a,b,c,n=source(x);ib=SP(z);E={}
  for k in range(1,len(y)+1):
   j=D.get(y[:k])
   if j is not None:E[j]=ib[k]
  # strict censor only at document end: y shorter than global max L.
  if len(y)<L:
   for j in X.get(y,()):E[j]=ib[-1]
  H=sum((P[j]*v for j,v in E.items()),F(0));A0=E.get(a,0);A1=E.get(b,0);A2=E.get(c,0)
  U=(H+A0+A1+A2)/n;Beta=F(1,n);Hmax=max(E.values(),default=F(0))
  R=(H,U+Beta*A0,U+Beta*A1,U+Beta*(A0+A1)/2,U+Beta*H,U+Beta*Hmax)
  for j,h in enumerate(R):
   f=(1+h)/2;total[j]=sumint(total[j],logf(f,q),m)
  # f_K/f_default = 1 + sum (K-P)d; use per-PAIR K common,
  # since exactly two selected singleton lexical arcs is the only
  # length>=2 path. Independent output events inside one site summed.
  denom=1+U+Beta*H;v=V[x];v[0]+=m
  s=Beta*H/denom;v[1]+=m*(s.numerator*Q//s.denominator)
  for j,h in E.items():
   d=Beta*h/denom;v[2][j]+=m*ceil(d.numerator*Q,d.denominator)
 tang=(0,0)
 for count,l,upper in V.values():
  B.check();h=max(upper.values(),default=0)-l
  # d estimates bracket actual simplex max - P-average, nonnegative.
  if h<0:raise ArithmeticError('negative tangent upper')
  tang=sumint(tang,logratio(count*Q+h,count*Q,q),count)
 # Cheapest valid BCD with the fixed alphabet/prior/lex/gate.
 # Same-length mode tag for PRIOR,FIRST,LAST,MEAN,COMPOSE.
 W=[r.pack(replace(M,gates=(replace(M.gates[0],mode=i),)))for i in range(5)]
 fee=[8*len(w)*Q for w in W];paid=[(l-f,u-f)for (l,u),f in zip(total,fee)]
 U=min(total[5][1],total[4][1]+tang[1])-fee[4]
 best=max(paid[i][0]for i in range(4));inc=max(0,best)
 return dict(id=sha256(G).hexdigest(),active=N,profiles=len(T),pair_rows=len(V),classes=C,
  wire_bytes=list(map(len,W)),control_modes=['prior','first','last','mean','compose_default'],
  paid_gain=[interval(v,Q)for v in paid],raw_gain=[interval(v,Q)for v in total[:5]],
  independent_any_K_upper=(total[5][1]-fee[4])/Q,shared_pair_any_K_upper=(total[4][1]+tang[1]-fee[4])/Q,combined_any_K_upper=U/Q,
  excluded_from_strict_improvement_over_OFF_and_best_control=bool(U<=inc),tick_bits=q,
  best_noncomp_lower=best/Q,complete=True,seconds=perf_counter()-start)

def run(raw,cp,ledger,seconds,expect=None):
 B=Budget(seconds,PROCESS_START);out=dict(status='unresolved',completed=[],screened=0)
 try:
  raw,wire,rows,ids,pre,p=read_inputs(raw,cp,ledger,expect,B)
  O=support(raw,wire,pre,p,B);Q=1<<p
  active=[v for v in O if v['upper']>0];out['screened']=len(O)-len(active)
  # Work-order: first finish cheap full offer, then grow actual support.
  # No partial score is ever a quality result. No approximate exclusion.
  active.sort(key=lambda v:(len(v['site']),-v['upper'],v['trigger']))
  for v in active:
   B.check();a=read_score(raw,rows,ids,v,B,p);out['completed'].append(a);B.stage('completed_offer',**a)
  out['status']='complete offered family'
 except StopBudget:out['status']='partial resource refusal'
 finally:
  out['total_seconds']=perf_counter()-B.start;out['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;out['progress']=B.events
 return out
def control():
 # Verify exact disjoint offer scores against small reference raw renewal
 # and arbitrary K oracle upper, no production raw.
 from itertools import product
 import tempfile
 for a,b in ((1,1),(2,3),(3,2),(2**142+1,3**17+1),(15,7)):
  p=14;l,u=logratio(a,b,p);x,y=log2_bounds(a,p);z,w=log2_bounds(b,p)
  assert l<=y-z and x-w<=u
 for w in (b'',b'a',b'aaaa',b'ababa',b'abcd',b'abaabb'):
  k=period(w);assert k>=1 and all(w[i:]!=w[:-i]for i in range(1,k)) and (not w or k==len(w) or w[k:]==w[:-k])
 raw=b'abcabacabcab';S=tuple(sorted(set(bytes([x])for x in raw)|{b'ab',b'aba'}));P=tuple(F(i+1,sum(range(1,len(S)+1)))for i in range(len(S)))
 M,W=minwire(S,P,b'abc');rows=np.zeros((1,8),np.uint64);rows[0]=(1<<32)|2
 ids=np.zeros(len(raw),np.int64);a=positions(raw,b'abc')+3;a=a[(a>=5)&(a<len(raw))]
 v=dict(M=M,trigger=b'abc',site=a,wire=W)
 B=Budget(30);res=read_score(raw,rows,ids,v,B,14)
 d=r.RawDoc(raw,(F(1,256),)*len(raw))
 for i in range(5):
  R=replace(M,gates=(replace(M.gates[0],mode=i),));bag,_=r.paid(R,[d])
  z=F(1)
  for n,c in bag:z*=F(n)**c
  l,u=logf(z,res['tick_bits']);Q=1<<res['tick_bits'];target=res['paid_gain'][i]
  assert l/Q<=target[1] and target[0]<=u/Q,(i,l,u,target)
 assert res['combined_any_K_upper']>=res['paid_gain'][4][0]
 print(json.dumps(dict(status='control PASS',scope='constructed; five modes vs audited renewal reference and oracle',result=res)))
if __name__=='__main__':
 if sys.argv[1:]==['--control']:control()
 else:
  # cap on full live preflight after interpreter import, external hard
  # wall counts interpreter/import/cleanup separately and terminates.
  a=run(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),(sys.argv[5],sys.argv[6],int(sys.argv[7]),sys.argv[8]))
  print(json.dumps(dict(final=a),sort_keys=True),flush=True)

