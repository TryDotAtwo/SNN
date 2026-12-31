"""SHN1 fused certified integer readout/log reference, no CUDA execution.
Host admission uses root's exact metric/row certificate. Fixed signed word
state and score; only q ± ceil(D * A * t * e /2) and log denominators enter
the score consumer. A monotone mantissa chord table with curvature correction
encloses log2 for integers without constructing D*2**p or rational event masses.
"""
from fractions import Fraction as F
from collections import Counter
from dataclasses import dataclass
from time import perf_counter
from math import ceil
from signed_interval_score import choose_precision,sqrt_upper,chain,quantize,evalrow,wire,ceil as fceil
from certified_log_accumulation import log2_bounds
from signed_hankel_native import ceil_log2
from functools import lru_cache

def ceildiv(a,b):
 if b<=0:raise ValueError('denominator')
 return -((-a)//b)

def fraction_log(q,r):
 q=F(q);a,b=log2_bounds(q.numerator,r);c,d=log2_bounds(q.denominator,r)
 return a-d,b-c

@lru_cache(None)
def dyadic_mantissa(n,h,r):
 # factor out common powers of 2 to reuse endpoints across table levels
 while h and n%2==0:n>>=1;h-=1
 a,b=log2_bounds(n,r);s=h<<r
 return a-s,b-s

class LogTable:
 def __init__(self,h,r,W):
  if h<0 or r<0 or W<3 or h>=W-1:raise ValueError('table')
  self.h=h;self.r=r;self.W=W;self.Q=Q=1<<r;self.lim=(1<<(W-1))-1
  self.m=1<<h
  self.table=tuple(dyadic_mantissa(i,h,r)for i in range(self.m,2*self.m+1))
  if any(not 0<=l<=u<=Q for l,u in self.table):raise ArithmeticError('table endpoints')
  d=max(max(b-a for a,b in zip(x,y))for x,y in zip(self.table,self.table[1:]))
  if not d or d>self.lim:raise ArithmeticError('table slope')
  # Difference multiply, not full table value multiply.
  self.u=min(W-1,(self.lim//d).bit_length()-1)
  self.T=1<<self.u
  self.curve=ceildiv(Q,1<<(2*h+2))
  if (W+2)*Q>self.lim:raise ArithmeticError('log word')
 def bounds(self,n):
  if not 0<n<(1<<self.W):raise ArithmeticError('operand')
  k=n.bit_length()-1;s=k-self.h;Q=self.Q
  if s<=0:
   i=(n<<(-s))-self.m;l,u=self.table[i]
   return k*Q+l,k*Q+u
  j=n>>s;i=j-self.m;rem=n-(j<<s)
  a,b=self.table[i]
  if not rem:return k*Q+a,k*Q+b
  if s<=self.u:
   x=y=rem<<(self.u-s)
  else:
   z=s-self.u;x=rem>>z;y=x+int((x<<z)!=rem)
  c,d=self.table[i+1]
  l=a+((c-a)*x>>self.u)
  u=b+ceildiv((d-b)*y,self.T)+self.curve
  return k*Q+l,k*Q+min(Q,u)

@dataclass
class Plan:
 p:int
 H:int
 floor:tuple
 D:tuple
 C:int
 counts:tuple
 # Endpoint record (symbol, lower numerator positive or 0 for floor-only, upper numerator, count)
 records:tuple
 segments:tuple
 row_bytes:int
 peak_q:int
 max_bound:int
 events:int
 updates:int

def compile_one(B,docs,W):
 c=choose_precision(B,W)
 if c is None:return None
 p,E,I,O,P,Flo=c;S=1<<p;d=len(B['init'])
 e=sqrt_upper(F(d)*sum(B['G'][i][i]for i in range(d)))/2
 H=chain(B,docs)
 if H*e/S>E:return None
 A=tuple(sqrt_upper(v)*e for v in B['readnorm'])
 D=tuple(r[2]for r in P)
 count=Counter();hist=Counter();N=updates=0;peak=mb=0
 # All t-dependent radii are exact host precomputed integers.
 Rad=tuple(tuple(fceil(D[a]*A[a]*t)for t in range(H+1))for a in range(len(P)))
 seg=Counter()
 for x,k in docs:
  X=tuple(quantize(r,(0,)*d,S)for r in I);t=1;length=0
  for i,a in enumerate(tuple(x)+((len(B['alphabet']),)if k else ())):
   q,D_=evalrow(P[a],X,S);assert D_==D[a] and 0<q<1<<(W-1)
   g=Rad[a][t];hi=q+g
   if not 0<hi<1<<W:return None
   lo=max(0,q-g);peak=max(peak,q);mb=max(mb,hi)
   hist[a,lo,hi]+=1;count[a]+=1;N+=1;length+=1
   if i<len(x):
    X=tuple(quantize(r,X,S)for r in O[a]);updates+=1
    if B['ops'][a][0]=='reset':seg[length]+=1;length=0;t=1
    else:t+=1
  if length:seg[length]+=1
 # S row and D exact; allocation formulas account actual ABI+rounding per row.
 rows=d+(len(O)*d)+len(P)
 code=8*len(wire(B))
 return Plan(p,H,Flo,D,code,tuple(count[a]for a in range(len(P))),
   tuple((a,l,u,n)for (a,l,u),n in sorted(hist.items())),
   tuple(sorted(seg.items())),8*rows*(d+2),peak,mb,N,updates)

def score_precision(plans,W):
 # Scores lower clipped by exact global positive floors. floor_log error <2/Q.
 # For local intermediates the factored denominator and q log are each <= W Q,
 # pQ <= W Q. Additional two units for interpolation rounding.
 gross=max(3*W+4,*(p.C+sum(n*(max(0,ceil_log2(1/f))+2)for n,f in zip(p.counts,p.floor))for p in plans))
 if gross>(1<<(W-1))-1:return None,gross
 return (((1<<(W-1))-1)//gross).bit_length()-1,gross

def score(P,T):
 Q=T.Q;r=T.r
 dlog=tuple(log2_bounds(d,r)for d in P.D)
 flog=tuple(fraction_log(f,r)[0]for f in P.floor)
 L=U=-(P.C*Q);dscale=P.p*Q
 for a,l,u,n in P.records:
  dl,du=dlog[a];lo=flog[a] if not l else max(flog[a],T.bounds(l)[0]-du-dscale)
  hi=min(0,T.bounds(u)[1]-dl-dscale)
  if lo>hi or hi>0:raise ArithmeticError('enclosure')
  L+=n*lo;U+=n*hi
 if not -T.lim<=L<=U<=0:raise ArithmeticError('score word')
 return L,U

def rank(V):
 l=max(a for a,b in V)
 return tuple(i for i,(a,b)in enumerate(V)if b>=l)

def run(B,docs,word=64,seconds=None,max_table_entries=None):
 t=perf_counter()
 P=[compile_one(b,docs,word)for b in B]
 if any(p is None for p in P):return {'status':'exact fallback needed','prepare':perf_counter()-t}
 r,G=score_precision(P,word)
 if r is None:return {'status':'exact fallback needed','prepare':perf_counter()-t}
 prepare=perf_counter()-t;trials=[]
 h=0
 while h<word-1 and (max_table_entries is None or (1<<h)+1<=max_table_entries):
  if seconds is not None and perf_counter()-t>=seconds:break
  t1=perf_counter();T=LogTable(h,r,word);t2=perf_counter()
  V=tuple(score(p,T)for p in P);t3=perf_counter();s=rank(V)
  trials.append({'h':h,'u':T.u,'table_entries':len(T.table),'table_bytes':16*len(T.table),'table_seconds':t2-t1,
   'rank_seconds':t3-t2,'survivors':s,'intervals':[(a/T.Q,b/T.Q)for a,b in V],
   'integer_intervals':V,'score_word':word})
  if len(s)==1:break
  h+=1
 out=dict(status='certified' if trials and len(trials[-1]['survivors'])==1 else 'unresolved/exact fallback',
   selected=trials[-1]['survivors'][0] if trials and len(trials[-1]['survivors'])==1 else None,
   prepare=prepare,total=perf_counter()-t,r=r,gross=G,trials=trials,
   plans=[dict(p=p.p,H=p.H,records=len(p.records),events=p.events,updates=p.updates,
    segments=p.segments,row_bytes=p.row_bytes,peak_q=p.peak_q,max_upper=p.max_bound,
    radius_bytes=8*len(p.D)*(p.H+1),endpoint_csr_bytes=32*len(p.records))for p in P])
 return out

def controls():
 from random import Random
 r=Random(97);nchecks=0
 # Arithmetic boundary cases: powers of two, adjacent endpoints, max word,
 # and random positive operands. Verify against independently exact log floor/ceil.
 for W in (8,16,64):
  rlog=max(0,((1<<(W-1))//(3*W+4)).bit_length()-1)
  for h in range(min(4,W-1)):
   T=LogTable(h,rlog,W)
   S={1,(1<<W)-1}
   for k in range(W):
    S.update(x for x in ((1<<k)-1,1<<k,(1<<k)+1)if 0<x<1<<W)
   S.update(r.randrange(1,1<<W)for _ in range(15))
   for x in S:
    l,u=T.bounds(x);a,b=log2_bounds(x,rlog)
    assert l<=a<=b<=u,(W,rlog,h,x,l,a,b,u)
    nchecks+=1
 return nchecks

# Native affine row division, exact for admitted signed numerator [-lim,lim].
def reciprocal(D,W=64):
 if not 0<D<1<<(W-1):raise ValueError('denominator word')
 return 0 if D==1 else (1<<W)//D

def nearest_mulhi(z,D,R,W=64):
 if not -(1<<(W-1))<z<1<<(W-1) or R!=reciprocal(D,W):raise ValueError('word ABI')
 n=abs(z)
 if D==1:return z
 q=(n*R)>>W;r=n-q*D
 if r>=D:q+=1;r-=D
 if not 0<=r<D:raise ArithmeticError('division correction')
 q+=int(r>D-r or (r==D-r and q%2!=0))
 return -q if z<0 else q

def reciprocal_controls():
 from integer_reflection_step import nearest_ratio
 from random import Random
 count=0
 W=8;lim=(1<<(W-1))-1
 for D in range(1,lim+1):
  R=reciprocal(D,W)
  for n in range(-lim,lim+1):
   assert nearest_mulhi(n,D,R,W)==nearest_ratio(n,D);count+=1
 rr=Random(31);W=64;lim=(1<<(W-1))-1
 Ds={1,2,3,4,5,7,8,16,20,lim,lim-1,*[rr.randrange(1,lim+1)for _ in range(300)]}
 for D in Ds:
  R=reciprocal(D,W)
  for n in {0,lim,-lim,D,-D,D//2,-(D//2),D//2+1,-(D//2+1),rr.randrange(-lim,lim+1)}:
   assert nearest_mulhi(n,D,R,W)==nearest_ratio(n,D);count+=1
 return count

def align(n,a=16):
 if n<0 or a<=0:raise ValueError('layout')
 return (n+a-1)//a*a

def packed_layout(B,plans,N,docs,table_entries,retain_base=False,capacity=None,csr_records=0):
 """Proposed serial-bank 64-bit GPU allocation ledger, no CUDA allocations.
 Inputs: actual CPs, immutable preflight plan metadata, compiled event count.
 No hidden allocator/driver/graph/communication/host fallback reserve included.
 """
 if len(B)!=len(plans) or not B or N<0 or docs<0 or table_entries<2:raise ValueError('layout')
 C=len(B);m=len(B[0]['alphabet'])
 if not 0<=m<1<<31 or any(b['alphabet']!=B[0]['alphabet']for b in B):raise ValueError('token ABI')
 tokenbytes=1 if m<256 else 2 if m<65536 else 4
 offbytes=4 if N<1<<32 and docs<1<<32 else 8
 if C>=1<<32 or N>=1<<64 or docs>=1<<64:raise ValueError('count ABI')
 # Model-specific dimensions allowed; all offsets absolute byte offsets checked.
 z={}
 def block(name,b):
  if b<0 or b>=1<<64:raise ArithmeticError('allocation')
  z[name]=b
 block('candidate_desc',64*C)
 block('raw_events',N*tokenbytes)
 block('doc_offsets',(docs+1)*offbytes)
 block('opmap',sum(align(4*m)for b in B))
 block('seeds',sum(align(8*len(b['init'])*len(set([b['init']]+[o[1]for o in b['ops']if o[0]=='reset'])))for b in B))
 block('affine_rows',sum(align(8*(len(b['init'])+3))*len(b['init'])*len(set(o for o in b['ops']if o[0]=='affine'))for b in B))
 block('readouts',sum(align(8*(len(b['init'])+4))*(m+1)for b in B))
 block('radii',sum(align(8*(m+1)*(p['H']+1))for p in plans))
 block('log_table',16*table_entries)
 # One warp/doc and candidate; per-doc exact bounded partial, then one per candidate.
 # Generic multiple blocks per long doc requires distinct declared profile here.
 block('doc_partials',24*C*docs)
 block('final_scores',24*C)
 block('survivor_flags',C)
 if retain_base:block('base_event_intervals',16*N)
 if csr_records:
  block('csr_roots',8*(C+1));block('csr_records',32*csr_records)
 pos=0;blocks={}
 for k,n in z.items():
  pos=align(pos);blocks[k]=(pos,n);pos+=n
 resident=align(pos)
 if resident>=1<<64:raise ArithmeticError('allocation exceeded64')
 if capacity is not None and resident>capacity:return dict(status='refused',required=resident,available=capacity,regions=blocks)
 return dict(status='ledger',resident=resident,regions=blocks,tokenbytes=tokenbytes,offsetbytes=offbytes)
