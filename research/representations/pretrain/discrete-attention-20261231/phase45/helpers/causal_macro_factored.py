"""Exact factored same frozen CMG1 candidate verification, no structure or
ticket selection. Leading unused random fields separated by convolution;
array kernel directed over remaining repeated bindings, positive scaled F.
"""
from causal_macro_natural import *
from math import frexp,ldexp,nextafter,inf,isfinite
from collections import Counter
from collections import deque
from time import perf_counter
import resource

def strip_free(o):
 used=Counter()
 for x in o:
  if x[0]=="ref":used[x[1]]+=1
  else:used.update(x[2])
 k=0
 while k<len(o)and o[k][0]=="ref"and o[k][1]==k and used[k]==1:k+=1
 tail=[]
 for x in o[k:]:
  if x[0]=="ref":tail.append(("ref",x[1]-k))
  else:tail.append(("op",x[1],tuple(y-k for y in x[2])))
 if not tail or min(variable_count(tail),len(tail))<=0:raise ValueError("reused tail required")
 return k,tuple(tail)

def bracket(x):
 q=float(x)
 if not isfinite(q)or q<=0:raise OverflowError("non-normal coefficient")
 v=F.from_float(q)
 return (nextafter(q,0)if v>x else q,nextafter(q,inf)if v<x else q)

def directed_vector(op,a,b,up):
 x=op(a,b)
 if not np.all(np.isfinite(x)):raise OverflowError("native coefficient overflow; exact scalar fallback or resource refusal")
 return np.nextafter(x,np.inf if up else 0.)

def invspans(P,M):
 n=len(P);v=np.array([bracket(F(d,n))for n,d in P],dtype=np.float64)
 L=[np.ones(n+1),v[:,0]];H=[np.ones(n+1),v[:,1]]
 for l in range(2,M+1):
  L.append(directed_vector(np.multiply,L[-1][:-1],v[l-1:,0],False))
  H.append(directed_vector(np.multiply,H[-1][:-1],v[l-1:,1],True))
 return L,H

def kernel(raw,P,tail,M,idx,*,time_cap=60):
 """All complete plus strict-terminal length paths of tail, independent
 of leading free launch lengths. Dense duration indexing compiled only
 after exact max output and byte cost known; overflow explicit."""
 n=len(raw);K=variable_count(tail);dmax=len(tail)*M;st=perf_counter();L,H=invspans(P,min(M,n));a,b=bracket(F(1,M**K))
 lo=np.zeros((n,dmax+1),dtype=np.float64);hi=np.zeros_like(lo);log=Counter()
 for q in product(range(1,M+1),repeat=K):
  if perf_counter()-st>=time_cap:raise TimeoutError("tail kernel cap")
  total,det=layout(tail,q);s=starts(idx,total,det);log["tail_length_tuples"]+=1;log["complete_tail_events"]+=len(s)
  if len(s):
   u=np.full(len(s),a);v=np.full(len(s),b)
   for x,d,l,r in det:
    u=directed_vector(np.multiply,u,L[l][s+d],False);v=directed_vector(np.multiply,v,H[l][s+d],True)
   lo[s,total]=directed_vector(np.add,lo[s,total],u,False);hi[s,total]=directed_vector(np.add,hi[s,total],v,True)
  for p in range(max(0,n-total+1),n):
   S=partial(raw,p,total,det)
   if S is None:continue
   x=a;y=b
   for i,j in S:x=nextafter(x*L[j-i][i],0.);y=nextafter(y*H[j-i][i],inf)
   d=n-p;lo[p,d]=nextafter(lo[p,d]+x,0.);hi[p,d]=nextafter(hi[p,d]+y,inf);log["censored_tail_events"]+=1
 if not np.all(np.isfinite(hi)):raise OverflowError("kernel coefficient")
 log.update(kernel_seconds=perf_counter()-st,kernel_bytes=lo.nbytes+hi.nbytes,span_bytes=sum(x.nbytes for x in L+H),nonzero=int(np.count_nonzero(hi)),max_coefficient=display_float(float(np.max(hi))))
 return lo,hi,dict(log)
def display_float(x):return log2(x)if x else float("-inf")

Z=(0.,0);ONE=(.5,1)
def norm(m,e,up):
 if not m:return Z
 if not isfinite(m):raise OverflowError("scaled mantissa")
 a,b=frexp(m);return a,b+e
def add(x,y,up):
 a,e=x;b,f=y
 if not a:return y
 if not b:return x
 if e<f:a,b=b,a;e,f=f,e
 d=f-e
 if d < -60:return norm(nextafter(a,inf),e,up)if up else(a,e)
 z=nextafter(a+ldexp(b,d),inf if up else 0.)
 return norm(z,e,up)
def mul(x,k,up):
 if not x[0]or not k:return Z
 if not isfinite(k)or k<0:raise OverflowError("coefficient")
 a,b=frexp(k);return norm(nextafter(x[0]*a,inf if up else 0.),x[1]+b,up)

class SWAG:
 """Exact-order associative positive enclosure queue. Endpoint addition is
 not strictly associative numerically, but every grouping encloses the
 mathematical sum. No subtraction/cancellation."""
 def __init__(self,up):self.a=[];self.b=[];self.up=up;self.n=0
 def push(self,x):
  z=add(self.a[-1][1],x,self.up)if self.a else x;self.a.append((x,z));self.n+=1
 def pop(self):
  if not self.b:
   while self.a:
    x,_=self.a.pop();z=add(x,self.b[-1][1],self.up)if self.b else x;self.b.append((x,z))
  self.b.pop();self.n-=1
 def total(self):return add(self.a[-1][1]if self.a else Z,self.b[-1][1]if self.b else Z,self.up)

def score(K,eligible,M,q,g,up,*,time_cap=60):
 n=len(eligible);st=perf_counter();F0=[Z]*(n+1);F0[0]=ONE;queues=[SWAG(up)for _ in range(q)];c=bracket(F(1,M))[int(up)]
 log=Counter()
 for t in range(n):
  if t%4096==0 and perf_counter()-st>=time_cap:raise TimeoutError("scaled forward cap")
  # Stage h consumes one independent free random variable before tail.
  # Targets t receive arrivals from launches at strictly earlier positions.
  f=F0[t];v=mul(f,g/256,up)if eligible[t]else Z
  base=mul(f,(256-g)/256,up)if eligible[t]else f
  F0[t+1]=add(F0[t+1],base,up)
  for Q in queues:
   w=mul(Q.total(),c,up)
   if Q.n>=M:Q.pop()
   Q.push(v)
   # Lengths reaching or exceeding raw end leave remaining nonempty tail
   # unobserved. All such uniform choices integrated once; no F[N] launch.
   if n-t<=M:F0[n]=add(F0[n],mul(v,bracket(F(M-(n-t)+1,M))[int(up)],up),up)
   v=w
  if v[0]:
   row=K[t]
   for d in np.flatnonzero(row):
    j=t+int(d)
    if not t<j<=n:raise AssertionError("kernel advancing")
    F0[j]=add(F0[j],mul(v,float(row[d]),up),up);log["kernel_transitions"]+=1
 log["seconds"]=perf_counter()-st
 return F0[n],dict(log)

def dyad(x):
 # Binary64 mantissa exactly rational, exponent separate.
 if not x[0]:return Dyadic(0,0)
 a,b=x[0].as_integer_ratio();return Dyadic(a,x[1]-(b.bit_length()-1))
def run_frozen(path,cp_path,wires):
 st=perf_counter();raw=Path(path).read_bytes();cp=Path(cp_path).read_bytes();D,slots=ppmcp(cp)
 if len(raw)!=262144 or D!=4:raise ValueError("authorized old FIT")
 P,dsp,Plog=ppm_scalar(raw,D,slots);idx=Index(raw);out=[];kernels={};Klog=[]
 for w in map(bytes,wires):
  o,M,suf,g=unpack(w);key=(o,M)
  if key not in kernels:
   q,tail=strip_free(o);lo,hi,log=kernel(raw,P,tail,M,idx);kernels[key]=(q,tail,lo,hi);Klog.append(dict(log,removed_free_prefix=q,tail=repr(tail)))
  q,tail,lo,hi=kernels[key]
  E=np.zeros(len(raw),dtype=np.bool_);E[eligible(raw,suf)]=True;threshold=Dyadic(1,8*len(w))
  a,al=score(lo,E,M,q,g,False);b,bl=score(hi,E,M,q,g,True);a=dyad(a);b=dyad(b)
  if a>b:raise AssertionError("outward")
  out.append(dict(suffix_hex=suf.hex(),gate=g,M=M,wire_hex=w.hex(),wire_bytes=len(w),full_wire_bytes=len(cp)+len(w),lower=[str(a.m),a.e],upper=[str(b.m),b.e],raw_bits_display=[display(a),display(b)],paid_bits_display=[display(a)-8*len(w),display(b)-8*len(w)],status="paid_positive"if a>threshold else"paid_rejected"if b<=threshold else"unresolved",lower_work=al,upper_work=bl))
 return dict(scope="only caller-supplied frozen wires, no support scan or retune",base_bits=float(dsp.sum()),base_records=Plog,kernels=Klog,arms=out,total_seconds=perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
