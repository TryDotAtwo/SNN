"""From-scratch 4-bit dyadic hard-GRU; exact integer forward and rational batch acceptance.
STE is only a proposal gradient. CPU NumPy reference, no GPU claims.
"""
import collections, decimal, hashlib, heapq, json, math, resource, struct, sys, time
import numpy as np
DOC=256
BDOC=16
CAP=9330
WBITS=4
HBITS=4
SH=HBITS-1
QH=(1<<SH)-1
SG=3
DG=1<<SG
MAX64=(1<<63)-1
COUNTS=collections.Counter()
def maxabs(x):
 if not x.size:return 0
 if x.dtype==object:return max(abs(int(y)) for y in x.flat)
 return int(np.max(np.abs(x)))
def dtype64(a):
 a=np.asarray(a)
 if a.dtype==object:
  lo=min((int(x) for x in a.flat),default=0);hi=max((int(x) for x in a.flat),default=0)
  if lo>=-MAX64 and hi<=MAX64:return a.astype(np.int64)
 return a
def round_scale(x,src,dst,lo=None,hi=None):
 # x*2^-src -> integer ticket at dst, nearest with ties away from zero.
 a=np.asarray(x);sh=dst-src
 if sh>=0:
  if sh and a.dtype!=object and maxabs(a)*(1<<sh)>MAX64:a=a.astype(object)
  o=a*(1<<sh)
 else:
  den=1<<(-sh);half=den//2
  if a.dtype!=object and (den>MAX64 or maxabs(a)+half>MAX64):a=a.astype(object)
  o=np.where(a>=0,(a+half)//den,-((-a+half)//den))
 if lo is not None:o=np.clip(o,lo,hi)
 return dtype64(o)
def sum_dyadic(terms):
 # Terms arrays + exponent; broadcast compatible.
 terms=[(np.asarray(a),int(s)) for a,s in terms if np.any(a)]
 if not terms: return np.array(0,dtype=np.int64),0
 S=max(s for a,s in terms);bound=sum(maxabs(a)*(1<<(S-s)) for a,s in terms)
 ob=bound>MAX64
 acc=0
 for a,s in terms:acc=acc+(a.astype(object) if ob else a)*(1<<(S-s))
 return dtype64(acc),S
def qarray(p,bits=WBITS):
 qmax=(1<<(bits-1))-1;m=float(np.max(np.abs(p)))
 if not math.isfinite(m):raise ValueError("nonfinite master")
 if not m:return np.zeros_like(p,dtype=np.int64),0
 s=math.floor(math.log2(qmax/m))
 while math.ldexp(m,s)>qmax:s-=1
 while math.ldexp(m,s+1)<=qmax:s+=1
 a=np.ldexp(p.astype(np.float64),s)
 q=np.sign(a)*np.floor(np.abs(a)+.5)
 return q.clip(-qmax,qmax).astype(np.int64),s
def shapes(K,h):return [(K+1,h)]*3+[(h,h)]*3+[(h,)]*3+[(h,K),(K,)]
def wiresize(n,h):
 K=n+int(n<256)
 return 4+2+n+2+3+sum(2+(math.prod(z)+1)//2 for z in shapes(K,h))
def pack(alphabet,h,q):
 out=bytearray(b'QGRD')+struct.pack('<H',len(alphabet))+bytes(alphabet)+struct.pack('<HBBB',h,WBITS,HBITS,SG+1)
 for a,s in q:
  flat=(a.reshape(-1)&15).astype(np.uint8);out+=struct.pack('<h',s)
  if len(flat)%2:flat=np.pad(flat,(0,1))
  out+=(flat[0::2]|(flat[1::2]<<4)).tobytes()
 assert len(out)==wiresize(len(alphabet),h)
 return bytes(out)
def unpack(cp):
 assert cp[:4]==b'QGRD';n=struct.unpack_from('<H',cp,4)[0];a=list(cp[6:6+n]);h,wb,hb,gb=struct.unpack_from('<HBBB',cp,6+n)
 assert (wb,hb,gb)==(WBITS,HBITS,SG+1)
 K=n+int(n<256);pos=11+n;q=[]
 for z in shapes(K,h):
  s,=struct.unpack_from('<h',cp,pos);pos+=2;N=math.prod(z);nbytes=(N+1)//2
  v=np.frombuffer(cp,dtype=np.uint8,count=nbytes,offset=pos);pos+=nbytes
  t=np.empty(2*nbytes,np.uint8);t[0::2]=v&15;t[1::2]=v>>4
  x=t[:N].astype(np.int64);x=np.where(x>=8,x-16,x).reshape(z)
  assert np.all((-7<=x)&(x<=7));q.append((x,s))
 assert pos==len(cp)
 return a,h,q
class Affine:
 def __init__(self,E,W,b):
  self.W,sw=W;self.kw=sw+SH;self.E=E;self.b=b
  bound_w=self.W.shape[0]*QH*maxabs(self.W)
  self.fp32=bound_w<=1<<24
  self.int64=bound_w<=MAX64
  self.Wf=self.W.astype(np.float32) if self.fp32 else None
  terms=[(bound_w,self.kw),(maxabs(b[0]),b[1])]
  if E is not None:terms.append((maxabs(E[0]),E[1]))
  nz=[s for v,s in terms if v]
  self.S=max(nz,default=0);bound=sum(v*(1<<(self.S-s)) for v,s in terms if v)
  self.ob=bound>MAX64
  self.mw=(1<<(self.S-self.kw)) if bound_w else 0
  def scaled(z):
   a,s=z
   if not np.any(a):return np.zeros(a.shape,dtype=object if self.ob else np.int64)
   return (a.astype(object) if self.ob else a)*(1<<(self.S-s))
  self.es=scaled(E) if E is not None else None;self.bs=scaled(b)
 def run(self,h,x=None):
  if self.fp32:
   z=(h.astype(np.float32)@self.Wf).astype(np.int64)
   COUNTS['dot_fp32_exact']+=1
  elif self.int64:
   z=h@self.W;COUNTS['dot_i64']+=1
  else:
   z=h.astype(object)@self.W.astype(object);COUNTS['dot_bigint']+=1
  if self.ob:z=z.astype(object);COUNTS['affine_bigint']+=1
  v=z*self.mw+self.bs
  return v+(self.es[x] if self.es is not None else 0)
def real(a,s):return np.ldexp(np.asarray(a,dtype=np.float32),-s)
def gate(a,s):
 # exact dyadic .5 + a/4, rounded to gate grid, clipped.
 z,S=sum_dyadic(((a,s+2),(np.ones((),dtype=np.int64),1)))
 return round_scale(z,S,SG,0,DG)
class Net:
 def __init__(self,cp):
  self.a,self.h,self.q=unpack(cp);q=self.q
  self.K=len(self.a)+int(len(self.a)<256)
  self.af=[Affine(q[j],q[3+j],q[6+j]) for j in range(3)]
  self.out=Affine(None,q[9],q[10])
  self.p=[real(a,s) for a,s in q]
 def step(self,h,x,cache):
  az=self.af[0].run(h,x);ar=self.af[1].run(h,x)
  u=gate(az,self.af[0].S);r=gate(ar,self.af[1].S)
  rh=round_scale(r*h,SG+SH,SH,-QH,QH)
  an=self.af[2].run(rh,x);n=round_scale(an,self.af[2].S,SH,-QH,QH)
  H=round_scale((DG-u)*h+u*n,SG+SH,SH,-QH,QH)
  oo=self.out.run(H);lg=round_scale(oo,self.out.S,0)
  if lg.dtype==object:raise ValueError("integer logit exceeds machine representable range")
  if not cache:return H,lg,None
  zr=real(az,self.af[0].S);rr=real(ar,self.af[1].S);nr=real(an,self.af[2].S)
  aux=(real(h,SH),real(H,SH),real(u,SG),real(r,SG),real(n,SH),real(rh,SH),
       (abs(zr)<2)*np.float32(.25),(abs(rr)<2)*np.float32(.25),(abs(nr)<QH/(1<<SH)).astype(np.float32))
  return H,lg,aux
class Score:
 def __init__(self):self.Z=collections.Counter();self.S=0;self.N=0
 def add(self,z,s):
  self.Z.update(map(int,z));self.S+=int(s);self.N+=len(z)
 def merge(self,t):self.Z.update(t.Z);self.S+=t.S;self.N+=t.N
 def bits(self):return math.fsum(n*math.log2(z) for z,n in self.Z.items())-self.S
def partition(logits,y):
 mn=logits.min(axis=1);mx=logits.max(axis=1)
 if int(mx.max())-int(mn.min())>MAX64:raise ValueError("logit span overflow")
 shift=logits-mn[:,None];r=int(shift.max());K=logits.shape[1]
 # Bound from actual integer logit span and class count. Fallback exact Python integers.
 if r+K.bit_length()<=62:
  z=np.sum(np.left_shift(np.int64(1),shift),axis=1,dtype=np.int64)
  COUNTS['partition_i64_rows']+=len(z)
 else:
  z=[sum(1<<int(a) for a in row) for row in shift]
  COUNTS['partition_bigint_rows']+=len(z)
 s=sum(int(x) for x in shift[np.arange(len(y)),y])
 return z,s
LOGCACHE={}
def ln_bound(z,prec):
 key=(z,prec)
 if key in LOGCACHE:return LOGCACHE[key]
 # Python Decimal.ln is correctly rounded in ROUND_HALF_EVEN. Enclose by one ulp.
 ctx=decimal.Context(prec=prec,rounding=decimal.ROUND_HALF_EVEN)
 ans=decimal.Decimal(int(z)).ln(context=ctx);t=ans.as_tuple();C=int(''.join(map(str,t.digits))) if t.digits else 0
 if t.sign:C=-C
 r=(C-1,C+1,t.exponent);LOGCACHE[key]=r;return r
def exact_product(vals):
 heap=[];serial=0
 for x in vals:
  heapq.heappush(heap,(x.bit_length(),serial,x));serial+=1
 while len(heap)>1:
  _,_,x=heapq.heappop(heap);_,_,y=heapq.heappop(heap);z=x*y
  heapq.heappush(heap,(z.bit_length(),serial,z));serial+=1
 return heap[0][2] if heap else 1
def cmp(a,b):
 # sign P_a-P_b. Probability product over identical observed batch.
 t=time.perf_counter();assert a.N==b.N
 E=a.S-b.S;delta=collections.Counter(b.Z);delta.subtract(a.Z);odd=collections.Counter()
 for z,d in delta.items():
  if not d:continue
  k=(z&-z).bit_length()-1;E+=k*d
  u=z>>k
  if u!=1:odd[u]+=d
 terms=[(u,d) for u,d in odd.items() if d]
 def done(v,kind):
  COUNTS['compare_'+kind]+=1;COUNTS['compare_ns']+=int((time.perf_counter()-t)*1e9)
  return v
 if not terms:return done((E>0)-(E<0),'powers2')
 lo=hi=E
 for u,d in terms:
  k=u.bit_length()-1
  lo+=d*(k if d>0 else k+1);hi+=d*(k+1 if d>0 else k)
 if lo>0 or hi<0:return done(1 if lo>0 else -1,'bitinterval')
 # Decimal interval precision from actual total variation of multiplicities and max log magnitude.
 M=abs(E)+sum(abs(d) for u,d in terms);D=len(str(max(u.bit_length() for u,d in terms)))
 prec=max(2,D+len(str(max(1,M))))
 pieces=[(d,*ln_bound(u,prec)) for u,d in terms]
 if E:pieces.append((E,*ln_bound(2,prec)))
 ex=min(e for d,l,r,e in pieces);low=high=0
 for d,l,r,e in pieces:
  m=10**(e-ex)
  low+=d*(l if d>0 else r)*m;high+=d*(r if d>0 else l)*m
 if low>0 or high<0:return done(1 if low>0 else -1,'decimalinterval')
 # Exact integer fallback, balanced products after cancelling powers2 and identical factors.
 n=exact_product([pow(u,d) for u,d in terms if d>0]);v=exact_product([pow(u,-d) for u,d in terms if d<0])
 COUNTS['compare_bigint_max_bits']=max(COUNTS['compare_bigint_max_bits'],n.bit_length(),v.bit_length())
 L=n.bit_length()+max(E,0);R=v.bit_length()+max(-E,0)
 if L!=R:return done(1 if L>R else -1,'bigint')
 if E>=0:n<<=E
 else:v<<=-E
 return done((n>v)-(n<v),'bigint')
def ids(raw,a):
 n=len(a);K=n+int(n<256);m=np.zeros(256,dtype=np.int32)+n;m[np.asarray(a)]=np.arange(n)
 y=m[np.frombuffer(raw,dtype=np.uint8)].reshape(-1,DOC).T
 x=np.empty_like(y);x[0]=K;x[1:]=y[:-1]
 return x,y
def batch(net,x,y,grad=False):
 h=np.zeros((x.shape[1],net.h),np.int64);sc=Score();cache=[];idx=np.arange(x.shape[1])
 for xt,yt in zip(x,y):
  H,lg,aux=net.step(h,xt,grad);Z,S=partition(lg,yt);sc.add(Z,S)
  if grad:
   logits=(lg-lg.max(axis=1,keepdims=True)).astype(np.float32)
   dy=np.exp2(logits);dy/=dy.sum(axis=1,keepdims=True);dy[idx,yt]-=1
   cache.append((xt,aux,dy))
  h=H
 if not grad:return sc,None
 p=net.p;Wz,Wr,Wn=p[3:6];O=p[-2];g=[np.zeros_like(a) for a in p];dhnext=np.zeros((x.shape[1],net.h),np.float32)
 for xt,aux,dy in reversed(cache):
  hp,H,u,r,n,rh,mz,mr,mn=aux
  dh=dy@O.T+dhnext;g[-2]+=H.T@dy;g[-1]+=dy.sum(0)
  du=dh*(n-hp);dn=dh*u;dhprev=dh*(1-u)
  dn0=dn*mn;drh=dn0@Wn.T;dr=drh*hp;dhprev+=drh*r
  dz0=du*mz;dr0=dr*mr
  g[3]+=hp.T@dz0;g[4]+=hp.T@dr0;g[5]+=rh.T@dn0
  g[6]+=dz0.sum(0);g[7]+=dr0.sum(0);g[8]+=dn0.sum(0)
  np.add.at(g[0],xt,dz0);np.add.at(g[1],xt,dr0);np.add.at(g[2],xt,dn0)
  dhnext=dhprev+dz0@Wz.T+dr0@Wr.T
 return sc,g
def fullscore(net,x,y):
 # Exact forward semantics over all independent docs; vectorized as many at once as fit.
 # Actual states/output buffers under shared 512MiB working cap (no gradient cache).
 cells=net.h*30+net.K*5
 B=max(1,min(x.shape[1],(1<<29)//(8*cells)))
 out=Score()
 for j in range(0,x.shape[1],B):
  s,_=batch(net,x[:,j:j+B],y[:,j:j+B]);out.merge(s)
 return out
def init(K,h):
 rng=np.random.default_rng(0)
 return [(rng.normal(size=s)*math.sqrt(2/sum(s))).astype(np.float32) if len(s)==2 else np.zeros(s,np.float32) for s in shapes(K,h)]
def quant(p,a,h):return pack(a,h,[qarray(w) for w in p])
def train(raw,mode,seconds,output):
 start=time.perf_counter();sec=lambda:time.perf_counter()-start
 a=sorted(set(raw));K=len(a)+int(len(a)<256);h=1
 while wiresize(len(a),h+1)<=CAP:h+=1
 if wiresize(len(a),h)>CAP:raise ValueError("cap")
 p=init(K,h);m=[np.zeros_like(z) for z in p];v=[np.zeros_like(z) for z in p]
 x,y=ids(raw,a);cp=quant(p,a,h);net=Net(cp);rng=np.random.default_rng(0)
 history=[];updates=epochs=0;accepted=rejected=neutral=noop=checks=backtracks=0;invalid=0
 initial=fullscore(net,x,y);best=initial;bestcp=cp;last=cp;grad_bytes=0;replay_bytes=0
 def freeze(kind):
  nonlocal best,bestcp,last
  s=fullscore(net,x,y);last=cp
  if cmp(s,best)>0:best=s;bestcp=cp
  row=dict(kind=kind,epochs=epochs,updates=updates,loss_bits=s.bits(),best_bits=best.bits(),sec=sec(),
    accepted=accepted,rejected=rejected,neutral=neutral,latent_noop=noop,checks=checks)
  history.append(row);print(json.dumps(row),flush=True)
 print(json.dumps(dict(kind='initial',mode=mode,hidden=h,params=sum(z.size for z in p),wire=len(cp),loss_bits=initial.bits(),sec=sec())),flush=True)
 while sec()<seconds:
  order=rng.permutation(x.shape[1]);complete=True
  for j in range(0,len(order),BDOC):
   if sec()>=seconds:complete=False;break
   ii=order[j:j+BDOC];xx=x[:,ii];yy=y[:,ii];old,g=batch(net,xx,yy,True)
   updates+=1;grad_bytes+=yy.size
   delta=[]
   for k in range(len(p)):
    z=g[k]/yy.size;m[k]=0.9*m[k]+0.1*z;v[k]=0.999*v[k]+0.001*z*z
    mh=m[k]/(1-0.9**updates);vh=v[k]/(1-0.999**updates)
    delta.append((0.001*mh/(np.sqrt(vh)+1e-8)).astype(np.float32))
   alpha=1.0
   while True:
    q=[(u-np.float32(alpha)*d).astype(np.float32) for u,d in zip(p,delta)]
    if all(np.array_equal(u,z) for u,z in zip(p,q)):noop+=1;break
    try:c2=quant(q,a,h)
    except ValueError:invalid+=1;break
    if c2==cp:p=q;noop+=1;break
    if mode=='ste':
     p=q;cp=c2;net=Net(cp);accepted+=1;break
    # Atomic exact whole-batch replay; stop before a new probe if wall exhausted.
    if sec()>=seconds:break
    n2=Net(c2)
    try:s2,_=batch(n2,xx,yy)
    except ValueError:invalid+=1;break
    checks+=1;replay_bytes+=yy.size
    c=cmp(s2,old)
    if c>=0:
     p=q;cp=c2;net=n2;accepted+=1;neutral+=int(c==0);break
    rejected+=1;alpha*=.5;backtracks+=1
  epochs+=int(complete)
  if complete:freeze('epoch')
  else:break
 if cp!=last:freeze('terminal')
 # score exactly chosen checkpoint and report quantized tensor scales
 with open(output,'wb') as f:f.write(bestcp)
 aa,hh,q=unpack(bestcp)
 print(json.dumps(dict(type='FIT',mode=mode,alphabet=aa,hidden=hh,parameters=sum(z.size for z in p),wire=len(bestcp),
  train_bits=best.bits(),train_bpb=best.bits()/len(raw),epochs=epochs,updates=updates,accepted=accepted,rejected=rejected,neutral=neutral,
  latent_noop=noop,checks=checks,backtracks=backtracks,invalid=invalid,gradient_bytes=grad_bytes,candidate_replay_bytes=replay_bytes,
  actual_wall_sec=sec(),peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,master_Adam_bytes=sum(z.nbytes for z in p+m+v),
  exact_counter=dict(COUNTS),log_cache_entries=len(LOGCACHE),sha256=hashlib.sha256(bestcp).hexdigest(),scales=[s for z,s in q],history=history)),flush=True)
def selfcheck():
 from fractions import Fraction
 rng=np.random.default_rng(123);n=0
 for _ in range(256):
  K=int(rng.integers(2,9));T=int(rng.integers(1,15));y=rng.integers(K,size=T)
  aa=rng.integers(-8,8,size=(T,K),dtype=np.int64);bb=rng.integers(-8,8,size=(T,K),dtype=np.int64)
  a=Score();b=Score();a.add(*partition(aa,y));b.add(*partition(bb,y))
  def P(logits):
   v=Fraction(1)
   for l,j in zip(logits,y):
    mn=int(min(l));w=[1<<(int(x)-mn) for x in l];v*=Fraction(w[j],sum(w))
   return v
  x=P(aa);z=P(bb);assert cmp(a,b)==((x>z)-(x<z));assert cmp(a,a)==0
  # Uniform shift of all logits preserves exactly the score.
  c=Score();c.add(*partition(aa+int(rng.integers(-9,10)),y));assert cmp(a,c)==0;n+=3
 # Affine/rounding equivalence controls, including signed ties.
 for ss in range(-6,8):
  v=np.arange(-20,21,dtype=np.int64);r=round_scale(v,ss,0)
  for x,z in zip(v,r):
   f=Fraction(int(x),1)*Fraction(2)**(-ss)
   a=abs(f);q=(a.numerator*2+a.denominator)//(2*a.denominator);q=q if f>=0 else -q
   assert int(z)==q
 # Actual exact-FP32 dot path vs scalar integer matrix multiplication.
 a=rng.integers(-7,8,size=(16,47),dtype=np.int64);b=rng.integers(-7,8,size=(47,65),dtype=np.int64)
 assert np.array_equal((a.astype(np.float32)@b.astype(np.float32)).astype(np.int64),a@b)
 # Quantized CP + positive probability law smoke.
 p=init(4,3);cp=quant(p,[1,2,3],3);net=Net(cp);x=np.array([[4,4],[1,2],[3,1]]);y=np.array([[1,2],[3,1],[2,0]])
 a,g=batch(net,x,y,True);assert a.N==6 and all(np.isfinite(z).all() for z in g)
 print(json.dumps(dict(selfcheck_ratio=n,round_cells=14*41,dot_cells=16*65,surrogate_finite=True,score=a.bits(),counters=dict(COUNTS))))
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='check':selfcheck()
 elif mode in ('ste','exact'):train(open(sys.argv[2],'rb').read(),mode,float(sys.argv[3]),sys.argv[4])
 elif mode=='eval':
  st=time.perf_counter();raw=open(sys.argv[2],'rb').read();cp=open(sys.argv[3],'rb').read();net=Net(cp);x,y=ids(raw,net.a)
  s=fullscore(net,x,y);oov=int((y==len(net.a)).sum()) if len(net.a)<256 else 0
  bits=s.bits()+(oov*math.log2(256-len(net.a)) if oov else 0)
  print(json.dumps(dict(type='EVAL',size=len(raw),wire=len(cp),bpb=bits/len(raw),nll_bits=bits,oov=oov,
   exact_counter=dict(COUNTS),sec=time.perf_counter()-st,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
   sha256=hashlib.sha256(cp).hexdigest())))

