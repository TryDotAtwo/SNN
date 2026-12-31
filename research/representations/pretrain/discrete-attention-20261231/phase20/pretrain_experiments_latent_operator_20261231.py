"""SLM1: from-scratch discrete latent stochastic operator LM, certified real marginal acceptance."""
import collections,ctypes,decimal,functools,hashlib,json,math,resource,struct,sys,time
from pathlib import Path
import numpy as np
import qrnn as Q
DOC=256;CAP=9330;QMAX=15;CB=(1<<62);C=collections.Counter()
# Fixed log interval precision derived from integer count headroom and maximum model row length.
PDEC=len(str(CB))+len(str(31))+3;LOGPREC=PDEC+len(str(31))+2
def floor10(a,e,p):
 k=e+p;return a*10**k if k>=0 else a//10**(-k)
def ceil10(a,e,p):return -floor10(-a,e,p)
@functools.lru_cache(maxsize=None)
def log_fixed(z):
 if z==1:return (0,0)
 l,u,e=Q.ln_bound(z,LOGPREC);return floor10(l,e,PDEC),ceil10(u,e,PDEC)
def coarse_log(z,b):
 sh=max(0,z.bit_length()-1-b);q=z>>sh;u=q+int(z!=(q<<sh));l2,h2=log_fixed(2)
 return sh*l2+log_fixed(q)[0],sh*h2+log_fixed(u)[1]
def rowcmp(A,S,B,T,N):
 # Sign (A-B) ln2 - N ln(S/T), exact; N positive integer.
 x=(S&-S).bit_length()-1;y=(T&-T).bit_length()-1;d=A-B
 if S>>x==T>>y:
  v=d-N*(x-y);C['row_cmp_power']+=1;return (v>0)-(v<0)
 coeff=collections.Counter({2:d});coeff[T]+=N;coeff[S]-=N
 prec=max(2,len(str(N))+len(str(max(S,T).bit_length()))+3)
 while True:
  terms=[]
  for q,c in coeff.items():
   if c and q!=1:terms.append((c,*Q.ln_bound(q,prec)))
  e=min(t[3] for t in terms);lo=hi=0
  for c,l,u,r in terms:
   f=10**(r-e);lo+=c*(l if c>0 else u)*f;hi+=c*(u if c>0 else l)*f
  if lo>0 or hi<0:C['row_cmp_interval']+=1;return 1 if lo>0 else -1
  # Non-equality established by unequal odd parts of S,T, so refinement terminates.
  prec*=2;C['row_cmp_refine']+=1
def rowfit(n,old):
 n=list(map(int,n));N=sum(n)
 if not N:return np.asarray(old,np.uint8).copy()
 q=[QMAX if v>0 else 0 for v in n];A=sum(v*x for v,x in zip(n,q));S=sum(1<<x for x in q)
 events=sorted((v<<(QMAX-j),i,j) for i,v in enumerate(n) if v>0 for j in range(QMAX))
 candidates=[(A,S,0)];k=0
 while k<len(events):
  z=events[k][0]
  while k<len(events) and events[k][0]==z:
   _,i,j=events[k];A-=n[i];S-=1<<j;k+=1
  candidates.append((A,S,k))
 # Coarse rigorous log intervals; mantissa bits from actual candidate count.
 b=(len(candidates)-1).bit_length();l2,h2=log_fixed(2);bound=[]
 for A,S,k in candidates:
  l,h=coarse_log(S,b);bound.append((A*l2-N*h,A*h2-N*l,A,S,k))
 best_lower=max(v[0] for v in bound);sur=[v for v in bound if v[1]>=best_lower]
 best=sur[0]
 for v in sur[1:]:
  if rowcmp(v[2],v[3],best[2],best[3],N)>0:best=v
 A,S,k=best[2:];o=list(map(int,old));A0=sum(v*x for v,x in zip(n,o));S0=sum(1<<x for x in o)
 sg=rowcmp(A,S,A0,S0,N);assert sg>=0,(n,old,A,S,A0,S0)
 C['row_candidates']+=len(candidates);C['row_interval_excluded']+=len(candidates)-len(sur);C['rows']+=1
 if not sg:C['rows_tie_keep']+=1;return np.asarray(old,np.uint8).copy()
 for _,i,j in events[:k]:q[i]-=1
 z=min(q);C['rows_changed']+=1
 return np.array([v-z for v in q],np.uint8)
def tickets(c):
 c=np.asarray(c,np.float64);assert np.isfinite(c).all() and np.all(c>=0)
 total=float(c.sum())
 if not total:return np.zeros(len(c),np.int64)
 p=math.floor(math.log2(CB/total));a=np.rint(np.ldexp(c,p)).astype(np.int64)
 while int(sum(map(int,a)))>CB+len(c):p-=1;a=np.rint(np.ldexp(c,p)).astype(np.int64)
 assert np.all(a>=0);C['ticket_scale_min']=min(C.get('ticket_scale_min',p),p);C['ticket_scale_max']=max(C.get('ticket_scale_max',p),p)
 return a
def shapes(K,S,C):return [(S,K),(K,C),(C,S,S),(S,)]
def wire_size(n,S,C):
 K=n+int(n<256);return 4+2+n+4+sum((math.prod(z)+1)//2 for z in shapes(K,S,C))
def pack(a,S,C,qs):
 out=bytearray(b'SLM1')+struct.pack('<H',len(a))+bytes(a)+struct.pack('<HH',S,C)
 for q in qs:
  z=q.reshape(-1).astype(np.uint8);assert np.all(z<=15)
  if len(z)%2:z=np.pad(z,(0,1))
  out+=(z[::2]|(z[1::2]<<4)).tobytes()
 assert len(out)==wire_size(len(a),S,C);return bytes(out)
def unpack(cp):
 assert cp[:4]==b'SLM1';n=struct.unpack_from('<H',cp,4)[0];a=list(cp[6:6+n]);S,C=struct.unpack_from('<HH',cp,6+n);K=n+int(n<256);pos=10+n;q=[]
 for sh in shapes(K,S,C):
  N=math.prod(sh);z=np.frombuffer(cp,np.uint8,count=(N+1)//2,offset=pos);pos+=len(z)
  t=np.empty(2*len(z),np.uint8);t[::2]=z&15;t[1::2]=z>>4;q.append(t[:N].reshape(sh))
 assert pos==len(cp);return a,S,C,q
def ids(raw,a):
 n=len(a);m=np.zeros(256,np.int32)+n;m[np.asarray(a)]=np.arange(n)
 return m[np.frombuffer(raw,np.uint8)].reshape(-1,DOC)
def norm(q):
 a=np.exp2(q.astype(np.float64));return a/a.sum(axis=-1,keepdims=True)
def model(cp):
 a,S,C,q=unpack(cp);E,G,T,pi=map(norm,q);A=(G@T.reshape(C,S*S)).reshape(len(G),S,S)
 return a,S,C,q,E,G,T,pi,A
def context_cluster(Y,K,S):
 X=np.empty_like(Y);X[:,0]=K;X[:,1:]=Y[:,:-1]
 mat=np.bincount((X*(K)+Y).reshape(-1),minlength=(K+1)*K).reshape(K+1,K)
 groups=[([i],mat[i].copy()) for i in range(K+1)]
 def h(v):
  n=int(v.sum());return n*math.log2(n)-math.fsum(int(x)*math.log2(int(x)) for x in v if x) if n else 0.
 # Deterministic raw empirical conditional-entropy agglomeration, no heldout.
 while len(groups)>S:
  loss=[h(g[1]) for g in groups];best=None
  for i in range(len(groups)):
   for j in range(i):
    g=h(groups[i][1]+groups[j][1])-loss[i]-loss[j]
    key=(g,j,i)
    if best is None or key<best:best=key
  _,j,i=best;g1,v1=groups[j];g2,v2=groups[i];groups[j]=(g1+g2,v1+v2);groups.pop(i)
 lab=np.empty(K+1,np.int32);E=np.zeros((S,K),np.int64)
 for i,(members,counts) in enumerate(groups):
  lab[members]=i;E[i]=counts
 return X,mat,lab,E
def initialize(raw):
 a=sorted(set(raw));K=len(a)+int(len(a)<256);S=1
 while wire_size(len(a),S+1,S+1)<=CAP:S+=1
 Cc=S;Y=ids(raw,a);X,mat,lab,E=context_cluster(Y,K,S)
 # Integer twice-counts+1 implements KT half-count initialization smoothing.
 qE=np.array([rowfit(2*v+1,np.zeros(K,np.uint8)) for v in E],np.uint8)
 gcounts=np.zeros((K,Cc),np.int64);freq=np.bincount(Y.reshape(-1),minlength=K)
 for x in range(K):gcounts[x,lab[x]]=freq[x]
 qG=np.array([rowfit(2*v+1,np.zeros(Cc,np.uint8)) for v in gcounts],np.uint8)
 tcounts=np.zeros((Cc,S,S),np.int64)
 prev=lab[X];dest=lab[Y]
 # counts for each source-cluster and emitted-byte operator, destination initially the operator's cluster.
 pair=np.bincount((prev*Cc+dest).reshape(-1),minlength=S*Cc).reshape(S,Cc)
 for o in range(Cc):
  for s in range(S):tcounts[o,s,o]=pair[s,o]
 qT=np.empty((Cc,S,S),np.uint8)
 for o in range(Cc):
  for s in range(S):qT[o,s]=rowfit(2*tcounts[o,s]+1,np.zeros(S,np.uint8))
 pc=np.zeros(S,np.int64);pc[lab[K]]=len(Y);qp=rowfit(2*pc+1,np.zeros(S,np.uint8))
 return pack(a,S,Cc,[qE,qG,qT,qp]),Y,lab.tolist()
def fb(cp,Y):
 a,S,Cc,qs,E,G,T,pi,A=model(cp);x=Y.T;Tlen,B=x.shape
 f=np.empty((Tlen,B,S),np.float64);scale=np.empty((Tlen,B),np.float64);v=np.broadcast_to(pi,(B,S)).copy()
 for i,xx in enumerate(x):
  f[i]=v;e=E[:,xx].T;v=np.einsum('bi,bij->bj',v*e,A[xx],optimize=False);z=v.sum(1)
  assert np.all(z>0) and np.isfinite(z).all();scale[i]=z;v/=z[:,None]
 U=np.empty_like(f);V=np.empty_like(f);b=np.ones((B,S),np.float64)
 for i in range(Tlen-1,-1,-1):
  xx=x[i];e=E[:,xx].T;U[i]=f[i]*e/scale[i,:,None];V[i]=b
  b=e*np.einsum('bij,bj->bi',A[xx],b,optimize=False)/scale[i,:,None]
 pi_count=(pi[None,:]*b).sum(0)
 K=len(G);flat=x.reshape(-1);u=U.reshape(-1,S);v=V.reshape(-1,S)
 order=np.argsort(flat,kind='stable');ends=np.r_[0,np.cumsum(np.bincount(flat,minlength=K))]
 cx=np.zeros((K,S,S),np.float64)
 for k in range(K):
  ii=order[ends[k]:ends[k+1]]
  if len(ii):cx[k]=u[ii].T@v[ii]
 ec=(cx*A).sum(axis=2).T
 gc=G*(cx.reshape(K,-1)@T.reshape(Cc,-1).T)
 tc=T*(G.T@cx.reshape(K,-1)).reshape(Cc,S,S)
 n=Y.size;err=[abs(float(z.sum())-n) for z in (ec,gc,tc)]+[abs(float(pi_count.sum())-len(Y))]
 assert all(np.isfinite(z).all() and np.all(z>=0) for z in (ec,gc,tc,pi_count))
 return [ec,gc,tc,pi_count],err,float(-np.log2(scale).sum(dtype=np.float64))
def mstep(cp,counts,deadline):
 a,S,Cc,q=unpack(cp);out=[]
 for old,c in zip(q,counts):
  sh=old.shape;K=sh[-1];v=np.empty_like(old.reshape(-1,K))
  for i,(x,z) in enumerate(zip(old.reshape(-1,K),c.reshape(-1,K))):
   if time.perf_counter()>=deadline:return None
   v[i]=rowfit(tickets(z),x)
  out.append(v.reshape(sh))
 return pack(a,S,Cc,out)
def loadlib(path):
 l=ctypes.CDLL(path);P=ctypes.c_void_p
 l.score_model.argtypes=[P,P,P,P,P,ctypes.c_int64,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,P,P];l.score_model.restype=ctypes.c_int
 return l
def ptr(x):return x.ctypes.data_as(ctypes.c_void_p)
def score(cp,Y,lib):
 a,S,Cc,q=unpack(cp);K=len(a)+int(len(a)<256);Y=np.ascontiguousarray(Y,np.uint16);z=np.empty(len(Y),np.uint64);e=np.empty(len(Y),np.int64)
 q=[np.ascontiguousarray(v,np.uint8) for v in q];r=lib.score_model(*[ptr(v) for v in q],ptr(Y),Y.size,Y.shape[1],K,S,Cc,ptr(z),ptr(e))
 if r:raise ValueError("certificate domain refusal "+str(r))
 sc=Q.Score();sc.N=len(Y);sc.S=sum(map(int,e))
 for v in z:sc.Z[int(v)]-=1
 M=Y.size*(Cc+S+6)+len(Y)*(S+1);assert 2*M<(1<<53)
 return sc,M
def certify(new,old):
 a,M=new;b,L=old;ds=[(1<<53)-M,(1<<53)-L]
 low=Q.Score();low.N=a.N;low.S=a.S-106;low.Z=collections.Counter(a.Z)
 for d in ds:low.Z[d]-=1
 if Q.cmp(low,b)>0:return 1
 hi=Q.Score();hi.N=a.N;hi.S=a.S+106;hi.Z=collections.Counter(a.Z)
 for d in ds:hi.Z[d]+=1
 if Q.cmp(hi,b)<0:return -1
 return 0
def train(raw,seconds,output,initout,lib):
 start=time.perf_counter();sec=lambda:time.perf_counter()-start;deadline=start+seconds
 cp,Y,lab=initialize(raw);a,S,Cc,q=unpack(cp);Path(initout).write_bytes(cp);t=sec();cur=score(cp,Y,lib);initial=cur[0].bits();history=[];accepted=attempted=0;stop='wall'
 print(json.dumps(dict(kind='initial',hidden=S,operators=Cc,parameters=sum(z.size for z in q),wire=len(cp),bits=initial,init_sec=t,wall=sec(),sha256=hashlib.sha256(cp).hexdigest(),cluster_labels=lab)),flush=True)
 while sec()<seconds:
  t=sec();cnt,err,lp=fb(cp,Y);t1=sec();candidate=mstep(cp,cnt,deadline);t2=sec()
  if candidate is None:stop='incomplete_mstep';break
  attempted+=1
  if candidate==cp:stop='identical_cp';break
  s=score(candidate,Y,lib);sg=certify(s,cur);t3=sec()
  row=dict(iteration=attempted,before=cur[0].bits(),candidate=s[0].bits(),exact_sign=sg,fb_sec=t1-t,mstep_sec=t2-t1,cert_sec=t3-t2,
   fb_count_errors=err,fb_display_bits=lp,wall=t3,candidate_sha256=hashlib.sha256(candidate).hexdigest())
  if sg>0:cp=candidate;cur=s;accepted+=1
  else:stop='rejected' if sg<0 else 'unresolved'
  row['accepted']=sg>0;row['after']=cur[0].bits();history.append(row);print(json.dumps(row),flush=True)
  if sg<=0:break
 # Final actual independently scored CP; identical model law, exact wire validation.
 final=score(cp,Y,lib);assert final[0].Z==cur[0].Z and final[0].S==cur[0].S
 Path(output).write_bytes(cp);v=final[0].bits()
 print(json.dumps(dict(type='FIT',wire=len(cp),hidden=S,operators=Cc,parameters=sum(z.size for z in q),train_bits=v,train_bpb=v/len(raw),initial_bits=initial,
  accepted=accepted,attempted=attempted,stop=stop,roundoff_M=final[1],total_loss_error_bits_bound=4*final[1]/(1<<53),
  actual_wall=sec(),peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,row_solver=dict(C),compare_counters=dict(Q.COUNTS),
  fixed_log_cache=log_fixed.cache_info().currsize,ln_cache=len(Q.LOGCACHE),sha256=hashlib.sha256(cp).hexdigest(),history=history)),flush=True)
def exact_rows(q):
 from fractions import Fraction as F
 K=q.shape[-1];r=[]
 for row in q.reshape(-1,K):
  w=[1<<int(v) for v in row];d=sum(w);r.append([F(x,d) for x in w])
 return r
class ExactDecoder:
 def __init__(self,cp):
  from fractions import Fraction as F
  a,S,C,q=unpack(cp);self.a=a;self.S=S;E,G,T,pi=map(exact_rows,q);self.E=E;self.pi=pi[0];self.K=len(G)
  self.A=[[[sum((G[x][o]*T[o*S+i][j] for o in range(C)),F(0)) for j in range(S)] for i in range(S)] for x in range(self.K)]
  self.f=list(self.pi);self.N=0;self.map={x:i for i,x in enumerate(a)}
 def reset(self):self.f=list(self.pi);self.N=0
 def vector(self):
  from fractions import Fraction as F
  cats=[sum((self.f[i]*self.E[i][x] for i in range(self.S)),F(0)) for x in range(self.K)]
  out=[cats[len(self.a)]/(256-len(self.a))]*256 if len(self.a)<256 else [F(0)]*256
  for x,i in self.map.items():out[x]=cats[i]
  return out
 def observe(self,byte,reset=True):
  from fractions import Fraction as F
  x=self.map.get(int(byte),len(self.a));v=[self.f[i]*self.E[i][x] for i in range(self.S)];p=sum(v,F(0));f=[sum((v[i]*self.A[x][i][j] for i in range(self.S)),F(0))/p for j in range(self.S)]
  self.f=f;self.N+=1
  if reset and self.N==DOC:self.reset()
  return p/(256-len(self.a)) if x==len(self.a) else p
def check(lib):
 from fractions import Fraction as F
 import itertools
 rng=np.random.default_rng(0)
 # Exact row optimum vs brute 16^3 on arbitrary integer counts.
 for nn in ([0,0,0],[1,2,3],[7,7,0],[1,100,5],[3,3,3]):
  old=np.array([5,2,7],np.uint8);q=rowfit(nn,old);N=sum(nn)
  def obj(q):
   A=sum(n*int(v) for n,v in zip(nn,q));S=sum(1<<int(v) for v in q);return F(1<<A,S**N)
  assert obj(q)==max(obj(v) for v in itertools.product(range(16),repeat=3))
 S=Cc=3;a=[3,5,7];K=4;q=[rng.integers(0,16,z,dtype=np.uint8) for z in shapes(K,S,Cc)];cp=pack(a,S,Cc,q)
 Y=rng.integers(0,K,(2,5),dtype=np.uint16);sc,M=score(cp,Y,lib)
 # Exact category likelihood including transition after every symbol.
 P=F(1)
 for yy in Y:
  d=ExactDecoder(cp)
  for x in yy:
   raw=a[x] if x<len(a) else 0
   p=d.observe(raw,reset=False);P*=p*(256-len(a)) if x==len(a) else p
   assert sum(d.vector(),F(0))==1
 hat=F(2)**sc.S
 for z,n in sc.Z.items():hat*=F(z)**(-n)
 L=F((1<<53)-M,1<<53)
 assert L*hat<=P<=hat/L
 print(json.dumps(dict(row_brute=5,exact_doc_controls=2,normalization_controls=10,certified=True,approx_bits=sc.bits())),flush=True)
if __name__=='__main__':
 mode=sys.argv[1];lib=loadlib(sys.argv[-1])
 if mode=='check':check(lib)
 elif mode=='train':train(Path(sys.argv[2]).read_bytes(),float(sys.argv[3]),sys.argv[4],sys.argv[5],lib)
 elif mode=='eval':
  st=time.perf_counter();raw=Path(sys.argv[2]).read_bytes();cp=Path(sys.argv[3]).read_bytes();a,S,C,q=unpack(cp);Y=ids(raw,a);sc,M=score(cp,Y,lib)
  oov=int((Y==len(a)).sum()) if len(a)<256 else 0.;v=sc.bits()+(oov*math.log2(256-len(a)) if oov else 0)
  print(json.dumps(dict(type='EVAL',wire=len(cp),bpb=v/len(raw),bits=v,oov=oov,roundoff_M=M,error_bits_bound=4*M/(1<<53),sha256=hashlib.sha256(cp).hexdigest(),sec=time.perf_counter()-st,rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
