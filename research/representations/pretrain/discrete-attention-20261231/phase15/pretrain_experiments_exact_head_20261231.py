"""Exact fractional-dyadic hierarchical head on a learned 4-bit recurrent backbone."""
import collections,copy,hashlib,heapq,json,math,resource,struct,sys,time
import numpy as np
import qrnn as Q
DOC=Q.DOC;BDOC=Q.BDOC;CAP=Q.CAP;QH=Q.QH;SH=Q.SH;SG=Q.SG;DG=Q.DG;MAX64=Q.MAX64
def shapes(K,h):return [(K+1,h)]*3+[(h,h)]*3+[(h,)]*3+[(h+1,K-1)]
def wiresize(n,h):
 K=n+int(n<256);return 4+2+n+2+4*(K-1)+sum(2+(math.prod(s)+1)//2 for s in shapes(K,h))
def huffman(raw,a):
 K=len(a)+int(len(a)<256);freq=collections.Counter(raw);heap=[(freq[b],j) for j,b in enumerate(a)]
 if len(a)<256:heap.append((1,len(a)))
 heapq.heapify(heap);tree=[]
 while len(heap)>1:
  x,u=heapq.heappop(heap);y,v=heapq.heappop(heap);heapq.heappush(heap,(x+y,K+len(tree)));tree.append((u,v))
 return tuple(tree)
def pack(a,h,tree,q):
 K=len(a)+int(len(a)<256);assert len(tree)==K-1
 p=bytearray(b'QHRT')+struct.pack('<H',len(a))+bytes(a)+struct.pack('<H',h)
 for u,v in tree:p+=struct.pack('<HH',u,v)
 for A,s in q:
  z=(A.reshape(-1)&15).astype(np.uint8)
  if len(z)%2:z=np.pad(z,(0,1))
  p+=struct.pack('<h',s)+(z[0::2]|(z[1::2]<<4)).tobytes()
 assert len(p)==wiresize(len(a),h)
 return bytes(p)
def unpack(cp):
 assert cp[:4]==b'QHRT';n=struct.unpack_from('<H',cp,4)[0];a=list(cp[6:6+n]);h=struct.unpack_from('<H',cp,6+n)[0]
 K=n+int(n<256);pos=8+n;tree=[]
 for j in range(K-1):
  u,v=struct.unpack_from('<HH',cp,pos);pos+=4
  assert u<K+j and v<K+j and u!=v;tree.append((u,v))
 q=[]
 for s0 in shapes(K,h):
  s,=struct.unpack_from('<h',cp,pos);pos+=2;N=math.prod(s0)
  z=np.frombuffer(cp,dtype=np.uint8,count=(N+1)//2,offset=pos);pos+=len(z)
  t=np.empty(2*len(z),np.uint8);t[::2]=z&15;t[1::2]=z>>4
  A=t[:N].astype(np.int64);A=np.where(A>=8,A-16,A).reshape(s0)
  assert np.all((-7<=A)&(A<=7));q.append((A,s))
 assert pos==len(cp)
 return a,h,tuple(tree),q
def quant(a,h,tree,p):return pack(a,h,tree,[Q.qarray(w) for w in p])
def init(K,h):
 rng=np.random.default_rng(0);p=[]
 for s in shapes(K,h):
  p.append((rng.normal(size=s)*math.sqrt(2/sum(s))).astype(np.float32) if len(s)==2 else np.zeros(s,np.float32))
 p[-1][-1]=0
 return p
def real(a,s):
 # Learned from finite FP32 masters, hence the actual aligned mantissa fits FP64 first.
 # This avoids overflow converting giant aligned integers to FP32 before downscale.
 return np.ldexp(np.asarray(a,dtype=np.float64),-s).astype(np.float32)
def paths(tree,K):
 out=[[] for _ in range(K)]
 stack=[(K+len(tree)-1,[])]
 while stack:
  i,p=stack.pop()
  if i<K:out[i]=p
  else:
   j=i-K;u,v=tree[j]
   stack.append((u,p+[(j,0)]));stack.append((v,p+[(j,1)]))
 assert all(out)
 L=max(map(len,out));T=np.full((K,L),-1,np.int32);Y=np.zeros((K,L),np.int8)
 for i,p in enumerate(out):
  for j,(k,b) in enumerate(p):T[i,j]=k;Y[i,j]=b
 return out,T,Y
def ints(a,s):
 # Exact centered binary law, logits (0,a*2^-s).
 D=1<<max(s,0);m=abs(int(a))<<max(-s,0)
 k,r=divmod(-m,D);small=D+r;large=D<<(-k);g=math.gcd(small,large)
 small//=g;large//=g
 return (small,large,small+large) if a>=0 else (large,small,small+large)
def effective(a,s):
 x=np.ldexp(np.asarray(a,dtype=np.float64),-s);f=np.floor(-np.abs(x));u=-np.abs(x)-f
 return np.sign(x)*(-f-np.log2(1+u))
def prob(a,s):
 z=effective(a,s);q=np.exp2(-np.abs(z))
 return np.where(z>=0,1/(1+q),q/(1+q))
def loss(a,s,y):
 z=effective(a,s);t=np.where(y!=0,-z,z)
 return np.maximum(t,0)+np.log2(1+np.exp2(-np.abs(t)))
class Net:
 def __init__(self,cp):
  self.a,self.h,self.tree,q=unpack(cp);self.K=len(self.a)+int(len(self.a)<256)
  self.q=q;self.af=[Q.Affine(q[j],q[3+j],q[6+j]) for j in range(3)]
  self.path,self.P,self.Y=paths(self.tree,self.K);self.HW,self.hs=q[-1];self.es=self.hs+SH
  self.p=[real(A,s) for A,s in q]
 def step(self,h,x,cache=False):
  az=self.af[0].run(h,x);ar=self.af[1].run(h,x)
  u=Q.gate(az,self.af[0].S);r=Q.gate(ar,self.af[1].S)
  rh=Q.round_scale(r*h,SG+SH,SH,-QH,QH)
  an=self.af[2].run(rh,x);n=Q.round_scale(an,self.af[2].S,SH,-QH,QH)
  H=Q.round_scale((DG-u)*h+u*n,SG+SH,SH,-QH,QH)
  if not cache:return H,None
  zr=real(az,self.af[0].S);rr=real(ar,self.af[1].S);nr=real(an,self.af[2].S)
  aux=(real(h,SH),real(H,SH),real(u,SG),real(r,SG),real(n,SH),real(rh,SH),
       (abs(zr)<2)*np.float32(.25),(abs(rr)<2)*np.float32(.25),(abs(nr)<QH/(1<<SH)).astype(np.float32))
  return H,aux
 def dot(self,F,w):
  # All integer partial sums exactly within FP32 mantissa for learned grid and width.
  assert F.shape[-1]*8*7<=1<<24
  return (F.astype(np.float32)@w.astype(np.float32)).astype(np.int64)
 def distribution(self,H):
  # Reference exact full category distribution for one observed state.
  from fractions import Fraction as Fr
  F=np.r_[np.asarray(H,dtype=np.int64),8];logits=self.dot(F,self.HW)
  out=[]
  for path in self.path:
   p=Fr(1)
   for j,b in path:
    w=ints(logits[j],self.es);p*=Fr(w[b],w[2])
   out.append(p)
  return out
def trace(net,x,cache=False):
 h=np.zeros((x.shape[1],net.h),np.int64);H=np.empty((len(x)*x.shape[1],net.h+1),np.int8);H[:,-1]=8
 aux=[];pos=0
 for xt in x:
  h,c=net.step(h,xt,cache);H[pos:pos+len(h),:-1]=h;pos+=len(h)
  if cache:aux.append((xt,c))
 return H,aux
def batch(net,x,y):
 F,cache=trace(net,x,True);flat=y.reshape(-1);N=len(flat);A=net.dot(F,net.HW)
 pp=net.P[flat];yy=net.Y[flat];rows=np.broadcast_to(np.arange(N)[:,None],pp.shape);mask=pp>=0
 i=rows[mask];j=pp[mask];b=yy[mask];aa=A[i,j]
 # Correct actual fractional dyadic probability law, displayed score numerical.
 dy=(prob(aa,net.es)-b).astype(np.float32);D=np.zeros_like(A,dtype=np.float32);D[i,j]=dy
 p=net.p;Wz,Wr,Wn=p[3:6];g=[np.zeros_like(a) for a in p]
 g[-1]=(F.astype(np.float32)/8).T@D
 dH=(D@p[-1][:-1].T).reshape(len(x),x.shape[1],net.h)
 dhnext=np.zeros((x.shape[1],net.h),np.float32)
 for k in range(len(cache)-1,-1,-1):
  xt,aux=cache[k];hp,H,u,r,n,rh,mz,mr,mn=aux
  dh=dH[k]+dhnext;du=dh*(n-hp);dn=dh*u;dhprev=dh*(1-u)
  dn0=dn*mn;drh=dn0@Wn.T;dr=drh*hp;dhprev+=drh*r
  dz0=du*mz;dr0=dr*mr
  g[3]+=hp.T@dz0;g[4]+=hp.T@dr0;g[5]+=rh.T@dn0
  g[6]+=dz0.sum(0);g[7]+=dr0.sum(0);g[8]+=dn0.sum(0)
  np.add.at(g[0],xt,dz0);np.add.at(g[1],xt,dr0);np.add.at(g[2],xt,dn0)
  dhnext=dhprev+dz0@Wz.T+dr0@Wr.T
 return g
def nodeevents(net,flat):
 # Group path facts by actual observed leaf. No target bits enter the hidden trajectory.
 order=np.argsort(flat,kind='stable');ends=np.r_[0,np.cumsum(np.bincount(flat,minlength=net.K))]
 rows=[[] for _ in net.tree];bits=[[] for _ in net.tree]
 for k,path in enumerate(net.path):
  r=order[ends[k]:ends[k+1]]
  if not len(r):continue
  for j,b in path:rows[j].append(r);bits[j].append(np.full(len(r),b,np.int8))
 return [(np.concatenate(r) if r else np.empty(0,np.int64),
          np.concatenate(b) if b else np.empty(0,np.int8)) for r,b in zip(rows,bits)]
def fullscore(cp,raw):
 net=Net(cp);x,y=Q.ids(raw,net.a);F,_=trace(net,x);flat=y.reshape(-1);ev=nodeevents(net,flat)
 v=math.fsum(float(loss(net.dot(F[r],net.HW[:,j]),net.es,b).sum(dtype=np.float64)) for j,(r,b) in enumerate(ev) if len(r))
 if len(net.a)<256:v+=int((flat==len(net.a)).sum())*math.log2(256-len(net.a))
 return v
def stamp(cp):return hashlib.sha256(cp).hexdigest()
def save_state(path,p,m,v,rng,order,pos,updates,epochs,seen):
 q={**{f'p{i}':a for i,a in enumerate(p)},**{f'm{i}':a for i,a in enumerate(m)},**{f'v{i}':a for i,a in enumerate(v)},
  'state':np.array(json.dumps(dict(rng=rng.bit_generator.state,pos=pos,updates=updates,epochs=epochs,seen=seen))),
  'order':order}
 np.savez(path,**q)
def load_state(path):
 with np.load(path,allow_pickle=False) as z:
  n=(len(z.files)-2)//3;p=[z[f'p{i}'].copy() for i in range(n)];m=[z[f'm{i}'].copy() for i in range(n)];v=[z[f'v{i}'].copy() for i in range(n)]
  st=json.loads(str(z['state'].item()));rng=np.random.default_rng();rng.bit_generator.state=st['rng']
  return p,m,v,rng,z['order'].copy(),st['pos'],st['updates'],st['epochs'],st['seen']
def train_ste(raw,seconds,output,statep=None,savep=None):
 start=time.perf_counter();sec=lambda:time.perf_counter()-start
 a=sorted(set(raw));K=len(a)+int(len(a)<256);tree=huffman(raw,a);h=1
 while wiresize(len(a),h+1)<=CAP:h+=1
 assert wiresize(len(a),h)<=CAP
 x,y=Q.ids(raw,a)
 if statep:p,m,v,rng,order,pos,updates,epochs,seen=load_state(statep)
 else:
  p=init(K,h);m=[np.zeros_like(z) for z in p];v=[np.zeros_like(z) for z in p]
  rng=np.random.default_rng(0);order=rng.permutation(x.shape[1]);pos=updates=epochs=seen=0
 start_updates=updates;start_seen=seen
 cp=quant(a,h,tree,p);net=Net(cp)
 # Terminal comparison checkpoints, no per-DEV or post-hoc model selection.
 while sec()<seconds:
  if pos>=len(order):epochs+=1;order=rng.permutation(x.shape[1]);pos=0
  ii=order[pos:pos+BDOC];pos+=len(ii)
  g=batch(net,x[:,ii],y[:,ii]);updates+=1;seen+=len(ii)*DOC
  for j in range(len(p)):
   z=g[j]/(len(ii)*DOC);m[j]=0.9*m[j]+0.1*z;v[j]=0.999*v[j]+0.001*z*z
   mh=m[j]/(1-0.9**updates);vh=v[j]/(1-0.999**updates);p[j]-=(.001*mh/(np.sqrt(vh)+1e-8)).astype(np.float32)
  cp=quant(a,h,tree,p);net=Net(cp)
 with open(output,'wb') as f:f.write(cp)
 if savep:save_state(savep,p,m,v,rng,order,pos,updates,epochs,seen)
 score=fullscore(cp,raw)
 print(json.dumps(dict(type='STE',mode='warmup' if savep else 'continue',wall=sec(),updates=updates-start_updates,total_updates=updates,
  gradient_bytes=seen-start_seen,total_gradient_bytes=seen,epoch_counter=epochs,position=pos,train_bits=score,train_bpb=score/len(raw),
  rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wire=len(cp),hidden=h,parameters=sum(z.size for z in p),
  master_Adam_bytes=sum(z.nbytes for z in p+m+v),head_exp=net.hs,sha256=stamp(cp))),flush=True)

def floor_scale(c,e,p):
 k=e+p
 return c*10**k if k>=0 else c//10**(-k)
def ceil_scale(c,e,p):return -floor_scale(-c,e,p)
class Table:
 # All coefficients bounded; exact interval log table in natural-log units * Q.
 def __init__(self,A,s,N):
  self.A=A;self.s=s;self.factors=[]
  L=0
  for a in range(-A,A+1):
   u,v,d=ints(a,s);self.factors.append((u,d));self.factors.append((v,d));L=max(L,d.bit_length())
  maxq=MAX64//max(1,N*(L+4))
  self.p=max(0,len(str(max(1,maxq)))-1);self.prec=self.p+len(str(max(1,L)))+2
  while True:
   lo=[];hi=[]
   for n,d in self.factors:
    dl,du,de=Q.ln_bound(d,self.prec);nl,nu,ne=Q.ln_bound(n,self.prec) if n!=1 else (0,0,0)
    lo.append(max(0,floor_scale(dl,de,self.p)-ceil_scale(nu,ne,self.p)))
    hi.append(ceil_scale(du,de,self.p)-floor_scale(nl,ne,self.p))
   if max(hi,default=0)*N<=MAX64:
    self.lo=np.array(lo,np.int64);self.hi=np.array(hi,np.int64);break
   if self.p==0:
    self.lo=np.array(lo,dtype=object);self.hi=np.array(hi,dtype=object);break
   self.p-=1
  assert np.all(self.lo<=self.hi)
  self.ll=np.array([math.log2(d)-math.log2(n) for n,d in self.factors])
 def index(self,a,y):return (a+self.A)*2+y
 def exact(self,idx,cnt):
  sc=Q.Score();sc.N=int(cnt.sum(dtype=np.int64))
  for i,n in zip(idx,cnt):
   u,v=self.factors[int(i)];n=int(n);sc.Z[v]+=n;sc.Z[u]-=n
  return sc
def groups(A,z,b,B):
 # Integer sufficient counts of (current logit, causal feature ticket, observed path bit).
 assert np.all((-7<=z)&(z<=8));assert np.all((-B<=A)&(A<=B))
 k=((A+B)*16+(z+7))*2+b;k,cnt=np.unique(k,return_counts=True)
 y=k%2;z=k//2%16-7;a=k//32-B
 return a,z,y,cnt.astype(np.int64)
def coord(A,z,b,q0,T,C):
 a,v,y,cnt=groups(A,z,b,T.A);C['groups']+=len(a)
 cand=[]
 for q1 in range(-7,8):
  idx=T.index(a+(q1-q0)*v,y)
  assert 0<=idx.min() and idx.max()<len(T.lo)
  lo=int(cnt@T.lo[idx]);hi=int(cnt@T.hi[idx]);cand.append((q1,lo,hi,idx))
 C['candidates']+=len(cand)
 upper=min(c[2] for c in cand);sur=[c for c in cand if c[1]<=upper]
 C['interval_excluded']+=len(cand)-len(sur)
 if len(sur)==1:C['interval_unique']+=1;return sur[0][0]
 # Incumbent first on exact equal loss; otherwise closest deterministic ticket.
 sur.sort(key=lambda c:(abs(c[0]-q0),c[0]));best=sur[0];score=T.exact(best[3],cnt)
 for c in sur[1:]:
  new=T.exact(c[3],cnt);C['exact_pairs']+=1
  if Q.cmp(new,score)>0:best=c;score=new
 return best[0]
def train_head(raw,seconds,warm,output):
 st=time.perf_counter();sec=lambda:time.perf_counter()-st
 cp=open(warm,'rb').read();net=Net(cp);x,y=Q.ids(raw,net.a);F,_=trace(net,x);tt=sec();flat=y.reshape(-1);ev=nodeevents(net,flat)
 q=net.HW.copy();A=7*(7*net.h+8);T=Table(A,net.es,len(flat));data=[]
 for j,(r,b) in enumerate(ev):
  X=F[r];log=net.dot(X,q[:,j]);data.append((X,log,b))
 prep=sec();total=lambda:math.fsum(float(T.ll[T.index(l,b)].sum(dtype=np.float64)) for X,l,b in data if len(b))
 initial=total();counts=collections.Counter();sweeps=0
 while sec()<seconds:
  # All nodes independent; prioritize local surrogate improvement per observed-event cost.
  priority=[]
  for j,(X,l,b) in enumerate(data):
   if not len(b):continue
   g=X.astype(np.float32).T@(prob(l,net.es)-b).astype(np.float32)
   room=np.where(g>0,q[:,j]+7,7-q[:,j]);p=np.abs(g)*room/len(b)
   priority.extend((-float(v),j,k) for k,v in enumerate(p))
  priority.sort()
  accepted=0;complete=True
  for _,j,k in priority:
   if sec()>=seconds:complete=False;break
   X,l,b=data[j];z=X[:,k].astype(np.int64);q0=int(q[k,j]);qn=coord(l,z,b,q0,T,counts);counts['coordinates']+=1
   if qn!=q0:
    l+=(qn-q0)*z;q[k,j]=qn;counts['accepted']+=1;accepted+=1
  sweeps+=int(complete);print(json.dumps(dict(kind='sweep',wall=sec(),sweeps=sweeps,accepted=accepted,train_bits=total(),counts=dict(counts))),flush=True)
  if not complete or not accepted:break
 cp2=pack(net.a,net.h,net.tree,net.q[:-1]+[(q,net.hs)]);predicted=total()
 with open(output,'wb') as f:f.write(cp2)
 actual=fullscore(cp2,raw)
 assert abs(predicted-actual)<=1e-6*max(1,actual),(predicted,actual)
 print(json.dumps(dict(type='HEAD',wall=sec(),trace_sec=tt,prep_sec=prep,initial_train_bits=initial,train_bits=actual,train_bpb=actual/len(raw),
  sweeps=sweeps,counters=dict(counts),compare_counts=dict(Q.COUNTS),log_cache_entries=len(Q.LOGCACHE),scale10=T.p,
  state_feature_bytes=F.nbytes,node_feature_bytes=sum(X.nbytes+b.nbytes+l.nbytes for X,l,b in data),rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  wire=len(cp2),hidden=net.h,head_exp=net.hs,sha256=stamp(cp2))),flush=True)
def selfcheck():
 from fractions import Fraction as Fr
 r=np.random.default_rng(1);n=0;C=collections.Counter()
 for s in (-1,0,1,4,8):
  for a in range(-20,21):
   u,v,d=ints(a,s);assert u>0 and v>0 and u+v==d
   assert abs(float(Fr(v,d))-float(prob(a,s)))<=1e-14
  T=Table(150,s,32)
  for _ in range(20):
   A=r.integers(-20,21,32,dtype=np.int64);z=r.integers(-7,9,32,dtype=np.int64);y=r.integers(0,2,32,dtype=np.int64);q=int(r.integers(-7,8))
   # Bound all candidate tickets for this test, not the real model maximum.
   for q1 in range(-7,8):
    assert np.max(np.abs(A+(q1-q)*z))<=T.A
   win=coord(A,z,y,q,T,C)
   def pr(q1):
    p=Fr(1)
    for a,b in zip(A+(q1-q)*z,y):
     f=ints(a,s);p*=Fr(f[b],f[2])
    return p
   assert pr(win)==max(pr(q1) for q1 in range(-7,8));n+=1
 raw=b'abacabadcbabadaa'*16;a=sorted(set(raw));h=3;tree=huffman(raw,a);cp=quant(a,h,tree,init(len(a)+1,h))
 net=Net(cp);x,y=Q.ids(raw,a);F,_=trace(net,x);assert sum(net.distribution(F[-1,:-1]),Fr(0))==1
 g=batch(net,x,y);assert all(np.isfinite(v).all() for v in g)
 print(json.dumps(dict(coord_controls=n,binary_cells=205,normalized_tree=True,finite_grad=True,counters=dict(C),score=fullscore(cp,raw))),flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='check':selfcheck()
 elif mode=='warmup':train_ste(open(sys.argv[2],'rb').read(),float(sys.argv[3]),sys.argv[4],savep=sys.argv[5])
 elif mode=='continue':train_ste(open(sys.argv[2],'rb').read(),float(sys.argv[3]),sys.argv[4],statep=sys.argv[5])
 elif mode=='head':train_head(open(sys.argv[2],'rb').read(),float(sys.argv[3]),sys.argv[4],sys.argv[5])
 elif mode=='eval':
  st=time.perf_counter();raw=open(sys.argv[2],'rb').read();cp=open(sys.argv[3],'rb').read();n=fullscore(cp,raw)
  print(json.dumps(dict(type='EVAL',size=len(raw),bits=n,bpb=n/len(raw),wire=len(cp),sha256=stamp(cp),sec=time.perf_counter()-st,rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
