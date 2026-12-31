"""SLSP: positive sparse latent categorical operators, exact code-penalized row search."""
import collections,ctypes,functools,hashlib,json,math,resource,struct,sys,time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import qrnn as Q
import latent as L
DOC=L.DOC;CAP=L.CAP;CB=L.CB;SC=collections.Counter()
def cb(K):return K.bit_length()
def ib(K):return (K-1).bit_length()
def cost(K):return ib(K)+4
def model_bits(a,S,C,qs):
 return 8*(10+len(a))+sum((q.size//q.shape[-1])*cb(q.shape[-1])+int(np.count_nonzero(q))*cost(q.shape[-1]) for q in qs)
class Writer:
 def __init__(self):self.buf=0;self.n=0;self.out=bytearray()
 def write(self,x,n):
  x=int(x);assert 0<=x<(1<<n);self.buf|=x<<self.n;self.n+=n
  while self.n>=8:self.out.append(self.buf&255);self.buf>>=8;self.n-=8
 def finish(self):
  if self.n:self.out.append(self.buf&255)
  return bytes(self.out)
class Reader:
 def __init__(self,b):self.b=b;self.i=0;self.n=0;self.buf=0
 def read(self,n):
  while self.n<n:
   if self.i>=len(self.b):raise ValueError("truncated bit wire")
   self.buf|=self.b[self.i]<<self.n;self.i+=1;self.n+=8
  x=self.buf&((1<<n)-1);self.buf>>=n;self.n-=n;return x
 def end(self):assert self.i==len(self.b) and self.buf==0
def pack(a,S,C,qs):
 h=b'SLSP'+struct.pack('<H',len(a))+bytes(a)+struct.pack('<HH',S,C);w=Writer()
 for q in qs:
  K=q.shape[-1];z=q.reshape(-1,K)
  for r in z:
   ii=np.flatnonzero(r);w.write(len(ii),cb(K))
   for i in ii:w.write(i,ib(K));w.write(r[i],4)
 cp=h+w.finish();assert len(cp)==(model_bits(a,S,C,qs)+7)//8
 return cp
def unpack(cp):
 assert cp[:4]==b'SLSP';n=struct.unpack_from('<H',cp,4)[0];a=list(cp[6:6+n]);S,C=struct.unpack_from('<HH',cp,6+n);K=n+int(n<256);R=Reader(cp[10+n:]);qs=[]
 assert S>0 and C>0
 for sh in L.shapes(K,S,C):
  k=sh[-1];q=np.zeros(sh,np.uint8)
  for r in q.reshape(-1,k):
   n=R.read(cb(k));assert n<=k;last=-1
   for _ in range(n):
    j=R.read(ib(k));z=R.read(4);assert last<j<k and z>0;r[j]=z;last=j
  qs.append(q)
 R.end();assert (model_bits(a,S,C,qs)+7)//8==len(cp);return a,S,C,qs
def ticket(c):
 c=np.asarray(c,np.float64);assert np.isfinite(c).all() and np.all(c>=0);s=float(c.sum())
 if not s:return np.zeros(len(c),np.int64),0
 p=math.floor(math.log2(CB/s));z=np.ldexp(c,p)
 while float(z.max())>CB+len(c) or int(sum(map(int,np.rint(z))))>CB+len(c):
  p-=1;z=np.ldexp(c,p)
 a=np.rint(z).astype(np.int64);assert np.all(a>=0)
 return a,p
def code_row(n,p,old,e):
 # Exact finite row objective from integer count proposal and additive override bits.
 if p+e<0:
  n=[int(z)<<( -(p+e)) for z in n];P=1
 else:n=list(map(int,n));P=1<<(p+e)
 K=len(n);N=sum(n);pen=P*cost(K);SC['rows']+=1
 if not N:
  SC['zero_count_rows']+=1;return np.zeros(K,np.uint8)
 q=[15 if 15*v>pen else 0 for v in n];SC['safe_pruned_coordinates']+=sum(x==0 for x in q)
 def intercept(v,k):return v*k-pen if k else 0
 if not any(q):
  SC['all_default_rows']+=1
  if np.any(old):SC['rows_changed']+=1
  return np.zeros(K,np.uint8)
 A=sum(intercept(v,k) for v,k in zip(n,q));S=sum(1<<k for k in q);events=[]
 for i,v in enumerate(n):
  if not q[i]:continue
  # Upper hull first jump from origin: max slope, tie farthest; adjacent positive branch thereafter.
  best=0;bn=0;bd=1
  for k in range(1,16):
   z=intercept(v,k);d=(1<<k)-1
   if z>0 and (best==0 or z*bd>=bn*d):best=k;bn=z;bd=d
  assert best>0
  events.append((F(bn,bd),i,0,best,-bn,1-(1<<best)))
  for k in range(best,15):events.append((F(v,1<<k),i,k,k+1,-v,-(1<<k)))
 events.sort();cand=[(A,S,0)];j=0
 while j<len(events):
  s=events[j][0]
  while j<len(events) and events[j][0]==s:
   _,i,k,u,dA,dS=events[j];A+=dA;S+=dS;j+=1
  cand.append((A,S,j))
 b=(len(cand)-1).bit_length();l2,h2=L.log_fixed(2);bounds=[]
 for A,S,j in cand:
  l,h=L.coarse_log(S,b);bounds.append((A*(l2 if A>=0 else h2)-N*h,A*(h2 if A>=0 else l2)-N*l,A,S,j))
 lo=max(v[0] for v in bounds);sur=[v for v in bounds if v[1]>=lo];best=sur[0]
 for v in sur[1:]:
  if L.rowcmp(v[2],v[3],best[2],best[3],N)>0:best=v
 A,S,j=best[2:];o=list(map(int,old));A0=sum(intercept(v,k) for v,k in zip(n,o));S0=sum(1<<k for k in o)
 sg=L.rowcmp(A,S,A0,S0,N);assert sg>=0,(n,p,e,old,A,S,A0,S0)
 SC['row_candidates']+=len(cand);SC['row_interval_excluded']+=len(cand)-len(sur)
 if not sg:SC['rows_tie_keep']+=1;return np.asarray(old,np.uint8).copy()
 for _,i,k,u,dA,dS in events[:j]:q[i]=k
 assert min(q)==0 # otherwise shift all exponents down preserves law and strictly saves positive code.
 SC['rows_changed']+=1;return np.array(q,np.uint8)
def qinit(c):
 return np.rint(np.log2(2*np.asarray(c,np.float64)+1)).clip(0,15).astype(np.uint8)
def initialize(raw):
 a=sorted(set(raw));K=len(a)+int(len(a)<256);Y=L.ids(raw,a);X=np.empty_like(Y);X[:,0]=K;X[:,1:]=Y[:,:-1]
 mat=np.bincount((X*K+Y).reshape(-1),minlength=(K+1)*K).reshape(K+1,K)
 groups=[([i],mat[i].copy()) for i in range(K+1)];freq=np.bincount(Y.reshape(-1),minlength=K);sizes=[]
 def h(v):
  n=int(v.sum());return n*math.log2(n)-math.fsum(int(x)*math.log2(int(x)) for x in v if x) if n else 0.
 while True:
  S=len(groups);C=S;lab=np.empty(K+1,np.int32);E=np.zeros((S,K),np.int64)
  for i,(keys,v) in enumerate(groups):lab[keys]=i;E[i]=v
  g=np.zeros((K,C),np.int64);g[np.arange(K),lab[:K]]=freq
  pair=np.bincount((lab[X]*C+lab[Y]).reshape(-1),minlength=S*C).reshape(S,C)
  t=np.zeros((C,S,S),np.uint8);qp=np.zeros(S,np.int64);qp[lab[K]]=len(Y)
  for o in range(C):t[o,:,o]=qinit(pair[:,o])
  qs=[qinit(E),qinit(g),t,qinit(qp)];wire=(model_bits(a,S,C,qs)+7)//8;sizes.append([S,wire])
  if wire<=CAP:return pack(a,S,C,qs),Y,lab.tolist(),sizes
  assert len(groups)>1
  loss=[h(z[1]) for z in groups];best=None
  for i in range(len(groups)):
   for j in range(i):
    d=h(groups[i][1]+groups[j][1])-loss[i]-loss[j];key=(d,j,i)
    if best is None or key<best:best=key
  _,j,i=best;keys,v=groups[j];k,w=groups[i];groups[j]=(keys+k,v+w);groups.pop(i)
def loadlib(path):
 l=ctypes.CDLL(path);P=ctypes.c_void_p
 args=[P,P,P,P,P,ctypes.c_int64,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
 l.sparse_score.argtypes=args+[P,P,P];l.sparse_score.restype=ctypes.c_int
 l.sparse_fb.argtypes=args+[P,P,P,P,P];l.sparse_fb.restype=ctypes.c_int
 return l
def ptr(x):return x.ctypes.data_as(ctypes.c_void_p)
def common(cp,Y):
 a,S,C,q=unpack(cp);K=len(a)+int(len(a)<256);Y=np.ascontiguousarray(Y,np.uint16);q=[np.ascontiguousarray(x,np.uint8) for x in q]
 return a,S,C,K,q,Y
def stats(z):return dict(sparse_symbols=int(z[0]),sparse_union_edges=int(z[1]),sparse_events=int(z[2]),forward_multiplies=int(z[3]),operator_payload_bytes=int(z[4]))
def score(cp,Y,lib):
 a,S,C,K,q,Y=common(cp,Y);z=np.empty(len(Y),np.uint64);e=np.empty(len(Y),np.int64);st=np.zeros(5,np.uint64)
 r=lib.sparse_score(*[ptr(x) for x in q],ptr(Y),Y.size,Y.shape[1],K,S,C,ptr(z),ptr(e),ptr(st))
 if r:raise ValueError("sparse certificate domain "+str(r))
 sc=Q.Score();sc.N=len(Y);sc.S=sum(map(int,e))
 for v in z:sc.Z[int(v)]-=1
 M=Y.size*(C+2*S+10)+len(Y)*(S+1);assert M*2<(1<<53)
 return sc,M,stats(st)
def fb(cp,Y,lib):
 a,S,C,K,q,Y=common(cp,Y);U=np.empty((Y.size,S),np.float64);V=np.empty_like(U);pc=np.empty(S,np.float64);ll=np.empty(1,np.float64);st=np.zeros(5,np.uint64)
 r=lib.sparse_fb(*[ptr(x) for x in q],ptr(Y),Y.size,Y.shape[1],K,S,C,ptr(U),ptr(V),ptr(pc),ptr(ll),ptr(st))
 if r:raise ValueError("sparse FB domain "+str(r))
 E,G,T,pi=map(L.norm,q);A=(G@T.reshape(C,S*S)).reshape(K,S,S)
 flat=Y.reshape(-1);order=np.argsort(flat,kind='stable');ends=np.r_[0,np.cumsum(np.bincount(flat,minlength=K))];cx=np.zeros((K,S,S),np.float64)
 for k in range(K):
  ii=order[ends[k]:ends[k+1]]
  if len(ii):cx[k]=U[ii].T@V[ii]
 ec=(cx*A).sum(2).T;gc=G*(cx.reshape(K,-1)@T.reshape(C,-1).T);tc=T*(G.T@cx.reshape(K,-1)).reshape(C,S,S)
 n=Y.size;err=[abs(float(z.sum())-n) for z in (ec,gc,tc)]+[abs(float(pc.sum())-len(Y))]
 assert all(np.isfinite(z).all() and np.all(z>=0) for z in (ec,gc,tc,pc))
 return [ec,gc,tc,pc],err,float(ll[0]),stats(st)
def ticket_rows(q,c):
 R=[];upper=0
 for old,counts in zip(q,c):
  K=old.shape[-1];rows=[]
  for x,z in zip(old.reshape(-1,K),counts.reshape(-1,K)):
   n,p=ticket(z);rows.append((n,p));mx=15*max(map(int,n),default=0);base=cost(K)
   if p>=0:base<<=p
   else:mx<<=-p
   ratio=(mx+base-1)//base;e=max(0,(max(1,ratio)-1).bit_length());upper=max(upper,e)
  R.append(rows)
 return R,upper
def full_mstep(a,S,C,q,R,e,deadline):
 out=[]
 for old,rows in zip(q,R):
  K=old.shape[-1];v=np.empty_like(old.reshape(-1,K))
  for i,(x,(n,p)) in enumerate(zip(old.reshape(-1,K),rows)):
   if time.perf_counter()>=deadline:return None
   v[i]=code_row(n,p,x,e)
  out.append(v.reshape(old.shape))
 return pack(a,S,C,out)
def choose(cp,counts,start_e,deadline):
 a,S,C,q=unpack(cp);R,upper=ticket_rows(q,counts);start_e=min(start_e,upper);history=[]
 def attempt(e):
  st=time.perf_counter();z=full_mstep(a,S,C,q,R,e,deadline)
  history.append(dict(price_exp=e,wire=None if z is None else len(z),sec=time.perf_counter()-st))
  return z
 z=attempt(start_e)
 if z is None:return None,start_e,history
 if len(z)<=CAP:return z,start_e,history
 lo=start_e;hi=upper
 # At upper price all positive overrides dominated; exact all-default row solution feasible.
 best=pack(a,S,C,[np.zeros_like(x) for x in q]);assert len(best)<=CAP and hi>lo
 history.append(dict(price_exp=hi,wire=len(best),proof_all_default=True,sec=0.))
 while hi-lo>1 and time.perf_counter()<deadline:
  e=(lo+hi)//2;z=attempt(e)
  if z is None:break
  if len(z)<=CAP:hi=e;best=z
  else:lo=e
 return best,hi,history
def mdl(score,cp):
 sc,M,_=score;z=Q.Score();z.N=sc.N;z.S=sc.S-8*len(cp);z.Z=collections.Counter(sc.Z);return z,M
def mdlsign(new,old,cnew,cold):return L.certify(mdl(new,cnew),mdl(old,cold))
def train(raw,seconds,output,initout,lib):
 start=time.perf_counter();sec=lambda:time.perf_counter()-start;deadline=start+seconds
 cp,Y,lab,sizes=initialize(raw);a,S,C,q=unpack(cp);Path(initout).write_bytes(cp);t=sec();cur=score(cp,Y,lib);initial=cur[0].bits();initialwire=len(cp);initsupport=[int(np.count_nonzero(x)) for x in q]
 history=[];attempted=accepted=0;price=0;stop='wall'
 print(json.dumps(dict(kind='initial',hidden=S,operators=C,dense_entries=sum(x.size for x in q),wire=len(cp),support=initsupport,bits=initial,mdl=initial+8*len(cp),init_sec=t,wall=sec(),size_trials=sizes,stats=cur[2],sha256=hashlib.sha256(cp).hexdigest(),labels=lab)),flush=True)
 while sec()<seconds:
  t=sec();cnt,err,lp,fs=fb(cp,Y,lib);t1=sec();cand,e,trials=choose(cp,cnt,price,deadline);t2=sec()
  if cand is None:stop='incomplete_mstep';history.append(dict(kind='incomplete',fb_sec=t1-t,mstep_sec=t2-t1,price_trials=trials,wall=t2));break
  if cand==cp:stop='identical_cp';history.append(dict(kind='identical',fb_sec=t1-t,mstep_sec=t2-t1,price_trials=trials,wall=t2));break
  attempted+=1;assert len(cand)<=CAP;s=score(cand,Y,lib);sg=mdlsign(s,cur,cand,cp);t3=sec();qq=unpack(cand)[3]
  row=dict(iteration=attempted,old_wire=len(cp),candidate_wire=len(cand),before=cur[0].bits(),candidate=s[0].bits(),before_mdl=cur[0].bits()+8*len(cp),
   candidate_mdl=s[0].bits()+8*len(cand),exact_sign=sg,price_exp=e,price_trials=trials,fb_sec=t1-t,mstep_sec=t2-t1,cert_sec=t3-t2,fb_count_errors=err,
   fb_display_bits=lp,stats=fs,candidate_stats=s[2],support=[int(np.count_nonzero(x)) for x in qq],wall=t3,candidate_sha256=hashlib.sha256(cand).hexdigest())
  if sg>0:cp=cand;cur=s;accepted+=1;price=max(0,e-1)
  else:stop='rejected' if sg<0 else 'unresolved'
  row.update(accepted=sg>0,after=cur[0].bits(),after_mdl=cur[0].bits()+8*len(cp));history.append(row);print(json.dumps(row),flush=True)
  if sg<=0:break
 final=score(cp,Y,lib);assert final[0].Z==cur[0].Z and final[0].S==cur[0].S;Path(output).write_bytes(cp);qf=unpack(cp)[3];v=final[0].bits()
 print(json.dumps(dict(type='FIT',wire=len(cp),hidden=S,operators=C,dense_entries=sum(x.size for x in qf),initial_support=initsupport,final_support=[int(np.count_nonzero(x)) for x in qf],train_bits=v,train_bpb=v/len(raw),
  initial_bits=initial,initial_wire=initialwire,train_mdl=v+8*len(cp),initial_mdl=initial+8*initialwire,accepted=accepted,attempted=attempted,stop=stop,roundoff_M=final[1],
  total_loss_error_bits_bound=4*final[1]/(1<<53),actual_wall=sec(),peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  row_solver=dict(SC),exact_row_comparisons=dict(L.C),compare_counters=dict(Q.COUNTS),stats=final[2],sha256=hashlib.sha256(cp).hexdigest(),history=history)),flush=True)
def dense_cp(cp):
 a,S,C,q=unpack(cp);return L.pack(a,S,C,q)
def check(lib):
 import itertools
 # Exact penalized row optimum vs exhaustive small positive ticket grid.
 for n,p,e in (([0,0,0],0,0),([1,2,3],0,0),([100,2,7],1,1),([20,20,20],0,0),([1,100,5],0,2)):
  old=np.array([5,2,7],np.uint8);q=code_row(np.array(n),p,old,e);N=sum(n);pen=(1<<(p+e))*cost(3)
  def obj(v):
   A=sum(x*int(y)-pen*int(y!=0) for x,y in zip(n,v));S=sum(1<<int(y) for y in v);return F(2)**A/F(S)**N
  assert obj(q)==max(obj(v) for v in itertools.product(range(16),repeat=3))
 a=[3,5,7];S=C=3;K=4;rng=np.random.default_rng(0);Y=rng.integers(0,K,(2,5),dtype=np.uint16)
 controls=[]
 for sparse in (True,False):
  q=[rng.integers(0,16,z,dtype=np.uint8) for z in L.shapes(K,S,C)]
  if sparse:
   q[2].fill(0);q[2][0,0,1]=3
  cp=pack(a,S,C,q);assert all(np.array_equal(x,y) for x,y in zip(q,unpack(cp)[3]))
  s=score(cp,Y,lib);v=F(1)
  dc=dense_cp(cp)
  for yy in Y:
   d=L.ExactDecoder(dc)
   for x in yy:
    raw=a[x] if x<len(a) else 0;p=d.observe(raw,reset=False);v*=p*(256-len(a)) if x==len(a) else p
  hat=F(2)**s[0].S
  for z,n in s[0].Z.items():hat*=F(z)**(-n)
  err=F((1<<53)-s[1],1<<53);assert err*hat<=v<=hat/err
  c,er,lp,st=fb(cp,Y,lib);d,err2,lp2=L.fb(dc,Y)
  assert max(float(np.max(np.abs(x-y))) for x,y in zip(c,d))<1e-10 and abs(lp-lp2)<1e-10
  controls.append(s[2])
 print(json.dumps(dict(row_brute=5,wire_roundtrip=True,exact_sparse_dense_controls=controls,fb_equal=True)),flush=True)
if __name__=='__main__':
 mode=sys.argv[1];lib=loadlib(sys.argv[-1])
 if mode=='check':check(lib)
 elif mode=='train':train(Path(sys.argv[2]).read_bytes(),float(sys.argv[3]),sys.argv[4],sys.argv[5],lib)
 elif mode=='eval':
  st=time.perf_counter();raw=Path(sys.argv[2]).read_bytes();cp=Path(sys.argv[3]).read_bytes();a,S,C,q=unpack(cp);Y=L.ids(raw,a);sc,M,z=score(cp,Y,lib)
  oov=int((Y==len(a)).sum()) if len(a)<256 else 0;v=sc.bits()+(oov*math.log2(256-len(a)) if oov else 0)
  print(json.dumps(dict(type='EVAL',wire=len(cp),bpb=v/len(raw),bits=v,oov=oov,roundoff_M=M,error_bits_bound=4*M/(1<<53),stats=z,sha256=hashlib.sha256(cp).hexdigest(),sec=time.perf_counter()-st,rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
