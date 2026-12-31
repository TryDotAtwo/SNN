"""Causal prequential memory over real QHRT hidden observations, exact edit checks."""
import collections,ctypes,functools,hashlib,json,math,resource,struct,sys,time
from pathlib import Path
import numpy as np
import qrnn as Q
import qhrt as H
MEM=4096;CAP=9330;OFF=255;HARD=65535;BASE_WALL=91.80026866600019;EXTRA=45.
C=collections.Counter()
@functools.lru_cache(maxsize=None)
def probf(a,s):return H.ints(a,s)
def loadlib(path):
 l=ctypes.CDLL(path);P=ctypes.c_void_p
 l.rank_splits.argtypes=[P,ctypes.c_int64,ctypes.c_int,P,P,P,ctypes.c_int,P];l.rank_splits.restype=None
 l.radial_stats.argtypes=[P,ctypes.c_int64,ctypes.c_int,ctypes.c_int,ctypes.c_int,P,P,P];l.radial_stats.restype=None
 return l
def ptr(x):return x.ctypes.data_as(ctypes.c_void_p)
def sha(b):return hashlib.sha256(b).hexdigest()
def base_size(cp):
 n=struct.unpack_from('<H',cp,4)[0];h=struct.unpack_from('<H',cp,6+n)[0];return H.wiresize(n,h)
def prepare(raw,base):
 st=time.perf_counter();net=H.Net(base);x,y=Q.ids(raw,net.a);Ft,_=H.trace(net,x);flat=y.reshape(-1);ev=H.nodeevents(net,flat)
 N=len(raw);num=[1]*N;den=[1]*N
 for j,(r,b) in enumerate(ev):
  A=net.dot(Ft[r],net.HW[:,j])
  for t,a,z in zip(r,A,b):
   k=int(t);w=probf(int(a),net.es);num[k]*=w[int(z)];den[k]*=w[2]
 if len(net.a)<256:
  for i in np.flatnonzero(flat==len(net.a)):den[int(i)]*=256-len(net.a)
 for i in range(N):
  g=math.gcd(num[i],den[i]);num[i]//=g;den[i]//=g
 order=np.arange(N,dtype=np.int64).reshape(H.DOC,-1).T.reshape(-1)
 f=np.ascontiguousarray(Ft[order,:-1],np.int8);a=np.array([num[int(i)] for i in order],dtype=object);b=np.array([den[int(i)] for i in order],dtype=object)
 p=np.array([int(u)/int(v) for u,v in zip(a,b)],np.float64);assert np.all(p>0)
 return dict(raw=raw,F=f,num=a,den=b,p=p,y=np.frombuffer(raw,np.uint8).copy(),docs=(np.arange(N)//MEM).astype(np.int32),
  base_bits=float(-np.log2(p).sum(dtype=np.float64)),prep_sec=time.perf_counter()-st)
def bits(a,b):return math.fsum(math.log2(int(v))-math.log2(int(u)) for u,v in zip(a,b))
def alphas():return range(MEM.bit_length()) # alpha 1,2,...,4096
def rank_alpha(p,n,c):
 return sorted(((float(np.log2((c+(1<<e)*p)/((n+(1<<e))*p)).sum(dtype=np.float64)),e) for e in alphas()),reverse=True)
def interval_sum(cnt,prec):
 parts=[]
 for q,d in cnt.items():
  if not d or q==1:continue
  l,u,e=Q.ln_bound(q,prec);parts.append((d,l,u,e))
 if not parts:return 0,0
 e0=min(z[3] for z in parts);lo=hi=0
 for d,l,u,e in parts:
  w=10**(e-e0);lo+=d*(l if d>0 else u)*w;hi+=d*(u if d>0 else l)*w
 return lo,hi
def certified(sc,proposal_net,deadline):
 # Positive score iff proposed likelihood including exact 2^-code cost improves.
 # Mantissa interval aggregation avoids distinct huge integer logarithms.
 start=time.perf_counter();ds=[(int(z),-int(d)) for z,d in sc.Z.items() if d and z!=1]
 if not ds:return (sc.S>0)-(sc.S<0)
 M=sum(abs(d) for z,d in ds);maxb=max(z.bit_length()-1 for z,d in ds)
 b=min(maxb,max(0,(M//max(1,int(abs(proposal_net)))).bit_length()+1))
 while b<maxb:
  lo=collections.Counter({2:sc.S});hi=collections.Counter({2:sc.S})
  for z,d in ds:
   sh=max(0,z.bit_length()-1-b);q=z>>sh;up=q+int(z!=(q<<sh))
   lo[2]+=d*sh;hi[2]+=d*sh
   lo[q if d>0 else up]+=d;hi[up if d>0 else q]+=d
  prec=max(2,len(str(max(1,sum(abs(d) for d in lo.values())+sum(abs(d) for d in hi.values()))))+len(str(max(1,b)))+2)
  l,_=interval_sum(lo,prec);_,u=interval_sum(hi,prec);C['mantissa_intervals']+=1
  if l>0 or u<0:
   C['mantissa_certified']+=1;C['cert_ns']+=int((time.perf_counter()-start)*1e9);return 1 if l>0 else -1
  if time.perf_counter()>=deadline:C['cert_undecided']+=1;return None
  b=min(maxb,max(b+1,2*b))
 old=Q.Score();old.N=sc.N;C['exact_fallback']+=1
 v=Q.cmp(sc,old);C['cert_ns']+=int((time.perf_counter()-start)*1e9);return v
def apply(a,b,n,c,e,D=None,code=0,probe=None,deadline=math.inf):
 # n,c integer scaled weights, D common weight denominator per event (unit if None).
 alpha=1<<e;an=np.empty(len(a),object);bn=np.empty(len(b),object);sc=Q.Score();sc.N=len(a);sc.S=-int(code)
 for i,(x,y,j,k) in enumerate(zip(a,b,n,c)):
  x=int(x);y=int(y);j=int(j);k=int(k)
  if not j:an[i]=x;bn[i]=y;continue
  q=alpha if D is None else alpha*int(D[i]);u=k*y+q*x;v=(j+q)*y
  g=math.gcd(u,v);an[i]=u//g;bn[i]=v//g
  # Ratio p'/p reduces base denominator: exact signed factor product.
  w=(j+q)*x;g=math.gcd(u,w);sc.Z[w//g]+=1;sc.Z[u//g]-=1
 raw_gain=code-sc.bits()
 sg=None if probe is None else certified(sc,float(probe)-code,deadline)
 return an,bn,raw_gain,sg
def localcounts(P,idx,side=None):
 n=np.empty(len(idx),np.int32);c=np.empty_like(n);doc=-1;tot=[0,0];tab=[[0]*256 for _ in range(2)]
 for j,i in enumerate(idx):
  i=int(i);d=int(P['docs'][i]);y=int(P['y'][i]);z=0 if side is None else int(side[j])
  if d!=doc:doc=d;tot=[0,0];tab=[[0]*256 for _ in range(2)]
  n[j]=tot[z];c[j]=tab[z][y];tot[z]+=1;tab[z][y]+=1
 return n,c
def rawcounts(P,d):
 raw=P['raw'];N=len(raw);n=np.empty(N,np.int32);c=np.empty(N,np.int32)
 for k in range(0,N,MEM):
  tot={};hit={}
  for i in range(k,min(k+MEM,N)):
   q=raw[max(k,i-d):i];y=raw[i];a=tot.get(q,0);b=hit.get((q,y),0)
   n[i]=a;c[i]=b;tot[q]=a+1;hit[(q,y)]=b+1
 return n,c
def node(e=OFF):return dict(alpha=e)
def treewire(root):
 if 'feature' not in root and root['alpha']==OFF:return b''
 def rec(t):
  if 'feature' not in t:return bytes([t['alpha'],0])
  return bytes([t['alpha'],1,t['feature']])+struct.pack('<b',t['threshold'])+rec(t['left'])+rec(t['right'])
 return b'MCM1'+bytes([0])+rec(root)
def rawwire(levels):
 return b'' if not levels else b'MCM1'+bytes([1,len(levels)])+b''.join(struct.pack('<HB',d,e) for d,e in levels)
def densewire(e,lam):return b'MCM1'+bytes([2,e])+struct.pack('<H',lam)
def parse(w):
 if not w:return dict(mode='off')
 assert w[:4]==b'MCM1';mode=w[4]
 if mode==0:
  def rec(i):
   e,k=w[i:i+2];t=node(e);i+=2
   if k:
    t['feature']=w[i];t['threshold']=struct.unpack_from('<b',w,i+1)[0];i+=2
    t['left'],i=rec(i);t['right'],i=rec(i)
   return t,i
  t,i=rec(5);assert i==len(w);return dict(mode='tree',tree=t)
 if mode==1:
  L=w[5];s=[struct.unpack_from('<HB',w,6+3*i) for i in range(L)];assert len(w)==6+3*L;return dict(mode='raw',levels=s)
 if mode==2:
  assert len(w)==8;return dict(mode='dense',alpha=w[5],penalty=struct.unpack_from('<H',w,6)[0])
 raise ValueError("mode")
def floating(a,b):return np.array([int(x)/int(y) for x,y in zip(a,b)],np.float64)
def fit_tree(P,lib,budget,spare):
 start=time.perf_counter();deadline=start+budget;left=lambda:time.perf_counter()<deadline
 root=node();idx=np.arange(len(P['raw']),dtype=np.int64);a=P['num'];b=P['den'];p=P['p'];history=[];gain=0.
 n,c=localcounts(P,idx);ra=rank_alpha(p,n,c);hint=ra[0][1];g,e=ra[0]
 if left() and len(treewire(node(e)))<=spare and g>8*len(treewire(node(e))):
  aa,bb,rg,sg=apply(a,b,n,c,e,code=8*len(treewire(node(e))),probe=g,deadline=deadline)
  if sg==1:root['alpha']=e;a,b=aa,bb;p=floating(a,b);gain+=rg;history.append(dict(kind='root',alpha=e,gain=rg))
 L=[dict(t=root,idx=idx,a=a,b=b,p=p,hint=hint,candidates=None)];attempts=0
 while left():
  # Wire increment is exact (new first root-off split=13, subsequent +6).
  old=len(treewire(root));new=old+6 if old else 13
  if new>spare:break
  for q in L:
   if q['candidates'] is not None:continue
   if not left():break
   ii=q['idx'];F=np.ascontiguousarray(P['F'][ii].T,np.int8);docs=np.ascontiguousarray(P['docs'][ii]);y=np.ascontiguousarray(P['y'][ii]);v=np.ascontiguousarray(q['p'])
   s=np.empty(F.shape[0]*14,np.float64);lib.rank_splits(ptr(F),len(ii),F.shape[0],ptr(docs),ptr(y),ptr(v),1<<q['hint'],ptr(s))
   q['candidates']=sorted(((float(g),j//14,j%14-7) for j,g in enumerate(s) if math.isfinite(g)),reverse=True)
   C['tree_surrogate_candidates']+=len(q['candidates'])
  if not left():break
  offered=[(q['candidates'][0][0],i) for i,q in enumerate(L) if q['candidates']]
  if not offered:break
  _,i=max(offered);q=L[i];pred,j,t=q['candidates'].pop(0);ii=q['idx'];side=P['F'][ii,j]>t;nn,cc=localcounts(P,ii,side)
  ra=rank_alpha(q['p'],nn,cc);g,e=ra[0];code=8*(new-old);attempts+=1
  if g<=code:
   # Surrogate ranking not a certificate; no positive proposed gain in this trial.
   if pred<=code:q['candidates']=[]
   continue
  aa,bb,rg,sg=apply(q['a'],q['b'],nn,cc,e,code=code,probe=g,deadline=deadline)
  if sg!=1:continue
  t0=q['t'];t0.update(feature=j,threshold=t,left=node(e),right=node(e));w=treewire(root);assert len(w)==new
  gain+=rg;history.append(dict(kind='split',j=j,threshold=t,alpha=e,gain=rg,wire=len(w),left=int((~side).sum()),right=int(side.sum())))
  pnew=floating(aa,bb)
  L.pop(i)
  for v,key in ((False,'left'),(True,'right')):
   z=side==v;L.append(dict(t=t0[key],idx=ii[z],a=aa[z],b=bb[z],p=pnew[z],hint=e,candidates=None))
 return treewire(root),dict(history=history,raw_gain=gain,attempts=attempts,fit_sec=time.perf_counter()-start)
def fit_raw(P,budget,spare):
 start=time.perf_counter();deadline=start+budget;levels=[];a=P['num'];b=P['den'];p=P['p'];gain=0.;history=[];tried=0;stop='wall'
 for d in range(MEM):
  if time.perf_counter()>=deadline:break
  old=len(rawwire(levels));new=6+3*(len(levels)+1)
  if new>spare:stop='wire';break
  n,c=rawcounts(P,d);tried+=1
  if not np.any(n):stop='no_repeat';break
  g,e=rank_alpha(p,n,c)[0];code=8*(new-old)
  if g<=code:continue
  aa,bb,rg,sg=apply(a,b,n,c,e,code=code,probe=g,deadline=deadline)
  if sg!=1:continue
  levels.append((d,e));a,b=aa,bb;p=floating(a,b);gain+=rg;history.append(dict(depth=d,alpha=e,gain=rg,wire=len(rawwire(levels))))
 return rawwire(levels),dict(history=history,raw_gain=gain,tried_depths=tried,stop=stop,fit_sec=time.perf_counter()-start)
def packed(F):
 out=np.zeros((len(F),(F.shape[1]+15)//16),np.uint64)
 for j in range(F.shape[1]):out[:,j//16]|=(F[:,j].astype(np.uint64)&15)<<np.uint64(4*(j%16))
 return out
def radial(P,lib):
 F=P['F'];k=packed(F);h=F.shape[1];n=np.zeros((len(F),h+1),np.int32);c=np.zeros_like(n)
 lib.radial_stats(ptr(k),len(F),k.shape[1],h,MEM,ptr(P['y']),ptr(n),ptr(c))
 return n,c
def radius(n,c,lam,exact=False):
 m=np.argmax(n>0,axis=1);M=n.shape[1]-1-np.argmax(n[:,::-1]>0,axis=1)
 if lam==HARD:
  i=np.arange(len(n));return n[i,m],c[i,m],None
 if lam==0:return n.sum(1,dtype=np.int64),c.sum(1,dtype=np.int64),None
 if not exact:
  d=np.maximum(0,np.arange(n.shape[1])[None,:]-m[:,None]);w=np.exp2(-lam*d.astype(np.float64))
  return (n*w).sum(1),(c*w).sum(1),None
 N=np.empty(len(n),object);C1=np.empty(len(n),object);D=np.empty(len(n),object)
 for i in range(len(n)):
  a=int(m[i]);z=int(M[i]);u=v=0
  if not n[i,a]:N[i]=C1[i]=0;D[i]=1;continue
  D[i]=1<<(lam*(z-a))
  for j in range(a,z+1):
   if n[i,j]:
    sh=lam*(z-j);u+=int(n[i,j])<<sh;v+=int(c[i,j])<<sh
  N[i]=u;C1[i]=v
 return N,C1,D
def fit_dense(P,lib,budget,spare):
 start=time.perf_counter();deadline=start+budget;n,c=radial(P,lib);prep=time.perf_counter()-start
 # Data-derived hard-nearest approximation cutoff: total far-mass relative-log bound <1bit.
 B=max(int(x).bit_length() for x in P['den']);lim=(len(P['raw'])*MEM).bit_length()+B+3;ls=[0,1]
 while ls[-1]<lim:ls.append(ls[-1]*2)
 ls.append(HARD);rank=[]
 for lam in ls:
  if time.perf_counter()>=deadline:break
  nn,cc,_=radius(n,c,lam);g,e=rank_alpha(P['p'],nn,cc)[0];rank.append((g,e,lam))
 if not rank or time.perf_counter()>=deadline:return b'',dict(not_completed=True,rank=rank,pair_prep=prep,fit_sec=time.perf_counter()-start),None
 g,e,lam=max(rank);wire=densewire(e,lam);gain=0.;sg=None
 if len(wire)<=spare and g>8*len(wire):
  nn,cc,D=radius(n,c,lam,True)
  aa,bb,gain,sg=apply(P['num'],P['den'],nn,cc,e,D,code=8*len(wire),probe=g,deadline=deadline)
  if sg==1:return wire,dict(rank=rank,selected=[e,lam],raw_gain=gain,pair_prep=prep,fit_sec=time.perf_counter()-start), (n,c)
 return b'',dict(rank=rank,raw_gain=0.,candidate_gain=gain,exact_sign=sg,pair_prep=prep,fit_sec=time.perf_counter()-start),(n,c)
def eval_memory(P,w,lib,rad=None):
 t=parse(w);a=P['num'];b=P['den'];mode=t['mode']
 if mode=='off':return P['base_bits']
 if mode=='tree':
  def rec(t,idx,a,b):
   if t['alpha']!=OFF:
    n,c=localcounts(P,idx);a,b,_,_=apply(a,b,n,c,t['alpha'])
   if 'feature' not in t:return bits(a,b)
   side=P['F'][idx,t['feature']]>t['threshold']
   return sum(rec(t[k],idx[z],a[z],b[z]) for k,z in (('left',~side),('right',side)))
  return rec(t['tree'],np.arange(len(a),dtype=np.int64),a,b)
 if mode=='raw':
  for d,e in t['levels']:
   n,c=rawcounts(P,d);a,b,_,_=apply(a,b,n,c,e)
  return bits(a,b)
 if mode=='dense':
  n,c=rad if rad is not None else radial(P,lib);nn,cc,D=radius(n,c,t['penalty'],True)
  a,b,_,_=apply(a,b,nn,cc,t['alpha'],D)
  return bits(a,b)
def train(raw,base,lib,outputdir,compile_sec):
 P=prepare(raw,base);spare=CAP-len(base);assert spare>=0;start=time.perf_counter();results=[]
 print(json.dumps(dict(type='PREP',base_wire=len(base),base_sha256=sha(base),base_bits=P['base_bits'],base_bpb=P['base_bits']/len(raw),common_sec=P['prep_sec'],spare=spare,
  trace_bytes=P['F'].nbytes,payload_lower_bound=P['F'].nbytes+P['p'].nbytes+P['num'].nbytes+P['den'].nbytes)),flush=True)
 for mode in ('tree','raw','dense'):
  C.clear();Q.COUNTS.clear();Q.LOGCACHE.clear()
  st=time.perf_counter();cc=compile_sec if mode!='raw' else 0.;budget=max(0,EXTRA-P['prep_sec']-cc);rad=None
  if mode=='tree':w,res=fit_tree(P,lib,budget,spare)
  elif mode=='raw':w,res=fit_raw(P,budget,spare)
  else:w,res,rad=fit_dense(P,lib,budget,spare)
  assert len(base)+len(w)<=CAP;v=eval_memory(P,w,lib,rad)
  expect=P['base_bits']-res.get('raw_gain',0.)
  assert abs(v-expect)<1e-5*max(1,v),(mode,v,expect)
  cp=base+w;(outputdir/(mode+'.bin')).write_bytes(cp);extra=time.perf_counter()-st+P['prep_sec']+cc
  row=dict(type='FIT',mode=mode,wire=len(cp),module_bytes=len(w),module_hex=w.hex(),sha256=sha(cp),train_bits=v,train_bpb=v/len(raw),train_gain=P['base_bits']-v,
   base_wall=BASE_WALL,extra_wall=extra,total_wall=BASE_WALL+extra,model=parse(w),detail=res,counters=dict(C),exact_counters=dict(Q.COUNTS),
   rss_highwater_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  results.append(row);print(json.dumps(row),flush=True)
  del rad
def continuation(raw,cp,output,statep):
 net=H.Net(cp);p=[H.real(a,s) for a,s in net.q];m=[np.zeros_like(z) for z in p];v=[np.zeros_like(z) for z in p]
 rng=np.random.default_rng(0);x,y=Q.ids(raw,net.a);order=rng.permutation(x.shape[1]);H.save_state(statep,p,m,v,rng,order,0,0,0,0)
 # Base physical values preserved under canonical qarray re-encoding.
 cp2=H.quant(net.a,net.h,net.tree,p);q=H.unpack(cp2)[3]
 for (a,s),(b,t) in zip(q,net.q):
  S=max(s,t);assert np.array_equal(a.astype(object)*(1<<(S-s)),b.astype(object)*(1<<(S-t)))
 H.train_ste(raw,EXTRA,output,statep=statep)
def check(lib):
 from fractions import Fraction as Fr
 r=np.random.default_rng(0);F=r.integers(-7,8,(32,19),dtype=np.int8);y=r.integers(0,5,32,dtype=np.uint8);P=dict(F=F,y=y)
 n,c=radial(P,lib)
 for i in range(len(F)):
  d=np.count_nonzero(F[:i]!=F[i],axis=1)
  assert np.array_equal(n[i],np.bincount(d,minlength=20))
  assert np.array_equal(c[i],np.bincount(d[y[:i]==y[i]],minlength=20))
 a=np.array([1,2,3,1],object);b=np.array([3,5,7,8],object);n=np.array([0,2,5,3]);c=np.array([0,1,2,0])
 aa,bb,g,sg=apply(a,b,n,c,1,code=0,probe=0.,deadline=math.inf)
 x=Fr(1);z=Fr(1)
 for u,v,j,k,i,w in zip(a,b,n,c,aa,bb):
  q=(int(k)+2*Fr(int(u),int(v)))/(int(j)+2);assert q==Fr(int(i),int(w));x*=q;z*=Fr(int(u),int(v))
 assert sg==((x>z)-(x<z))
 print(json.dumps(dict(pair_hist_exact=True,mixture_exact=True,sign=sg)),flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='check':check(loadlib(sys.argv[2]))
 elif mode=='fit':train(Path(sys.argv[2]).read_bytes(),Path(sys.argv[3]).read_bytes(),loadlib(sys.argv[4]),Path(sys.argv[5]),float(sys.argv[6]))
 elif mode=='continue':continuation(Path(sys.argv[2]).read_bytes(),Path(sys.argv[3]).read_bytes(),sys.argv[4],sys.argv[5])
 elif mode=='eval':
  st=time.perf_counter();raw=Path(sys.argv[2]).read_bytes();cp=Path(sys.argv[3]).read_bytes();n=base_size(cp);P=prepare(raw,cp[:n]);v=eval_memory(P,cp[n:],loadlib(sys.argv[4]))
  print(json.dumps(dict(type='EVAL',wire=len(cp),module_bytes=len(cp)-n,sha256=sha(cp),bits=v,bpb=v/len(raw),sec=time.perf_counter()-st,base_bits=P['base_bits'],rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
