"""MCG1 exact affine local memory + optional stochastic native span renewal, weighted CGM."""
import collections,hashlib,json,math,resource,struct,sys,time,gzip,base64,bisect,signal
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import joint_native as J
import shared_decode as C
import qrnn as Q
CAP=9330
def digest(d):return hashlib.sha256(b'mcg-affine-v1'+d).digest()
def get_docs(root,mode):
 b=(root/'qgrd_plateau_fresh_train.bin').read_bytes();P=[]
 for i in range(0,len(b),4096):
  d=b[i:i+4096]
  if int.from_bytes(hashlib.sha256(d).digest(),'big')%5 and int.from_bytes(hashlib.sha256(b'native-em-v1'+d).digest(),'big')%5:P.append(d)
 with gzip.open(root/'alllearned_tz_train.json.gz','rt') as f:O=[base64.b64decode(d) for d in json.load(f)]
 assert len(P)==41 and sum(map(len,P))==167936 and len(O)==6 and sum(map(len,O))==696973
 P.sort(key=digest);O.sort(key=digest);o=next(d for d in O if len(d)<=262144-4096);A=[(3,o)];N=len(o);k=0;reserve=(len(P)+4)//5
 while k<len(P)-reserve and N+len(P[k])<=262144:A.append((2,P[k]));N+=len(P[k]);k+=1
 assert k>0
 if mode=='train':return sorted(A,key=lambda v:digest(v[1]))
 assert mode=='diagnostic';o2=next(d for d in O if d!=o and len(d)<=262144-4096);A=[(3,o2)];N=len(o2)
 while k<len(P) and N+len(P[k])<=262144:A.append((2,P[k]));N+=len(P[k]);k+=1
 assert len(A)>1;return sorted(A,key=lambda v:digest(v[1]))
def sources(D):
 s=collections.Counter();n=collections.Counter()
 for k,d in D:s[k]+=len(d);n[k]+=1
 return {str(k):dict(docs=n[k],bytes=v) for k,v in s.items()}
def prepare(tmp,root):
 t=time.perf_counter();A=get_docs(root,'train');D=[d for _,d in A];raw=b''.join(D);pos=b''.join(bytes(min(255,i)for i in range(len(d)))for d in D)
 for p,v in [('raw_train.bin',raw),('positions.bin',pos)]: (tmp/p).write_bytes(v)
 (tmp/'lengths.json').write_text(json.dumps([len(d)for d in D]));(tmp/'source_ids.json').write_text(json.dumps([k for k,d in A]))
 print(json.dumps(dict(kind="PREPARE",docs=len(D),bytes=len(raw),by_source=sources(A),doc_sha256=J.docsha(D),raw_sha256=hashlib.sha256(raw).hexdigest(),sec=time.perf_counter()-t)),flush=True)
def provider_import(root):
 sys.path.insert(0,str(root))
 from gsm_arithmetic_deploy import Cursor,packbase
 from gsm_raw_arithmetic import field
 from alllearned_native_deploy import Model
 return Cursor,packbase,field,Model
def extract(cp,root):
 Cursor,_,_,_=provider_import(root);r=Cursor(cp);assert r.take(4)==b'MNL6';n,mask=r.take(2);k=[(r.take(1)[0]+1 if mask>>i&1 else 0)for i in range(5)];order=r.take(n);p=r.i;old=r.field();tail=cp[r.i:]
 to=r.field() if mask&3 else b''
 return cp[:p]+tail,len(old),k,order,to
def restore(payload,root):
 Cursor,packbase,field,Model=provider_import(root);r=Cursor(payload);assert r.take(4)==b'MNL6';n,mask=r.take(2);r.take(mask.bit_count()+n)
 dummy=packbase({(0,0):(0,0,{})},4);return Model(payload[:r.i]+field(dummy)+payload[r.i:])
def pack(base,provider):return b'MCG1'+struct.pack('<II',len(base),len(provider))+base+provider if provider else base
def unpack(cp):
 if cp[:4]!=b'MCG1':assert cp[:4]==b'CGM1';return cp,b''
 a,b=struct.unpack_from('<II',cp,4);assert 12+a+b==len(cp);return cp[12:12+a],cp[12+a:]
class Native:
 def __init__(self,payload,root):
  self.M=restore(payload,root);m=self.M;self.triggers=tuple(sorted({N.bound for N in (m.F,m.G) if N is not None}))
 def local(self,y=None):
  m=self.M;a=F(1);d=F(0) if y is not None else collections.defaultdict(F);n=hits=0
  if m.TO:
   for i,(x,g) in enumerate(m.TO.offers()):
    f=F(g)*m.k[i]/256
    if not f:continue
    assert 0<f<1 and x is not None;a*=1-f;n+=1;hits+=int(x==y)
    if y is not None:d=d*(1-f)+f*(x==y)
    else:
     for j in list(d):d[j]*=1-f
     d[x]+=f
  if y is None:assert a+sum(d.values(),F(0))==1
  return a,d,n,hits
 def spans(self,prefix):
  m=self.M
  if not self.triggers or not prefix.endswith(self.triggers):return F(1),[]
  m.raw=bytearray(prefix);m.activation();r=F(1);A=[]
  for j in m.order:
   if j not in m.offers:continue
   w,g=m.offers[j];f=F(g)*m.k[j+2]/256;assert 0<=f<1
   if not f:continue
   N=m.G if j==1 else m.F
   A.append((j,r*f,lambda x,j=j,w=w:m.atom(j,w,x),bytes([N.marker])));r*=1-f
  assert r+sum((f for j,f,g,d in A),F(0))==1;return r,A
 def compile(self,doc):
  m=self.M;m.reset();L=[];stats=collections.Counter()
  if m.TO:
   for i,y in enumerate(doc):
    a,d,n,h=self.local(y)
    if n:L.append((i,a,d));stats['local_sites']+=1;stats['local_offers']+=n;stats['local_hits']+=h
    m.TO.observe(y)
  defs={};edges=[];sites=set()
  for u in self.triggers:
   p=doc.find(u)
   while p>=0:
    k=p+len(u)
    if k<len(doc):sites.add(k)
    p=doc.find(u,p+1)
  for p in sorted(sites):
   r,A=self.spans(doc[:p])
   if not A:continue
   defs[p]=r;stats['span_sites']+=1;stats['span_offers']+=len(A)
   for j,f,g,d in A:
    i=doc.find(d,p);e=i+len(d) if i>=0 else len(doc);assert e>p;q=g(doc[p:e]);assert 0<=q<=1
    if q:edges.append((p,e,f*q,j,i<0));stats['matching_span_edges']+=1;stats['censored']+=int(i<0)
  return (L,defs,edges),dict(stats)
def compile_all(D,A,root,deadline):
 wfull=(root/'ALLLEARNED_all_012.bin').read_bytes();woff=(root/'ALLLEARNED_object_.bin').read_bytes()
 assert hashlib.sha256(wfull).hexdigest()=='b23698ec00b429e4d915911fcbbff9ed197a99251a1a15852210ed7eb458b841'
 assert hashlib.sha256(woff).hexdigest()=='ac682d06d74d3f7f516e65054d66bf736aa901dbad089e5de23550c0b6fec3c9'
 p,old,k,o,to=extract(wfull,root);q,old2,k2,o2,to2=extract(woff,root);assert old==old2 and k[:2]==k2[:2] and to==to2 and not any(k2[2:])
 M=Native(p,root);G=[];by=collections.defaultdict(collections.Counter)
 for d,s in zip(D,A):
  if time.perf_counter()>=deadline:raise TimeoutError('source compile budget')
  g,v=M.compile(d);G.append(g);by[s].update(v)
 no_span=all(not g[1] for g in G)
 return (q if no_span else p),G,dict(full_payload=len(p),object_payload=len(q),span_inactive_train_exactly=no_span,to_and_gate_wire_identical=True,chosen='object_only exact TRAIN inactive elimination' if no_span else 'full',old_base_wire=old,by_source={str(k):dict(v)for k,v in by.items()})
def round_ticket(x,K):
 assert 0<=x<=1
 return (2*x.numerator*K+x.denominator)//(2*x.denominator)
def affine(graph,nums,scale=None):
 N=len(nums);L,defs,edges=graph;ratio={};factors=collections.Counter();local_gain=0.
 for p,a,d in L:
  r=a+d*F(1<<64,nums[p]);assert r>0;ratio[p]=(r,a/r);factors[r.numerator]-=1;factors[r.denominator]+=1;local_gain+=math.log2(r.numerator)-math.log2(r.denominator)
 ids=sorted(ratio);diff=collections.defaultdict(F);cover=0.;post=[];Z=F(1)
 if defs:
  pts=sorted({0,N}|set(defs)|{e for p,e,g,j,c in edges});idx={p:i for i,p in enumerate(pts)};M=len(pts);nl=[[]for _ in pts]
  for p,e,g,j,c in edges:
   x=F(1<<(64*(e-p)),math.prod(nums[p:e]))
   for k in ids[bisect.bisect_left(ids,p):bisect.bisect_left(ids,e)]:x/=ratio[k][0]
   nl[idx[p]].append((idx[e],g*x,p,e,j,c))
  A=[F(0)]*M;A[0]=F(1)
  for i,p in enumerate(pts[:-1]):
   A[i+1]+=A[i]*defs.get(p,F(1))
   for k,g,*_ in nl[i]:A[k]+=A[i]*g
  Z=A[-1];assert Z>0
  if scale is not None:
   B=[F(0)]*M;B[-1]=F(1)
   for i in range(M-2,-1,-1):
    B[i]+=defs.get(pts[i],F(1))*B[i+1]
    for k,g,*_ in nl[i]:B[i]+=g*B[k]
   assert B[0]==Z
   for i,T in enumerate(nl):
    for k,g,p,e,j,c in T:
     w=A[i]*g*B[k]/Z;assert 0<=w<=1;diff[p]+=w;diff[e]-=w;cover+=float(w)*(e-p);post.append((p,e,j,w,c))
 factors[Z.numerator]-=1;factors[Z.denominator]+=1
 W=None;memory=0.
 if scale is not None:
  W=np.full(N,scale,np.uint64);z=F(0);p=0;j=0
  for e,x in sorted({**diff,N:diff.get(N,F(0))}.items()):
   u=1-z;assert 0<=u<=1;W[p:e]=round_ticket(u,scale)
   while j<len(ids) and ids[j]<e:
    k=ids[j];a=ratio[k][1];W[k]=round_ticket(u*a,scale);memory+=float(u*(1-a));j+=1
   p=e;z+=x
  assert z==0 and j==len(ids)
 return factors,W,dict(local_gain=local_gain,span_gain=math.log2(Z.numerator)-math.log2(Z.denominator),native_span_covered=cover,local_memory_covered=memory,max_factor_bits=max([Z.numerator.bit_length(),Z.denominator.bit_length()]+[v.bit_length()for v in factors]))
def score(D,base,G,scale=None,A=None):
 st=time.perf_counter();B=J.Base(base);s=Q.Score();c=[0]*256;W=[];stat=collections.Counter();by={}
 for i,d in enumerate(D):
  cnt=[0]*256;nums=B.raw(d,cnt)
  for j,n in enumerate(cnt):c[j]+=n
  if G is not None:
   z,w,v=affine(G[i],nums,scale);s.Z.update(z);stat.update({k:x for k,x in v.items()if k!='max_factor_bits'});stat['max_factor_bits']=max(stat['max_factor_bits'],v['max_factor_bits'])
   if scale is not None:W.append(w)
  else:
   z={};v={};
   if scale is not None:W.append(np.full(len(d),scale,np.uint64))
  if A is not None:
   k=A[i];u=by.setdefault(str(k),dict(docs=0,bytes=0,bits=0.,native_relative_gain=0.));u['docs']+=1;u['bytes']+=len(d);u['bits']+=math.fsum(n*(8-math.log2(j))for j,n in enumerate(cnt)if j)-v.get('local_gain',0.)-v.get('span_gain',0.);u['native_relative_gain']+=v.get('local_gain',0.)+v.get('span_gain',0.)
 s.N=sum(c);s.S=-8*s.N;s.Z.update({i:-n for i,n in enumerate(c)if i and n});w=np.concatenate(W) if scale else None
 for u in by.values():u['bpb']=u['bits']/u['bytes']
 return s,w,dict(sec=time.perf_counter()-st,**dict(stat),by_source=by,base_compile=B.stats)
def train(mode,tmp,root,bin,seconds):
 st=time.perf_counter();wall=lambda:time.perf_counter()-st;deadline=st+seconds
 D=J.load_train(tmp);A=json.loads((tmp/'source_ids.json').read_text());N=sum(map(len,D));scale=1<<(((1<<62)//N).bit_length()-1);G=None;provider=b'';gst={}
 if mode=='joint':
  def expire(*_):raise TimeoutError("provider graph budget")
  signal.signal(signal.SIGALRM,expire);signal.setitimer(signal.ITIMER_REAL,max(1e-6,seconds-wall()))
  try:provider,G,gst=compile_all(D,A,root,deadline)
  except TimeoutError:print(json.dumps(dict(kind='GRAPH_BLOCKED',wall=wall())),flush=True);raise SystemExit(2)
  finally:signal.setitimer(signal.ITIMER_REAL,0)
 graph_time=wall();cap=CAP-(12+len(provider)if provider else 0);base=J.initbase(D);cp=pack(base,provider);cur,w,data=score(D,base,G,scale);initial=cp;initbits=cur.bits()
 current=tmp/(mode+'.current');candidate=tmp/(mode+'.candidate');weights=tmp/(mode+'.weights');current.write_bytes(base);(tmp/(mode+'_init.bin')).write_bytes(cp)
 if provider:(tmp/'provider.bin').write_bytes(provider)
 history=[];accepted=attempted=0;stop='wall'
 print(json.dumps(dict(kind='INITIAL',mode=mode,wire=len(cp),base_cap=cap,provider_wire=len(provider),graph_stats=gst,graph_prep_wall=graph_time,grid_scale=scale,rounding_surrogate_error_bound=64*N/(2*scale),bits=initbits,mdl=initbits+8*len(cp),score=data,wall=wall(),sha256=hashlib.sha256(cp).hexdigest())),flush=True)
 while wall()<seconds:
  t=wall();weights.write_bytes(w.astype('<u8',copy=False).tobytes());t0=wall();z=J.call(bin,'sweep',tmp/'raw_train.bin',current,candidate,cap,max(0.,seconds-wall()),tmp/'positions.bin',weights,scale);t1=wall()
  if z.get('status'):stop=z['status'];history.append(z);break
  b=candidate.read_bytes()
  if b==base:stop='identical';history.append(dict(kind='identical',proposal=z));break
  news=pack(b,provider);assert len(news)<=CAP;s,v,ndata=score(D,b,G,scale);t2=wall();sign=Q.cmp(J.priced(s,news),J.priced(cur,cp));attempted+=1
  row=dict(iteration=attempted,proposal=z,before=cur.bits(),candidate=s.bits(),before_mdl=cur.bits()+8*len(cp),candidate_mdl=s.bits()+8*len(news),wire=len(news),sign=sign,accepted=sign>0,
   local_relative_gain=ndata.get('local_gain',0.),span_relative_gain=ndata.get('span_gain',0.),local_memory_covered=ndata.get('local_memory_covered',0.),native_span_covered=ndata.get('native_span_covered',0.),
   score_sec=t2-t1,sweep_wall=t1-t0,weights_io_sec=t0-t,compare_sec=wall()-t2,wall=wall(),candidate_sha256=hashlib.sha256(news).hexdigest())
  if sign>0:cp=news;base=b;cur=s;w=v;data=ndata;accepted+=1;current.write_bytes(b)
  else:stop='exact rejection or tie'
  history.append(row);print(json.dumps(row),flush=True)
  if sign<=0:break
 s,_,z=score(D,base,G,None,A);assert s.S==cur.S and s.Z==cur.Z;(tmp/(mode+'.bin')).write_bytes(cp)
 print(json.dumps(dict(kind='FIT',mode=mode,wire=len(cp),base_wire=len(base),provider_wire=len(provider),initial_wire=len(initial),initial_bits=initbits,train_bits=cur.bits(),train_bpb=cur.bits()/N,final_mdl=cur.bits()+8*len(cp),
  accepted=accepted,attempted=attempted,stop=stop,wall=wall(),graph_stats=gst,graph_prep_wall=graph_time,final_local_gain=z.get('local_gain',0.),final_span_gain=z.get('span_gain',0.),final_source=z['by_source'],
  posterior_local_memory_covered=data.get('local_memory_covered',0.),posterior_native_span_covered=data.get('native_span_covered',0.),child_peak_rss_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,own_peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact_cmp=dict(Q.COUNTS),sha256=hashlib.sha256(cp).hexdigest(),history=history)),flush=True)
def eval(cp,A,root):
 st=time.perf_counter();b,p=unpack(cp);D=[d for _,d in A];k=[s for s,d in A];G=None;stats=collections.defaultdict(collections.Counter)
 if p:
  G=[];M=Native(p,root)
  for d,s in zip(D,k):g,v=M.compile(d);G.append(g);stats[s].update(v)
 s,_,m=score(D,b,G,None,k);N=sum(map(len,D))
 print(json.dumps(dict(kind='EVAL',docs=len(D),raw_bytes=N,doc_sha256=J.docsha(D),wire=len(cp),base_wire=len(b),bits=s.bits(),bpb=s.bits()/N,graph_stats={str(k):dict(v)for k,v in stats.items()},local_relative_gain=m.get('local_gain',0.),span_relative_gain=m.get('span_gain',0.),by_source=m['by_source'],sec=time.perf_counter()-st,sha256=hashlib.sha256(cp).hexdigest())),flush=True)
if __name__=='__main__':
 mode=sys.argv[1];tmp=Path(sys.argv[2]);root=Path(sys.argv[3])
 if mode=='prepare':prepare(tmp,root)
 elif mode=='eval':eval(Path(sys.argv[4]).read_bytes(),get_docs(root,'diagnostic'),root)
 else:train(mode,tmp,root,sys.argv[4],float(sys.argv[5]))
