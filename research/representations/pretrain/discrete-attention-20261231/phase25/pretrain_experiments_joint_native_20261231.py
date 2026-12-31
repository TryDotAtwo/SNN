"""JCG1: exact native renewal + strong causal shared-context raw bit law.
The provider-only JNV payload is frozen and charged; no old base side input.
"""
import collections,hashlib,json,math,resource,struct,sys,time,subprocess,signal
from functools import lru_cache
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import qrnn as Q
import shared_decode as C
ROOT=Path.cwd()
CAP=9330
def import_provider(root):
 sys.path.insert(0,str(root))
 from gsm_arithmetic_deploy import Cursor,packbase
 from gsm_raw_arithmetic import field
 from joint_invocation_deploy import Model
 return Cursor,packbase,field,Model
def strip_old(cp,root):
 Cursor,_,_,_=import_provider(root);r=Cursor(cp);assert r.take(4)==b'JNV1';mode,n=r.take(2);r.take(2*n);p=r.i;old=r.field()
 return cp[:p]+cp[r.i:],len(old)
def restore_provider(payload,root,optimized=True):
 Cursor,packbase,field,Model=import_provider(root);r=Cursor(payload);assert r.take(4)==b'JNV1';mode,n=r.take(2);r.take(2*n)
 # Deterministic parser placeholder; old B not used by activation or native atom law.
 dummy=packbase({(0,0):(0,0,{})},4);M=Model(payload[:r.i]+field(dummy)+payload[r.i:])
 if optimized and M.F is not None:
  # Pure exact compiler: defer composition until a matching prefix actually consumes it,
  # and share all immutable FST integer coefficients across distinct words/trees.
  from learned_composition import Composition,assoc
  from learned_composition_int import IntegerComposition
  from learned_native_fst import ABC,AI
  old=M.op;cell=lru_cache(None)(M.F.cell);shared=None;counters=collections.Counter()
  class Shared(IntegerComposition):
   def __init__(self,w):
    nonlocal shared
    Composition.__init__(self,M.F,assoc(len(w),bool(M.side)),w);self.cell=cell
    if shared is None:
     C={(s,u):cell(s,u)for s in range(len(M.F.cells))for u in range(len(ABC)**2)}
     d=math.lcm(*(v.denominator for _,p in C.values()for v in p));T={k:(q,tuple(int(x*d)for x in p))for k,(q,p) in C.items()};shared=(d,T);counters['immutable_compiles']+=1
    self.D,self.tickets=shared;self.istep=lru_cache(None)(self._istep);counters['actual_compositions']+=1
  def lazy(w,g):
   if len(w)==2 or not all(x==M.F.op for x in g):return old(w,g)
   counters['composition_offers']+=1;C=None
   def f(x):
    nonlocal C
    if C is None:C=Shared(w)
    return C.likelihood_auto(x[:-1])[0] if x[-1:]==bytes([M.F.marker]) and all(y in AI for y in x[:-1]) else C.atom_prefix(x)
   return f
  M.op=lazy;M.compiler_counts=counters
 return M
def pack(base,provider):
 return b'JCG1'+struct.pack('<II',len(base),len(provider))+base+provider if provider else base
def unpack(cp):
 if cp[:4]!=b'JCG1':assert cp[:4]==b'CGM1';return cp,b''
 a,b=struct.unpack_from('<II',cp,4);assert 12+a+b==len(cp);return cp[12:12+a],cp[12+a:]
def get_docs(root,mode):
 # Read the allowed source only. Exact five existing nested FIT filters.
 salts=[b'',b'native-em-v1',b'invocation-v1',b'invocation-shape-v2',b'joint-invoke-v1'];D=[]
 for line in open(root/'gsm8k_train.jsonl','rb'):
  v=json.loads(line);d=v['question'].encode()+b'\n'+v['answer'].encode()
  if any(int.from_bytes(hashlib.sha256(s+d).digest(),'big')%5==0 for s in salts):continue
  D.append((hashlib.sha256(b'cgmnative-v1'+d).digest(),d))
 D.sort(key=lambda v:v[0]);assert len(D)==2555 and sum(len(d) for _,d in D)==1328073
 A=[];N=0;k=0
 while k<len(D) and N+len(D[k][1])<=262144:A.append(D[k][1]);N+=len(A[-1]);k+=1
 if mode=='train':return A
 assert mode=='diagnostic';A=[];N=0
 while k<len(D) and N+len(D[k][1])<=65536:A.append(D[k][1]);N+=len(A[-1]);k+=1
 return A
def docsha(D):
 z=hashlib.sha256()
 for d in D:z.update(struct.pack('<Q',len(d)));z.update(d)
 return z.hexdigest()
def prepare(tmp,root):
 t=time.perf_counter();D=get_docs(root,'train');raw=b''.join(D);pos=b''.join(bytes(min(255,i) for i in range(len(d))) for d in D)
 (tmp/'raw_train.bin').write_bytes(raw);(tmp/'positions.bin').write_bytes(pos);(tmp/'lengths.json').write_text(json.dumps([len(d) for d in D]))
 orig=(root/'JOINTINV_1_all_JI.bin').read_bytes();assert hashlib.sha256(orig).hexdigest()=='ee343780a27f5ace755fac0dc7f33bd53ee216a7294f03a827c5d8310b5c531a';prov,old=strip_old(orig,root);(tmp/'provider.bin').write_bytes(prov)
 print(json.dumps(dict(kind='PREPARE',docs=len(D),bytes=len(raw),doc_sha256=docsha(D),raw_sha256=hashlib.sha256(raw).hexdigest(),provider_wire=len(prov),old_base_wire=old,provider_sha256=hashlib.sha256(prov).hexdigest(),joint_base_cap=CAP-12-len(prov),sec=time.perf_counter()-t)),flush=True)
def load_train(tmp):
 raw=(tmp/'raw_train.bin').read_bytes();L=json.loads((tmp/'lengths.json').read_text());D=[];p=0
 for n in L:D.append(raw[p:p+n]);p+=n
 assert p==len(raw);return D
class Offers:
 def __init__(self,payload,root):
  self.M=restore_provider(payload,root);x=[];M=self.M
  if M.tree is not None:x.append(M.trigger)
  if M.F is not None:x.extend((M.F.bound,M.G.bound))
  self.triggers=tuple(sorted(set(x)));assert all(self.triggers)
 def offer(self,prefix):
  if not prefix or not prefix.endswith(self.triggers):return {},self.M.order
  self.M.raw=bytearray(prefix);self.M.activation();return self.M.offers,self.M.order
 def exact_starts(self,prefix):
  S,order=self.offer(prefix);r=F(1);A=[]
  for j in order:
   if j not in S:continue
   f,g,d=S[j];x=g*self.M.k[j]/256
   assert 0<=x<1
   if x:A.append((j,r*x,f,d));r*=1-x
  assert r+sum((g for j,g,f,d in A),F(0))==1;return r,A
 def graph(self,doc):
  # Necessary suffix of any actual activation, as verified in JNV source.
  sites=set()
  for u in self.triggers:
   p=doc.find(u)
   while p>=0:
    q=p+len(u)
    if q<len(doc):sites.add(q)
    p=doc.find(u,p+1)
  defs={};edges=[];offered=0;censored=0
  for p in sorted(sites):
   r,A=self.exact_starts(doc[:p])
   if not A:continue
   defs[p]=r;offered+=len(A)
   for j,w,f,d in A:
    i=doc.find(d,p);e=i+len(d) if i>=0 else len(doc);assert e>p
    q=f(doc[p:e]);assert 0<=q<=1
    if q:edges.append((p,e,w*q,j,i<0));censored+=int(i<0)
  return (defs,edges),dict(start_sites=len(defs),offered=offered,matching_edges=len(edges),censored=censored)
class Base:
 def __init__(self,cp):
  root,gr=C.parse(cp);self.ac,self.stats=C.compile_ac(root,gr)
 def raw(self,doc,counts=None):
  a=self.ac;s=a['root'];v=[]
  for i,y in enumerate(doc):
   q=a['bos'] if i==0 else a['oq'][a['out'][s]];z=1
   for p,b in C.PATH[y]:
    t=int(q[p]);u=t if b else 256-t;z*=u
    if counts is not None:counts[u]+=1
   v.append(z);s=int(a['go'][s,y])
  return v
def relative(graph,nums,scale=None):
 N=len(nums);defs,edges=graph
 if not defs:return F(1),np.full(N,scale,np.uint64) if scale else None,0.,0,[]
 pts=sorted({0,N}|set(defs)|{e for p,e,g,j,c in edges});idx={p:i for i,p in enumerate(pts)};M=len(pts);nl=[[]for _ in pts]
 for p,e,g,j,c in edges:
  x=F(1<<(64*(e-p)),math.prod(nums[p:e]));nl[idx[p]].append((idx[e],g*x,p,e,j,c))
 A=[F(0)]*M;A[0]=F(1)
 for i,p in enumerate(pts[:-1]):
  A[i+1]+=A[i]*defs.get(p,F(1))
  for k,g,*_ in nl[i]:A[k]+=A[i]*g
 Z=A[-1];assert Z>0
 if scale is None:return Z,None,0.,0,[]
 B=[F(0)]*M;B[-1]=F(1)
 for i in range(M-2,-1,-1):
  B[i]+=defs.get(pts[i],F(1))*B[i+1]
  for k,g,*_ in nl[i]:B[i]+=g*B[k]
 assert A[-1]==B[0]
 diff=collections.defaultdict(F);post=[];cover=0.;n=0
 for i,T in enumerate(nl):
  for k,g,p,e,j,c in T:
   w=A[i]*g*B[k]/Z;assert 0<=w<=1;diff[p]+=w;diff[e]-=w;cover+=float(w)*(e-p);n+=1;post.append((p,e,j,w,c))
 W=np.full(N,scale,np.uint64);z=F(0);p=0
 for e,x in sorted(diff.items()):
  w=1-z;assert 0<=w<=1
  t=(2*w.numerator*scale+w.denominator)//(2*w.denominator);W[p:e]=t;p=e;z+=x
 assert z==0;assert np.all(W<=scale)
 return Z,W,cover,n,post
def initbase(D):
 n=collections.defaultdict(lambda:[0,0])
 for d in D:
  for y in d:
   for p,b in C.PATH[y]:n[p][b]+=1
 root=bytearray([128]*255)
 for p,(a,b) in n.items():
  z=max(1,min(255,256*b//(a+b)));r=min(255,z+1);root[p]=z if (256-z)**a*z**b >= (256-r)**a*r**b else r
 return b'CGM1'+bytes(root)+bytes(4)
def score(D,base,graphs,scale=None):
 st=time.perf_counter();B=Base(base);c=[0]*256;R=[];W=[];coverage=0.;events=0;maxbits=0;rel_bits=0.
 for i,d in enumerate(D):
  nums=B.raw(d,c)
  if graphs is not None:
   Z,w,co,n,post=relative(graphs[i],nums,scale);R.append(Z);coverage+=co;events+=n;maxbits=max(maxbits,Z.numerator.bit_length(),Z.denominator.bit_length());rel_bits+=math.log2(Z.numerator)-math.log2(Z.denominator)
   if scale is not None:W.append(w)
  elif scale is not None:W.append(np.full(len(d),scale,np.uint64))
 s=Q.Score();s.N=sum(c);s.S=-8*s.N;s.Z=collections.Counter({i:-n for i,n in enumerate(c) if i and n})
 for z in R:s.Z[z.numerator]-=1;s.Z[z.denominator]+=1
 w=np.concatenate(W) if scale else None
 return s,w,dict(sec=time.perf_counter()-st,relative_bits_gain=rel_bits,posterior_native_covered_bytes=coverage,posterior_event_terms=events,relative_factor_max_bits=maxbits,base_bit_factors=c,base_compile=B.stats)
def priced(s,cp):
 v=Q.Score();v.N=s.N;v.S=s.S-8*len(cp);v.Z=collections.Counter(s.Z);return v
def call(bin,*args):
 r=subprocess.run([bin,*map(str,args)],text=True,capture_output=True)
 if r.returncode:
  if r.returncode==2 and r.stdout.startswith('{'):return json.loads(r.stdout)
  raise RuntimeError(r.stderr+r.stdout)
 return json.loads(r.stdout)
def training(mode,tmp,root,bin,seconds):
 st=time.perf_counter();wall=lambda:time.perf_counter()-st
 D=load_train(tmp);N=sum(map(len,D));scale=1<<(((1<<62)//N).bit_length()-1);provider=(tmp/'provider.bin').read_bytes() if mode=='joint' else b'';cap=CAP-(12+len(provider) if provider else 0)
 G=None;gst=collections.Counter()
 if provider:
  P=Offers(provider,root);G=[]
  def expire(*_):raise TimeoutError("provider graph prep exceeded declared wall cap")
  signal.signal(signal.SIGALRM,expire);signal.setitimer(signal.ITIMER_REAL,max(1e-6,seconds-wall()))
  try:
   for i,d in enumerate(D,1):
    a,b=P.graph(d);G.append(a);gst.update(b)
    if i%max(1,len(D)//8)==0:print(json.dumps(dict(kind='GRAPH_PROGRESS',docs=i,wall=wall(),stats=dict(gst),compiler=dict(getattr(P.M,'compiler_counts',{})))),flush=True)
  except TimeoutError:
   print(json.dumps(dict(kind='GRAPH_BLOCKED',docs=len(G),total_docs=len(D),wall=wall(),stats=dict(gst),compiler=dict(getattr(P.M,'compiler_counts',{})))),flush=True);raise SystemExit(2)
  finally:signal.setitimer(signal.ITIMER_REAL,0)
  gst.update({('compiler_'+k):v for k,v in getattr(P.M,'compiler_counts',{}).items()})
 graph_time=wall();base=initbase(D);cp=pack(base,provider);cur,w,data=score(D,base,G,scale);initbits=cur.bits();initial=cp;current=tmp/(mode+'.current');candidate=tmp/(mode+'.candidate');weights=tmp/(mode+'.weights')
 current.write_bytes(base);(tmp/(mode+'_init.bin')).write_bytes(cp);history=[];accepted=attempted=0;stop='wall'
 print(json.dumps(dict(kind='INITIAL',mode=mode,wire=len(cp),base_wire=len(base),base_cap=cap,grid_scale=scale,rounding_surrogate_error_bits_bound=64*N/(2*scale),graph_stats=dict(gst),graph_prep_wall=graph_time,bits=initbits,mdl=initbits+8*len(cp),
   relative_gain=data['relative_bits_gain'],posterior_native_covered_bytes=data['posterior_native_covered_bytes'],sec=wall(),sha256=hashlib.sha256(cp).hexdigest())),flush=True)
 while wall()<seconds:
  t=wall();weights.write_bytes(w.astype('<u8',copy=False).tobytes());t0=wall();z=call(bin,'sweep',tmp/'raw_train.bin',current,candidate,cap,max(0.,seconds-wall()),tmp/'positions.bin',weights,scale);t1=wall()
  if z.get('status'):stop=z['status'];history.append(z);break
  b=candidate.read_bytes()
  if b==base:stop='identical';history.append(dict(kind='identical',proposal=z));break
  new=pack(b,provider);assert len(new)<=CAP;s,v,newdata=score(D,b,G,scale);t2=wall();sign=Q.cmp(priced(s,new),priced(cur,cp));attempted+=1
  row=dict(iteration=attempted,proposal=z,before=cur.bits(),candidate=s.bits(),before_mdl=cur.bits()+8*len(cp),candidate_mdl=s.bits()+8*len(new),wire=len(new),sign=sign,accepted=sign>0,
   raw_base_relative_gain=newdata['relative_bits_gain'],posterior_native_covered_bytes=newdata['posterior_native_covered_bytes'],relative_factor_max_bits=newdata['relative_factor_max_bits'],score_sec=t2-t1,weights_io_sec=t0-t,sweep_wall=t1-t0,compare_sec=wall()-t2,wall=wall(),candidate_sha256=hashlib.sha256(new).hexdigest())
  if sign>0:
   cp=new;base=b;cur=s;w=v;data=newdata;accepted+=1;current.write_bytes(b)
  else:stop='exact rejection or tie'
  history.append(row);print(json.dumps(row),flush=True)
  if sign<=0:break
 final,_,d=score(D,base,G,None);assert final.S==cur.S and final.Z==cur.Z;(tmp/(mode+'.bin')).write_bytes(cp)
 print(json.dumps(dict(kind='FIT',mode=mode,wire=len(cp),base_wire=len(base),provider_wire=len(provider),initial_bits=initbits,initial_wire=len(initial),train_bits=cur.bits(),train_bpb=cur.bits()/N,final_mdl=cur.bits()+8*len(cp),accepted=accepted,attempted=attempted,stop=stop,wall=wall(),graph_stats=dict(gst),graph_prep_wall=graph_time,full_final_relative_gain=d['relative_bits_gain'],posterior_native_covered_bytes=data['posterior_native_covered_bytes'],relative_factor_max_bits=d['relative_factor_max_bits'],child_peak_rss_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,own_peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,exact_cmp=dict(Q.COUNTS),sha256=hashlib.sha256(cp).hexdigest(),history=history)),flush=True)
def evaluate(cp,D,root):
 st=time.perf_counter();b,p=unpack(cp);G=None;gst=collections.Counter()
 if p:
  M=Offers(p,root);G=[]
  for d in D:g,s=M.graph(d);G.append(g);gst.update(s)
 s,_,z=score(D,b,G,None);print(json.dumps(dict(kind='EVAL',docs=len(D),raw_bytes=sum(map(len,D)),doc_sha256=docsha(D),wire=len(cp),base_wire=len(b),bits=s.bits(),bpb=s.bits()/sum(map(len,D)),graph_stats=dict(gst),native_relative_gain=z['relative_bits_gain'],relative_factor_max_bits=z['relative_factor_max_bits'],sec=time.perf_counter()-st,sha256=hashlib.sha256(cp).hexdigest())),flush=True)
if __name__=='__main__':
 mode=sys.argv[1];tmp=Path(sys.argv[2]);root=Path(sys.argv[3])
 if mode=='prepare':prepare(tmp,root)
 elif mode=='eval':evaluate(Path(sys.argv[4]).read_bytes(),get_docs(root,'diagnostic'),root)
 else:training(mode,tmp,root,sys.argv[4],float(sys.argv[5]))
