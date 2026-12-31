"""Native packed uint64 trie + GMP exact positive block runtime driver.
Typed invocation in Python only at actual trigger; graph compile callback only
for actual starts/selected continuation leaves. Whole exact projective replay
fallback before delivering any unsupported/resource-failed byte."""
import sys,time,math,json,resource,ctypes as ct,struct,collections
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from physical_context import corp,sha
from physical_stream import numeric_factor_sha,StreamBase
from sparse_greedy import certified_support
from direct_blocks import Typed,Cache
from reverse_provider import Manager,install,Budget,objsize
from projective_renewal import Kernel as Prior
P=ct.c_void_p;CB=ct.CFUNCTYPE(ct.c_int,ct.c_uint32)
L=ct.CDLL(str(Path(__file__).resolve().parent/'libnative_blocks.so'))
L.nb_err.argtypes=[];L.nb_err.restype=ct.c_char_p
L.nb_create.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_size_t,ct.c_char_p];L.nb_create.restype=P
L.nb_delete.argtypes=[P];L.nb_delete.restype=None
L.nb_cap.argtypes=[P,ct.c_size_t];L.nb_cap.restype=ct.c_int
L.nb_graph.argtypes=[P,ct.c_uint32,ct.c_char_p,ct.c_size_t];L.nb_graph.restype=ct.c_int
L.nb_begin.argtypes=[P,ct.c_char_p,ct.c_size_t];L.nb_begin.restype=ct.c_int
L.nb_trie.argtypes=[P,ct.c_char_p,ct.c_size_t];L.nb_trie.restype=ct.c_int
L.nb_offer.argtypes=[P,ct.c_uint32,ct.c_char_p,ct.c_size_t,CB];L.nb_offer.restype=ct.c_int
L.nb_step.argtypes=[P,ct.c_uint8,ct.c_int,CB,ct.POINTER(ct.c_uint8)];L.nb_step.restype=ct.c_char_p
L.nb_stats.argtypes=[P,P,ct.c_size_t];L.nb_stats.restype=ct.c_size_t
def uint(n):
 n=int(n);assert n>=0
 a=n.to_bytes(max(1,(n.bit_length()+7)//8),'little');return struct.pack('<I',len(a))+a
def rat(q):
 q=F(q);assert q>=0;return uint(q.numerator)+uint(q.denominator)
def fail():return Budget(L.nb_err().decode() if L.nb_err()else 'native error')
def check(v):
 if v:raise fail()
def graphwire(g):
 b=bytearray(struct.pack('<IBB',g.n,g.marker,int(g.reverse))+uint(g.D)+uint(g.Vden))
 for x in (*g.e,*g.V):b+=uint(x)
 if g.functional:E=[(y,i,j,p)for y,a in g.tickets.items()for i,(j,p)in enumerate(zip(g.dest,a))if p]
 else:E=[(y,i,j,p)for y,a in g.by.items()for i,j,p in a]
 b+=struct.pack('<I',len(E))
 for y,i,j,p in E:b+=struct.pack('<BII',y,i,j)+uint(p)
 return bytes(b)
class Driver:
 def __init__(self,J,cp,root,cap):
  self.J=J;self.cp=cp;self.root=root;self.cap=cap;self.b,self.v=J.unpack(cp);self.raw=bytearray();self.h=None;self.py=None
  self.desc=[];self.ids={};self.registry=0;self.st=collections.Counter();self.partial=None;self.error=None;self.cb_error=None
  self.P=J.Offers(self.v,root);S=certified_support(self.P,'JCG');self.T=Typed(self.P,Cache(cap),S)
  self.cb=CB(self.ensure)
  if self.T.support is None:self.fallback('unknown source ABI');return
  sup=bytes(int(y in self.T.support)for y in range(256));self.h=L.nb_create(self.b,len(self.b),cap,sup)
  if not self.h:self.fallback(L.nb_err().decode())
 def close(self):
  if self.h:L.nb_delete(self.h);self.h=None
  if self.py:self.py.base.close();self.py=None
 def native_stats(self):
  if not self.h:return self.partial
  n=L.nb_stats(self.h,None,0);s=ct.create_string_buffer(n);assert L.nb_stats(self.h,s,n)==n;return json.loads(s.value)
 def fallback(self,reason):
  st=time.perf_counter();self.error=reason
  if self.h:self.partial=self.native_stats();L.nb_delete(self.h);self.h=None
  P=self.J.Offers(self.v,self.root);S=certified_support(P,'JCG')
  manager=Manager(self.cap)
  if S is not None:install(P.M,manager)
  self.py=Prior(StreamBase(self.b,1),P.exact_starts,lambda:(F(1),{}),lambda y:None,S)
  for y in self.raw:self.py.observe(y)
  self.st['fallback_bytes']+=len(self.raw);self.st['fallback_sec']+=time.perf_counter()-st
 def did(self,d):
  k=d.key
  if k in self.ids:return self.ids[k]
  # Declared added registry ledger; shared source objects and allocator excluded.
  price=objsize(k)+sys.getsizeof(d)+sys.getsizeof(d.__dict__)+sys.getsizeof(d.old)
  if self.registry+price>=self.cap:raise Budget('Python descriptor ledger')
  i=len(self.desc);assert i<0xffffffff
  self.desc.append(d);self.ids[k]=i;self.registry+=price;self.st['descriptors']+=1
  check(L.nb_cap(self.h,self.cap-self.registry))
  return i
 def ensure(self,i):
  st=time.perf_counter()
  try:
   d=self.desc[i];v=self.native_stats();remain=self.cap-self.registry-v['static_graph_bytes']-v['live_trie_bytes']
   if remain<=0:raise Budget('native graph remaining')
   g=d.build(remain);wire=graphwire(g)
   check(L.nb_graph(self.h,i,wire,len(wire)));self.st['graph_wire_bytes']+=len(wire);self.st['graph_builds']+=1
   return 1
  except Exception as e:self.cb_error=str(e);return 0
  finally:self.st['graph_callback_sec']+=time.perf_counter()-st
 def trie_wire(self,gate,end,spec):
  D=math.lcm(*(w.denominator for e,w,d in spec))
  if D.bit_length()>64:raise Budget('arbitrary trie denominator fallback')
  b=bytearray(rat(gate)+struct.pack('<QI',D,len(spec)))
  assert sum(w for e,w,d in spec)==1
  for e,w,d in spec:
   a=e.find(end)
   if a>=0:e=e[:a+len(end)];d=None
   if not e or d is None and a<0 or d is not None and d.marker!=end:raise Budget('trie marker contract fallback')
   q=int(w*D);assert F(q,D)==w and 0<q<=D
   i=0xffffffff if d is None else self.did(d)
   b+=struct.pack('<I',len(e))+e+struct.pack('<QI',q,i)
  return bytes(b)
 def prepare(self):
  if not self.raw or not self.raw.endswith(self.P.triggers):return
  st=time.perf_counter()
  try:
   r,A=self.T.plan(bytes(self.raw));self.st['trigger_calls']+=1
   if not A:return
   check(L.nb_begin(self.h,rat(r),len(rat(r))))
   for o in A:
    if len(o)!=6:raise Budget('unknown scalar source')
    j,g,end,k,d,old=o
    if k=='graph':
     i=self.did(d);x=rat(g);check(L.nb_offer(self.h,i,x,len(x),self.cb))
    else:
     x=self.trie_wire(g,end,d);check(L.nb_trie(self.h,x,len(x)));self.st['trie_wire_bytes']+=len(x)
  finally:self.st['activation_and_binding_sec']+=time.perf_counter()-st
 def run(self,y,greedy):
  if self.py is not None:
   if greedy:y,q=self.py.greedy()
   else:q=self.py.observe(y)
   self.raw.append(y);return y,q
  try:
   self.prepare();out=ct.c_uint8();z=L.nb_step(self.h,y,int(greedy),self.cb,ct.byref(out))
   if not z:raise Budget(self.cb_error or L.nb_err().decode())
   q=F(z.decode());y=out.value
  except Budget as e:
   # Native state may have prepared/partial update; discard and exact replay
   # only the already observed prefix. No externally delivered byte yet.
   self.fallback(str(e))
   if greedy:y,q=self.py.greedy()
   else:q=self.py.observe(y)
  self.raw.append(y);return y,q
 def observe(self,y):return self.run(y,False)[1]
 def greedy(self):return self.run(0,True)
 def stats(self):
  return dict(native=self.native_stats(),registry_ledger=self.registry,registry_map_bytes=sys.getsizeof(self.ids),registry_list_bytes=sys.getsizeof(self.desc),
   counters=dict(self.st),fallback_reason=self.error,source_guard=self.T.support is not None)
def independent(J,cp,root,cap):
 b,v=J.unpack(cp);P=J.Offers(v,root);M=P.M;S=certified_support(P,'JCG');T=Typed(P,Cache(cap),S)
 shape=b'1 2 3'+M.trigger;O=T.plan(shape)[1]
 j2=next(o for o in O if o[0]==2);e,w,d=next(z for z in j2[4]if z[2] is not None)
 pref=[shape+e+b'1'+j2[2]]
 for N in (M.F,M.G):pref.append(N.left+b'3'+N.op+b'7'+N.bound+b'1'+bytes([N.marker]))
 pref.append(M.F.left+b'3'+M.F.op+b'7'+M.F.op+b'15'+M.F.bound+b'1'+bytes([M.F.marker]))
 cases=[]
 for i,p in enumerate(pref+[pref[0]]):
  cap0=1 if i==len(pref)else cap
  A=Driver(J,cp,root,cap0);O=J.Offers(v,root)
  R=Prior(StreamBase(b,1),O.exact_starts,lambda:(F(1),{}),lambda y:None,S)
  n=0
  for y in p:assert A.observe(y)==R.observe(y);n+=1
  for _ in range(2):
   a,u=A.greedy();b1,v1=R.greedy();assert a==b1 and u==v1;n+=1
  s=A.stats();assert (s['fallback_reason'] is not None)==(cap0==1)
  cases.append(dict(checks=n,cap=cap0,stats=s));A.close();R.base.close()
 return dict(cases=cases,exact_steps=sum(x['checks']for x in cases),fallback_certified=True)
def benchmark(prior_file,core_file):
 p,b,raw,pos=corp('JCG');sys.path.insert(0,str(p));ROOT=Path('/workspace/scratch/d8164a286e1c');cp=(p/'joint.bin').read_bytes()
 import joint_native as J
 prior=next(z for z in json.load(open(prior_file))if z.get('name')=='JCG');z=[z for z in map(json.loads,open(core_file))if z['name']=='JCG'and 'mode'in z]
 cap=next(z['before']['resident_capacity_bytes']for z in z if z['mode']==0)-next(z['before']['resident_capacity_bytes']for z in z if z['mode']==1)
 st=time.perf_counter();ind=independent(J,cp,ROOT,cap);ind['sec']=time.perf_counter()-st
 b,v=J.unpack(cp);P=J.Offers(v,ROOT);st=time.perf_counter()
 for d in J.load_train(p):
  g,s=P.graph(d)
  if g[1]:a,e,*_=g[1][0];prefix=d[:a];break
 select=time.perf_counter()-st;assert sha(cp)==prior['cp_sha']and sha(prefix)==prior['prefix_sha']
 st=time.perf_counter();M=Driver(J,cp,ROOT,cap);setup=time.perf_counter()-st;st=time.perf_counter();Q=[M.observe(y)for y in prefix];prefill=time.perf_counter()-st
 st=time.perf_counter();out=[]
 for _ in range(prior['output_bytes']):y,q=M.greedy();Q.append(q);out.append(y)
 gen=time.perf_counter()-st;st=time.perf_counter();prob=numeric_factor_sha(Q).hex();outs=sha(bytes(out));verify=time.perf_counter()-st
 assert prob==prior['probability_sha']and outs==prior['output_sha'];stats=M.stats();M.close()
 print(json.dumps(dict(name='JCG',cp_sha=sha(cp),prefix_sha=sha(prefix),probability_sha=prob,output_sha=outs,independent=ind,selection_sec=select,
  setup=setup,prefill=prefill,generate=gen,verify=verify,prior={k:prior[k]for k in ('setup','prefill','generate')},
  native=stats,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':benchmark(sys.argv[1],sys.argv[2])
