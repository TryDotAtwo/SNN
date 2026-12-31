"""Fair exact-GMP output-only vs certified interval output-only complete path."""
import sys,time,math,json,resource,ctypes as ct,struct,collections
from pathlib import Path
from fractions import Fraction as F
from physical_context import corp,sha
from physical_stream import StreamBase
from sparse_greedy import certified_support
from direct_blocks import Typed,Cache
from reverse_provider import Manager,install,Budget,objsize
from projective_renewal import Kernel as Prior
from native_blocks import uint,rat,graphwire
P=ct.c_void_p;CB=ct.CFUNCTYPE(ct.c_int,ct.c_uint32)
L=ct.CDLL(str(Path(__file__).resolve().parent/'libinterval_blocks.so'))
class API:
 def __init__(self,mode):
  x='ib'if mode=='interval'else'nb';self.mode=mode
  def bind(name,args,ret):
   f=getattr(L,x+'_'+name);f.argtypes=args;f.restype=ret;setattr(self,name,f)
  bind('err',[],ct.c_char_p)
  bind('create',[ct.c_char_p,ct.c_size_t,ct.c_size_t,ct.c_char_p]+([ct.c_uint32]if x=='ib'else[]),P)
  bind('delete',[P],None);bind('cap',[P,ct.c_size_t],ct.c_int)
  bind('graph',[P,ct.c_uint32,ct.c_char_p,ct.c_size_t],ct.c_int)
  bind('begin',[P,ct.c_char_p,ct.c_size_t],ct.c_int);bind('trie',[P,ct.c_char_p,ct.c_size_t],ct.c_int)
  bind('offer',[P,ct.c_uint32,ct.c_char_p,ct.c_size_t,CB],ct.c_int)
  bind('fast',[P,ct.c_uint8,ct.c_int,CB,ct.POINTER(ct.c_uint8)],ct.c_int)
  bind('stats',[P,P,ct.c_size_t],ct.c_size_t)
  if x=='ib':bind('bounds',[P,ct.POINTER(ct.c_uint64)],None)
class Driver:
 def __init__(self,J,cp,root,cap,mode,bits=63):
  self.J=J;self.cp=cp;self.root=root;self.cap=cap;self.b,self.v=J.unpack(cp);self.raw=bytearray();self.h=None;self.py=None
  self.desc=[];self.ids={};self.registry=0;self.st=collections.Counter();self.partial=None;self.error=None;self.cb_error=None;self.A=API(mode);self.mode=mode
  self.P=J.Offers(self.v,root);S=certified_support(self.P,'JCG');self.T=Typed(self.P,Cache(cap),S);self.cb=CB(self.ensure)
  if self.T.support is None:self.fallback('unknown source ABI');return
  sup=bytes(int(y in self.T.support)for y in range(256));self.h=self.A.create(self.b,len(self.b),cap,sup,*([bits]if mode=='interval'else[]))
  if not self.h:self.fallback(self.A.err().decode())
 def close(self):
  if self.h:self.A.delete(self.h);self.h=None
  if self.py:self.py.base.close();self.py=None
 def check(self,v):
  if v:raise Budget(self.A.err().decode())
 def native_stats(self):
  if not self.h:return self.partial
  n=self.A.stats(self.h,None,0);s=ct.create_string_buffer(n);assert self.A.stats(self.h,s,n)==n;return json.loads(s.value)
 def bounds(self):
  if not self.h or self.mode!='interval':return None
  x=(ct.c_uint64*4)();self.A.bounds(self.h,x);l,h,zl,zh=map(int,x);assert zh>0
  return F(l,zh),min(F(1),F(h,zl))if zl else F(1)
 def fallback(self,reason):
  t=time.perf_counter();self.error=reason
  if self.h:self.partial=self.native_stats();self.A.delete(self.h);self.h=None
  P=self.J.Offers(self.v,self.root);S=certified_support(P,'JCG');manager=Manager(self.cap)
  if S is not None:install(P.M,manager)
  self.py=Prior(StreamBase(self.b,1),P.exact_starts,lambda:(F(1),{}),lambda y:None,S)
  for y in self.raw:self.py.observe(y)
  self.st['fallback_bytes']+=len(self.raw);self.st['fallback_sec']+=time.perf_counter()-t
 def did(self,d):
  k=d.key
  if k in self.ids:return self.ids[k]
  price=objsize(k)+sys.getsizeof(d)+sys.getsizeof(d.__dict__)+sys.getsizeof(d.old)
  if self.registry+price>=self.cap:raise Budget('Python descriptor ledger')
  i=len(self.desc);assert i<0xffffffff;self.desc.append(d);self.ids[k]=i;self.registry+=price;self.st['descriptors']+=1
  self.check(self.A.cap(self.h,self.cap-self.registry));return i
 def ensure(self,i):
  t=time.perf_counter()
  try:
   d=self.desc[i];v=self.native_stats();remain=self.cap-self.registry-v['static_graph_bytes']-v['live_trie_bytes']
   if remain<=0:raise Budget('native graph remaining')
   g=d.build(remain);wire=graphwire(g);self.check(self.A.graph(self.h,i,wire,len(wire)));self.st['graph_wire_bytes']+=len(wire);self.st['graph_builds']+=1
   return 1
  except Exception as e:self.cb_error=str(e);return 0
  finally:self.st['graph_callback_sec']+=time.perf_counter()-t
 def trie_wire(self,gate,end,spec):
  D=math.lcm(*(w.denominator for e,w,d in spec))
  if D.bit_length()>64:raise Budget('arbitrary trie denominator fallback')
  b=bytearray(rat(gate)+struct.pack('<QI',D,len(spec)));assert sum(w for e,w,d in spec)==1
  for e,w,d in spec:
   a=e.find(end)
   if a>=0:e=e[:a+len(end)];d=None
   if not e or d is None and a<0 or d is not None and d.marker!=end:raise Budget('trie marker contract fallback')
   q=int(w*D);assert F(q,D)==w and 0<q<=D
   i=0xffffffff if d is None else self.did(d);b+=struct.pack('<I',len(e))+e+struct.pack('<QI',q,i)
  return bytes(b)
 def prepare(self):
  if not self.raw or not self.raw.endswith(self.P.triggers):return
  t=time.perf_counter()
  try:
   r,A=self.T.plan(bytes(self.raw));self.st['trigger_calls']+=1
   if not A:return
   x=rat(r);self.check(self.A.begin(self.h,x,len(x)))
   for o in A:
    if len(o)!=6:raise Budget('unknown scalar source')
    j,g,end,k,d,old=o
    if k=='graph':
     i=self.did(d);x=rat(g);self.check(self.A.offer(self.h,i,x,len(x),self.cb))
    else:
     x=self.trie_wire(g,end,d);self.check(self.A.trie(self.h,x,len(x)));self.st['trie_wire_bytes']+=len(x)
  finally:self.st['activation_and_binding_sec']+=time.perf_counter()-t
 def run(self,y,greedy):
  if self.py is not None:
   if greedy:y,_=self.py.greedy()
   else:self.py.observe(y)
   self.raw.append(y);return y
  try:
   self.prepare();out=ct.c_uint8()
   if self.A.fast(self.h,y,int(greedy),self.cb,ct.byref(out)):raise Budget(self.cb_error or self.A.err().decode())
   y=out.value
  except Budget as e:
   self.fallback(str(e))
   if greedy:y,_=self.py.greedy()
   else:self.py.observe(y)
  self.raw.append(y);return y
 def observe(self,y):assert self.run(y,False)==y
 def greedy(self):return self.run(0,True)
 def stats(self):
  return dict(mode=self.mode,native=self.native_stats(),registry_ledger=self.registry,registry_map_bytes=sys.getsizeof(self.ids),registry_list_bytes=sys.getsizeof(self.desc),
   counters=dict(self.st),fallback_reason=self.error,source_guard=self.T.support is not None)
def independent(J,cp,root,cap):
 b,v=J.unpack(cp);P=J.Offers(v,root);M=P.M;S=certified_support(P,'JCG');T=Typed(P,Cache(cap),S)
 shape=b'1 2 3'+M.trigger;O=T.plan(shape)[1];j2=next(o for o in O if o[0]==2);e,w,d=next(z for z in j2[4]if z[2]is not None)
 pref=[shape+e+b'1'+j2[2]]
 for N in (M.F,M.G):pref.append(N.left+b'3'+N.op+b'7'+N.bound+b'1'+bytes([N.marker]))
 pref.append(M.F.left+b'3'+M.F.op+b'7'+M.F.op+b'15'+M.F.bound+b'1'+bytes([M.F.marker]))
 cases=[]
 for i,(p,bits,cap0)in enumerate([(p,63,cap)for p in pref]+[(shape,1,cap),(shape,63,1)]):
  A=Driver(J,cp,root,cap0,'interval',bits);O=J.Offers(v,root);R=Prior(StreamBase(b,1),O.exact_starts,lambda:(F(1),{}),lambda y:None,S)
  n=0;bounds=0
  def test(q):
   nonlocal bounds
   x=A.bounds()
   if x is not None:
    assert x[0]<=q<=x[1],(x,q)
    bounds+=1
  for y in p:A.observe(y);q=R.observe(y);test(q);n+=1
  for _ in range(2):
   a=A.greedy();b1,q=R.greedy();assert a==b1;test(q);n+=1
  z=A.stats();assert (z['fallback_reason']is not None)==(bits==1 or cap0==1)
  if bits==1:assert 'uncertified interval greedy'in z['fallback_reason'],z
  cases.append(dict(checks=n,bounds=bounds,precision=bits,cap=cap0,stats=z));A.close();R.base.close()
 return dict(cases=cases,exact_steps=sum(x['checks']for x in cases),enclosed_probabilities=sum(x['bounds']for x in cases),low_word_ambiguity_and_cap_fallback=True)
def benchmark(prior_file,core_file):
 p,b,raw,pos=corp('JCG');sys.path.insert(0,str(p));ROOT=Path('/workspace/scratch/d8164a286e1c');cp=(p/'joint.bin').read_bytes()
 import joint_native as J
 prior=next(z for z in json.load(open(prior_file))if z.get('name')=='JCG');z=[z for z in map(json.loads,open(core_file))if z['name']=='JCG'and 'mode'in z]
 cap=next(z['before']['resident_capacity_bytes']for z in z if z['mode']==0)-next(z['before']['resident_capacity_bytes']for z in z if z['mode']==1)
 t=time.perf_counter();ind=independent(J,cp,ROOT,cap);ind['sec']=time.perf_counter()-t
 b,v=J.unpack(cp);P=J.Offers(v,ROOT);t=time.perf_counter()
 for d in J.load_train(p):
  g,s=P.graph(d)
  if g[1]:a,e,*_=g[1][0];prefix=d[:a];break
 select=time.perf_counter()-t;assert sha(cp)==prior['cp_sha']and sha(prefix)==prior['prefix_sha'];rows=[]
 for mode in ('exact','interval'):
  t=time.perf_counter();A=Driver(J,cp,ROOT,cap,mode);setup=time.perf_counter()-t;t=time.perf_counter()
  for y in prefix:A.observe(y)
  prefill=time.perf_counter()-t;t=time.perf_counter();output=bytes(A.greedy()for _ in range(prior['output_bytes']));gen=time.perf_counter()-t
  t=time.perf_counter();outs=sha(output);verify=time.perf_counter()-t;assert outs==prior['output_sha']
  rows.append(dict(mode=mode,setup=setup,prefill=prefill,generate=gen,verify=verify,output_sha=outs,stats=A.stats()));A.close()
 print(json.dumps(dict(cp_sha=sha(cp),prefix_sha=sha(prefix),prefix_bytes=len(prefix),output_bytes=prior['output_bytes'],independent=ind,selection_sec=select,
  arms=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
if __name__=='__main__':benchmark(sys.argv[1],sys.argv[2])
