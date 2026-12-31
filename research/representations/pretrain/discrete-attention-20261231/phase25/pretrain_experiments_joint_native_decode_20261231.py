"""Exact streaming conditional/independent relative-DAG checks for JCG1."""
import sys,json,math,time,collections
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import joint_native as J
import shared_decode as C
class Decoder:
 def __init__(self,cp,root):
  b,p=J.unpack(cp);self.base=J.Base(b);self.ac=self.base.ac;self.P=J.Offers(p,root) if p else None;self.reset()
 def reset(self):self.raw=bytearray();self.s=self.ac['root'];self.bound=F(1);self.open=[];self.startcache=None
 def q(self):return self.ac['bos'] if not self.raw else self.ac['oq'][self.ac['out'][self.s]]
 def starts(self):
  if self.startcache is None:
   r,A=self.P.exact_starts(bytes(self.raw)) if self.P else (F(1),[])
   self.startcache=(self.bound*r,self.open+[(self.bound*g,f,d,b'',F(1)) for j,g,f,d in A if self.bound*g])
  return self.startcache
 def vector(self):
  a,T=self.starts();v=[a*F(n,1<<64) for n in C.numerators(bytes(self.q()))]
  for w,f,d,p,q in T:
   for y in range(256):
    z=f(p+bytes([y]))
    if z:v[y]+=w*z/q
  assert min(v)>0 and sum(v,F(0))==1;return v
 def observe(self,y):
  a,T=self.starts();z=1;q=self.q()
  for p,b in C.PATH[y]:
   n=int(q[p]);z*=n if b else 256-n
  bound=a*F(z,1<<64);new=[]
  for w,f,d,p,q in T:
   x=p+bytes([y]);z=f(x)
   if not z:continue
   v=w*z/q
   if x.endswith(d):bound+=v
   else:new.append((v,f,d,x,z))
  n=bound+sum((w for w,*_ in new),F(0));assert n>0
  self.bound=bound/n;self.open=[(w/n,*x) for w,*x in new];self.raw.append(y);self.s=int(self.ac['go'][self.s,y]);self.startcache=None
  return n
def exact_toy():
 nums=[1<<63,1<<62,1<<61];G=({0:F(1,2),1:F(3,4)},[(0,2,F(1,4),0,False),(1,3,F(1,8),1,True)])
 Z,W,co,n,post=J.relative(G,nums,256);paths=[]
 def visit(i,w,A):
  if i==3:paths.append((w,A));return
  visit(i+1,w*G[0].get(i,F(1))*F(nums[i],1<<64),A+[i])
  for p,e,g,j,c in G[1]:
   if p==i:visit(e,w*g,A)
 visit(0,F(1),[]);P=sum((w for w,a in paths),F(0));base=F(math.prod(nums),1<<(64*3));assert P==base*Z
 for i in range(3):
  x=sum((w for w,a in paths if i in a),F(0))/P;t=(2*x.numerator*256+x.denominator)//(2*x.denominator);assert int(W[i])==t
 return dict(exact_relative_probability=True,exact_posterior_rounded_tickets=True,overlap_paths=len(paths),matching_native_edges=n)
def check(cp,D,root):
 st=time.perf_counter();b,p=J.unpack(cp);assert p;P=J.Offers(p,root);B=J.Base(b);chosen=None
 for d in D:
  g,s=P.graph(d)
  if g[1]:
   chosen=(d,g[1][0]);break
 assert chosen;doc,(a,e,*_)=chosen;prefix=doc[:e]
 # Verify no omitted activation on one actual raw FIT document; optimized source predicate only a necessary suffix.
 tests=0
 for i in range(len(prefix)):
  h=prefix[:i];P.M.raw=bytearray(h);P.M.activation();ref={j:(g,d) for j,(f,g,d) in P.M.offers.items()}
  q,o=P.offer(h);r={j:(g,d) for j,(f,g,d) in q.items()};assert ref==r;tests+=1
 dec=Decoder(cp,root);z=F(1);norm=0
 for i,y in enumerate(prefix):
  if i in (0,a,min(e-1,a+1)):
   v=dec.vector();n=dec.observe(y);assert v[y]==n;norm+=1
  else:n=dec.observe(y)
  z*=n
 G,s=P.graph(prefix);nums=B.raw(prefix);r,*_=J.relative(G,nums,None);true=F(math.prod(nums),1<<(64*len(prefix)))*r;assert z==true
 # Independent original root reference with its base consumer replaced, numerical display only.
 M=J.restore_provider(p,root,optimized=False);rr,gg=C.parse(b)
 def raw_base(y):
  q=C.slow(rr,gg,bytes(M.raw));v=1
  for i,k in C.PATH[y]:v*=q[i] if k else 256-q[i]
  return v/(1<<64)
 M.base=raw_base;lp=M.feed(prefix);exactlog=math.log(true.numerator)-math.log(true.denominator)
 print(json.dumps(dict(kind='CONTROL',tiny=exact_toy(),actual_prefix_bytes=len(prefix),activation_positions_checked=tests,all256_normalized=norm,exact_stream_batch_equal=True,relative_graph_stats=s,
  exact_numerator_bits=true.numerator.bit_length(),exact_denominator_bits=true.denominator.bit_length(),original_numeric_reference_log_difference=lp-exactlog,sec=time.perf_counter()-st)),flush=True)
def compiler_check(payload,root):
 a=J.restore_provider(payload,root,optimized=False);b=J.restore_provider(payload,root,optimized=True)
 w=(b'2',b'3',b'4');g=(a.F.op,)*2;u=a.op(w,g);v=b.op(w,g)
 for x in (b'',b'1',b'2'+bytes([a.F.marker])):assert u(x)==v(x)
 # Two differently bound closures must share immutable ticket table while preserving values.
 w2=(b'1',b'5',b'2');u=a.op(w2,g);v=b.op(w2,g)
 for x in (b'',b'3'+bytes([a.F.marker])):assert u(x)==v(x)
 assert b.compiler_counts['immutable_compiles']==1 and b.compiler_counts['actual_compositions']==2
 return dict(compiler_exact_equality=True,controls=5,counters=dict(b.compiler_counts))
if __name__=='__main__':check(Path(sys.argv[1]).read_bytes(),J.load_train(Path(sys.argv[2])),Path(sys.argv[3]))
