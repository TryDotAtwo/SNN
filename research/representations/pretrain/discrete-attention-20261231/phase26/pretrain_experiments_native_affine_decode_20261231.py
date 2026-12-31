"""Exact MCG1 streaming and independent overlap+local-mixture posterior controls."""
import sys,math,json,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import native_affine as N
import joint_native as J
import shared_decode as C
class Decoder:
 def __init__(self,cp,root):
  b,p=N.unpack(cp);self.B=J.Base(b);self.ac=self.B.ac;self.P=N.Native(p,root) if p else None;self.reset()
 def reset(self):
  self.raw=bytearray();self.state=self.ac['root'];self.boundary=F(1);self.open=[];self.cache=None
  if self.P:self.P.M.reset()
 def q(self):return self.ac['bos'] if not self.raw else self.ac['oq'][self.ac['out'][self.state]]
 def ordinary(self):
  a,d,_,_=self.P.local() if self.P else (F(1),{},0,0);return [a*F(x,1<<64)+d.get(y,F(0)) for y,x in enumerate(C.numerators(bytes(self.q())))]
 def starts(self):
  if self.cache is None:
   r,A=self.P.spans(bytes(self.raw)) if self.P else (F(1),[]);self.cache=(self.boundary*r,self.open+[(self.boundary*g,f,d,b'',F(1))for j,g,f,d in A if self.boundary*g])
  return self.cache
 def vector(self):
  a,T=self.starts();p=[a*x for x in self.ordinary()]
  for w,f,d,x,q in T:
   for y in range(256):
    z=f(x+bytes([y]))
    if z:p[y]+=w*z/q
  assert min(p)>0 and sum(p,F(0))==1;return p
 def observe(self,y):
  a,T=self.starts();q=self.q();n=1
  for p,b in C.PATH[y]:
   k=int(q[p]);n*=k if b else 256-k
  c,d,_,_=self.P.local(y) if self.P else (F(1),F(0),0,0);bound=a*(c*F(n,1<<64)+d);new=[]
  for w,f,d,x,q in T:
   x=x+bytes([y]);z=f(x)
   if not z:continue
   m=w*z/q
   if x.endswith(d):bound+=m
   else:new.append((m,f,d,x,z))
  z=bound+sum((w for w,*_ in new),F(0));assert z>0
  self.boundary=bound/z;self.open=[(w/z,*x)for w,*x in new];self.state=int(self.ac['go'][self.state,y]);self.raw.append(y);self.cache=None
  if self.P and self.P.M.TO:self.P.M.TO.observe(y)
  return z
def factors_probability(factors):
 z=F(1)
 for n,k in factors.items():
  if k:z*=F(n)**(-k)
 return z
def toy():
 nums=[1<<63,1<<62,1<<61];L=[(0,F(1,2),F(1,2)),(2,F(3,4),F(0))];defs={0:F(1,2),1:F(3,4)};E=[(0,2,F(1,4),0,False),(1,3,F(1,8),1,True)]
 G=(L,defs,E);z,W,v=N.affine(G,nums,256);A={p:(a,d)for p,a,d in L};paths=[]
 def visit(i,p,S):
  if i==3:paths.append((p,S));return
  a,d=A.get(i,(F(1),F(0)));r=defs.get(i,F(1));visit(i+1,p*r*a*F(nums[i],1<<64),S+[i])
  if d:visit(i+1,p*r*d,S)
  for q,e,c,j,t in E:
   if q==i:visit(e,p*c,S)
 visit(0,F(1),[]);P=sum((p for p,S in paths),F(0));assert P==F(math.prod(nums),1<<(3*64))*factors_probability(z)
 for i in range(3):
  w=sum((p for p,S in paths if i in S),F(0))/P;assert int(W[i])==N.round_ticket(w,256)
 return dict(exact_local_and_span_paths=len(paths),exact_total_probability=True,exact_posterior_base_tickets=True)
def check(cp,D,root,want_hit=False):
 st=time.perf_counter();b,p=N.unpack(cp);assert p;M=N.Native(p,root);chosen=None
 for d in D:
  g,v=M.compile(d)
  sites=[p for p,a,z in g[0] if z>0 or not want_hit]
  if sites:
   chosen=(d,sites[0]);break
 assert chosen;d,pos=chosen;raw=d[:pos+1];dec=Decoder(cp,root);total=F(1);norm=0
 for i,y in enumerate(raw):
  if i in (0,pos):
   v=dec.vector();r=dec.observe(y);assert v[y]==r;norm+=1
  else:r=dec.observe(y)
  total*=r
 G,v=M.compile(raw);nums=J.Base(b).raw(raw);z,_,_=N.affine(G,nums,None);truth=F(math.prod(nums),1<<(64*len(raw)))*factors_probability(z);assert total==truth
 # Original deployed provider state chronology + independent numerical raw-base substitution.
 R=N.restore(p,root);rr,gg=C.parse(b)
 def mbase(y):
  q=C.slow(rr,gg,bytes(R.raw));n=1
  for i,k in C.PATH[y]:n*=q[i] if k else 256-q[i]
  r=n/(1<<64)
  if R.TO:
   for i,(x,g) in enumerate(R.TO.offers()):
    a=g*R.k[i]/256;r=(1-a)*r+a*(x==y)
  return r
 R.base=mbase;lp=R.feed(raw);exactlog=math.log(truth.numerator)-math.log(truth.denominator)
 print(json.dumps(dict(kind='CONTROL',toy=toy(),exact_stream_batch_equal=True,actual_prefix_bytes=len(raw),all256_normalized=norm,actual_graph=v,exact_numerator_bits=truth.numerator.bit_length(),exact_denominator_bits=truth.denominator.bit_length(),original_reference_log_difference=lp-exactlog,sec=time.perf_counter()-st)),flush=True)
if __name__=='__main__':check(Path(sys.argv[1]).read_bytes(),J.load_train(Path(sys.argv[2])),Path(sys.argv[3]))
