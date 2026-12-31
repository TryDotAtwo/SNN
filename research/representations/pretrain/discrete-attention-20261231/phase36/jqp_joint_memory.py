"""Exact composition of transferred APQ rounded raw memory and frozen JCG
native renewal. Shared raw history is observed independently of latent path.
Four physical outer arms on the same already-used FIT documents; no refit."""
import sys,math,json,time,hashlib,struct,collections
from pathlib import Path
from fractions import Fraction as F
import joint_native as J
from lazy_apx import Decoder as APX
from math import lcm,gcd
class APQ(APX):
 def __init__(self,base,mod):
  assert mod[:4]==b'APQ1' and struct.unpack_from('<H',mod,4)[0]==256
  # Same checkpoint provider codec, APQ explicit rounded update below.
  super().__init__(b'IAC1'+struct.pack('<I',len(base))+base+b'APX1'+mod[6:])
 def observe(self,y):
  q,W,R,_=self.scales();B,_=self.raw_base();P=[]
  for j in range(len(W)):
   if j in self.P:p=self.P[j].factor(y)
   else:
    A,L,G,d=R[j];p=F(A*B[y]+L*self.C[q][y]+G*self.Y[y],d<<64)
   P.append(p)
  M=lcm(*(p.denominator for p in P));f=[w*p.numerator*(M//p.denominator)for w,p in zip(W,P)]
  tot=sum(f);K=len(f);z=[((257-K)*x+tot-1)//tot for x in f];n=sum(z)
  assert n<=256 and min(z)>0
  while n<256:
   k=0
   for j in range(1,K):
    if z[j]*f[k]<z[k]*f[j]:k=j
   z[k]+=1;n+=1
  assert max(z)<256 and all(a*tot>=(257-K)*b for a,b in zip(z,f))
  self.W[q]=bytearray(z);self.N[q]+=1;self.C[q][y]+=1;self.Y[y]+=1
  for p in self.P.values():p.observe(y)
  self.state=int(self.ac['go'][self.state,y]);self.t+=1;self.ppm_cache.clear();self.cached=None
  return F(tot,256*M),F(B[y],1<<64)
def round_add(u):
 K=len(u)
 if K==1:return None,0.
 if K>256:return None,None
 s=257-K;z=[(s*a.numerator+a.denominator-1)//a.denominator for a in u]
 for _ in range(256-sum(z)):
  j=min(range(K),key=lambda j:(F(z[j],256)-u[j],j));z[j]+=1
 assert sum(z)==256 and all(0<t<=255 and F(t,256)>=F(s,256)*x for t,x in zip(z,u))
 return bytearray(z),math.log2(256/s)
class Outer:
 def __init__(self,P):
  self.P=P;self.reset()
 def reset(self):
  self.raw=bytearray();self.coord=[];self.W=[[F(1)],[F(1)],[F(1)],[F(1)]];self.rounded=[None,None,None,None];self.maxK=0;self.rounds=[0]*4;self.fallback=[0]*4;self.regret=[0.]*4
 def weights(self,i):
  if i%2 and self.rounded[i] is not None:return [F(t,256)for t in self.rounded[i]]
  return self.W[i]
 def step(self,y,p_old,p_apq,check=False):
  r,L=self.P.exact_starts(bytes(self.raw))if self.P else (F(1),[])
  base=[p_old,p_old,p_apq,p_apq]
  if not self.coord and not L:
   self.raw.append(y);return base
  weights=[self.weights(i)for i in range(4)]
  V=[[w[0]*r*p]for w,p in zip(weights,base)]
  for i,w in enumerate(weights):V[i]+=w[1:]+[w[0]*g for j,g,f,d in L]
  coords=self.coord+[(f,d,b'',F(1))for j,g,f,d in L]
  after=[];out=[[a[0]]for a in V]
  for j,(f,d,p,q)in enumerate(coords):
   x=p+bytes([y]);z=f(x)
   if not z:continue
   g=z/q
   if x.endswith(d):
    for i in range(4):out[i][0]+=V[i][j+1]*g
   else:
    after.append((f,d,x,z))
    for i in range(4):out[i].append(V[i][j+1]*g)
  self.coord=after;probs=[];K=len(after)+1;self.maxK=max(K,self.maxK)
  for i,a in enumerate(out):
   n=sum(a);assert n>0 and min(a)>0;probs.append(n);u=[t/n for t in a]
   if i%2:
    ids,bound=round_add(u)
    self.rounded[i]=ids
    if K==1:self.W[i]=[F(1)]
    elif bound is None:self.W[i]=u;self.fallback[i]+=1
    else:self.W[i]=None;self.regret[i]+=bound;self.rounds[i]+=1
   else:self.W[i]=u
  self.raw.append(y);return probs
class Product:
 def __init__(self):self.a=[]
 def mul(self,x):
  if x==1:return
  j=0
  while j<len(self.a)and self.a[j]is not None:x*=self.a[j];self.a[j]=None;j+=1
  if j==len(self.a):self.a.append(x)
  else:self.a[j]=x
 def product(self):return math.prod(x for x in self.a if x is not None)
class Ratio:
 def __init__(self):self.a=Product();self.b=Product();self.n=0
 def add(self,x,y):
  if x==y:return
  f=x/y;self.a.mul(f.numerator);self.b.mul(f.denominator);self.n+=1
 def finish(self,wire):
  a=self.a.product();b=self.b.product();raw=(a>b)-(a<b)
  if wire>=0:a<<=8*wire
  else:b<<=-8*wire
  return dict(events=self.n,raw_gain_sign=raw,paid_gain_sign=(a>b)-(a<b),wire_gain_bytes=wire,product_numerator_bits=a.bit_length(),product_denominator_bits=b.bit_length())
def pack(base,p,m,mode):return b'JQP1'+struct.pack('<IIIB',len(base),len(p),len(m),mode)+base+p+m
def main(tmp,root,mod):
 st=time.perf_counter();cp=(tmp/'joint.bin').read_bytes();base,p=J.unpack(cp);P=J.Offers(p,root);D=J.load_train(tmp)
 assert hashlib.sha256(b''.join(D)).hexdigest()=='f91760a8269e95e0e281fa0421787dcf8b11392c93bd74d2628f150b801f5108'
 module=Path(mod).read_bytes();assert hashlib.sha256(module).hexdigest()=='641e50278699b1f7cad1ea9e5676fcd867ce3b4ff554109d1d9b06511b14eb0d'
 decoder=APQ(base,module);outer=Outer(P);strong=J.Base((tmp/'base.bin').read_bytes());full=J.pack(base,p);qold_wire=len(cp)+2 # fixed outer D field, same declared additive law
 jqe=pack(base,p,module,0);jqr=pack(base,p,module,1);apq_wire=8+len(base)+len(module)
 wires=[len(cp),qold_wire,len(jqe),len(jqr),apq_wire,(tmp/'base.bin').stat().st_size]
 # Compare actual paid gains on observed path. Ratios cancel common history.
 R=[Ratio()for _ in range(4)];B=[0.]*6;N=0;maxK=0;rounds=[0]*4;fallback=[0]*4;reg=[0.]*4;max_inner=0;max_ppm=0;max_counts=0
 for t,d in enumerate(D):
  decoder.reset();outer.reset();ss=strong.raw(d)
  for y,snum in zip(d,ss):
   pa,pb=decoder.observe(y);v=outer.step(y,pb,pa);ps=v+[pa,F(snum,1<<64)]
   for i,z in enumerate(ps):B[i]+=math.log2(z.denominator)-math.log2(z.numerator)
   R[0].add(v[2],pa);R[1].add(v[3],pa);R[2].add(v[3],v[1]);R[3].add(v[3],ps[5]);N+=1
  maxK=max(maxK,outer.maxK);max_inner=max(max_inner,sum(len(x)for x in decoder.W.values()));max_ppm=max(max_ppm,sum(len(p.r)*12 for p in decoder.P.values()));max_counts=max(max_counts,sum(len(v)for v in decoder.C.values()))
  for i in range(4):rounds[i]+=outer.rounds[i];fallback[i]+=outer.fallback[i];reg[i]+=outer.regret[i]
  if t%100==99:print(json.dumps(dict(progress=t+1,bytes=N,wall=time.perf_counter()-st)),flush=True)
 result=dict(scope='original already-used 513 FIT documents only; no refit or diagnostic',docs=len(D),bytes=N,base_sha=hashlib.sha256(base).hexdigest(),provider_sha=hashlib.sha256(p).hexdigest(),apq_module_sha=hashlib.sha256(module).hexdigest(),names=['JCG exact','JCG rounded additive','JQP exact outer','JQP rounded additive','APQ standalone','strong raw CGM'],bits=B,bpb=[x/N for x in B],wire_bytes=wires,complete_bits=[x+8*w for x,w in zip(B,wires)],outer_max_support=maxK,outer_rounds=rounds,outer_fallbacks=fallback,outer_regret_display_bits=reg,inner_peak_touched_ticket_bytes=max_inner,inner_full_ticket_bytes=decoder.K*len(decoder.E),ppm_peak_used_bytes=max_ppm,ppm_cap_bytes=sum(p.cap*12 for p in decoder.P.values()),inner_peak_sparse_count_entries=max_counts,precertificate_sec=time.perf_counter()-st)
 result['exact_paid']={name:r.finish(w)for name,r,w in zip(['JQPexact_vs_APQ','JQProunded_vs_APQ','JQProunded_vs_JCGrounded','JQProunded_vs_strong_raw'],R,[wires[4]-wires[2],wires[4]-wires[3],wires[1]-wires[3],wires[5]-wires[3]])}
 result['complete_sec']=time.perf_counter()-st
 Path('JQP1_exact_outer.bin').write_bytes(jqe);Path('JQP1_rounded_outer.bin').write_bytes(jqr)
 Path('jqp_joint_memory_fit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
