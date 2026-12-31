"""Independent exact rational tiny edit-path and FB oracle (no corpus)."""
import ctypes as ct,functools,random,collections,json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
P=ct.c_void_p
L=ct.CDLL(str(Path(__file__).resolve().parent/'libedit.so'))
L.edit_eval.argtypes=[P,P,P,ct.c_int,P,P,P,ct.c_int,ct.c_int,ct.c_int,ct.c_int,P,P,P,P];L.edit_eval.restype=ct.c_int
D,C,I,R,T,J=range(6)
def oracle(x,y,bn,rows,rm,end):
 m=len(x);n=len(y)
 @functools.lru_cache(None)
 def f(i,t):
  row=rows[rm[x[i]] if i<m else end];s=sum(row)
  c=y[t];B=F(bn[t],1<<64);terms=[]
  if i<m:terms.append((D,F(row[D],s),i+1,t))
  if c==254:terms.extend([(T,F(row[T],s),None,None),(I,B*F(row[I],s),None,None),(R,B*F(row[R],s),None,None)])
  else:
   terms.append((I,B*F(row[I],s),i,t+1))
   if i<m:
    terms.append((R,B*F(row[R],s),i+1,t+1))
    if x[i]==c:
     terms.append((C,F(row[C],s),i+1,t+1))
     targets=[k+1 for k,b in enumerate(x)if b==c]
     terms.extend((J,F(row[J],s*len(targets)),k,t+1)for k in targets)
  z=F(0);counts=collections.defaultdict(F)
  for op,w,j,v in terms:
   if not w:continue
   a,A=f(j,v)if j is not None else(F(1),{})
   z+=w*a
   for k,u in A.items():counts[k]+=w*u
   counts[(x[i]if i<m else 256,op)]+=w*a
   if op in(I,R):counts[('bg',t)]+=w*a
  return z,counts
 return f(0,0)
def frac(m,e):return F(int(m)<<int(e))if e>=0 else F(int(m),1<<-int(e))
def ptr(a):return P(a.ctypes.data)
rng=random.Random(20261231)
err=0.;width=0.;N=96
for _ in range(N):
 x=bytes(rng.randrange(3)+65 for j in range(rng.randrange(6)));y=bytes(rng.randrange(4)+65 for j in range(rng.randrange(6)))+b'\xfe'
 bn=[rng.randrange(1,1<<64)for c in y];rs=[]
 for j in range(4):rs.append([rng.randrange(1,17)for k in range(5)]+[rng.choice([0,rng.randrange(1,17)])])
 rs.append([0,0,rng.randrange(1,17),0,rng.randrange(1,17),0])
 rm=[rng.randrange(4)for j in range(256)];E,ec=oracle(x,y,bn,rs,rm,4)
 g=rng.randrange(257);B=F(1)
 for u in bn:B*=F(u,1<<64)
 rho=F(g,256)*E/((1-F(g,256))*B+F(g,256)*E)
 raw=np.frombuffer(x+b'\xff'+y,np.uint8);b=np.asarray([1]*(len(x)+1)+bn,np.uint64)
 lengths=np.asarray([len(raw)],np.uint32);slen=np.asarray([len(x)],np.uint32);r=np.asarray(rs,np.uint8);m=np.asarray(rm,np.uint16)
 M=np.empty(1,np.uint64);K=np.empty(1,np.int64);co=np.empty((257,6),np.float64);w=np.empty(len(raw),np.float64);out=[]
 for mode in (-1,1,0):
  status=L.edit_eval(ptr(raw),ptr(lengths),ptr(slen),1,ptr(b),ptr(r),ptr(m),len(rs),4,g,mode,ptr(M),ptr(K),ptr(co),ptr(w))
  assert status==0,status;out.append(frac(M[0],K[0]))
 assert out[0]<=E<=out[1],(out[0],E,out[1]);width=max(width,float((out[1]-out[0])/E))
 for b in range(257):
  for j in range(6):
   v=float(rho*ec.get((b,j),0)/E);err=max(err,abs(v-co[b,j]))
 for t in range(len(y)):
  v=float(1-rho+rho*ec.get(('bg',t),0)/E);err=max(err,abs(v-w[len(x)+1+t]))
assert err<=32*np.finfo(float).eps
print(json.dumps({'trials':N,'max_relative_outward_width':width,'max_expected_count_or_base_weight_abs_error':err,'roundcheck':L.roundcheck()}))

