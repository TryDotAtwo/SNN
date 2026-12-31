import base64,hashlib,struct,math,json,time
from fractions import Fraction as F
from functools import reduce
def inspect(w):
 assert hashlib.sha256(w).hexdigest()=='de61cd6c051ed784ef95395c9315cb340ddd841e6f25e148b684c30cdf528c37'
 n=struct.unpack_from('<H',w,4)[0];a=w[6:6+n];S,C=struct.unpack_from('<HH',w,6+n);K=n+(n<256);p=10+n
 def read(rows,cols):
  nonlocal p
  N=rows*cols;raw=w[p:p+(N+1)//2];p+=(N+1)//2;q=[(v>>s)&15 for v in raw for s in (0,4)][:N]
  a=[[1<<v for v in q[i*cols:(i+1)*cols]] for i in range(rows)];return a,[sum(z) for z in a]
 E,e=read(S,K);G,g=read(K,C);T,t=read(C*S,S);P,pi=read(1,S);assert p==len(w)
 # One exact common denominator per source state for all operator rows.
 L=[math.lcm(*(t[o*S+i] for o in range(C))) for i in range(S)]
 U=[[[v*(L[i]//t[o*S+i]) for v in T[o*S+i]] for i in range(S)] for o in range(C)]
 mn=F(min(P[0]),pi[0]);mw=('pi',P[0].index(min(P[0])));R=F(1);rw=None
 taus=[]
 for x in range(K):
  A=[[sum(G[x][o]*U[o][i][j] for o in range(C)) for j in range(S)] for i in range(S)]
  for i in range(S):
   for j in range(S):
    v=F(A[i][j],g[x]*L[i])
    if v<mn:mn=v;mw=(x,i,j)
  Rx=F(1)
  for i in range(S):
   for k in range(i):
    lo=hi=0
    for j in range(1,S):
     if A[i][j]*A[k][lo] < A[i][lo]*A[k][j]:lo=j
     if A[i][j]*A[k][hi] > A[i][hi]*A[k][j]:hi=j
    z=F(A[i][hi]*A[k][lo],A[k][hi]*A[i][lo])
    if z>Rx:Rx=z
    if z>R:R=z;rw=(x,i,k,hi,lo)
  taus.append((math.sqrt(float(Rx))-1)/(math.sqrt(float(Rx))+1))
 H=math.isqrt(R.numerator//R.denominator)
 if H*H*R.denominator<R.numerator:H+=1
 tu=F(H-1,H+1)
 # Conservative rational bound dH grid distortion <=2 rho/(1-rho).
 B=0
 while mn*(1<<B)<1:B+=1
 exp_bits=B.bit_length()
 out=[]
 for eps in (F(1),F(1,10),F(1,100),F(1,1000)):
  alpha=(1-tu)*eps;d=(2+alpha)/(mn*alpha);D=(d.numerator+d.denominator-1)//d.denominator
  b=(D-1).bit_length();grid=1<<b
  assert F(2,1)/(mn*grid-1)<=alpha
  mb=1+1/alpha;ceil_mb=(mb.numerator+mb.denominator-1)//mb.denominator
  bits_mantissa=(ceil_mb-1).bit_length();assert F(1,(1<<bits_mantissa)-1)<=alpha
  out.append(dict(epsilon_nats=str(eps),min_D=D,power2_D=grid,bits_each=b,posterior_bits_all=S*b,posterior_bits_omit_last=(S-1)*b,dyadic_mantissa_bits=bits_mantissa,dyadic_exponent_bits=exp_bits,dyadic_posterior_bits=S*(bits_mantissa+exp_bits)))
 return {'sha':hashlib.sha256(w).hexdigest(),'S':S,'C':C,'K':K,'min_p_rational':str(mn),'min_p_float':float(mn),'min_witness':mw,'cross_ratio_rational':str(R),'cross_ratio_float':float(R),'cross_witness':rw,'tau_float':(math.sqrt(float(R))-1)/(math.sqrt(float(R))+1),'tau_cert_upper':str(tu),'sqrt_R_ceil':H,'tau_min_across_x':min(taus),'tau_max_across_x':max(taus),'bounds':out,'transient_T_row_lcm_max_bits':max(x.bit_length() for x in L)}
if __name__=='__main__':
 import sys
 w=open(sys.argv[1],'rb').read();t=time.monotonic();r=inspect(w);r['seconds']=time.monotonic()-t;print(json.dumps(r,indent=2))
