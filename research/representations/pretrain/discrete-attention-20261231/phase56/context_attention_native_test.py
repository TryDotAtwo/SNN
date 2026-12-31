from context_attention_raw import *
from certified_log_accumulation import log2_bounds
from random import Random
r=Random(8);N=80;C0=7;e=np.array([(r.randrange(C0),r.randrange(1,10),10)for i in range(N)],dtype=DT);y=np.array([r.randrange(2)for i in range(N)],dtype=np.uint8)
A,q,k,a,b,m=prep(e,y,C0);H=[0,0];W=[0,0]
for t,(x,z) in enumerate(zip(e,y)):
 c=int(x['ctx']);z=int(z);n=int(x['n1'])if z else int(x['d']-x['n1'])
 X=2*H[z]+int(q[c])*W[z];D=2*t+int(q[c])*sum(W)
 assert int(a[t])==(X*int(x['d'])if t else 1)and int(b[t])==(D*n if t else 1)
 H[z]+=1;W[z]+=int(k[c])
R=[F(int(x),int(y))for x,y in zip(a,b)];K=0
for width in (1,8,16,32):
 for t in (0,1,(1<<width)//2,(1<<width)-1):
  g=deriv(A,a,b,m,width,t);assert g is not None
  _,l,u,_=g;z=sum((x-1)/(1+F(t,1<<width)*(x-1))for x in R)
  assert l<=z<=u;K+=1
for width in (1,8,16,32):
 t=(1<<width)//2;T=table_for(6,45);l,u=score(A,a,b,width,t,11,T)
 P=F(1)
 for x in R:P*=1+F(t,1<<width)*(x-1)
 p0,p1=log2_bounds(P.numerator,45);q0,q1=log2_bounds(P.denominator,45)
 assert l<=F(p0-q1,1<<45)-88<=F(p1-q0,1<<45)-88<=u
best,s=optimize(A,a,b,m,len(prefix_wire(q,k)),seconds=None,max_table_bytes=16*4097)
print({'derivative_controls':K,'score_controls':4,'proposal_contexts':C0,'gate_status':s['status'],'chosen':(best[0],best[1]),'bank_bytes':len(prefix_wire(q,k))})
