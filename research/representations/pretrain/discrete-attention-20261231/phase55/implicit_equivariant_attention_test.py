from implicit_equivariant_attention import *
from equivariant_streaming_attention import direct_polynomial
from random import Random
r=Random(1);U=((F(3,5),F(-4,5)),(F(4,5),F(3,5)));G=((F(1),F(0)),(F(0),F(1)))
# Degree7, fixed circle restriction has at most 2p+1 Fourier directions.
A=ImplicitAttention(U,G,1,1,1,F(1,1000),3,max_basis=15,max_direct=100)
H=[];k=(F(1,2),F(0));N=0
for t in range(12):
 if t==8:k=(F(1,4),F(0))
 j=r.randrange(3);v=tuple(F(i==j)for i in range(3));A.append(k,v);H.append((k,v))
 q=tuple(F(r.randrange(-4,5),10)for i in range(2));assert A.read(q)==direct_polynomial(U,G,H,q,A.p);N+=1
 k=mv(U,k)
print({'exact_steps':N,'degree':A.p,'full_features':A.D,'actual_basis':len(A.B.V),'direct_residuals':len(A.direct),'sparse_structural_cap':A.cap})
# Same fixed menu, new certified physical rounding comparison only.
A=QuantizedImplicitAttention(U,G,1,1,1,F(1,1000),3,max_basis=15,max_direct=100,round_tv=F(1,1000))
Q=[];mx=F(0)
for k,v in H:
 A.append(k,v);Q.append((k,v));q=(F(1,3),F(1,4));x=A.read(q);y=direct_polynomial(U,G,Q,q,A.p)
 e=sum(abs(a-b)for a,b in zip(x,y))/2;assert e<=A.round_tv;mx=max(mx,e)
print({'rounded_steps':len(Q),'fractional_precision':A.precision,'actual_max_tv':float(mx),'certified_tv':str(A.round_tv),'state_entries':len(A.S)*3,'whole_history_direct_residuals':len(A.direct)})
