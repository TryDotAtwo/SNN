from implicit_equivariant_attention import *
from equivariant_streaming_attention import direct_polynomial
U=((F(3,5),F(-4,5)),(F(4,5),F(3,5)));G=((F(1),F(0)),(F(0),F(1)))
A=QuantizedImplicitAttention(U,G,1,1,1,F(1,1000),3,max_basis=15,round_tv=F(1,1000))
k=(F(1,2),F(0));H=[];mx=F(0);q=(F(1,3),F(1,4))
for t in range(20):
 v=tuple(F((t+j)%3+1,6)for j in range(3));H.append((k,v));A.append(k,v)
 x=A.read(q);y=direct_polynomial(U,G,H,q,A.p);e=sum(abs(a-b)for a,b in zip(x,y))/2;assert e<=A.round_tv;mx=max(mx,e);k=mv(U,k)
assert mx>0
print({'steps':20,'p':A.precision,'max_tv':float(mx),'bound':str(A.round_tv)})
