from equivariant_streaming_attention import *
from random import Random
r=Random(10);U=((F(3,5),F(-4,5)),(F(4,5),F(3,5)));G=((F(1),F(0)),(F(0),F(1)));A=PolynomialAttention(U,G,1,1,1,F(1,1000),3);H=[]
for _ in range(10):
 k=tuple(F(r.randrange(-4,5),10)for i in range(2));j=r.randrange(3);v=tuple(F(i==j)for i in range(3));H.append((k,v));A.append(k,v)
 q=tuple(F(r.randrange(-4,5),10)for i in range(2));assert A.read(q)==direct_polynomial(U,G,H,q,A.degree)
print({'exact_steps':10,'degree':A.degree,'features':len(A.E),'sparse_edges':sum(map(len,A.T)),'relative_error_bound':str(A.error)})
