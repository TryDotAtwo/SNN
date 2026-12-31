from reachable_affine_compiler import *
from signed_hankel_native import compile_native,ellipsoid_positive,wire,read
A=(0,1);alpha=(F(1),F(0));omega=(F(1),F(1))
M=(((F(0),F(1,4)),(F(1,2),F(0))),((F(1,4),F(0)),(F(0),F(1,8))))
B,s=affine_maps((A,alpha,M,omega))
assert B==(((F(0),F(1)),(F(1),F(0))),((F(1),F(0)),(F(0),F(1))))
C,z=compile_native((A,alpha,M,omega));assert C is not None and ellipsoid_positive(C)
q=wire(C);assert read(q)==C
print(s,z,len(q))
