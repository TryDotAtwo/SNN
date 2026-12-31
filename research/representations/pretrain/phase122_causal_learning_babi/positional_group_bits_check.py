"""Constructed exact group selector, observable reduction and bit bound."""
from positional_group_bits import *
from itertools import product
A=mat(((1,1,F(1,4)),(0,1,F(1,2)),(0,0,1)))
M=minimize((A,inv(A)),((0,0,1),),((1,0,1),))
assert M.d==3
C=group_certificate(M.actions);assert C.status=='quasi-unipotent' and len(C.states)==1
B=polynomial_bound(C,M.insertions)
for T in range(6):
 bd=B.coordinates(T)
 for w in product(range(2),repeat=T):
  D=N=(F(0),)*M.d;age=[]
  for j,a in enumerate(w):
   age=[x+(1 if a==0 else -1)for x in age]+[0]
   D,N=realization_step(M,(D,N),action=a,insert=0,value=j%2)
  assert read(M,(D,N),0)==sum((1+F(x*x,4))*(j%2)for j,x in enumerate(age))/(1+sum(1+F(x*x,4)for x in age))
  assert all((x*bd['denominator']).denominator==1 and abs(x*bd['denominator'])<=bd['scaled_abs_bound']for x in D+N)
# Finite nonabelian action group actual permutation matrices.
P=mat(((0,1,0),(1,0,0),(0,0,1)));Q=mat(((0,0,1),(1,0,0),(0,1,0)))
C=group_certificate((P,Q),include_inverses=False);assert C.status=='quasi-unipotent' and len(C.states)==6
J=polynomial_bound(C,((1,0,0),));assert J.radical_norm==0
# Merely checking generators insufficient; hyperbolic product.
U=mat(((1,1),(0,1)));V=mat(((1,0),(1,1)))
D=group_certificate((U,V),include_inverses=False);assert D.status=='non-quasi-unipotent'
Z=ident(D.d)
for i in D.witness:Z=mm(Z,D.group_generators[i])
assert tr(Z)==D.trace and abs(D.trace)>D.d
# Archimedean-bounded exact positive rotational kernel; bad trace
# denominators rather than real norm growth.
R=mat(((1,0,0),(0,F(3,5),-F(4,5)),(0,F(4,5),F(3,5))))
K=minimize((R,inv(R)),((1,1,0),),((2,1,0),));assert K.d==3
C=group_certificate(K.actions);assert C.status=='non-quasi-unipotent' and C.trace.denominator>1
Z=ident(C.d)
for i in C.witness:Z=mm(Z,C.group_generators[i])
assert tr(Z)==C.trace
H=set()
for bits in product((0,1),repeat=5):
 d=n=(F(0),)*K.d
 for b in bits:d,n=realization_step(K,(d,n),action=0,insert=0,value=b)
 H.add(n)
assert len(H)==32
# Hidden expanding mode must not drive actual source decision.
K=minimize((mat(((2,0),(0,1))),),((1,1),),((0,1),));assert K.d==1 and K.actions[0]==((F(1),),)
assert group_certificate(K.actions).status=='quasi-unipotent'
assert group_certificate((P,Q),max_states=1).status=='unresolved'
assert group_certificate((P,),max_work=0).status=='unresolved'
print('PASS exact general trace selector, log bound',B.coordinates(1024),'finite group6; bad positive product & rational rotation; quotient hidden')

# Actual rational precision budget arithmetic, no approximate
# model quality claim. Telescoping step precision O(log time).
t=taylor_menu(F(2),F(1,100));assert t['tail_bound']<=F(1,100)*t['weight_lower']
G,ep=approximate_budget(11,F(5),F(3),t['weight_lower'],F(1),F(1,20))
assert 2*(2*ep)/(1-2*ep)==F(1,20)
assert sum(G.step(j)['matrix_op_error']for j in range(1,100))<G.matrix_total
assert sum(G.step(j)['state_round_error']for j in range(1,100))<G.round_total
print('approx budget',t['degree'],G.step(1024)['state_grid_bits'],G.state_bits(1024,1024))

