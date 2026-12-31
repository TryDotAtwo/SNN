"""Exact varying-key-width arbitrary hard byte cap counterexample."""
from typed_binding_operation import *
S=Schema((129,),((0,),),(None,b'x'))
L=object.__new__(PointLedger)
L.S=S;L.gate=(1,1);L.bit_cap=None
L.E=((0,(0,)),(0,(128,)),(0,(1,)),(0,(2,)))
L.V=((F(1),F(2*2**16)),(F(1),F(3*2**24)),(F(1),F(1,2**200)),(F(1),F(1,2**200)))
L.cache={};C=(Column(0,(0,)),);P=(0,1,2,3)
f=len(Model(b'B',S,C,0,(),L.gate).wire())-1;T=Meter(10000,10000)
X,z,_=best_rows(b'B',L,C,P,f+2,T);best=F(0)
for R in product(range(2),repeat=4):
    for d in range(2):
        M=Model(b'B',S,C,d,tuple(sorted(((e[1],v)for e,v in zip(L.E,R)if v!=d))),L.gate);fee=len(M.wire())-1
        if fee<=f+2:best=max(best,L.raw(M)/F(1<<(8*fee)))
assert z==best and X.rows==(((0,),1),)and T.S['row_knapsack_transitions']>0
print('hard cap exact knapsack PASS',X.rows,T.S)
