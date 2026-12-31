from pretrain_architecture_active_raw_20261231 import *
from pretrain_architecture_raw_relation_fit_20261231 import Context,hit,factors
from fractions import Fraction as F
N=0
for src,q in ((b'ababa',b'abz'),(b'aaaaa',b'aa'),(b'abcab',b'cab')):
    D=ActiveDoc(src,q);C=Context(src,q,Tok(),0)
    for cues in ({(0,b''):1},{(1,b'a'):2},{(0,b'b'):1,(1,b''):3},{(0,b'not'):1}):
        P=Params(Tok(),0,(1,1),0,1,cues=cues,sigma=F(3,4))
        A=D.prepare(P);assert A.same==hit(C,P,'zero')['hit']
        assert A.direct()==hit(C,P,'one')['hit']
        assert A.global_hit()==hit(C,P,'global')['hit']
        assert A.multi()['hit']==hit(C,P,'multi')['hit']
        if A.W:assert A.lifted()['hit']==A.sparse()['hit']
        N+=1
print('active all-span exact vs full',N)

