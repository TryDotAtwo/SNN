from fractions import Fraction as F
from collections import Counter
from random import Random
from itertools import product
from bank_layout_bound import before_byte,LogBounds
from bank_layout_codec import unrank_comp
from math import comb
from bank_layout_policy import Candidate,certified_choices,fixed_sparse_payload

def test():
    R=Random(20261231);n=0;cells=0
    for _ in range(100):
        C=tuple(R.randrange(0,4)for i in range(3));nS=sum(C);l=R.randrange(nS+1);h=R.randrange(l,nS+1);D=7;J=3;prior=(3,2,2)
        B=(F(1,6),F(1,3),F(1,2));P=(F(1,2),F(1,3),F(1,6));W=(2,3,2)
        rows=[];pooled=[]
        for y in range(3):
            a=((B[y],F(1)),(3*B[y],F(3)),(P[y],))
            p=(W[0]*(B[y]+C[y])/(1+nS)+W[1]*(3*B[y]+C[y])/(3+nS)+W[2]*P[y])/D
            rows.append((a,C[y],p));pooled.append(p)
        L=LogBounds.for_horizon(100,F(1,2));r,k=before_byte(rows,nS,l,h,D,prior,L,False)
        assert F(2)**k>=r**L.S and F(400,L.S)<=F(1,2)
        for c in product(*(range(x+1)for x in C)):
            a=sum(c)
            if not l<=a<=h:continue
            for j in range(comb(D-1,J-1)):
                w=unrank_comp(D,J,j)
                for y in range(3):
                    p=(w[0]*(B[y]+c[y])/(1+a)+w[1]*(3*B[y]+c[y])/(3+a)+w[2]*P[y])/D
                    assert p/pooled[y]<=r;cells+=1
        n+=1
    X=[Candidate('dense',(100,5),True),Candidate('sparse',(30,12),True),Candidate('pooled FIT',(20,8),False,1,'FIT'),Candidate('unknown',(10,None),True)]
    z=certified_choices(X,(40,20));assert [q[0].name for q in z['choices']]==['sparse']
    assert not certified_choices(X,(25,20))['choices']
    assert not certified_choices(X,(25,20),2,'future')['choices']
    assert certified_choices(X,(25,20),2,'FIT')['choices'][0][0].name=='pooled FIT'
    assert not certified_choices(X,(25,20),F(1,2),'FIT')['choices']
    a=fixed_sparse_payload(2965,23076,1<<20,256,9,256);b=fixed_sparse_payload(2817,22447,1<<20,256,9,256,5930)
    c=fixed_sparse_payload(2965,23076,1<<20,256,9,256,counter_bytes=4);d=fixed_sparse_payload(2817,22447,1<<20,256,9,256,5930,4)
    assert a['total']==136782 and b['total']==137976 and c['total']==162823 and d['total']==163240
    return dict(worst_next_controls=n,enumerated_cells=cells,payload_3={'identity':a,'pooled':b},payload_4={'identity':c,'pooled':d},status='PASS')
