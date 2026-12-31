from codec_projection import *
from behavior_quotient import *
from itertools import product
# Two semantic variables and three private codec alternatives with ties.
A=CostFactor((0,2),{(i,c):i+int(c==2)for i,c in product(range(2),range(3))})
B=CostFactor((1,2),{(j,c):j+int(c==1)for j,c in product(range(2),range(3))})
P,m=project_codec((2,2),(3,),(A,B));assert m['status'].startswith('complete')
for a in product(range(2),repeat=2):
 z=min(A.fees[a[0],c]+B.fees[a[1],c]for c in range(3));assert P.fee(a)==z
 c=P.codec(a)[0];assert A.fees[a[0],c]+B.fees[a[1],c]==z
D=DAG(((0,1),(0,1)));r=D.constant(True);Q=Quotient(D,(Observation(r,bool),),code_factors=P.factors)
for cap in range(4):
 q=Q.count_budget(cap)['counts'];assert sum(q.values())==sum(P.fee(a)<=cap for a in product(range(2),repeat=2))
# At cap1 three semantic versions have at least one encoding, while
# five physical encoding choices qualify; quantifier order matters.
assert sum(Q.count_budget(1)['counts'].values())==3
assert sum(A.fees[i,c]+B.fees[j,c]<=1 for i,j,c in product(range(2),range(2),range(3)))==5
print('codec projection PASS',m)
