from fractions import Fraction as F
from itertools import product
from collections import Counter
def test():
    common=[F(1,7),F(2,7),F(4,7)];pa=[F(1,4),F(2,4),F(1,4)];pb=[F(1,2),F(1,3),F(1,6)];cases=0
    for Aj,Bj,eta in product(range(8),range(8),(F(-1),F(-1,4),F(0),F(1,2),F(1))):
        A=lambda i:bool((Aj>>i)&1);B=lambda i:bool((Bj>>i)&1)
        d=sum(p-q for i,(p,q) in enumerate(zip(pa,pb)) if A(i));b=sum(p for i,p in enumerate(common) if B(i))
        law=[p*(1+eta*d*(B(i)-b)) for i,p in enumerate(common)]
        got=[F(0)]*3;changed=F(0)
        for i,j,x,y in product(range(3),repeat=4):
            a=int(A(i))-int(A(j));sgn=eta*a
            chosen=y if sgn and B(x)!=(sgn>0) and B(y)==(sgn>0) else x
            w=pa[i]*pb[j]*common[x]*common[y]
            got[x]+=w*(1-abs(sgn));got[chosen]+=w*abs(sgn)
            if chosen!=x:changed+=w*abs(sgn)
        assert got==law and sum(law)==1
        tv=sum(abs(p-q) for p,q in zip(common,law))/2
        assert tv==abs(eta*d)*b*(1-b) and changed>=tv
        cases+=1
    return cases
if __name__=='__main__':print(test())
