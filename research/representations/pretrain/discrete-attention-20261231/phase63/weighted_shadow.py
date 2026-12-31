"""Diagnostic: exact unnormalized mass carried by derivations whose EVERY
internal pair has a stored learned operation (row and/or viability).
No semantic/proof truth claim; separate from proper full output support."""
from weighted_composition_chart import WeightedRules
from fractions import Fraction as F
class Shadow(WeightedRules):
    def add_product(self,Z,A,B):
        # All untouched defaults omitted, nonnegative stored pairs only.
        base=0
        for a,b,sigma,T in self.rows:
            w=A[a]*B[b]
            if not w:continue
            if T is None:base+=w*sigma*self.G
            elif T[0]==0:
                _,y,g=T;base+=w*sigma*(self.G-g);Z[y]+=w*sigma*g*self.d
            else:
                for j,q in enumerate(T[1]):Z[j]+=w*q
        for j,q in enumerate(self.B):Z[j]+=base*q
def shadow(W,d):
    A=WeightedRules(W);B=Shadow(W);C=A.C;V=[0]*C;U=[0]*C
    for w,n in d:
        a,b=A.word(w),B.word(w)
        for j in range(C):V[j]+=n*a[j];U[j]+=n*b[j]
    assert all(0<=a<=b for a,b in zip(U,V))and sum(V)>0
    return dict(full=tuple(F(x,sum(V))for x in V),learned_mass=tuple(F(x,sum(V))for x in U))
if __name__=='__main__':
 from binary_composition_learning import Model,normalize
 from weighted_composition_chart import Weighted
 M=Model((b'a',b'b'),normalize((1,1)),{(0,1):(0,2,(0,3))});W=Weighted(M,{(1,0):1})
 q=shadow(W,(((0,1),2),((1,1),1)));assert sum(q['learned_mass'])<1 and sum(q['full'])==1
 print('PASS exact shadow subset')
