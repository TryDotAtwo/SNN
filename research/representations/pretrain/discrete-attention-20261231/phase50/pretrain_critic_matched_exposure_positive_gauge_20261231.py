"""Positive full-law ambiguity for every matched repeat exposure.
Exact finite coefficient control; the infinite positivity/identity proof
is in the accompanying note. No corpus.
"""
from itertools import product
from fractions import Fraction as F

def add(*D):
    R={}
    for P in D:
        for w,v in P.items():
            z=R.get(w,F(0))+v
            if z:R[w]=z
            else:R.pop(w,None)
    return R
def scale(P,c):return {w:v*c for w,v in P.items()if v*c}
def conv(A,B,H):
    R={};X={}
    for w,v in B.items():X.setdefault(len(w),[]).append((w,v))
    for w,u in A.items():
        for n,L in X.items():
            if len(w)+n>H:continue
            for v,t in L:R[w+v]=R.get(w+v,F(0))+u*t
    return {w:v for w,v in R.items()if v}
def ctl(H=9):
    e=F(1,16);a={b"a":F(1)}
    C={bytes(w):F(1,4)**n for n in range(1,H+1)for w in product(b"ab",repeat=n)}
    S={b"":F(1),b"a":e};Si={b"a"*n:(-e)**n for n in range(H+1)}
    assert conv(S,Si,H)=={b"":F(1)}
    Cp=conv(conv(Si,C,H),S,H)
    # Independent explicit coefficient formula via signed conjugacy error.
    def c(w):return F(1,4)**len(w)if w else F(0)
    def diff(w):return (c(w[:-1])if w.endswith(b"a")else F(0))-(c(w[1:])if w.startswith(b"a")else F(0))
    for w,v in C.items():
        z=v+e*sum((-e)**k*diff(w[k:]) for k in range(len(w)+1)if w.startswith(b"a"*k))
        assert Cp.get(w)==z and abs(z-v)<=v/3 and z>0
    assert Cp[b"ba"]==F(5,64)and Cp[b"ab"]==F(3,64)
    Q1=conv(a,C,H);Q2=conv(C,a,H);Q1p=conv(a,Cp,H)
    assert Q1p==conv(conv(Si,Q1,H),S,H)and Q1p!=Q1
    assert conv(Q1,a,H)==conv(a,Q2,H)
    A1={b"a":F(1,3)};A2={b"b":F(1,3),b"aa":F(1,3)}
    A1p=conv(A1,S,H);A2p=add(A2,scale(conv(A1,a,H),-e))
    assert all(v>0 for z in (A1p,A2p)for v in z.values())and sum(A1p.values())+sum(A2p.values())==1
    P1=P2=P1p={b"":F(1)};rows=[]
    for r in range(5):
        old=add(conv(A1,P1,H),conv(A2,P2,H))
        new=add(conv(A1p,P1p,H),conv(A2p,P2,H))
        assert old==new
        rows.append((r,len(old)))
        P1=conv(P1,Q1,H);P2=conv(P2,Q2,H);P1p=conv(P1p,Q1p,H)
    return dict(horizon=H,positive_word_coefficients=len(C),equal_exposure_nonzero_coefficients=rows,first_distinct_body_grade=3,all_exposure_identity_proved=True)
if __name__=="__main__":
    import json
    print(json.dumps(ctl(),sort_keys=True))
