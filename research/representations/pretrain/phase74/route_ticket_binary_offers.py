"""Exact finite binary ULEB ticket row auxiliary offers for FRM-style
single fixed availability set; no corpus/session access.

All nonuniform primitive rows have two ULEB fields plus constant
framing; uniform default and one-hots offered separately. Derive the
byte cap from actual posterior count mass and 8-bit byte price, not
a guessed denominator. Exact conditional auxiliary optimizer only;
whole raw score still required.
"""
from fractions import Fraction as F
from math import gcd
from ctw_quant_row import predecessor
from shared_route_tickets import ul
from collections import Counter

def normalize(v):
    g=gcd(*v);return tuple(x//g for x in v)

def binary_offers(count0,count1):
    a,b=F(count0),F(count1)
    if min(a,b)<0:raise ValueError('nonnegative posterior counts')
    V={(1,1),(1,0),(0,1)};N=a+b;S=Counter()
    if not a or not b:return tuple(sorted(V)),dict(pure=True,rectangles=0,offers=len(V))
    p=b/N;D=2
    # q_y≥(1−1/D) empirical p_y. Regret≤N log2(D/(D−1))
    # <2N/(D−1)<8, so every extra byte beyond this actual row
    # cannot repay itself on the auxiliary.
    while 2*N>=8*(D-1):D*=2
    r=p*(D-1);x=max(1,min(D-1,-(-r.numerator//r.denominator)))
    w=normalize((D-x,x));V.add(w);B=sum(map(ul,w))
    # Any row with more than B ULEB bytes is strictly dominated
    # unless its different structural code is cheaper (caller must
    # handle that explicitly; exact FRM one-row structure is fixed).
    ratio=b/a
    for i in range(1,B):
        for j in range(1,B-i+1):
            A=(1<<(7*i))-1;C=(1<<(7*j))-1;S['rectangles']+=1
            u=predecessor(A,C,ratio,1,S);v=predecessor(C,A,1/ratio,1,S)
            if u is not None:V.add(u)
            if v is not None:V.add((v[1],v[0]))
    return tuple(sorted(V)),dict(S,pure=False,offers=len(V),reference_precision=D.bit_length()-1,row_byte_bound=B,aux_regret_upper=2*N/(D-1))

if __name__=='__main__':
    from route_ticket_aux import Aux
    for a,b in ((F(12,7),F(29,11)),(F(1),F(1)),(F(71),F(9)),(F(1),F(2000)),(F(0),F(11))):
        V,S=binary_offers(a,b);Q=Aux({(0,1):{0:a,1:b}},(1,1));best=(1,1)
        def fee(w):return 0 if w==(1,1)else sum(map(ul,w))+8
        for v in V:
            if Q.cmp(v,fee(v),best,fee(best))>0:best=v
        # all small physical odds, plus selected analytical exact offers
        for i in range(16):
            for j in range(16):
                if i+j:
                    v=normalize((i,j));assert Q.cmp(v,fee(v),best,fee(best))<=0
    print('binary offers exact controls PASS')
