"""Rational coefficient decoding; retains integer numerator/denominator.
Same BGT1 wire law as shared_template.decode. Scores remain float unless
caller uses Fraction arithmetic in the base probability recursion.
"""
import gzip
from collections import Counter
from gsm_arithmetic_deploy import Cursor
from exact_repr import qread
def decode(w):
    r=Cursor(gzip.decompress(w));assert r.take(4)==b'BGT1';mode=r.take(1)[0]
    c=Counter(dict(qread(r)));B={(0,0):(sum(c.values()),len(c),c)}
    Q=[qread(r) for _ in range(r.u())]
    if mode:R=[(r.u(),r.u(),r.u()) for _ in range(r.u())]
    prev=0;m0=-1
    for _ in range(r.u()):
        m=r.take(1)[0]
        if m!=m0:prev=0;m0=m
        h=prev+r.u();prev=h
        if mode:a,b,i=R[r.u()]
        else:a,b,i=r.u(),r.u(),r.u()
        q=Q[i];D=sum(c for y,c in q)
        B[(m,h)]=(a*D,b*D,{y:a*c for y,c in q})
    assert r.i==len(r.b)
    return B
