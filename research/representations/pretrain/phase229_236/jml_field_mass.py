"""Actual directed target field mass of the proper JML1 local mixture.
Inputs are immutable owner-bound chronological PBI1 inverse PPM and
RLI1 role/base ratios. Read by field offsets; no new parser or state fit.
The caller must bind both ledger identities to the same source and CP.
"""
from fractions import Fraction as F
from struct import unpack_from
from causal_native_package import Reader

def endpoint(m,e):
    if not 1<<63<=m<1<<64:raise ValueError('normalized positive ledger endpoint')
    return F(m<<e)if e>=0 else F(m,1<<(-e))

def pair(z,i):
    m,e,n,f=unpack_from('<QqQq',z,i);a,b=endpoint(m,e),endpoint(n,f)
    if a>b:raise ValueError('actual ordered directed mass interval')
    return a,b

def field_masses(fields,ppcp,rate,pbi,rli,*,trusted,select=(0,1)):
    if trusted is not True:raise ValueError('actual owner-bound source/CP/ledger receipt')
    fields=tuple(fields);pbi=memoryview(pbi);rli=memoryview(rli);rate=F(rate)
    N=sum(len(a)+len(b)for a,b in fields);E=N+2*len(fields)
    if not 0<=rate<=1 or bytes(pbi[:4])!=b'PBI1'or bytes(rli[:4])!=b'RLI1'or len(pbi)!=12+32*N or len(rli)!=12+32*E or unpack_from('<Q',pbi,4)[0]!=N or unpack_from('<Q',rli,4)[0]!=E:raise ValueError('actual complete positive chronological ledgers')
    R=Reader(ppcp);assert R.raw(4)==b'JPP1';R.uint();R.uint();lengths=tuple((R.uint(),R.uint())for _ in (0,1));assert R.i==len(R.z)
    p=q=12;select=frozenset(select)
    for i,(s,w) in enumerate(fields):
        raw=(s,w)
        for j,x in enumerate(raw):
            n=len(x);a,b=lengths[j]
            if a<=0 or (n and b<=0):raise ValueError('actual proper positive field probability')
            if j in select:
                lo=hi=F(a,a+b)*F(b,a+b)**n
                for k in range(n):
                    l,h=pair(pbi,p+32*k);lo/=h;hi/=l
                for k in range(n+1):
                    l,h=pair(rli,q+32*k);lo*=1-rate+rate*l;hi*=1-rate+rate*h
                if not 0<lo<=hi:raise ArithmeticError('actual proper directed JML field target')
                yield i,j,(lo,min(F(1),hi))
            p+=32*n;q+=32*(n+1)
    if p!=len(pbi) or q!=len(rli):raise ArithmeticError('actual full source chronology')
