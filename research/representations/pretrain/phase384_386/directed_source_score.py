"""Recovered standalone directed log bounds and proper shared-gate fit.
Exact fixed-point atanh series with directed remainder, same historical
log_ticks implementation; numeric root only proposes physical rationals.
"""
from fractions import Fraction as F
from functools import lru_cache
import math

def ceil(n,d):return (n+d-1)//d
@lru_cache(None)
def ln2_ticks(bits):return ln_ticks(2,1,bits)
def ln_ticks(n,d,bits):
    B=1<<bits;l=B*(n-d)//(n+d);h=ceil(B*(n-d),n+d);pl=l;ph=h;sl=sh=0;ll=l*l//B;hh=ceil(h*h,B)
    for j in range((bits+2)//3+2):
        c=2*j+1;sl+=2*pl//c;sh+=ceil(2*ph,c);pl=pl*ll//B;ph=ceil(ph*hh,B)
    return sl,sh+3*ph

def log_ticks(q,bits):
    q=F(q)
    if q<1:raise ValueError('positive log gain factor')
    n,d=q.numerator,q.denominator;k=n.bit_length()-d.bit_length()
    if n<d<<k:k-=1
    d<<=k;l,h=ln_ticks(n,d,bits);a,b=ln2_ticks(bits);B=1<<bits
    return k*B+B*l//b,k*B+ceil(B*h,a)
def ticks(x,b):
    x=F(x)
    if x<=0:raise ValueError('positive law')
    if x==1:return 0,0
    if x>1:return log_ticks(x,b)
    l,h=log_ticks(1/x,b);return -h,-l

def score(R,rate,bits):
    a=b=0
    for lo,hi in R:
        a+=ticks(1-rate+rate*lo,bits)[0];b+=ticks(1-rate+rate*hi,bits)[1]
    return a,b

def fit_rate(R,bits=24):
    N=len(R);S=1<<bits;assert N>1
    rates={F(1,N),F(N-1,N),F(1,2)}
    try:
        r=tuple(float(hi)for lo,hi in R);assert all(math.isfinite(z)for z in r)
        def derivative(x):return sum((z-1)/(1-x+x*z)for z in r)
        a=0.;b=1.
        while (b-a)*N>1:
            c=(a+b)/2
            if derivative(c)>0:a=c
            else:b=c
        c=(a+b)/2;rates.add(F(c).limit_denominator(N));rates.add(F(max(1,min(N-1,round(c*N))),N))
    except (OverflowError,ZeroDivisionError,AssertionError):pass
    results=[]
    for v in sorted(x for x in rates if 0<x<1):
        lo,hi=score(R,v,bits);dl=dh=0
        for l,h in R:
            d=(h-1)/(1-v+v*h)*S;dl+=d.numerator//d.denominator;dh+=-((-d.numerator)//d.denominator)
        t=2*max(F(0),dh*(1-v),-dl*v);upper=hi+(t.numerator+t.denominator-1)//t.denominator;results.append((v,lo,hi,upper))
    return results
