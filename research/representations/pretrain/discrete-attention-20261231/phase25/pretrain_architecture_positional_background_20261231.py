"""WBX1 strong variable-depth causal PPM-style source. All raw context/mixture choices trained before test."""
import math,struct,zlib,base64,hashlib
from collections import Counter,defaultdict
from fractions import Fraction
import numpy as np
def vb(n):
    ret=[]
    while n>=128:ret.append((n&127)|128);n>>=7
    return bytes(ret+[n])
def count_model(raw,page):
    tables={};cur={b'':list(range(len(raw)))};d=0
    while cur:
        nex={}
        for w,jj in cur.items():
            tables[w]=Counter(raw[j] for j in jj)
            tmp={}
            for j in jj:
                if j%page>d:tmp.setdefault(raw[j-d-1],[]).append(j)
            for y,pos in tmp.items():
                if d<2 or len(pos)>=2:nex[bytes([y])+w]=pos
        d+=1;cur=nex
    return tables
def wire(tables,D,t):
    rows=sorted((w for w in tables if len(w)<=D),key=lambda s:(len(s),s));ix={s:i for i,s in enumerate(rows)}
    a=bytearray(b'WBX1')+vb(D)+bytes([t])+vb(len(rows))
    for w in rows:
        if w:a.extend(vb(ix[w[1:]])+bytes([w[0]]))
        c=tables[w];a.extend(vb(len(c)))
        for y,n in sorted(c.items()):a.extend(bytes([y])+vb(n))
    return bytes(a)
def unroll(b):
    if b[:4]!=b'WBX1':raise ValueError('header')
    i=4
    def u():
        nonlocal i
        v=j=0
        while True:
            x=b[i];i+=1;v|=(x&127)<<j
            if x<128:return v
            j+=7
    D=u();t=b[i];i+=1
    words=[];tab={}
    for k in range(u()):
        if k:p=u();w=bytes([b[i]])+words[p];i+=1
        else:w=b''
        c=Counter()
        for j in range(u()):y=b[i];i+=1;c[y]=u()
        words.append(w);tab[w]=c
    if i!=len(b):raise ValueError('trailing')
    return tab,D,t
def suffix(h,d):return b'' if d==0 else h[-d:]
def all_laws(raw,tab,D,page):
    cache={s:(c,sum(c.values()),len(c)) for s,c in tab.items()};N=len(raw)
    ps=np.empty((N,D+1));pa=np.empty_like(ps)
    for i,y in enumerate(raw):
        if i%page==0:h=b'';online={};tot={}
        a,b,s=1.,0.,1/256;seen=[]
        for d in range(D+1):
            if d>len(h):ps[i,d:]=s;pa[i,d:]=a*s+b;break
            w=suffix(h,d);v=cache.get(w)
            if v is None and d>2:ps[i,d:]=s;pa[i,d:]=a*s+b;break
            if v:
                c,n,g=v;s=(c.get(y,0)+g*s)/(n+g)
            v=online.get(w)
            if v is not None:
                n=tot[w];g=len(v);k=g/(n+g);a=k*a;b=(v.get(y,0)+g*b)/(n+g)
            seen.append(w);ps[i,d]=s;pa[i,d]=a*s+b
        for w in seen:
            c=online.setdefault(w,{});c[y]=c.get(y,0)+1;tot[w]=tot.get(w,0)+1
        h=(h+bytes([y]))[-D:] if D else b''
    return ps,pa
def best(base,alt):
    f=alt/base-1;l=0;r=256
    while r-l>1:
        t=(l+r)//2
        if (f/(1+t/256*f)).sum()>0:l=t
        else:r=t
    def value(t):return float(np.log(base*(1-t/256)+alt*(t/256)).sum())
    return (l,value(l)) if r==256 or value(l)>=value(r) else (r,value(r))
def train_bg(base_raw,cal,page):
    tab=count_model(base_raw,page);M=max(map(len,tab));ps,pa=all_laws(cal,tab,M,page);opts={}
    for d in range(M+1):opts[d]=best(ps[:,d],pa[:,d])
    D=max(opts,key=lambda d:opts[d][1]);t=opts[D][0];cp=wire(tab,D,t)
    return cp,dict(selected_depth=D,byte_ticket=t,max_repeated_depth=M,calibration_nats=-opts[D][1],
                   order2_nats=-opts[min(2,M)][1],wire_raw=len(cp),wire_deflate=len(zlib.compress(cp,9))),ps[:,D]*(1-t/256)+pa[:,D]*t/256
class ExactWB:
 def __init__(self,b):
    tab,self.D,self.t=unroll(b);self.m={k:(v,sum(v.values()),len(v)) for k,v in tab.items()};self.reset()
 def reset(self):self.h=b'';self.hist={};self.tot={}
 def keys(self):
    for d in range(min(len(self.h),self.D)+1):
        w=suffix(self.h,d)
        if d>2 and w not in self.m:break
        yield w
 def law(self,y):
    s=Fraction(1,256);a=Fraction(1);b=Fraction(0)
    for w in self.keys():
        if w in self.m:
            c,n,g=self.m[w];s=(c.get(y,0)+g*s)/(n+g)
        c=self.hist.get(w)
        if c is not None:
            n=self.tot[w];g=len(c);a=a*g/(n+g);b=(c.get(y,0)+g*b)/(n+g)
    return s*(256-self.t)/256+(a*s+b)*self.t/256
 def observe(self,y):
    for w in self.keys():
        c=self.hist.setdefault(w,{});c[y]=c.get(y,0)+1;self.tot[w]=self.tot.get(w,0)+1
    self.h=(self.h+bytes([y]))[-self.D:] if self.D else b''
