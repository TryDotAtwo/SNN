"""Generic positive directed frozen continuation-lift scorer and exact reference.
Caller supplies a decoded checkpoint; no source/validation access."""
import ctypes as C
from fractions import Fraction as F
from frozen_context_native import NativeFrozen,ExactFrozen,u as uint64
from semantic_shared_renewal_io import R,U,I,Z,structure,Unresolved
from pathlib import Path
from time import perf_counter
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from phase89_smoothing import cpread
import zlib
class Word(C.Structure):
    _fields_=[(k,U) for k in ("offset","length","odds")]
class Stats(C.Structure):
    _fields_=[("relative",R),("paid",R)]+[(k,U) for k in ("docs","events","normalizers","edges","complete","strict","maxdepth","named")]+[("seconds",C.c_double)]
def wire(base,tickets,den,words,effective=False):
    assert len(tickets)>1 and tickets[0]==0 and sum(tickets)>0 and den>0
    eta,rows=cpread(base);keys=sorted(rows,key=lambda c:(len(c),c));ids={c:i for i,c in enumerate(keys)}
    assert all(s in ids and s and len(s)<len(tickets) and (effective or tickets[len(s)]>0) and u>0 for s,u in words.items())
    ww=sorted((ids[s],u) for s,u in words.items());b=put(len(tickets)-1)+b"".join(put(x) for x in tickets[1:])+put(den)+put(len(ww))+b"".join(put(i)+put(u)for i,u in ww)
    body=min((b"\x00"+b,b"\x01"+zlib.compress(b,9)),key=lambda b:(len(b),b))
    return (b"NCL2" if effective else b"NCL1")+field(base)+field(body)
def read(cp):
    assert cp[:4] in (b"NCL1",b"NCL2");base,p=readfield(cp,4);body,p=readfield(cp,p);assert p==len(cp)
    b=body[1:] if body[0]==0 else zlib.decompress(body[1:]);d,p=get(b,0);tickets=[0]
    for _ in range(d):j,p=get(b,p);tickets.append(j)
    den,p=get(b,p);n,p=get(b,p);words={};_,rows=cpread(base);keys=sorted(rows,key=lambda c:(len(c),c))
    for _ in range(n):i,p=get(b,p);u,p=get(b,p);assert keys[i] not in words;words[keys[i]]=u
    assert p==len(b) and wire(base,tickets,den,words,effective=cp[:4]==b"NCL2")==cp
    return base,tuple(tickets),den,words
class NativeLift:
    def __init__(self,lib,base,memory,seconds):
        self.model=NativeFrozen(lib,base,memory,seconds);self.lib=self.model.lib;self.memory=memory;self.base=base
        for name in ("lift_score","lift_score_effective"):
            f=getattr(self.lib,name,None)
            if f is None:continue
            f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,Z,U,U,Z,U,Z,U,I,U,C.c_double,Z]
    def score(self,cp,raw,offsets,seconds):
        start=perf_counter();base,tickets,den,words=read(cp);assert base==self.base
        for x in (*tickets,den,*words.values(),*offsets,len(raw),len(offsets)-1):uint64(x)
        if not offsets or offsets[0] or offsets[-1]!=len(raw) or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError("document offsets")
        data=bytearray();w=[]
        for s,u in words.items():w.append(Word(len(data),len(s),u));data.extend(s)
        arr=(Word*len(w))(*w);ls=(U*len(tickets))(*tickets);off=(U*len(offsets))(*offsets);out=Stats()
        f=self.lib.lift_score_effective if cp[:4]==b"NCL2" else self.lib.lift_score
        rc=f(self.model.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,ls,len(tickets)-1,den,C.c_char_p(bytes(data)),len(data),arr,len(w),len(cp)-len(base),self.memory-self.model.preparation["named"],seconds-(perf_counter()-start),C.byref(out))
        if rc:raise Unresolved(("native lift",rc))
        return structure(out)
    def close(self):self.model.close()
def exact(cp,raw,offsets):
    base,ls,den,words=read(cp);M=ExactFrozen(base);T=sum(ls);result=F(1)
    coeff=lambda w,u:(T if cp[:4]==b"NCL2" else ls[len(w)])*u
    def pr(h,w):
        p=F(1)
        for y in w:p*=M.probability(M.leaf(h),y);h+=bytes([y])
        return p
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);f=[F(0)]*(N+1);f[N]=F(1)
        for i in range(N-1,-1,-1):
            h=x[:i];tail=x[i:];v=sum(F(t*den)*(f[i+l] if l<=len(tail) else 1)for l,t in enumerate(ls)if t)
            for w,u in words.items():
                if tail.startswith(w):v+=coeff(w,u)*f[i+len(w)]
                elif w.startswith(tail):v+=coeff(w,u)*pr(x,w[len(tail):])
            z=T*den+sum(coeff(w,u)*pr(h,w)for w,u in words.items())
            f[i]=v/z
        result*=f[0]
    return result
