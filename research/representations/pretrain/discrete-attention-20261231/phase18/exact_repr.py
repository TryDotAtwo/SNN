"""Lossless quotient of arbitrary categorical interpolation rows.
Selectable canonical encodings; no modification of learned probability law.
"""
import gzip,math,time,hashlib,json
from collections import Counter
from functools import reduce
from gsm_arithmetic_deploy import Cursor,packbase,unpackbase
from gsm_raw_arithmetic import uv
from mixed_native_deploy import unpack
def vec(c):
    ks=tuple(sorted(c));g=reduce(math.gcd,(c[y] for y in ks))
    return tuple((y,c[y]//g) for y in ks)
def mix(n,z):
    g=math.gcd(n,z);return n//g,z//g
def bits_pack(a,b):
    out=bytearray();v=k=0
    for u in a:
        v|=u<<k;k+=b
        while k>=8:out.append(v&255);v>>=8;k-=8
    if k:out.append(v)
    return bytes(out)
def bits_unpack(raw,n,b):
    v=k=i=0;out=[];mask=(1<<b)-1
    for _ in range(n):
        while k<b:v|=raw[i]<<k;k+=8;i+=1
        out.append(v&mask);v>>=b;k-=b
    return out
def qwrite(q,pack):
    sy=bytes(y for y,c in q);cs=[c for y,c in q];k=len(q)
    u=b'\x00'+b''.join(uv(c) for c in cs)
    b=max(cs).bit_length();p=bytes([1])+uv(b)+bits_pack(cs,b)
    return uv(k)+sy+(min((u,p),key=len) if pack else u)
def qread(r):
    k=r.u();sy=r.take(k);mode=r.take(1)[0]
    if mode==0:cs=[r.u() for _ in range(k)]
    else:
        b=r.u();cs=bits_unpack(r.take((k*b+7)//8),k,b)
    return tuple(zip(sy,cs))
def rank(items):
    c=Counter(items);return sorted(c,key=lambda x:(-c[x],x))
def pack(B,order,mode,packed,delta):
    # root raw original count distribution (smoothing semantics retained)
    root=tuple(sorted(B[(0,0)][2].items()))
    keys=sorted(k for k in B if k!=(0,0));Q=[];A=[]
    for K in keys:
        n,z,c=B[K];Q.append(vec(c));A.append(mix(n,z))
    out=bytearray(b'BGD1'+bytes([order,mode,packed,delta])+qwrite(root,packed))
    if mode==0: # fully factored Q dict + per-context mix
        qs=rank(Q);qi={q:i for i,q in enumerate(qs)}
        out+=uv(len(qs))
        for q in qs:out+=qwrite(q,packed)
        rows=[uv(a)+uv(b)+uv(qi[q]) for (a,b),q in zip(A,Q)]
    elif mode==1: # whole row dictionary
        rs=rank(list(zip(A,Q)));ri={r:i for i,r in enumerate(rs)}
        out+=uv(len(rs))
        for (a,b),q in rs:out+=uv(a)+uv(b)+qwrite(q,packed)
        rows=[uv(ri[(a,q)]) for a,q in zip(A,Q)]
    elif mode==2: # two levels: Q dict, mix+qid pair dict, row id
        qs=rank(Q);qi={q:i for i,q in enumerate(qs)}
        out+=uv(len(qs))
        for q in qs:out+=qwrite(q,packed)
        rkeys=[(a,b,qi[q]) for (a,b),q in zip(A,Q)]
        rs=rank(rkeys);ri={r:i for i,r in enumerate(rs)}
        out+=uv(len(rs))
        for a,b,i in rs:out+=uv(a)+uv(b)+uv(i)
        rows=[uv(ri[r]) for r in rkeys]
    else:raise ValueError(mode)
    out+=uv(len(keys));prev=0;m0=-1
    for (m,h),r in zip(keys,rows):
        if m!=m0:prev=0;m0=m
        out+=bytes([m]);out+=uv(h-prev) if delta else h.to_bytes(m,'big')
        out+=r;prev=h
    return gzip.compress(out,mtime=0)
def decode(w):
    r=Cursor(gzip.decompress(w));assert r.take(4)==b'BGD1';o,mode,p,d=r.take(4)
    c=Counter(dict(qread(r)));B={(0,0):(sum(c.values()),len(c),c)}
    qs=[];rs=[]
    if mode in (0,2):qs=[qread(r) for _ in range(r.u())]
    if mode==1:rs=[(r.u(),r.u(),qread(r)) for _ in range(r.u())]
    if mode==2:rs=[(r.u(),r.u(),qs[r.u()]) for _ in range(r.u())]
    prev=0;m0=-1
    for _ in range(r.u()):
        m=r.take(1)[0]
        if m!=m0:prev=0;m0=m
        h=prev+r.u() if d else int.from_bytes(r.take(m),'big');prev=h
        if mode==0:a,b,q=r.u(),r.u(),qs[r.u()]
        else:a,b,q=rs[r.u()]
        z=len(q);assert a*z%b==0;n=a*z//b;M=sum(v for y,v in q)
        assert all(v*n%M==0 for y,v in q)
        c=Counter({y:v*n//M for y,v in q});assert sum(c.values())==n
        B[(m,h)]=(n,z,c)
    assert r.i==len(r.b);return B,o
def go():
    B,a,b,o,A,O=unpack(open('EM_initial.bin','rb').read());B=B[0];order=4
    t=time.perf_counter();base=packbase(B,order);sec=time.perf_counter()-t;C=[]
    qset=set();rset=set()
    for K,(n,z,c) in B.items():
        if K==(0,0):continue
        q=vec(c);qset.add(q);rset.add((mix(n,z),q))
    row={'mode':'direct','wire':len(base),'encode_s':sec,'sha':hashlib.sha256(base).hexdigest()}
    C.append(row);best=base;name='direct'
    for m in range(3):
        for p in (0,1):
            for d in (0,1):
                t=time.perf_counter();w=pack(B,order,m,p,d);e=time.perf_counter()-t
                t=time.perf_counter();Q,o=decode(w);dd=time.perf_counter()-t;assert Q==B and o==order
                row={'mode':m,'packed_choice':p,'delta':d,'wire':len(w),'encode_s':e,'decode_s':dd,'sha':hashlib.sha256(w).hexdigest()};C.append(row);print(row,flush=True)
                if len(w)<len(best):best=w;name=(m,p,d)
    open('exact_repr_best.bin','wb').write(best)
    res=dict(rows=len(B),unique_normalized_q=len(qset),unique_full_row=len(rset),candidates=C,winner=name,wire_bytes=len(best),sha=hashlib.sha256(best).hexdigest(),scope='exact trained WB background, native outer modules unchanged; no corpus evaluation')
    open('exact_repr_result.json','w').write(json.dumps(res,indent=2));print('RESULT',res,flush=True)
if __name__=='__main__':go()
