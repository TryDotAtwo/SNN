"""Data-derived shared byte-cell edit proposals for proper direct program gate."""
from phase109_direct_provider import *
import numpy as np
class Term(C.Structure):
    _fields_=[('start',U),('end',U),('probability',R),('ratio',R),('doob',R)]
class Debit(C.Structure):
    _fields_=[('M',R),('E',R),('opportunities',U)]
class Prep(C.Structure):
    _fields_=[(k,U)for k in ('docs','events','available','complete_terms','strict_terms','tail_terms','named')]+[('seconds',C.c_double)]
class Score(C.Structure):
    _fields_=[('relative',R),('paid',R)]+[(k,U)for k in ('docs','events','available','complete','strict','named')]+[('seconds',C.c_double)]
def trans_wire(inc,a,b,tn,td):
    direct_read(inc);assert 0<=a<256 and 0<=b<256 and a!=b and tn>0 and td>0
    return b'TRG1'+field(inc)+bytes([a,b])+put(tn)+put(td)
def trans_read(cp):
    assert cp[:4]==b'TRG1';old,p=readfield(cp,4);a,b=cp[p:p+2];n,p=get(cp,p+2);d,p=get(cp,p);assert p==len(cp)and trans_wire(old,a,b,n,d)==cp
    return old,a,b,n,d
def fields(inc):
    writer,dn,dd=direct_read(inc);base,wd,pr=provider_read(writer);assert len(pr)==1;k,wn=next(iter(pr.items()));return base,k,wn,wd,dn,dd
class NativeTransducer:
    def __init__(self,lib,inc,raw,offsets,memory,seconds):
        t=perf_counter();self.raw=bytes(raw);self.base,k,wn,wd,dn,dd=fields(inc);self.M=NativeFrozen(lib,self.base,memory,seconds);self.lib=self.M.lib;self.h=None
        for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd):uint64(x)
        assert offsets and offsets[0]==0 and offsets[-1]==len(raw)and all(a<=b for a,b in zip(offsets,offsets[1:]))
        off=(U*len(offsets))(*offsets);p=Prep();rc=C.c_int();f=self.lib.transducer_prepare;f.restype=Z;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,U,C.c_double,Z,Z]
        self.h=f(self.M.h,C.c_char_p(self.raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,memory-self.M.preparation['named'],seconds-(perf_counter()-t),C.byref(p),C.byref(rc))
        if not self.h:raise Unresolved(('transducer prepare',rc.value))
        self.lib.transducer_free.argtypes=[Z];self.lib.transducer_free.restype=None
        self.lib.transducer_summary.argtypes=[Z,Z,Z,Z];self.lib.transducer_summary.restype=C.c_int
        self.lib.transducer_terms.argtypes=[Z,C.c_uint,C.c_uint,Z,U];self.lib.transducer_terms.restype=C.c_int
        self.debit=(Debit*256)();self.D=(R*65536)();self.count=(U*65536)()
        assert not self.lib.transducer_summary(self.h,self.debit,self.D,self.count);self.stats=structure(p)
    def terms(self,a,b):
        n=self.count[a*256+b];v=(Term*n)();assert not self.lib.transducer_terms(self.h,a,b,v,n);return np.ctypeslib.as_array(v)
    def close(self):
        if self.h:self.lib.transducer_free(self.h);self.h=None
        self.M.close()
def score(lib,inc,a,b,tn,td,raw,offsets,memory,seconds,fee=0):
    t=perf_counter();base,k,wn,wd,dn,dd=fields(inc);M=NativeFrozen(lib,base,memory,seconds)
    for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd,tn,td):uint64(x)
    off=(U*len(offsets))(*offsets);s=Score();f=M.lib.transducer_score;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,C.c_uint,C.c_uint,U,U,I,U,C.c_double,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,a,b,tn,td,fee,memory-M.preparation['named'],seconds-(perf_counter()-t),C.byref(s));M.close()
    if rc:raise Unresolved(('transducer score',rc))
    return structure(s)
def exact(inc,a,b,tn,td,raw,offsets):
    base,k,wn,wd,dn,dd=fields(inc);B=ExactFrozen(base);dict0=set(B.contexts);prefixes={c[:i]for c in dict0 for i in range(len(c)+1)};bw=F(wn,wd);lam=F(dn,dd);tau=F(tn,td);D=E=M0=F(0);total=F(1)
    def pr(h,w):
        p=F(1)
        for y in w:p*=B.probability(B.leaf(h),y);h+=bytes([y])
        return p
    def key(h):
        S=prefixes if k==0 else dict0
        return next((h[-d:]if d else b''for d in range(min(len(h),B.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    for lo,hi in zip(offsets,offsets[1:]):
        x=raw[lo:hi];N=len(x);last={};w=[];target=[];oldz=[];oldarc=[];newarc=[]
        for i in range(N):
            h=x[:i];q=key(h);j=last.get(q);last[q]=i;v=max((v0 for v0 in dict0 if v0 and x[j:i].startswith(v0)),key=len,default=b'')if j is not None else b'';w.append(v);p=pr(h,v)if v else F(0);tail=x[i:]
            t=bytes(b if c==a else c for c in v)if a in v else b'';target.append(t)
            z=1+(bw*p+lam if v else 0);oldz.append(z)
            c=F(0)
            if v and tail.startswith(v):c=F(1)
            elif v and v.startswith(tail):c=pr(x,v[len(tail):])
            oldarc.append((bw*c+lam*c/p)if c else F(0))
            newarc.append(1/pr(h,tail[:len(t)])if t and (tail.startswith(t)or t.startswith(tail))else F(0))
        f=[F(0)]*(N+1);old=[F(0)]*(N+1);f[N]=old[N]=F(1)
        for i in range(N-1,-1,-1):
            j=min(N,i+len(w[i]));old[i]=(old[i+1]+oldarc[i]*old[j])/oldz[i]
            f[i]=(f[i+1]+oldarc[i]*f[j]+tau*newarc[i]*f[j])/(oldz[i]+(tau if target[i]else 0))
        total*=f[0];g=[F(0)]*(N+1);g[0]=F(1)
        for i in range(N):
            j=i+len(w[i]);g[i+1]+=g[i]/oldz[i]
            if oldarc[i]and j<=N:g[j]+=g[i]*oldarc[i]/oldz[i]
            if target[i]:
                l=g[i]*old[i]/old[0];M0+=l;E+=l/oldz[i]
                if newarc[i]:D+=g[i]*newarc[i]*old[min(N,j)]/(oldz[i]*old[0])
    return total,D,E,M0
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
    def contains(r,e):lo,hi=map(ep,r);assert lo<=e<=hi,(lo,e,hi)
    for prog in ({0:2},{1:7}):
      inc=direct_wire(provider_wire(base,3,prog),1,5)
      for k in range(6):
       for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k);P=NativeTransducer('./libtransducer.so',inc,raw,off,2**28,60.)
        for a,b in ((97,98),(98,97),(97,99),(98,99)):
          z,D,E,M=exact(inc,a,b,1,7,raw,off);contains(P.D[a*256+b].pair(),D);contains(P.debit[a].E.pair(),E);contains(P.debit[a].M.pair(),M)
          q=score('./libtransducer.so',inc,a,b,1,7,raw,off,2**28,60.);contains(q['relative'],z);n+=1
        P.close()
    print('shared direct transducer exact exposure/score controls',n)
if __name__=='__main__':check()
