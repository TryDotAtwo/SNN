"""Actual all-use provider posterior aggregate (not future data)."""
from phase102_causal_provider import *
class Credit(C.Structure):
    _fields_=[('boosts',R),('exposure',R)]
class PostStat(C.Structure):
    _fields_=[('launches',R),('shadow',R)]+[(k,U)for k in ('docs','events','programs','named')]+[('seconds',C.c_double)]
def posterior(lib,base,cp,raw,offsets,memory,seconds):
    t=perf_counter();b,den,programs=provider_read(cp);assert b==base
    for x in (*offsets,len(raw),len(offsets)-1,den,*programs.keys(),*programs.values()):uint64(x)
    if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    M=NativeFrozen(lib,base,memory,seconds)
    p=(Program*len(programs))(*(Program(i,u)for i,u in sorted(programs.items())));off=(U*len(offsets))(*offsets);sr=(Credit*len(programs))();s=PostStat()
    f=M.lib.dynamic_provider_posterior;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,Z,U,U,U,C.c_double,Z,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,p,len(programs),den,memory-M.preparation['named'],seconds-(perf_counter()-t),sr,C.byref(s))
    M.close()
    if rc:raise Unresolved(('native provider post',rc))
    return structure(s),{i:structure(q)for i,q in zip(sorted(programs),sr)}
def reference(base,cp,raw,offsets):
    _,den,programs=provider_read(cp);M=ExactFrozen(base);dictionary=set(M.contexts);prefixes={w[:i]for w in dictionary for i in range(len(w)+1)}
    def key(h,k):
        S=prefixes if k==0 else dictionary
        return next((h[-d:]if d else b'' for d in range(min(len(h),M.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    def pr(h,w):
        p=F(1)
        for y in w:p*=M.probability(M.leaf(h),y);h+=bytes([y])
        return p
    J={k:F(0)for k in programs};A={k:F(0)for k in programs};launch=shadow=F(0)
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={k:{}for k in programs};events=[]
        for i in range(N):
            h=x[:i];E={}
            for k,u in programs.items():
                q=key(h,k);j=last[k].get(q);last[k][q]=i;w=max((w for w in dictionary if w and x[j:i].startswith(w)),key=len,default=b'')if j is not None else b''
                p=pr(h,w)if w else F(0);c=F(0);tail=x[i:]
                if w and tail.startswith(w):c=F(1)
                elif w and w.startswith(tail):c=pr(x,w[len(tail):])
                E[k]=(len(w),p,c)
            events.append(E)
        paths=[]
        def rec(i,w,arc):
            if i>=N:paths.append((w,arc));return
            e=events[i];z=den+sum(programs[k]*v[1]for k,v in e.items())
            rec(i+1,w*F(den,z),arc+[(i,-1,z)])
            for k,(l,p,c)in e.items():
                if c:rec(i+l,w*programs[k]*c/z,arc+[(i,k,z)])
        rec(0,F(1),[]);z=sum(w for w,p in paths)
        for w,arc in paths:
            for i,k,v in arc:
                p=w/z;launch+=p
                if k<0:shadow+=p
                else:J[k]+=p
                for j,(l,e,c)in events[i].items():A[j]+=p*e*den/v
    return launch,shadow,J,A
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
    def contains(r,e):
        lo,hi=map(ep,r);assert lo<=e<=hi
    for programs in ({0:1},{1:7},{0:2,1:3}):
      cp=provider_wire(base,3,programs)
      for k in range(5):
       for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k//2,k);s,q=posterior('./libprovider_posterior.so',base,cp,raw,off,2**28,60.);L,H,J,A=reference(base,cp,raw,off)
        contains(s['launches'],L);contains(s['shadow'],H)
        for j,u in q.items():contains(u['boosts'],J[j]);contains(u['exposure'],A[j])
        n+=1
    print('dynamic provider posterior exact controls',n)
def fit(cp_path,out="phase102_provider_post_result.json"):
    import json,time,hashlib,resource
    t=perf_counter();cp=Path(cp_path).read_bytes();base,_,_=provider_read(cp);m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];s,q=posterior('./libprovider_posterior.so',base,cp,raw,m['offsets'],mem,bud)
    o={'scope':'FIT only actual decoded causal provider CP, exact aggregate all-use posterior launch/boost/normalization exposure, no raw ledger/test','source_sha':m['sha'],'cp_sha':hashlib.sha256(cp).hexdigest(),'stats':s,'programs':q,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path(out).write_text(json.dumps(o,indent=2));print(o)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit(*sys.argv[1:])
    else:check()
