"""Exact direct+relative deterministic causal provider gate."""
from phase102_causal_provider import *
class DStats(C.Structure):
    _fields_=[(k,R)for k in ('relative','paid','J','JP','M','E','D','max_inverse')]+[(k,U)for k in ('docs','events','available','complete','strict','named')]+[('seconds',C.c_double)]
def direct_wire(writer,dn,dd):
    _,_,p=provider_read(writer);assert len(p)==1 and dn>0 and dd>0
    return b'DGR1'+field(writer)+put(dn)+put(dd)
def direct_read(cp):
    assert cp[:4]==b'DGR1';w,p=readfield(cp,4);n,p=get(cp,p);d,p=get(cp,p);assert p==len(cp)and direct_wire(w,n,d)==cp
    return w,n,d
def run(lib,writer,dn,dd,raw,offsets,memory,seconds,summary=False,fee=0):
    t=perf_counter();base,wd,programs=provider_read(writer);assert len(programs)==1;k,wn=next(iter(programs.items()));M=NativeFrozen(lib,base,memory,seconds)
    for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd):uint64(x)
    if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    s=DStats();off=(U*len(offsets))(*offsets);f=M.lib.direct_provider_run;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,I,U,C.c_double,C.c_int,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,fee,memory-M.preparation['named'],seconds-(perf_counter()-t),int(summary),C.byref(s));M.close()
    if rc:raise Unresolved(('direct provider',rc))
    return structure(s)
def exact(writer,dn,dd,raw,offsets):
    base,wd,pr0=provider_read(writer);k,wn=next(iter(pr0.items()));B=ExactFrozen(base);dict0=set(B.contexts);prefixes={c[:i]for c in dict0 for i in range(len(c)+1)};bw=F(wn,wd);lam=F(dn,dd)
    def pr(h,w):
        p=F(1)
        for y in w:p*=B.probability(B.leaf(h),y);h+=bytes([y])
        return p
    def key(h):
        S=prefixes if k==0 else dict0
        return next((h[-d:]if d else b''for d in range(min(len(h),B.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    total=F(1);J=JP=M0=E=D=F(0)
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={};w=[];p=[];c=[]
        for i in range(N):
            h=x[:i];q=key(h);j=last.get(q);last[q]=i
            v=max((v0 for v0 in dict0 if v0 and x[j:i].startswith(v0)),key=len,default=b'')if j is not None else b'';w.append(v);p.append(pr(h,v)if v else F(0));tail=x[i:]
            cv=F(0)
            if v and tail.startswith(v):cv=F(1)
            elif v and v.startswith(tail):cv=pr(x,v[len(tail):])
            c.append(cv)
        f=[F(0)]*(N+1);old=[F(0)]*(N+1);f[N]=old[N]=F(1)
        for i in range(N-1,-1,-1):
            l=len(w[i]);z=1+bw*p[i];a0=old[i+1];a1=f[i+1]
            if c[i]:
                a0+=bw*c[i]*(old[i+l]if i+l<=N else 1);a1+=(bw*c[i]+lam*c[i]/p[i])*(f[i+l]if i+l<=N else 1)
            old[i]=a0/z;f[i]=a1/(z+(lam if l else 0))
        total*=f[0];g=[F(0)]*(N+1);g[0]=F(1)
        for i in range(N):
            z=1+bw*p[i];g[i+1]+=g[i]/z
            if not w[i]:continue
            l=len(w[i]);m=g[i]*old[i]/old[0];M0+=m;E+=m/z
            if c[i]:
                a0=g[i]*bw*c[i]/z
                if i+l<=N:g[i+l]+=a0
                j=a0*(old[i+l]if i+l<=N else 1)/old[0]
                J+=j;JP+=j*p[i];D+=j/(bw*p[i])
    return total,J,JP,M0,E,D
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    from phase102_causal_provider import exact as old_exact
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
    def contains(r,e):a,b=map(ep,r);assert a<=e<=b,(a,e,b)
    for prog in ({0:2},{1:7}):
      writer=provider_wire(base,3,prog)
      for k in range(7):
       for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k);z,J,JP,M0,E,D=exact(writer,1,5,raw,off)
        s=run('./libdirect_provider.so',writer,1,5,raw,off,2**28,60.);contains(s['relative'],z)
        q=run('./libdirect_provider.so',writer,0,1,raw,off,2**28,60.,True)
        for name,v in zip(('J','JP','M','E','D'),(J,JP,M0,E,D)):contains(q[name],v)
        old=run('./libdirect_provider.so',writer,0,1,raw,off,2**28,60.);contains(old['relative'],old_exact(base,raw,off,3,prog)[0]);n+=1
    print('direct gate positive raw/Q exposure exact controls',n)
def fit_summary(writer):
    import json,time,hashlib,resource
    t=perf_counter();w=Path(writer).read_bytes();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];s=run('./libdirect_provider.so',w,0,1,raw,m['offsets'],mem,bud,True)
    r={'scope':'FIT-only direct gate addition to same causal relative writer, existing support all-use posterior J,JP,M,E,D; no test','source_sha':m['sha'],'writer_sha':hashlib.sha256(w).hexdigest(),'stats':s,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};Path('phase109_direct_summary_result.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit_summary(sys.argv[1])
    else:check()
