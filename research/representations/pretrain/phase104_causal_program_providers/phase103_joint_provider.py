"""Physical joint static-effective and causal program-provider law."""
from phase102_causal_provider import *
class JointStats(C.Structure):
    _fields_=[('relative',R),('paid',R)]+[(k,U)for k in ('docs','events','static_words','dynamic_programs','static_terms','dynamic_terms','strict_terms','named')]+[('seconds',C.c_double)]
def joint_wire(static,den,providers):
    assert static[:4]==b'NCL2';base,*_=read(static);_,p=readfield(provider_wire(base,den,providers),4)
    # Store provider parameters only, not a second copy of any base.
    z=put(den)+put(len(providers))+b''.join(put(i)+put(u)for i,u in sorted(providers.items()))
    return b'DPC1'+field(static)+field(z)
def joint_read(cp):
    assert cp[:4]==b'DPC1';static,p=readfield(cp,4);z,p=readfield(cp,p);assert p==len(cp)
    den,p=get(z,0);n,p=get(z,p);providers={}
    for _ in range(n):i,p=get(z,p);u,p=get(z,p);assert i not in providers;providers[i]=u
    assert p==len(z)and joint_wire(static,den,providers)==cp
    return static,den,providers
def score(lib,cp,raw,offsets,memory,seconds):
    t=perf_counter();static,pd,providers=joint_read(cp);base,ls,sd,words=read(static);den=sd*pd
    vals=(*ls,den,*[u*pd for u in words.values()],*[u*sd for u in providers.values()],*offsets,len(raw),len(offsets)-1)
    for v in vals:uint64(v)
    if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    M=NativeFrozen(lib,base,memory,seconds);buf=bytearray();W0=[]
    for w,u in words.items():W0.append(Word(len(buf),len(w),u*pd));buf.extend(w)
    ar=(Word*len(W0))(*W0);p=(Program*len(providers))(*(Program(i,u*sd)for i,u in sorted(providers.items())));l=(U*len(ls))(*ls);off=(U*len(offsets))(*offsets);o=JointStats()
    f=M.lib.joint_provider_score;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,Z,U,U,Z,U,Z,U,Z,U,I,U,C.c_double,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,l,len(ls)-1,den,C.c_char_p(bytes(buf)),len(buf),ar,len(W0),p,len(providers),len(cp)-len(base),memory-M.preparation['named'],seconds-(perf_counter()-t),C.byref(o))
    M.close()
    if rc:raise Unresolved(('joint provider',rc))
    return structure(o)
def exact(cp,raw,offsets):
    static,pd,providers=joint_read(cp);base,ls,sd,words=read(static);B=ExactFrozen(base);T=sum(ls);dictionary=set(B.contexts);prefixes={w[:i]for w in dictionary for i in range(len(w)+1)}
    def pr(h,w):
        p=F(1)
        for y in w:p*=B.probability(B.leaf(h),y);h+=bytes([y])
        return p
    def key(h,k):
        S=prefixes if k==0 else dictionary
        return next((h[-d:]if d else b'' for d in range(min(len(h),B.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    total=F(1)
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={k:{}for k in providers};offered=[]
        for i in range(N):
            h=x[:i];dynamic=[]
            for k,u in providers.items():
                q=key(h,k);j=last[k].get(q);last[k][q]=i
                if j is None:continue
                w=max((c for c in dictionary if c and x[j:i].startswith(c)),key=len,default=b'')
                if w:dynamic.append((w,F(u,pd)))
            offered.append([(w,F(u,sd))for w,u in words.items()]+dynamic)
        f=[F(0)]*(N+1);f[N]=F(1)
        for i in range(N-1,-1,-1):
            h=x[:i];tail=x[i:];Z=1+sum(u*pr(h,w)for w,u in offered[i]);z=sum(F(t,T)*(f[i+l]if l<=len(tail)else 1)for l,t in enumerate(ls)if t)
            for w,u in offered[i]:
                if tail.startswith(w):z+=u*f[i+len(w)]
                elif w.startswith(tail):z+=u*pr(x,w[len(tail):])
            f[i]=z/Z
        total*=f[0]
    return total
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
    for ls,static,providers in [((0,1,0,0),{b'aba':2},{0:1}),((0,3,7,1),{b'a':1,b'ab':3,b'baa':8},{1:2}),((0,2,0,5),{b'baa':4},{0:2,1:3})]:
      st=wire(base,ls,3,static,effective=True);cp=joint_wire(st,5,providers)
      for k in range(5):
       for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k//2,k);s=score('./libjoint_provider.so',cp,raw,off,2**28,60.);e=exact(cp,raw,off);lo,hi=map(ep,s['relative']);assert lo<=e<=hi,(raw,e,s);n+=1
    print('joint static/dynamic exact controls',n)
def fit(static_path,provider_path,out):
    import json,time,hashlib,resource
    from phase79_context_fit import disp
    t=perf_counter();static=Path(static_path).read_bytes();base,_,_,_=read(static);b,den,pr=provider_read(Path(provider_path).read_bytes());assert b==base
    cp=joint_wire(static,den,pr);Path(out+'.bin').write_bytes(cp)
    m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];s=score('./libjoint_provider.so',cp,raw,m['offsets'],mem,bud)
    r={'scope':'FIT only proper jointly normalized static NCL2 and causal DPR1, frozen component-selected source parameters, exact marginal/censor and whole code fee, no validation','static_sha':hashlib.sha256(static).hexdigest(),'provider_sha':hashlib.sha256(Path(provider_path).read_bytes()).hexdigest(),'code_bytes':len(cp),'cp_sha':hashlib.sha256(cp).hexdigest(),'source_sha':m['sha'],'raw_gain':disp(s['relative']),'paid_gain':disp(s['paid']),'stats':s,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path(out+'.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k!='stats'})
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit(*sys.argv[1:])
    else:check()
