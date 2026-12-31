"""Exact directed all-use neutral-continuation posterior for actual supplied CP."""
from phase100_neutral_lift import *
class Post(C.Structure):
    _fields_=[(k,U)for k in ('words','states','lengths','docs','events','complete','strict','prob_terms','named')]+[('seconds',C.c_double)]
def posterior(M,cp,raw,offsets,seconds,matrix=True):
    start=perf_counter();base,tickets,den,words=read(cp);assert base==M.base
    for x in (*tickets,den,*words.values(),*offsets,len(raw),len(offsets)-1):uint64(x)
    if not offsets or offsets[0] or offsets[-1]!=len(raw) or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    data=bytearray();w=[]
    for s,u in words.items():w.append(Word(len(data),len(s),u));data.extend(s)
    ns=M.model.preparation['nodes'];nw=len(w);D=len(tickets)-1
    rem=M.memory-M.model.preparation['named'];nc=ns*nw if matrix else 0
    if (nc+ns+nw+D+2)*C.sizeof(R)>rem:raise Unresolved('posterior output cap; use no-matrix or exact reference')
    arr=(Word*nw)(*w);ls=(U*(D+1))(*tickets);off=(U*len(offsets))(*offsets);dur=(R*(D+1))();boost=(R*nw)();sh=R();launch=(R*ns)();P=(R*nc)() if matrix else None;out=Post()
    f=M.lib.lift_posterior_effective if cp[:4]==b"NCL2" else M.lib.lift_posterior;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,Z,U,U,Z,U,Z,U,U,C.c_double,Z,Z,Z,Z,Z,U,Z]
    rc=f(M.model.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,ls,D,den,C.c_char_p(bytes(data)),len(data),arr,nw,rem,seconds-(perf_counter()-start),dur,boost,C.byref(sh),launch,P,nc,C.byref(out))
    if rc:raise Unresolved(('native posterior',rc))
    return dur,boost,sh,launch,P,structure(out)
def exact_counts(cp,raw,offsets):
    base,ls,den,words=read(cp);keys=tuple(words);M=ExactFrozen(base);T=sum(ls);coeff=lambda w,u:(T if cp[:4]==b"NCL2" else ls[len(w)])*u;duration=[F(0)]*len(ls);boost=[F(0)]*len(keys);shadow=F(0)
    def pr(h,w):
        p=F(1)
        for y in w:p*=M.probability(M.leaf(h),y);h+=bytes([y])
        return p
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x)
        if not N:continue
        paths=[]
        def rec(i,p,arcs):
            if i>=N:paths.append((p,arcs));return
            h=x[:i];tail=x[i:];Z=T*den+sum(coeff(w,u)*pr(h,w)for w,u in words.items())
            for l,t in enumerate(ls):
                if t:rec(i+l,p*F(t*den,Z),arcs+[(l,-1)])
            for j,(w,u)in enumerate(words.items()):
                if tail.startswith(w):rec(i+len(w),p*F(coeff(w,u),Z),arcs+[(len(w),j)])
                elif w.startswith(tail):rec(i+len(w),p*F(coeff(w,u),Z)*pr(x,w[len(tail):]),arcs+[(len(w),j)])
        rec(0,F(1),[]);Z=sum(p for p,a in paths)
        for p,arc in paths:
            for l,j in arc:
                duration[l]+=p/Z
                if j<0:shadow+=p/Z
                else:boost[j]+=p/Z
    return duration,boost,shadow
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1))
    M=NativeLift('./libneutral_posterior.so',base,2**28,60.);n=0
    def contains(r,e):
        lo,hi=map(ep,r.pair());assert lo<=e<=hi,(lo,e,hi)
    for tickets,den,words,effective in [((0,2,3,5),1,{},False),((0,4,0,1),4,{b'aba':2,b'baa':7},False),((0,3,7,1),2,{b'a':1,b'ab':3,b'aba':6,b'baa':8},False),((0,1,0,0),2,{b'ab':3,b'aba':6,b'baa':8},True)]:
      cp=wire(base,tickets,den,words,effective)
      for k in range(5):
       for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k//2,k);d,w,s,a,P,stats=posterior(M,cp,raw,off,10.);D,W,S=exact_counts(cp,raw,off)
        for r,e in zip(d,D):contains(r,e)
        for r,e in zip(w,W):contains(r,e)
        contains(s,S);lo=sum(ep(r.pair()[0])for r in a);hi=sum(ep(r.pair()[1])for r in a);assert lo<=sum(D)<=hi
        n+=1
    M.close();print('neutral actual posterior exact controls',n)
def fit(cp_path,prefix="phase100_post"):
    import json,time,hashlib,resource
    t=time.monotonic();cp=Path(cp_path).read_bytes();base,ls,den,words=read(cp)
    raw=Path('phase96_tinystories_train.raw').read_bytes();meta=json.load(open('phase96_tinystories_train_meta.json'));assert hashlib.sha256(raw).hexdigest()==meta['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];budget=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds']
    M=NativeLift('./libneutral_posterior.so',base,mem,budget)
    d,w,s,a,P,st=posterior(M,cp,raw,meta['offsets'],budget-(time.monotonic()-t));M.close()
    # Private numeric state ledger with canonical operation IDs, no raw bytes.
    import numpy as np
    idx=np.asarray([i for i,r in enumerate(a)if r.lo.m],dtype=np.uint32);A=np.ctypeslib.as_array(a)[idx];P0=np.ctypeslib.as_array(P).reshape(len(a),len(w))[idx,:] if P is not None else None
    idx.tofile(prefix+'_state_ids.u32');A.tofile(prefix+'_launch.r32')
    if P0 is not None:P0.tofile(prefix+'_probs.r32')
    out={'scope':'FIT-only actual full all-use posterior with strict censor and state launch normalizers; source frozen prior CP, no validation','source_sha':meta['sha'],'cp_sha':hashlib.sha256(cp).hexdigest(),'duration':[r.pair()for r in d],'boost':[r.pair()for r in w],'shadow':s.pair(),'active_states':len(idx),'words':len(w),'stats':st,'elapsed_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path(prefix+'_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k not in ('duration','boost','shadow')})
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit(*sys.argv[1:])
    else:check()
