"""Matched deterministic public-store control, no latent commit assumption."""
from phase106_keyed_score import *
class PStats(C.Structure):
    _fields_=[(k,R)for k in ('relative','paid','expected','compatible','launches','zmax')]+[(k,U)for k in ('docs','events','commits','eligible','complete','strict','named')]+[('seconds',C.c_double)]
def public_wire(writer,mode,rn,rd):
    keyed_wire(writer,mode,rn,rd)
    return b'PMR1'+field(writer)+put(mode)+put(rn)+put(rd)
def public_read(cp):
    assert cp[:4]==b'PMR1';w,p=readfield(cp,4);m,p=get(cp,p);n,p=get(cp,p);d,p=get(cp,p);assert p==len(cp)and public_wire(w,m,n,d)==cp
    return w,m,n,d
def run(lib,writer,mode,rn,rd,raw,offsets,memory,seconds,summary=False,fee=0):
    t=perf_counter();base,wd,programs=provider_read(writer);assert len(programs)==1;k,wn=next(iter(programs.items()));M=NativeFrozen(lib,base,memory,seconds)
    for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,mode,rn,rd):uint64(x)
    if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    D=M.preparation['maxdepth']+1;q=(R*D)();off=(U*len(offsets))(*offsets);s=PStats()
    f=M.lib.public_store_run;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,U,I,U,C.c_double,C.c_int,Z,U,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,mode,rn,rd,fee,memory-M.preparation['named'],seconds-(perf_counter()-t),int(summary),q,D,C.byref(s));M.close()
    if rc:raise Unresolved(('public store',rc))
    return structure(s),[z.pair()for z in q]
def exact(writer,mode,rn,rd,raw,offsets):
    base,wd,programs=provider_read(writer);k,wn=next(iter(programs.items()));B=ExactFrozen(base);dict0=set(B.contexts);prefixes={c[:i]for c in dict0 for i in range(len(c)+1)};bw=F(wn,wd);br=F(rn,rd)
    def pr(h,w):
        p=F(1)
        for y in w:p*=B.probability(B.leaf(h),y);h+=bytes([y])
        return p
    def key(h,mo):
        S=prefixes if mo==0 else dict0
        return next((h[-d:]if d else b''for d in range(min(len(h),B.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    total=F(1);C0=E0=M0=F(0);D=[F(0)]*(B.D+1)
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={};w=[];keys=[];commits={}
        for i in range(N):
            h=x[:i];keys.append(key(h,mode));q=key(h,k);j=last.get(q);last[q]=i
            v=max((c for c in dict0 if c and x[j:i].startswith(c)),key=len,default=b'')if j is not None else b'';w.append(v)
            if v and x[i:].startswith(v):commits[i+len(v)]=(keys[-1],v)
        slot=None;read=[]
        for i in range(N):
            if i in commits:slot=commits[i]
            read.append(slot[1]if slot is not None and slot[0]==keys[i]else b'')
        def c(i,word):
            if not word:return F(0)
            tail=x[i:]
            if tail.startswith(word):return F(1)
            if word.startswith(tail):return pr(x,word[len(tail):])
            return F(0)
        f=[F(0)]*(N+1);f[N]=F(1);old=[F(0)]*(N+1);old[N]=F(1);z=[]
        for i in range(N):
            h=x[:i];z.append(F(1)+(bw*pr(h,w[i])if w[i]else 0))
        for i in range(N-1,-1,-1):
            h=x[:i];v=f[i+1];v0=old[i+1]
            for s,beta in ((w[i],bw),(read[i],br)):
                cv=c(i,s)
                if cv:v+=beta*cv*(f[i+len(s)]if i+len(s)<=N else 1)
            if c(i,w[i]):v0+=bw*c(i,w[i])*(old[i+len(w[i])]if i+len(w[i])<=N else 1)
            f[i]=v/(z[i]+(br*pr(h,read[i])if read[i]else 0));old[i]=v0/z[i]
        total*=f[0];g=[F(0)]*(N+1);g[0]=F(1)
        for i in range(N):
            h=x[:i];M0+=g[i]*old[i]/old[0];g[i+1]+=g[i]/z[i]
            if c(i,w[i])and i+len(w[i])<=N:g[i+len(w[i])]+=g[i]*bw*c(i,w[i])/z[i]
            if not read[i]:continue
            E0+=g[i]*old[i]*pr(h,read[i])/(z[i]*old[0]);cv=c(i,read[i])
            if cv:
                q=g[i]*cv*(old[i+len(read[i])]if i+len(read[i])<=N else 1)/(z[i]*old[0]);C0+=q;D[min(len(read[i]),N-i)]+=q
    return total,E0,C0,M0,D
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
    def contains(r,e):a,b=map(ep,r);assert a<=e<=b,(raw,prog,mode,a,e,b)
    for prog in ({0:2},{1:7}):
      writer=provider_wire(base,3,prog)
      for mode in (0,1):
       for k in range(7):
        for seq in product(b'ab',repeat=k):
         raw=bytes(seq);off=(0,k);z,E0,C0,M0,D=exact(writer,mode,1,5,raw,off)
         s,q=run('./libpublic_store.so',writer,mode,1,5,raw,off,2**28,60.);contains(s['relative'],z)
         s,q=run('./libpublic_store.so',writer,mode,0,1,raw,off,2**28,60.,True);contains(s['expected'],E0);contains(s['compatible'],C0);contains(s['launches'],M0)
         for r,e in zip(q,D):contains(r,e)
         n+=1
    print('public deterministic store exact controls',n)
def fit(writer_path,mode):
    import json,time,hashlib,resource
    t=perf_counter();writer=Path(writer_path).read_bytes();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];s,q=run('./libpublic_store.so',writer,mode,0,1,raw,m['offsets'],mem,bud,True)
    r={'scope':'FIT-only matched deterministic public-store read-neutral control, same causal writer and selected key mode, commit latest matching proposal completion, no hidden labels and no test','source_sha':m['sha'],'writer_sha':hashlib.sha256(writer).hexdigest(),'mode':mode,'stats':s,'compatible_by_consumed_length':q,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};Path('phase107_public_exposure_result.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit(sys.argv[1],int(sys.argv[2]))
    else:check()
