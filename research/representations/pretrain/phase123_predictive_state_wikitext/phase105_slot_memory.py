"""Exact neutral latent store/read exposure for the existing causal writer."""
from phase102_causal_provider import *
class SlotStats(C.Structure):
    _fields_=[(k,R)for k in ('expected','compatible','launches','zmax')]+[(k,U)for k in ('docs','events','stores','unique_words','max_words','max_active','active_queries','cache_hits','cache_misses','direct_queries','named')]+[('seconds',C.c_double)]
def expose(lib,writer,raw,offsets,memory,seconds):
    t=perf_counter();base,den,programs=provider_read(writer);assert len(programs)==1
    key,u=next(iter(programs.items()));M=NativeFrozen(lib,base,memory,seconds)
    for x in (*offsets,len(raw),len(offsets)-1,key,u,den):uint64(x)
    if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    d=M.preparation['maxdepth']+1;v=(R*d)();s=SlotStats();off=(U*len(offsets))(*offsets)
    f=M.lib.slot_read_exposure;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,C.c_double,Z,U,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,key,u,den,memory-M.preparation['named'],seconds-(perf_counter()-t),v,d,C.byref(s));M.close()
    if rc:raise Unresolved(('slot read exposure',rc))
    return structure(s),[x.pair()for x in v]
def exact(writer,raw,offsets):
    base,den,programs=provider_read(writer);k,u=next(iter(programs.items()));M=ExactFrozen(base);words=set(M.contexts);prefixes={c[:i]for c in words for i in range(len(c)+1)}
    def key(h):
        S=prefixes if k==0 else words
        return next((h[-d:]if d else b''for d in range(min(len(h),M.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    def pr(h,w):
        p=F(1)
        for y in w:p*=M.probability(M.leaf(h),y);h+=bytes([y])
        return p
    E=C0=L0=F(0);Zmax=F(1);D=[F(0)]*(M.D+1)
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={};w=[];e=[];c=[];z=[]
        for i in range(N):
            h=x[:i];q=key(h);j=last.get(q);last[q]=i
            v=max((c0 for c0 in words if c0 and x[j:i].startswith(c0)),key=len,default=b'')if j is not None else b'';w.append(v);ev=pr(h,v)if v else F(0);e.append(ev);tail=x[i:];cv=F(0)
            if v and tail.startswith(v):cv=F(1)
            elif v and v.startswith(tail):cv=pr(x,v[len(tail):])
            c.append(cv);z.append(1+F(u,den)*ev);Zmax=max(Zmax,z[-1])
        f=[F(0)]*(N+1);f[N]=F(1)
        for i in range(N-1,-1,-1):
            l=len(w[i]);p=f[i+1]
            if c[i]:p+=F(u,den)*c[i]*(f[i+l]if i+l<=N else 1)
            f[i]=p/z[i]
        alpha=[{}for _ in range(N+1)];alpha[0][b'']=F(1)
        for i in range(N):
            h=x[:i];tail=x[i:];l=len(w[i])
            for v,av in alpha[i].items():
                L0+=av*f[i]/f[0]
                alpha[i+1][v]=alpha[i+1].get(v,F(0))+av/z[i]
                if c[i] and i+l<=N:alpha[i+l][w[i]]=alpha[i+l].get(w[i],F(0))+av*F(u,den)*c[i]/z[i]
                if not v:continue
                E+=av*f[i]*pr(h,v)/(z[i]*f[0]);l0=min(len(v),len(tail));cv=F(0)
                if tail.startswith(v):cv=F(1)
                elif v.startswith(tail):cv=pr(x,v[len(tail):])
                if cv:
                    q=av*cv*(f[i+len(v)]if i+len(v)<=N else 1)/(z[i]*f[0]);D[l0]+=q;C0+=q
    return E,C0,L0,Zmax,D
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
    def contains(r,e):
        lo,hi=map(ep,r);assert lo<=e<=hi,(lo,e,hi)
    for programs in ({0:2},{1:7}):
     cp=provider_wire(base,3,programs)
     for k in range(7):
      for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k);s,q=expose('./libslot_memory.so',cp,raw,off,2**28,60.);E,C0,L,Z,D=exact(cp,raw,off)
        for name,v in zip(('expected','compatible','launches','zmax'),(E,C0,L,Z)):contains(s[name],v)
        for r,e in zip(q,D):contains(r,e)
        n+=1
    print('latent slot neutral exposure exact controls',n)
def fit(writer_path,prefix=False):
    import json,time,hashlib,resource
    t=perf_counter();writer=Path(writer_path).read_bytes();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    offsets=m['offsets']
    if prefix:
        idx=max(i for i,q in enumerate(offsets)if q<=248996);offsets=offsets[:idx+1];raw=raw[:offsets[-1]]
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];s,q=expose('./libslot_memory.so',writer,raw,offsets,mem,bud)
    r={'scope':'FIT only accepted causal writer with law-neutral latent store on complete emission, reader-rate zero true all-use derivative with per-length compatible numerator and normalized expected denominator, docs reset; no test','source_sha':m['sha'],'writer_sha':hashlib.sha256(writer).hexdigest(),'stats':s,'compatible_by_consumed_length':q,'prefix_source_pilot':prefix,'raw_bytes':len(raw),'docs':len(offsets)-1,'raw_sha':hashlib.sha256(raw).hexdigest(),'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path('phase105_slot_prefix_result.json' if prefix else 'phase105_slot_exposure_result.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit(sys.argv[1],len(sys.argv)>2)
    else:check()
