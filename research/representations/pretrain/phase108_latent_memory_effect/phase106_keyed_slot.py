"""Exact source-neutral typed (launch key,word) slot reader exposures."""
from phase105_slot_memory import *
class KStats(C.Structure):
    _fields_=[('expected',R*2),('compatible',R*2),('launches',R),('zmax',R)]+[(k,U)for k in ('docs','events','stores','max_states')]+[('max_bucket',U*2),('queries',U*2)]+[(k,U)for k in ('hypothetical','named')]+[('seconds',C.c_double)]
def exposure(lib,writer,raw,offsets,memory,seconds):
    t=perf_counter();base,den,progs=provider_read(writer);assert len(progs)==1;k,u=next(iter(progs.items()));M=NativeFrozen(lib,base,memory,seconds)
    for x in (*offsets,len(raw),len(offsets)-1,k,u,den):uint64(x)
    if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    d=M.preparation['maxdepth']+1;v=(R*(2*d))();s=KStats();off=(U*len(offsets))(*offsets)
    f=M.lib.keyed_slot_exposure;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,C.c_double,Z,U,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,u,den,memory-M.preparation['named'],seconds-(perf_counter()-t),v,d,C.byref(s));M.close()
    if rc:raise Unresolved(('keyed slot exposure',rc))
    q={name:(x.pair()if isinstance(x,R)else [y.pair()if isinstance(y,R)else int(y)for y in x]if isinstance(x,C.Array)else x)for name,_ in s._fields_ for x in (getattr(s,name),)}
    return q,[[v[i*d+j].pair()for j in range(d)]for i in range(2)]
def exact(writer,raw,offsets):
    base,den,programs=provider_read(writer);k,u=next(iter(programs.items()));M=ExactFrozen(base);words=set(M.contexts);prefixes={c[:i]for c in words for i in range(len(c)+1)}
    def key(h,mode):
        S=prefixes if mode==0 else words
        return next((h[-d:]if d else b''for d in range(min(len(h),M.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    def pr(h,w):
        p=F(1)
        for y in w:p*=M.probability(M.leaf(h),y);h+=bytes([y])
        return p
    E=[F(0)]*2;CC=[F(0)]*2;D=[[F(0)]*(M.D+1)for _ in range(2)];L0=F(0);Zmax=F(1)
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={};w=[];e=[];c=[];z=[];keys=[]
        for i in range(N):
            h=x[:i];keys.append((key(h,0),key(h,1)));q=keys[-1][k];j=last.get(q);last[q]=i
            v=max((v0 for v0 in words if v0 and x[j:i].startswith(v0)),key=len,default=b'')if j is not None else b'';w.append(v);ev=pr(h,v)if v else F(0);e.append(ev);tail=x[i:];cv=F(0)
            if v and tail.startswith(v):cv=F(1)
            elif v and v.startswith(tail):cv=pr(x,v[len(tail):])
            c.append(cv);z.append(1+F(u,den)*ev);Zmax=max(Zmax,z[-1])
        f=[F(0)]*(N+1);f[N]=F(1)
        for i in range(N-1,-1,-1):
            l=len(w[i]);p=f[i+1]
            if c[i]:p+=F(u,den)*c[i]*(f[i+l]if i+l<=N else 1)
            f[i]=p/z[i]
        alpha=[{}for _ in range(N+1)];alpha[0][None]=F(1)
        for i in range(N):
            h=x[:i];tail=x[i:];l=len(w[i])
            for v,av in alpha[i].items():
                L0+=av*f[i]/f[0];alpha[i+1][v]=alpha[i+1].get(v,F(0))+av/z[i]
                if c[i]and i+l<=N:
                    v0=(keys[i],w[i]);alpha[i+l][v0]=alpha[i+l].get(v0,F(0))+av*F(u,den)*c[i]/z[i]
                if v is None:continue
                kk,ww=v
                for mode in range(2):
                    if kk[mode]!=keys[i][mode]:continue
                    E[mode]+=av*f[i]*pr(h,ww)/(z[i]*f[0]);l0=min(len(ww),len(tail));cv=F(0)
                    if tail.startswith(ww):cv=F(1)
                    elif ww.startswith(tail):cv=pr(x,ww[len(tail):])
                    if cv:
                        q=av*cv*(f[i+len(ww)]if i+len(ww)<=N else 1)/(z[i]*f[0]);D[mode][l0]+=q;CC[mode]+=q
    return E,CC,L0,Zmax,D
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
    def contains(r,e):
        lo,hi=map(ep,r);assert lo<=e<=hi,(lo,e,hi)
    for pr0 in ({0:2},{1:7}):
      cp=provider_wire(base,3,pr0)
      for k in range(7):
       for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k);s,q=exposure('./libkeyed_slot.so',cp,raw,off,2**28,60.);E,C0,L,Z,D=exact(cp,raw,off)
        contains(s['launches'],L);contains(s['zmax'],Z)
        for mode in range(2):
            contains(s['expected'][mode],E[mode]);contains(s['compatible'][mode],C0[mode])
            for r,e in zip(q[mode],D[mode]):contains(r,e)
        n+=1
    print('keyed latent slot neutral exposure exact controls',n)
def fit(writer_path):
    import json,time,hashlib,resource
    t=perf_counter();writer=Path(writer_path).read_bytes();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];s,q=exposure('./libkeyed_slot.so',writer,raw,m['offsets'],mem,bud)
    r={'scope':'FIT-only typed memory slot stores causal launch key and emitted word, reader eligible by structural full/emitted key equality; exact all-use read-neutral exposure, complete/censor, no test','source_sha':m['sha'],'writer_sha':hashlib.sha256(writer).hexdigest(),'stats':s,'compatible_by_consumed_length':q,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path('phase106_keyed_exposure_result.json').write_text(json.dumps(r,indent=2));print(r)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit(sys.argv[1])
    else:check()
