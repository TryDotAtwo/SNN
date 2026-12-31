"""Exact causal dynamic program providers and independent rational reference.
DPR1 stores only FNG base, program ID and positive integer odds, not output words."""
from phase100_neutral_lift import *
class Program(C.Structure):
    _fields_=[('id',U),('odds',U)]
class Summary(C.Structure):
    _fields_=[('expected',R),('compatible',R),('nonoverlap',R)]+[(k,U)for k in ('available','complete','strict','bytes')]
class Stats(C.Structure):
    _fields_=[('relative',R),('paid',R)]+[(k,U)for k in ('docs','events','programs','available','complete','strict','named','lookups')]+[('seconds',C.c_double)]
def provider_wire(base,den,programs):
    assert den>0 and programs and all(type(i)is int and i in (0,1) and type(u)is int and u>0 for i,u in programs.items())
    z=put(den)+put(len(programs))+b''.join(put(i)+put(u)for i,u in sorted(programs.items()))
    return b'DPR1'+field(base)+field(z)
def provider_read(cp):
    assert cp[:4]==b'DPR1';base,p=readfield(cp,4);z,p=readfield(cp,p);assert p==len(cp)
    den,p=get(z,0);n,p=get(z,p);programs={}
    for _ in range(n):i,p=get(z,p);u,p=get(z,p);assert i not in programs;programs[i]=u
    assert p==len(z)and provider_wire(base,den,programs)==cp
    return base,den,programs
class NativeProvider:
    def __init__(self,lib,base,memory,seconds):
        self.M=NativeFrozen(lib,base,memory,seconds);self.lib=self.M.lib;self.base=base;self.mem=memory
        f=self.lib.dynamic_provider_run;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,Z,U,U,I,U,C.c_double,C.c_int,Z,Z]
    def run(self,raw,offsets,den,programs,seconds,summary=False,code=None):
        t=perf_counter()
        for x in (*offsets,len(raw),len(offsets)-1,den,*programs.keys(),*programs.values()):uint64(x)
        if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
        p=(Program*len(programs))(*(Program(i,u)for i,u in sorted(programs.items())));off=(U*len(offsets))(*offsets);sr=(Summary*len(programs))();s=Stats()
        if not summary and (code is None or provider_read(code)!=(self.base,den,programs)):raise ValueError("actual provider code/law mismatch")
        fee=0 if summary else len(code)-len(self.base)
        rc=self.lib.dynamic_provider_run(self.M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,p,len(programs),den,fee,self.mem-self.M.preparation['named'],seconds-(perf_counter()-t),int(summary),sr,C.byref(s))
        if rc:raise Unresolved(('native dynamic provider',rc))
        return structure(s),{i:structure(q)for i,q in zip(sorted(programs),sr)}
    def close(self):self.M.close()
def exact(base,raw,offsets,den,programs):
    M=ExactFrozen(base);dictionary=set(M.contexts);prefixes={w[:i]for w in dictionary for i in range(len(w)+1)}
    def key(h,k):
        s=prefixes if k==0 else dictionary
        return next((h[-d:]if d else b'' for d in range(min(len(h),M.D),-1,-1)if (h[-d:]if d else b'')in s),b'')
    def pr(h,w):
        z=F(1)
        for y in w:z*=M.probability(M.leaf(h),y);h+=bytes([y])
        return z
    total=F(1);stats={k:{'expected':F(0),'compatible':F(0),'nonoverlap':F(0),'available':0,'complete':0,'strict':0,'bytes':0}for k in programs}
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={k:{}for k in programs};ledger={k:[]for k in programs}
        for i in range(N):
            h=x[:i]
            for k in programs:
                q=key(h,k);j=last[k].get(q);last[k][q]=i;w=b''
                if j is not None:w=max((w0 for w0 in dictionary if w0 and x[j:i].startswith(w0)),key=len,default=b'')
                if not w:ledger[k].append((0,F(0),F(0)));continue
                e=pr(h,w);c=F(0);tail=x[i:]
                if tail.startswith(w):c=F(1)
                elif w.startswith(tail):c=pr(x,w[len(tail):])
                ledger[k].append((len(w),e,c));s=stats[k];s['expected']+=e;s['compatible']+=c;s['available']+=1;s['bytes']+=len(w)
                if c:s['complete' if len(w)<=len(tail) else 'strict']+=1
        f=[F(0)]*(N+1);f[N]=F(1)
        for i in range(N-1,-1,-1):
            z=F(den);v=den*f[i+1]
            for k,u in programs.items():
                l,e,c=ledger[k][i];z+=u*e
                if c:v+=u*c*(f[i+l]if i+l<=N else 1)
            f[i]=v/z
        total*=f[0]
        for k in programs:
            dp=[F(0)]*(N+1)
            for i,(l,e,c)in enumerate(ledger[k]):
                if i:dp[i]=max(dp[i],dp[i-1])
                if c:dp[min(N,i+l)]=max(dp[min(N,i+l)],dp[i]+c)
            if N:dp[N]=max(dp[N],dp[N-1])
            stats[k]['nonoverlap']+=dp[N]
    return total,stats
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1))
    M=NativeProvider('./libdynamic_provider.so',base,2**28,60.);n=0
    for programs in ({0:1},{1:7},{0:2,1:3}):
      cp=provider_wire(base,3,programs);assert provider_read(cp)==(base,3,programs)
      for k in range(6):
       for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k//2,k);s,q=M.run(raw,off,3,programs,10.,code=cp);e,r=exact(base,raw,off,3,programs);lo,hi=map(ep,s['relative']);assert lo<=e<=hi,(raw,programs,lo,e,hi)
        for j,u in q.items():
         for key in ('expected','compatible','nonoverlap'):
          lo,hi=map(ep,u[key]);assert lo<=r[j][key]<=hi
         for key in ('available','complete','strict','bytes'):assert u[key]==r[j][key]
        n+=1
    M.close();print('causal dynamic provider exact controls',n)
def fit_summary():
    import json,time,hashlib,resource
    t=time.monotonic();base=Path('phase96_smoothed_selected.bin').read_bytes();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];M=NativeProvider('./libdynamic_provider.so',base,mem,bud)
    s,q=M.run(raw,m['offsets'],1,{0:0,1:0},bud-(time.monotonic()-t),summary=True);M.close()
    z={'scope':'FIT-only two structurally derived causal provider key representations, no validation, prior fully observed prefix only; exact C,E and weighted disjoint opportunity lower W','source_sha':m['sha'],'base_sha':hashlib.sha256(base).hexdigest(),'stats':s,'programs':q,'elapsed_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path('phase102_provider_summary.json').write_text(json.dumps(z,indent=2));print(z)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit_summary()
    else:check()
