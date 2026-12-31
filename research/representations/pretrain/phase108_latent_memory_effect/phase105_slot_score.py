"""Portable actual latent store/read code, exact finite raw marginal."""
from phase105_slot_memory import *
from phase102_causal_provider import exact as writer_exact
class ScoreStats(C.Structure):
    _fields_=[('relative',R),('paid',R)]+[(k,U)for k in ('docs','events','states','max_states','read_terms','write_terms','strict_terms','cache_hits','cache_misses','named')]+[('seconds',C.c_double)]
def slot_wire(writer,reader_num,reader_den):
    provider_read(writer);assert reader_num>0 and reader_den>0
    return b'SMR1'+field(writer)+put(reader_num)+put(reader_den)
def slot_read(cp):
    assert cp[:4]==b'SMR1';writer,p=readfield(cp,4);n,p=get(cp,p);v,p=get(cp,p);assert p==len(cp)and slot_wire(writer,n,v)==cp
    return writer,n,v
def score(lib,writer,reader_num,reader_den,raw,offsets,memory,seconds,fee=0):
    t=perf_counter();base,den,programs=provider_read(writer);assert len(programs)==1
    k,u=next(iter(programs.items()));M=NativeFrozen(lib,base,memory,seconds)
    for x in (*offsets,len(raw),len(offsets)-1,k,u,den,reader_num,reader_den):uint64(x)
    if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    off=(U*len(offsets))(*offsets);s=ScoreStats()
    f=M.lib.slot_read_score;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,I,U,C.c_double,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,u,den,reader_num,reader_den,fee,memory-M.preparation['named'],seconds-(perf_counter()-t),C.byref(s));M.close()
    if rc:raise Unresolved(('slot read score',rc))
    return structure(s)
def exact_score(writer,reader_num,reader_den,raw,offsets):
    base,den,programs=provider_read(writer);k,u=next(iter(programs.items()));B=ExactFrozen(base);dict0=set(B.contexts);prefixes={c[:i]for c in dict0 for i in range(len(c)+1)};bw=F(u,den);br=F(reader_num,reader_den)
    def pr(h,w):
        p=F(1)
        for y in w:p*=B.probability(B.leaf(h),y);h+=bytes([y])
        return p
    def key(h):
        S=prefixes if k==0 else dict0
        return next((h[-d:]if d else b''for d in range(min(len(h),B.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    total=F(1)
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={};words=[]
        for i in range(N):
            h=x[:i];q=key(h);j=last.get(q);last[q]=i
            w=max((c for c in dict0 if c and x[j:i].startswith(c)),key=len,default=b'')if j is not None else b'';words.append(w)
        alpha=[{}for _ in range(N+1)];alpha[0][b'']=F(1);censor=F(0)
        for i in range(N):
            h=x[:i];tail=x[i:];w=words[i]
            for v,p in alpha[i].items():
                z=1+(bw*pr(h,w)if w else 0)+(br*pr(h,v)if v else 0)
                alpha[i+1][v]=alpha[i+1].get(v,F(0))+p/z
                for s,beta,target in ((w,bw,w),(v,br,v)):
                    if not s or not beta:continue
                    if tail.startswith(s):alpha[i+len(s)][target]=alpha[i+len(s)].get(target,F(0))+p*beta/z
                    elif s.startswith(tail):censor+=p*beta*pr(x,s[len(tail):])/z
        total*=sum(alpha[N].values())+censor
    return total
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
    for prog in ({0:2},{1:7}):
      writer=provider_wire(base,3,prog)
      for rn,rd in ((0,1),(1,5),(3,2)):
       for k in range(7):
        for seq in product(b'ab',repeat=k):
         raw=bytes(seq);off=(0,k//2,k);s=score('./libslot_score.so',writer,rn,rd,raw,off,2**28,60.);e=exact_score(writer,rn,rd,raw,off);lo,hi=map(ep,s['relative']);assert lo<=e<=hi,(raw,rn,e,s)
         if rn==0:assert e==writer_exact(base,raw,off,3,prog)[0]
         n+=1
    print('latent slot actual store/read controls',n)
if __name__=='__main__':check()
