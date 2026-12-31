"""Actual typed keyed last-write associative memory code and raw score."""
from phase106_keyed_slot import *
from phase102_causal_provider import exact as writer_exact
class KScore(C.Structure):
    _fields_=[('relative',R),('paid',R)]+[(k,U)for k in ('docs','events','states','max_states','active','exceptions','sparse_docs','dense_docs','affine_queries','affine_compositions','read_terms','write_terms','strict_terms','named')]+[('seconds',C.c_double)]
def keyed_wire(writer,mode,reader_num,reader_den):
    _,_,p=provider_read(writer);assert len(p)==1 and type(mode)is int and mode in (0,1) and reader_num>0 and reader_den>0
    return b'KMR1'+field(writer)+put(mode)+put(reader_num)+put(reader_den)
def keyed_read(cp):
    assert cp[:4]==b'KMR1';writer,p=readfield(cp,4);mode,p=get(cp,p);n,p=get(cp,p);v,p=get(cp,p);assert p==len(cp)and keyed_wire(writer,mode,n,v)==cp
    return writer,mode,n,v
def score(lib,writer,mode,reader_num,reader_den,raw,offsets,memory,seconds,fee=0,route='auto'):
    t=perf_counter();base,den,programs=provider_read(writer);assert len(programs)==1
    k,u=next(iter(programs.items()));M=NativeFrozen(lib,base,memory,seconds)
    for x in (*offsets,len(raw),len(offsets)-1,k,u,den,mode,reader_num,reader_den):uint64(x)
    if not offsets or offsets[0]or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError('offsets')
    off=(U*len(offsets))(*offsets);s=KScore()
    f=M.lib.keyed_slot_score;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,U,I,U,C.c_double,C.c_int,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,u,den,mode,reader_num,reader_den,fee,memory-M.preparation['named'],seconds-(perf_counter()-t),{'auto':0,'sparse':1,'dense':2}[route],C.byref(s));M.close()
    if rc:raise Unresolved(('keyed scorer',rc))
    return structure(s)
def exact_score(writer,mode,rn,rd,raw,offsets):
    base,den,programs=provider_read(writer);k,u=next(iter(programs.items()));B=ExactFrozen(base);dict0=set(B.contexts);prefixes={c[:i]for c in dict0 for i in range(len(c)+1)};bw=F(u,den);br=F(rn,rd)
    def pr(h,w):
        p=F(1)
        for y in w:p*=B.probability(B.leaf(h),y);h+=bytes([y])
        return p
    def key(h,mo):
        S=prefixes if mo==0 else dict0
        return next((h[-d:]if d else b''for d in range(min(len(h),B.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    total=F(1)
    for a,b in zip(offsets,offsets[1:]):
        x=raw[a:b];N=len(x);last={};words=[];keys=[]
        for i in range(N):
            h=x[:i];keys.append(key(h,mode));q=key(h,k);j=last.get(q);last[q]=i
            w=max((c for c in dict0 if c and x[j:i].startswith(c)),key=len,default=b'')if j is not None else b'';words.append(w)
        alpha=[{}for _ in range(N+1)];alpha[0][None]=F(1);censor=F(0)
        for i in range(N):
            h=x[:i];tail=x[i:];w=words[i];pkey=keys[i]
            for v,p in alpha[i].items():
                r=v[1]if v is not None and v[0]==pkey else b''
                z=1+(bw*pr(h,w)if w else 0)+(br*pr(h,r)if r else 0)
                alpha[i+1][v]=alpha[i+1].get(v,F(0))+p/z
                for s,beta,target in ((w,bw,(pkey,w)),(r,br,v)):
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
      for mode in (0,1):
       for rn,rd in ((0,1),(1,5),(3,2)):
        for k in range(6):
         for seq in product(b'ab',repeat=k):
          raw=bytes(seq);off=(0,k);e=exact_score(writer,mode,rn,rd,raw,off)
          for route in ('sparse','dense','auto'):
           s=score('./libkeyed_score.so',writer,mode,rn,rd,raw,off,2**28,60.,route=route);lo,hi=map(ep,s['relative']);assert lo<=e<=hi,(raw,mode,rn,route,e,s);n+=1
          if rn==0:assert e==writer_exact(base,raw,off,3,prog)[0]
    print('keyed memory dense/sparse exact controls',n)
def fit(cp_path,out):
    import json,time,hashlib,resource
    from phase79_context_fit import disp
    t=perf_counter();cp=Path(cp_path).read_bytes();writer,mode,rn,rd=keyed_read(cp);base,_,_=provider_read(writer);m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];s=score('./libkeyed_score.so',writer,mode,rn,rd,raw,m['offsets'],mem,300.,fee=len(cp)-len(base))
    r={'scope':'FIT-only actual learned keyed latent store/read law, adaptive exact sparse/dense source chart; no test','mode':mode,'reader_num':rn,'reader_den':rd,'code_bytes':len(cp),'cp_sha':hashlib.sha256(cp).hexdigest(),'writer_sha':hashlib.sha256(writer).hexdigest(),'raw_gain':disp(s['relative']),'paid_gain':disp(s['paid']),'stats':s,'source_sha':m['sha'],'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path(out).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items()if k!='stats'})
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:fit(*sys.argv[1:])
    else:check()
