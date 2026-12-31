"""Neutral joint duration/operation birth derivatives from supplied raw split."""
from phase100_neutral_lift import *
class Exposure(C.Structure):
    _fields_=[(k,U)for k in ('words','events','docs','complete','strict','flow_edges','flow_terms','max_frontier','named')]+[('seconds',C.c_double)]
def expose(M,raw,offsets,words,seconds):
    start=perf_counter();words=tuple(words); assert words and len(set(words))==len(words)
    for x in (*offsets,len(raw),len(offsets)-1):uint64(x)
    if not offsets or offsets[0] or offsets[-1]!=len(raw) or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError("document offsets")
    bank=bytearray();w=[]
    for s in words:w.append(Word(len(bank),len(s),1));bank.extend(s)
    D=max(map(len,words));arr=(Word*len(w))(*w);ls=(U*(D+1))(0,*([1]*D));off=(U*len(offsets))(*offsets);E=(R*len(w))();O=(R*len(w))();out=Exposure()
    f=M.lib.lift_exposure;f.argtypes=[Z,Z,U,Z,U,Z,U,Z,U,Z,U,U,C.c_double,Z,Z,Z];f.restype=C.c_int
    rc=f(M.model.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,ls,D,C.c_char_p(bytes(bank)),len(bank),arr,len(w),M.memory-M.model.preparation['named'],seconds-(perf_counter()-start),E,O,C.byref(out))
    if rc:raise Unresolved(('native exposure',rc))
    return [(e.pair(),o.pair())for e,o in zip(E,O)],structure(out)
def check():
    from phase88_frozen_context import wire as fw
    from phase89_smoothing import cpwire
    from phase100_neutral_lift_check import ep
    from itertools import product
    base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1))
    words=[b'a',b'aa',b'ab',b'aba',b'baa',b'bbb',b'baab'];M=NativeLift('./libneutral_exposure.so',base,2**28,60.);X=ExactFrozen(base)
    def pr(h,w):
        p=F(1)
        for y in w:p*=X.probability(X.leaf(h),y);h+=bytes([y])
        return p
    n=0
    for k in range(5):
      for seq in product(b'ab',repeat=k):
        raw=bytes(seq);off=(0,k//2,k);q,s=expose(M,raw,off,words,10.)
        for w,(e,o)in zip(words,q):
          E=O=F(0)
          for a,b in zip(off,off[1:]):
            x=raw[a:b]
            for i in range(len(x)):
              E+=pr(x[:i],w);tail=x[i:]
              if tail.startswith(w):O+=1
              elif w.startswith(tail):O+=pr(x,w[len(tail):])
          assert ep(e[0])<=E<=ep(e[1]),(raw,w,e,E)
          assert ep(o[0])<=O<=ep(o[1]),(raw,w,o,O)
          n+=1
    M.close();print('neutral exposure controls',n)
def run():
    import json,time,hashlib,resource
    t=time.monotonic();raw=Path('phase96_tinystories_train.raw').read_bytes();m=json.load(open('phase96_tinystories_train_meta.json'));assert hashlib.sha256(raw).hexdigest()==m['sha']
    cp=Path('phase96_smoothed_selected.bin').read_bytes();eta,rows=cpread(cp);keys=tuple(sorted(rows,key=lambda c:(len(c),c)));offered=[(i,s)for i,s in enumerate(keys)if len(s)>=2];mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];budget=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds']
    M=NativeLift('./libneutral_exposure.so',cp,mem,budget);v,q=expose(M,raw,m['offsets'],[s for i,s in offered],budget-(time.monotonic()-t));M.close()
    r={'scope':'all actual FIT source FNG selected context ids length>=2; directed expected and observed (complete plus strict future) at neutral r1=1, no validation','source_sha':m['sha'],'base_sha':hashlib.sha256(cp).hexdigest(),'rows':[{'id':i,'length':len(s),'expected':e,'observed':o}for (i,s),(e,o)in zip(offered,v)],'stats':q,'total_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    Path('phase100_neutral_exposure_result.json').write_text(json.dumps(r,separators=(',',':')))
    print({k:v for k,v in r.items()if k!='rows'},flush=True)
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:run()
    else:check()
