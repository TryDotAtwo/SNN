from phase109_direct_provider import *
from phase89_smoothing import lam
class Bin(C.Structure):
    _fields_=[(k,R)for k in ('J','JP','M','E')]
class BinStats(C.Structure):
    _fields_=[(k,U)for k in ('docs','events','available','used','named')]+[('seconds',C.c_double)]
def bins(lib,writer,raw,offsets,memory,seconds):
    t=perf_counter();base,wd,pr=provider_read(writer);assert len(pr)==1;k,wn=next(iter(pr.items()));M=NativeFrozen(lib,base,memory,seconds)
    eta,rows=cpread(base);maxden=max(sum(u for _,u in r)+lam(len(r),eta)for r in rows.values());cap=2+M.preparation['maxdepth']*(8+M.preparation['maxchain']*maxden.bit_length())
    if cap*C.sizeof(Bin)>memory-M.preparation['named']:raise Unresolved('derived bin capacity')
    q=(Bin*cap)();off=(U*len(offsets))(*offsets);s=BinStats()
    f=M.lib.direct_provider_bins;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,C.c_double,Z,U,Z]
    rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,memory-M.preparation['named'],seconds-(perf_counter()-t),q,cap,C.byref(s));M.close()
    if rc:raise Unresolved(('direct bins',rc))
    return structure(s),[{'exponent':-i,**structure(a)}for i,a in enumerate(q)if a.M.lo.m]
def fit():
    import json,time,hashlib,resource
    from phase105_slot_complete import p
    t=perf_counter();w=Path('training_phase102_key0_em_proposal.bin').read_bytes();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();assert hashlib.sha256(raw).hexdigest()==m['sha']
    mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];s,q=bins('./libdirect_bins.so',w,raw,m['offsets'],mem,bud)
    old=json.load(open('phase109_direct_summary_result.json'));assert hashlib.sha256(w).hexdigest()==old['writer_sha']
    for k in ('J','JP','M','E'):
        lo=sum(p(r[k][0])for r in q);hi=sum(p(r[k][1])for r in q);a,b=map(p,old['stats'][k]);assert lo<=b and a<=hi
    o={'scope':'FIT-only exact actual old writer posterior dyadic probability exponent partition, grouped Jensen sufficient statistics, no raw/word rows/test','source_sha':m['sha'],'writer_sha':old['writer_sha'],'stats':s,'bins':q,'elapsed_s':perf_counter()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};Path('phase109_direct_bins_result.json').write_text(json.dumps(o,indent=2));print({k:v for k,v in o.items()if k!='bins'})
if __name__=='__main__':fit()
