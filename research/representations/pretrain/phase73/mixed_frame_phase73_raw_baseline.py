from pathlib import Path
from fractions import Fraction as F
from big_factor_log_intervals import mantissa_bounds
from raw_lexical_odds import put
from time import perf_counter
import hashlib,json,resource,subprocess,sys
def bound(r):
    q=1<<32;return F(mantissa_bounds(int(r['lo_m']),32)[0],q)+int(r['lo_e']),F(mantissa_bounds(int(r['hi_m']),32)[1],q)+int(r['hi_e'])
def fit(raw,sha,out):
    start=perf_counter();P=Path(raw);assert hashlib.sha256(P.read_bytes()).hexdigest()==sha;N=P.stat().st_size
    old=json.load(open('clutrr_phase72_raw_ppm_result.json'));scale=N/Path('clutrr_phase72_fit.raw').stat().st_size;basebudget=(old['full_seconds']-old['copy_seconds'])*scale;fullbudget=old['full_seconds']*scale
    avail=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2
    resource.setrlimit(resource.RLIMIT_AS,(avail,avail));d=0;prev=0.;V=[];best=None
    while True:
        remain=basebudget-(perf_counter()-start)
        cap=12*(2+N*(3*d+1))
        # Actual capacity of live arena plus raw, inverse, temporary and
        # external AS. No arbitrary depth cutoff; remaining measured.
        if cap+N*35>=avail or cap//12>=2**32 or remain<=prev:break
        t=perf_counter()
        try:r=subprocess.check_output(['./ppm_interval_copy',raw,str(d),str(cap),'base',str(remain)],text=True,timeout=max(.001,remain))
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):break
        Z=list(map(json.loads,r.splitlines()));a,b=bound(Z[0]);w=b'PPM2'+put(d)+put(cap);g=(a+8*len(w),b+8*len(w));prev=perf_counter()-t
        row=dict(depth=d,capacity=cap,bytes=len(w),raw_NLL=list(map(str,(a,b))),paid_NLL=list(map(str,g)),paid_display=list(map(float,g)),wall=prev,state=Z[1]);V.append(row);print(json.dumps(row),flush=True)
        if best is None or g[1]<best[0][0]:best=(g,w,row)
        d+=1
    if best is None:raise RuntimeError('no base')
    base=best[2];w=best[1];Path(out+'_base.bin').write_bytes(w);Path(out+'_base_selection.json').write_text(json.dumps(dict(scope='fresh raw FIT-only affordable depth menu',rows=V,best=base,seconds=perf_counter()-start,base_budget=basebudget,AS_cap=avail),indent=2))
    remain=fullbudget-(perf_counter()-start)
    if remain<=0:raise RuntimeError('no copy budget')
    t=perf_counter()
    r=subprocess.check_output(['./ppm_interval_copy',raw,str(base['depth']),str(base['capacity']),'fit',str(remain)],text=True,timeout=remain+1)
    Path(out+'_native.jsonl').write_text(r);Z=list(map(json.loads,r.splitlines()));A=[]
    # Base exact counter law same as selected depth/cap, verify intersect.
    lo,hi=bound(Z[0]);assert max(lo,F(base['raw_NLL'][0]))<=min(hi,F(base['raw_NLL'][1]));inc=None
    for x in Z:
        if x['kind']!='score':continue
        cp=b'AIPC'+put(len(w))+w+put(x['K'])+put(x['a'])+put(x['b']);fee=8*(len(cp)-len(w));a,b=bound(x);g=(a-fee,b-fee)
        q=dict(K=x['K'],a=x['a'],b=x['b'],bytes=len(cp),paid_gain=list(map(str,g)),paid_display=list(map(float,g)),wall=x['seconds']);A.append(q)
        if inc is None or g[0]>inc[0][1]:inc=(g,cp,q)
    good=bool(inc and inc[0][0]>0);R=dict(scope='same adaptive PPM base and copy, fresh self-supervised raw FIT only; no TEST',base=base,base_sha=hashlib.sha256(w).hexdigest(),candidate_count=len(A),best=inc[2]if inc else None,accepted=good,full_seconds=perf_counter()-start,copy_seconds=perf_counter()-t,AS_cap=avail,final=Z[-1],candidates=A)
    if good:Path(out+'_copy.bin').write_bytes(inc[1]);R['copy_sha']=hashlib.sha256(inc[1]).hexdigest()
    Path(out+'_result.json').write_text(json.dumps(R,indent=2));print(json.dumps({k:v for k,v in R.items()if k!='candidates'}),flush=True)
if __name__=='__main__':fit(*sys.argv[1:])
