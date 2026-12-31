"""Prospective TRAIN-only packed first insertion with exact PPM target law."""
import pathlib,subprocess,json,time,resource,math,hashlib,sys
from fractions import Fraction as F
from collections import Counter
from packed_feature_bestfirst import fit
from causal_squared_features import feature_code
from affine_address_template import uv
raw=pathlib.Path('carroll11_train_chapter.raw').read_bytes();N=len(raw)
t=time.perf_counter();R=[];best=None
for d in range(17): # declared 128-bit byte suffix comparator contract
 cap=12*(2+N*(3*d+1));z=subprocess.check_output(['./ppm_target_rational','carroll11_train_chapter.raw',str(d),str(cap)],text=True)
 Q=[F(*map(int,l.split()))for l in z.splitlines()];assert len(Q)==N
 A=Counter(p.numerator for p in Q);B=Counter(p.denominator for p in Q)
 p=F(math.prod(a**k for a,k in A.items()),math.prod(b**k for b,k in B.items()))
 r=dict(order=d,arena_cap=cap,nll=-math.log2(p.numerator)+math.log2(p.denominator));R.append(r)
 if best is None or p>best[0]or(p==best[0]and cap<best[2]):best=p,d,cap,Q
p,d,cap,Q=best;base_sec=time.perf_counter()-t
# Explicit cooperative fair-share memory estimate (root plus five workers).
mem=int(next(l.split()[1]for l in pathlib.Path('/proc/meminfo').read_text().splitlines()if l.startswith('MemAvailable:')))*1024
share=mem//6
bits=sum((1+p).numerator.bit_length()+p.numerator.bit_length()+p.denominator.bit_length() for p in Q)
# Conservative integer storage estimates using measured Python object size;
# this is a named logical cap, not total RSS proof.
frac_bytes=2*sys.getsizeof(1<<(bits+N))+sys.getsizeof(F(1));mask_bytes=sys.getsizeof(1<<(N+1))
node=frac_bytes+6*mask_bytes+1024;cache=frac_bytes+mask_bytes+128
max_live=max(1,share//(2*node));max_cached=max(1,share//(2*cache))
ts=time.perf_counter();(f,y),r=fit([tuple(x+1 for x in raw)],tuple(x+1 for x in raw)+(0,),Q+[F(1)],120,allowed=(1<<N)-1,max_live=max_live,max_cached=max_cached)
model=b'QFP1'+uv(d)+uv(int(f is not None))
if f is not None:model+=feature_code(f,y,1)
pathlib.Path('natural_first_feature_frozen.bin').write_bytes(model)
ratio=F(r['paid_ratio']);inc=len(model)-len(b'QFP1'+uv(d)+uv(0))
out=dict(source='Gutenberg11 first chapter',bytes=N,sha256=hashlib.sha256(raw).hexdigest(),base_order=d,base_arena_cap=cap,base_trials=R,base_seconds=base_sec,search=r,search_total_seconds=time.perf_counter()-ts,feature=f,output=y,incremental_bytes=inc,paid_gain_bits=math.log2(ratio.numerator)-math.log2(ratio.denominator),raw_gain_bits=math.log2(ratio.numerator)-math.log2(ratio.denominator)+8*inc,checkpoint_sha256=hashlib.sha256(model).hexdigest(),memory_logical_share=share,estimated_node_bytes=node,max_live=max_live,max_cached=max_cached,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_seconds=time.perf_counter()-t,scope='TRAIN-only; positive paid incumbent required before holdout fetch')
print(json.dumps(out,indent=2))
