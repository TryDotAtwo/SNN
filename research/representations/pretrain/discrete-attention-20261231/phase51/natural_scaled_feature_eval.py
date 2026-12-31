"""Single frozen paid dyadic feature evaluation; fixed-length raw byte law."""
import pathlib,subprocess,json,hashlib,time,math,resource
from fractions import Fraction as F
from causal_feature_bitsets import Tape
from packed_feature_selector import indices
from dyadic_amplitude import alpha,raw_ratio
from affine_address_template import uv,zig
from causal_squared_features import feature_code
from collections import Counter
R=json.loads(pathlib.Path('natural_scaled_feature_fit_result.json').read_text());b=pathlib.Path('natural_scaled_feature_frozen.bin').read_bytes()
assert hashlib.sha256(b).hexdigest()==R['checkpoint_sha256'] and R['feature'] is not None and R['paid_gain_bits']>0
u,h,m=R['feature'];f=tuple(u),tuple(h),m;y=R['output'];k=R['shift'];d=R['base_order'];a=alpha(k)
assert b==b'QFS1'+uv(d)+uv(1)+feature_code(f,y,1)+uv(zig(k))
t=time.perf_counter();raw=pathlib.Path('wells35_holdout_chapter.raw').read_bytes();N=len(raw);cap=12*(2+N*(3*d+1))
z=subprocess.check_output(['./ppm_target_rational','wells35_holdout_chapter.raw',str(d),str(cap)],text=True);Q=[F(*map(int,l.split()))for l in z.splitlines()];assert len(Q)==N
T=Tape([tuple(c+1 for c in raw)]);P=T.pattern(f[0],m!=2);G=T.gate(f[1]);mask=T.feature(P,G,'even'if m==3 else'parity')&((1<<N)-1)
hits=[Q[i]for i in indices(mask)if raw[i]+1==y];r=raw_ratio(hits,mask.bit_count(),a)
A=Counter(p.numerator for p in Q);B=Counter(p.denominator for p in Q)
p=F(math.prod(x**n for x,n in A.items()),math.prod(x**n for x,n in B.items()))
base=-math.log2(p.numerator)+math.log2(p.denominator);gain=math.log2(r.numerator)-math.log2(r.denominator);bits=8*R['incremental_bytes']
print(json.dumps(dict(bytes=N,sha256=hashlib.sha256(raw).hexdigest(),base_order=d,base_nll=base,model_nll=base-gain,raw_gain_bits=gain,paid_gain_bits=gain-bits,activated=mask.bit_count(),target_hits=len(hits),model_incremental_bytes=R['incremental_bytes'],ppm_cap=cap,seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
