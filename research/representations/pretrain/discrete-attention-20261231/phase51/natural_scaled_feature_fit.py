from pathlib import Path
import subprocess,json,time,math,resource,hashlib,sys
from fractions import Fraction as F
from affine_address_template import uv,zig
from causal_squared_features import feature_code
from scaled_feature_stream import fit
raw=Path('carroll11_train_chapter.raw').read_bytes();N=len(raw);old=json.loads(Path('natural_first_feature_fit_result.json').read_text());d=old['base_order'];c=old['base_arena_cap']
t=time.perf_counter();z=subprocess.check_output(['./ppm_target_rational','carroll11_train_chapter.raw',str(d),str(c)],text=True);Q=[F(*map(int,l.split()))for l in z.splitlines()];assert len(Q)==N;prep=time.perf_counter()-t
mem=int(next(l.split()[1]for l in Path('/proc/meminfo').read_text().splitlines()if l.startswith('MemAvailable:')))*1024
node=8*sys.getsizeof(1<<(N+1))+1024;cap=mem//6//node
(f,y,k),r=fit(tuple(x+1 for x in raw),tuple(x+1 for x in raw)+(0,),Q+[F(1)],120,max_live=cap,max_alpha_bits=mem//6*8//(N+1))
p=F(r.pop('paid_ratio'));r['paid_ratio_num_bits']=p.numerator.bit_length();r['paid_ratio_den_bits']=p.denominator.bit_length();b=b'QFS1'+uv(d)+uv(int(f is not None))
if f is not None:b+=feature_code(f,y,1)+uv(zig(k))
inc=len(b)-len(b'QFS1'+uv(d)+uv(0));Path('natural_scaled_feature_frozen.bin').write_bytes(b)
gain=math.log2(p.numerator)-math.log2(p.denominator)
print(json.dumps(dict(source_bytes=N,source_sha256=old['sha256'],base_order=d,base_nll=min(a['nll']for a in old['base_trials']),feature=f,output=y,shift=k,incremental_bytes=inc,paid_gain_bits=gain,raw_gain_bits=gain+8*inc,checkpoint_sha256=hashlib.sha256(b).hexdigest(),search=r,prep_seconds=prep,total_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,logical_live_cap=cap),indent=2))
