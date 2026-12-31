"""Frozen independent raw prefix evaluation, proper adaptive PPM2 vs AIPC.
Both fresh same-history causal base, no candidate selection or fit."""
from pathlib import Path
from fractions import Fraction as F
from raw_lexical_odds import put,get
from ppm_interval_fit import bound
from time import perf_counter
import json,hashlib,resource,subprocess,sys
def main(raw,sha,base,base_sha,copy,copy_sha,out,seconds):
 t=perf_counter();P=Path(raw);assert hashlib.sha256(P.read_bytes()).hexdigest()==sha
 B=Path(base).read_bytes();C=Path(copy).read_bytes();assert hashlib.sha256(B).hexdigest()==base_sha and hashlib.sha256(C).hexdigest()==copy_sha
 assert B[:4]==b'PPM2';d,p=get(B,4);cap,p=get(B,p);assert p==len(B)and B==b'PPM2'+put(d)+put(cap)
 assert C[:4]==b'AIPC';n,p=get(C,4);assert C[p:p+n]==B;p+=n;K,p=get(C,p);a,p=get(C,p);b,p=get(C,p);assert p==len(C)and C==b'AIPC'+put(len(B))+B+put(K)+put(a)+put(b)
 avail=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2;resource.setrlimit(resource.RLIMIT_AS,(avail,avail))
 r=subprocess.check_output(['./ppm_interval_copy',raw,str(d),str(cap),'frozen',str(seconds),str(K),f'{a}:{b}'],text=True,timeout=float(seconds)+1)
 V=list(map(json.loads,r.splitlines()));baseL=bound(V[0]);g=bound(V[-1]);fee=8*(len(C)-len(B));Q=(baseL[0]-g[1],baseL[1]-g[0]);R=dict(scope='new independent raw book, frozen adaptive PPM and same-history causal copy, no retune',input_sha256=sha,bytes=P.stat().st_size,base_sha=base_sha,copy_sha=copy_sha,base_bytes=len(B),copy_bytes=len(C),base_NLL=list(map(str,baseL)),copy_NLL=list(map(str,Q)),raw_gain=list(map(str,g)),paid_gain=list(map(str,(g[0]-fee,g[1]-fee))),base_NLL_display=list(map(float,baseL)),copy_NLL_display=list(map(float,Q)),paid_gain_display=list(map(float,(g[0]-fee,g[1]-fee))),depth=d,K=K,gate=[a,b],state=V[1],native=V[-1],base_seconds=V[0]['seconds'],total_seconds=perf_counter()-t,peak_child_RSS_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,AS_cap=avail)
 Path(out).write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(*sys.argv[1:])
