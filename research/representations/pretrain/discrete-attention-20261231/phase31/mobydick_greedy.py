"""Existing weighted antichain trainer, same raw FIT/cap and new total budget."""
import os,sys,time,json,subprocess,struct,hashlib
from pathlib import Path
sys.path.insert(0,sys.argv[1]);from qrnn import Score,cmp
exe=str(Path(sys.argv[1])/'wctx');start=time.perf_counter();cap=int(os.environ['CAP']);budget=float(sys.argv[3]) if len(sys.argv)>3 else 90.;raw=os.environ['DATA']+'.raw';pos=os.environ['DATA']+'.pos';name=sys.argv[4] if len(sys.argv)>4 else 'global_context_greedy';cp=Path(name+'.bin');trial=Path(name+'_temp.bin');weights=os.environ['DATA']+'.weights';cp.write_bytes(Path(sys.argv[2]).read_bytes() if len(sys.argv)>2 else b'CGM1'+bytes([128])*255+bytes(4))
def run(a):return json.loads(subprocess.check_output([exe]+list(map(str,a))))
def price(r):
 # cost in bits -log2 product + 8*wire; exact factor form
 z=Score();z.N=sum(r['counts']);z.Z.update({k:-n for k,n in enumerate(r['counts'])if k and n});z.S=-8*z.N-8*r['wire'];return z
r=run(['score',raw,cp,pos]);trace=[];print('INIT',r['wire'],r['bpb'],flush=True)
while time.perf_counter()-start<budget:
 rem=budget-(time.perf_counter()-start);s=run(['sweep',raw,cp,trial,cap,rem,pos,weights,1]);v=run(['score',raw,trial,pos]);a=cmp(price(r),price(v))<0 # cmp returns higher P for a; candidate lower NLL+wire => candidate higher P
 trace.append(dict(old=r['bits'],candidate=v['bits'],oldwire=r['wire'],wire=v['wire'],accepted=a,sweep=s,elapsed=time.perf_counter()-start));print(trace[-1],flush=True)
 if not a:break
 cp.write_bytes(trial.read_bytes());r=v
out=dict(score=r,fit_seconds=time.perf_counter()-start,trace=trace,sha=hashlib.sha256(cp.read_bytes()).hexdigest());Path(name+'_result.json').write_text(json.dumps(out,indent=2));print('FROZEN',out['score']['bpb'],out['fit_seconds'],flush=True)
