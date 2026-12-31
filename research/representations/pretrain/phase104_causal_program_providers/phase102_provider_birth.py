"""Generic source-only provider support proposals from directed all-use counts.
For up to A simultaneous providers and max actual dictionary word length D,
hard-core relative partition gives log numerator ≥ (C/A)log(1+Aβ/(1+Aβ)^(D-1)).
The lower quadratic β(C-E)-A*C*(D-1/2)*β² is a sufficient natural-log bound.
Candidate primitive dyadic rates derived from exact directed C/E, no test."""
from pathlib import Path
import json,time,hashlib,resource
from fractions import Fraction as F
from itertools import combinations
from phase102_causal_provider import *
from phase100_neutral_lift_check import ep
from phase79_context_fit import disp
def run():
 t=perf_counter();base=Path('phase96_smoothed_selected.bin').read_bytes();m=json.load(open('phase96_tinystories_train_meta.json'));raw=Path('phase96_tinystories_train.raw').read_bytes();data=json.load(open('phase102_provider_summary.json'));assert hashlib.sha256(raw).hexdigest()==m['sha']==data['source_sha'] and hashlib.sha256(base).hexdigest()==data['base_sha']
 _,keys=cpread(base);D=max(1,max(map(len,keys)));mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=json.load(open('phase96_training_result.json'))['seconds']+json.load(open('phase96_calibration_result.json'))['seconds'];M=NativeProvider('./libdynamic_provider.so',base,mem,bud)
 ids=tuple(map(int,data['programs']));rows=[]
 for k in range(1,len(ids)+1):
  for support in combinations(ids,k):
   C0=sum(ep(data['programs'][str(i)]['compatible'][0])for i in support);E=sum(ep(data['programs'][str(i)]['expected'][1])for i in support)
   if C0<=E:continue
   b=(C0-E)/(k*C0*(2*D-1));j=0
   while F(1,2**j)>b:j+=1
   beta=F(1,2**j);gain=beta*(C0-E)-k*C0*(F(D)-F(1,2))*beta**2
   cp=provider_wire(base,beta.denominator,{i:beta.numerator for i in support});fee=8*(len(cp)-len(base));cert=gain-fee # ln2<1, conservative positive raw bits
   if cert<=0:continue
   name='phase102_provider_candidate_'+''.join(map(str,support))+'.bin';Path(name).write_bytes(cp);s,q=M.run(raw,m['offsets'],beta.denominator,{i:beta.numerator for i in support},bud-(perf_counter()-t),code=cp)
   row={'path':name,'support':support,'beta':str(beta),'code_bytes':len(cp),'source_gain_lower_nats':float(gain),'conservative_paid_lower_bits':float(cert),'raw_gain':disp(s['relative']),'paid_gain':disp(s['paid']),'stats':s,'sha':hashlib.sha256(cp).hexdigest()};rows.append(row);print({k:v for k,v in row.items()if k!='stats'},flush=True)
 M.close()
 z={'scope':'FIT-only variable causal provider support, all nonempty program subsets at analytic positive hard-core rate; no global optimum or test','rows':rows,'elapsed_s':perf_counter()-t,'source_sha':m['sha'],'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase102_root_provider_birth_result.json').write_text(json.dumps(z,indent=2))
if __name__=='__main__':run()
