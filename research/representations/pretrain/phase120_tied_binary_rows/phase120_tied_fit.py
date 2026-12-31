from pathlib import Path
import json,hashlib,time
from phase120_tied_provider import *
from phase79_context_fit import disp
from phase100_neutral_lift_check import ep
def main():
 t=perf_counter();raw=Path('phase117_tinystories_train.raw').read_bytes();m=json.load(open('phase117_tinystories_train_meta.json'));assert hashlib.sha256(raw).hexdigest()==m['sha']
 cp=Path('phase120_tied_proposal.bin').read_bytes();a=json.load(open('phase120_tied_proposal_result.json'));assert hashlib.sha256(cp).hexdigest()==a['candidate_sha'] and a['source_sha']==m['sha']
 apr,H=read(cp);p0=json.load(open('phase118_prefix_fit_result.json'));p1=json.load(open('phase119_hazard_fit_result.json'));assert p0['candidate_sha']==hashlib.sha256(apr).hexdigest()
 inc,_,_=prefix_read(apr);writer,_,_=direct_read(inc);base,_,_=provider_read(writer);mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];q=run_tied('./libtied_provider.so',cp,raw,m['offsets'],mem,1200,fee=len(cp)-len(base))
 v=disp(q['relative']);p=disp(q['paid']);diff={};strict={}
 for k,r in [('APR',p0),('HPX',p1)]:
  g=r['paid_gain_base_bits'];diff[k]=[p[0]-g[1],p[1]-g[0]];strict[k]=ep(q['paid'][0])>ep(r['native']['paid'][1])
 if strict['APR']:Path('phase120_tied_candidate.bin').write_bytes(cp)
 out={'scope':'actual whole source replay of grouped binary-row code, no test tuning; compare physical paid vs uniform APR and sparse HPX','source_sha':m['sha'],'source_bytes':len(raw),'source_docs':m['docs'],'candidate_bytes':len(cp),'extension_bytes':len(cp)-len(apr),'candidate_sha':hashlib.sha256(cp).hexdigest(),'raw_gain_base_bits':v,'paid_gain_base_bits':p,'incremental_paid_gain_bits':diff,'strict':strict,'native':q,'all_in_seconds':perf_counter()-t}
 Path('phase120_tied_fit_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='native'},flush=True)
if __name__=='__main__':main()
