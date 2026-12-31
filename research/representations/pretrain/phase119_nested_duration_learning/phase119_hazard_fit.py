from pathlib import Path
import json,hashlib,time
from phase119_hazard_provider import *
from phase79_context_fit import disp
from phase100_neutral_lift_check import ep
def main():
 t=perf_counter();raw=Path('phase117_tinystories_train.raw').read_bytes();m=json.load(open('phase117_tinystories_train_meta.json'));assert hashlib.sha256(raw).hexdigest()==m['sha']
 cp=Path('phase119_hazard_proposal.bin').read_bytes();a=json.load(open('phase119_hazard_proposal_result.json'));assert hashlib.sha256(cp).hexdigest()==a['candidate_sha']
 apr,H=hazard_read(cp);old=json.load(open('phase118_prefix_fit_result.json'));assert old['candidate_sha']==hashlib.sha256(apr).hexdigest()
 inc,_,_=prefix_read(apr);writer,_,_=direct_read(inc);base,_,_=provider_read(writer)
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];q=run_hazard('./libhazard_provider.so',cp,raw,m['offsets'],mem,1200,fee=len(cp)-len(base))
 v=disp(q['relative']);p=disp(q['paid']);oldp=old['paid_gain_base_bits'];diff=[p[0]-oldp[1],p[1]-oldp[0]];selected=ep(q['paid'][0])>ep(old['native']['paid'][1])
 if selected:Path('phase119_hazard_candidate.bin').write_bytes(cp)
 out={'scope':'actual whole source replay of sparse reverse-hazard Q proposal; no validation tuning, no raw global optimum','source_sha':m['sha'],'source_bytes':len(raw),'source_docs':m['docs'],'inc_bytes':len(apr),'candidate_bytes':len(cp),'extension_bytes':len(cp)-len(apr),'candidate_sha':hashlib.sha256(cp).hexdigest(),'raw_gain_base_bits':v,'paid_gain_base_bits':p,'incremental_paid_gain_bits':diff,'strict_selected':selected,'native':q,'all_in_seconds':perf_counter()-t}
 Path('phase119_hazard_fit_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='native'},flush=True)
if __name__=='__main__':main()
