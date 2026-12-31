from pathlib import Path
import json,hashlib,time
from phase119_hazard_posterior import *
def main():
 t=perf_counter();raw=Path('phase117_tinystories_train.raw').read_bytes();m=json.load(open('phase117_tinystories_train_meta.json'));assert hashlib.sha256(raw).hexdigest()==m['sha']
 cp=Path('phase118_prefix_candidate.bin').read_bytes();a=json.load(open('phase118_prefix_fit_result.json'));assert hashlib.sha256(cp).hexdigest()==a['candidate_sha'];mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap']
 s,rows,meta=run_posterior('./libhazard_posterior.so',cp,raw,m['offsets'],mem,1200)
 # Exact hexadecimal dyadic counts, no raw byte strings or targets.
 obj={'scope':'uniform APR latent length posterior complete/censor expected stop/pass, source only','source_sha':m['sha'],'cp_sha':hashlib.sha256(cp).hexdigest(),'native':s,'meta':meta,'rows':{str(k):[[hex(v.numerator),hex(v.denominator)]for v in row]for k,row in rows.items()},'all_in_seconds':perf_counter()-t}
 Path('phase119_hazard_posterior_result.json').write_text(json.dumps(obj,separators=(',',':')));print({'rows':len(rows),'native':s,'meta':{k:v for k,v in meta.items()if k not in ['stop_total','launch_total']},'all_in_seconds':obj['all_in_seconds']},flush=True)
if __name__=='__main__':main()
