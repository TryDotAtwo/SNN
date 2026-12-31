"""One source-only structural direct gate proposal, inherited rate control.
No test data. Retain incumbent unless directed actual paid gain is strict."""
import json,hashlib,time
from pathlib import Path
from phase118_prefix_provider import *
from phase79_context_fit import disp
from phase100_neutral_lift_check import ep
def main():
 t=perf_counter();raw=Path('phase117_tinystories_train.raw').read_bytes();m=json.load(open('phase117_tinystories_train_meta.json'));assert hashlib.sha256(raw).hexdigest()==m['sha']
 inc=Path('phase117_dgr.bin').read_bytes();old=json.load(open('phase117_dgr.json'));assert hashlib.sha256(inc).hexdigest()==old['refit']['cp_sha'];writer,n,d=direct_read(inc);base,_,_=provider_read(writer)
 cp=prefix_wire(inc,n,d); assert len(cp)<=108377
 # Reuse source-fit rate of the incumbent direct arm, not a new test-tuned number.
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];q=run('./libprefix_provider.so',inc,n,d,raw,m['offsets'],mem,1200,fee=len(cp)-len(base))
 v=disp(q['relative']);p=disp(q['paid']);oldp=old['refit']['paid_gain'];gain=[p[0]-oldp[1],p[1]-oldp[0]]
 selected=ep(q["paid"][0])>ep(old["refit"]["stats"]["paid"][1])
 if selected:Path('phase118_prefix_candidate.bin').write_bytes(cp)
 result={'scope':'expanded nested raw FIT, one arbitrary causal return-span all-prefix direct comparator with transferred incumbent source rate; exact directed full score, no test access/global optimality','source_sha':m['sha'],'source_bytes':len(raw),'source_docs':m['docs'],'inc_bytes':len(inc),'candidate_bytes':len(cp),'extension_bytes':len(cp)-len(inc),'candidate_sha':hashlib.sha256(cp).hexdigest(),'rate':[n,d],'raw_gain_base_bits':v,'paid_gain_base_bits':p,'incremental_paid_gain_bits':gain,'selected':selected,'native':q,'all_in_seconds':perf_counter()-t}
 Path('phase118_prefix_fit_result.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='native'},flush=True)
if __name__=='__main__':main()
