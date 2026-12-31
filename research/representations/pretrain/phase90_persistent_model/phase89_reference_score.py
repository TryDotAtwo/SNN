from pathlib import Path
import json,time,hashlib,resource
from phase89_smoothing import exact_score
def run():
 z=Path('phase89_smoothed_selected.bin').read_bytes();t=time.monotonic();out=[]
 for p in ['phase85_transformer_common_prefix.raw','phase79_pg2097_test.raw','phase81_pg1228_test.raw','phase84_pg1342_test.raw']:
  raw=Path(p).read_bytes();q=time.monotonic();n=exact_score(z,raw);out.append({'name':p,'bytes':len(raw),'sha':hashlib.sha256(raw).hexdigest(),'raw_NLL':n,'raw_bpb':n/len(raw),'seconds':time.monotonic()-q});print(out[-1],flush=True)
 d={'scope':'posthoc fixed smoothed persistent source model; all referenced docs excluded from Phase88 FIT but previously exposed, no test update or model selection','checkpoint_bytes':len(z),'sha':hashlib.sha256(z).hexdigest(),'rows':out,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase89_reference_score_result.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':run()
