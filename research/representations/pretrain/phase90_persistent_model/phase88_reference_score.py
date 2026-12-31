from pathlib import Path
import json,time,hashlib,resource
from phase88_frozen_context import read,exact_score
def run():
 z=Path('phase88_frozen_context_selected.bin').read_bytes();rows=read(z);t=time.monotonic();out=[]
 # Previously exposed reference documents, none in Phase88 FIT; no model selection here.
 for p in ['phase85_transformer_common_prefix.raw','phase79_pg2097_test.raw','phase81_pg1228_test.raw','phase84_pg1342_test.raw']:
  raw=Path(p).read_bytes();q=time.monotonic();nll=exact_score(rows,raw);out.append({'name':p,'bytes':len(raw),'sha':hashlib.sha256(raw).hexdigest(),'raw_NLL':nll,'raw_bpb':nll/len(raw),'one_document_full_code_paid_bpb':(nll+8*len(z))/len(raw),'seconds':time.monotonic()-q});print(out[-1],flush=True)
 d={'scope':'post-hoc immutable source-trained model, no test counts update; previously exposed reference corpus excluded from FIT, not new virgin tests; exact rational row probabilities with numerical log display','checkpoint_bytes':len(z),'checkpoint_sha':hashlib.sha256(z).hexdigest(),'rows':out,'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase88_reference_score_result.json').write_text(json.dumps(d,indent=2))
if __name__=='__main__':run()
