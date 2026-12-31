"""One actual frozen scaled AEX CP, fixed 256-byte FIT prompt, 1024 free bytes.
Compare strongest exact sparse and bounded exact with same observed output.
"""
import time,sys,json,resource,hashlib
from pathlib import Path
from expert_aex import Decoder,ExactNative
if __name__=='__main__':
 cp=Path(sys.argv[1]).read_bytes();prompt=Path(sys.argv[2]).read_bytes()[:256];mode=sys.argv[3];out=sys.argv[4];a=time.perf_counter();m=ExactNative(cp) if mode=='exact' else Decoder(cp,p=64);init=time.perf_counter()-a
 a=time.perf_counter()
 for y in prompt:m.observe(y)
 pre=time.perf_counter()-a;a=time.perf_counter();v=bytes(m.step() for _ in range(1024));gen=time.perf_counter()-a;Path(out+'.raw').write_bytes(v)
 r=dict(mode=mode,cp_sha=hashlib.sha256(cp).hexdigest(),prompt_bytes=len(prompt),prompt_sha=hashlib.sha256(prompt).hexdigest(),output_bytes=len(v),output_sha=hashlib.sha256(v).hexdigest(),init_sec=init,prefill_sec=pre,generate_sec=gen,complete_sec=init+pre+gen,generated_bytes_per_sec=len(v)/gen,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 if mode=='exact':r.update(maxbits=m.maxbits,candidate_cells=m.candidate_cells)
 else:r.update(ledger=m.ledger())
 Path(out+'.json').write_text(json.dumps(r,indent=2));print(r)
