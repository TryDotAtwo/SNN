"""Actual frozen APX1 sparse exact CPU generation; same fixed FIT prompt."""
import time,sys,json,resource,hashlib
from pathlib import Path
from lazy_apx import SparseDecoder
if __name__=='__main__':
 cp=Path(sys.argv[1]).read_bytes();prompt=Path(sys.argv[2]).read_bytes()[:256];out=sys.argv[3];a=time.perf_counter();m=SparseDecoder(cp,lazy=False);init=time.perf_counter()-a
 a=time.perf_counter()
 for y in prompt:m.observe(y)
 pre=time.perf_counter()-a;a=time.perf_counter();v=bytes(m.step()for _ in range(1024));gen=time.perf_counter()-a;Path(out+'.raw').write_bytes(v)
 r=dict(cp_sha=hashlib.sha256(cp).hexdigest(),prompt_sha=hashlib.sha256(prompt).hexdigest(),prompt_bytes=len(prompt),output_bytes=len(v),output_sha=hashlib.sha256(v).hexdigest(),init_sec=init,prefill_sec=pre,generate_sec=gen,complete_sec=init+pre+gen,generated_bytes_per_sec=len(v)/gen,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,ledger=m.log,maxbits=m.maxbits)
 Path(out+'.json').write_text(json.dumps(r,indent=2));print(r)
