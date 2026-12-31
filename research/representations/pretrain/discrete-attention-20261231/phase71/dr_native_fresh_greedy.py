"""Exact fresh-prompt consumer for declared single LF Q/A frame.
Requires literal and causal-copy base (copy cannot invent unseen marker),
no earlier learned semantic onset, deterministic prefix-free native word.
General decoder remains mandatory if certificate conditions fail.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json,resource
from dm_math_phase69_model import Model
from dm_math_phase69_schema import records
from dm_math_phase70_model import Composition
@dataclass(frozen=True)
class Certified:
 word:bytes
 lower:F

def native_fresh(M,prompt):
 # The first LF has never occurred in the fresh causal-copy donor prefix.
 # A past-interval copy cannot contain it; literal emission completes there.
 # The declared Q/A frame prevents earlier native activations.
 if not prompt or prompt[-1]!=10 or prompt.count(b'\n')!=1 or len(prompt)==1:return None
 g=F(M.gate[1],sum(M.gate))
 if g<=F(1,2):return None
 w=M.predict(prompt[:-1])
 if w is None or b'\n'in w or not w:return None
 # Cylinder lower >= g; incompatible words carry total <1/2. All
 # next-byte greedy choices along the entire word must be this word.
 return Certified(w+b'\n\n',g)

def assay(cp,raw,cls):
 t=perf_counter();M=cls.read(Path(cp).read_bytes());R=list(records(Path(raw).read_bytes()));prep=perf_counter()-t;S=U=matches=active=0;B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;t=perf_counter()
 for i,q,a in R:
  p=q+b'\n';z=native_fresh(M,p);S+=len(p)
  if z is None:continue
  active+=1;U+=len(z.word);matches+=z.word==a+b'\n\n'
 sec=perf_counter()-t;return dict(checkpoint_bytes=Path(cp).stat().st_size,records=len(R),active=active,source_exact=matches,input_bytes=S,output_bytes=U,prepare_seconds=prep,consumer_seconds=sec,records_per_second=active/sec,output_bytes_per_second=U/sec,input_bytes_per_second=S/sec,RSS_before_KiB=B,RSS_after_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='source-only CPU fresh prompt full scan/parse/render/certificate, in-memory input and output word; no repeated native PPM base work; not general sampling or tokenizer throughput')
if __name__=='__main__':
 # Constructed refusal controls without touching any test records.
 M=Model.read(Path('dm_math_phase69_selected.bin').read_bytes());assert native_fresh(M,b'')is None and native_fresh(M,b'\n')is None and native_fresh(M,b'a\nb\n')is None
 O={k:assay(cp,raw,cls)for k,cp,raw,cls in [('phase69','dm_math_phase69_selected.bin','dm_math_phase69_fit.raw',Model),('phase70','dm_math_phase70_quotient.bin','dm_math_phase70_fit.raw',Composition)]};Path('dr_native_fresh_greedy_result.json').write_text(json.dumps(O,indent=2));print(O,flush=True)
