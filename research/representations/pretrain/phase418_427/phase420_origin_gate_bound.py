"""Actual exact upper for any conditional raw response law emitted only
when a uniformly selected preceding-field occurrence has earlier-field
ultimate origin. Retains old full-field donor otherwise. Not a bound on
arbitrary provenance-conditioned or repeated-read programs.
"""
from pathlib import Path
from fractions import Fraction as F
from directed_source_score import ticks
from phase416_raw_gate_reader import Online
import pickle,json,time
def main():
 t=time.monotonic();M=Online.read(Path('phase416_raw_gate_portable.private.bin').read_bytes());bits,frames=pickle.loads(Path('phase419_raw_origin_fields.private.bin').read_bytes());tape=pickle.loads(Path('phase412_raw_field_tape.private.bin').read_bytes());S=1<<bits;K=len(M.A);Q=1<<24;rows=[]
 assert len(tape)==K*len(frames)
 for j in range(1,K):
  if not M.A[j]:continue
  n=0;u=0;total=F(0);nz=0
  for i,frame in enumerate(frames):
   count,lo,hi=frame[j-1];assert count>0
   a,b,c,d,e=tape[K*i+j];assert a==j and 0<d<=e<=1
   w=F(sum(hi[:j-1]),count*S);assert 0<=w<=1
   total+=w;n+=1;nz+=w>0
   # Even an oracle that emits all observed mass on target cannot surpass.
   u+=ticks(1+w*(1/d-1),24)[1]
  rows.append(dict(phase=j,frames=n,nonzero_origin=nz,posterior_mean_upper=float(total/n),all_conditional_heads_raw_gain_upper_bits=u/Q,whole_extension_min_code_bytes=5,paid_upper_if_five_byte_code=u/Q-40,scope='uniform prior-field occurrence root earlier, any conditional head, old law otherwise'))
 R=dict(scope='TRAIN only causal posterior gate bound; not a bound on learned arbitrary provenance programs or conditioning on nonuniform origin choice',rows=rows,seconds=time.monotonic()-t);Path('phase420_origin_gate_bound.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
