"""Numerical frozen BRM1 source NLL; exact same actual reset geometry.
No training or held-out data. Whole source must be completed to compare.
"""
from time import monotonic
START=monotonic()
import argparse,json,math,hashlib,resource,struct
from pathlib import Path
from byte_recurrent_lm import cap_as,source,Reader,header,encode,Refused,report,usage

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True);p.add_argument('--metadata',required=True);p.add_argument('--cp',required=True);p.add_argument('--out',required=True);p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);p.add_argument('--threads',type=int,required=True);p.add_argument('--block',type=int,required=True);a=p.parse_args()
 if not math.isfinite(a.seconds) or a.seconds<=0 or a.threads<1 or a.block<1:raise ValueError('declared source scoring resources')
 cap=cap_as(a.as_limit);end=START+a.seconds
 import torch
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 cp=Path(a.cp).read_bytes();d,k,theta,lam=header(cp)
 if k or theta or lam:raise ValueError('this direct conventional control excludes optional cache')
 raw,O,D,s=source(a.raw,a.metadata);offsets_hash=hashlib.sha256(b"".join(struct.pack("<Q",x) for x in O)).hexdigest();R=Reader(cp,a.block,0,end)
 if encode(R.M)!=cp:raise ValueError('actual decoded BRM weights differ from selected CP')
 total=0.;correction=0.;count=0;docs=0;status='complete'
 try:
  for a0,b0 in zip(O,O[1:]):
   expected=a0
   for i,v in R.view(raw,a0,a0,b0):
    if i!=expected or i+len(v)>b0 or any(not math.isfinite(x) or x<0 for x in v):raise ValueError('actual finite source target extent')
    expected+=len(v);count+=len(v);x=math.fsum(v)-correction;y=total+x;correction=(y-total)-x;total=y
   if expected!=b0:raise ValueError('incomplete actual document')
   docs+=1
 except (Refused,MemoryError) as e:status='resource partial: '+str(e)
 except RuntimeError as e:
  if 'alloc' not in str(e).lower() and 'out of memory' not in str(e).lower():raise
  status='resource partial: allocation refusal'
 if status=='complete' and (count!=len(raw) or docs!=len(O)-1):raise AssertionError('whole source extent')
 Z={'scope':'actual decoded BRM1 numerical source likelihood; no heldout, no certified FP rounding','status':status,'source':{'sha256':s,'bytes':len(raw),'docs':len(O)-1,'offsets_sha256_le64':offsets_hash},'cp_sha256':hashlib.sha256(cp).hexdigest(),'cp_bytes':len(cp),'width':d,'model_targets':count,'docs_completed':docs,'numerical_NLL_bits':total,'numerical_bpb':total/count if count else None,'actual_as_limit':cap,'seconds_contract':a.seconds,'elapsed_seconds_before_finalization':monotonic()-START,'wall_deadline_exceeded':monotonic()>end,'threads':a.threads,'block':a.block,'reader_stats':dict(R.stat),**usage()}
 report(a.out,Z);print(json.dumps(Z),flush=True)
if __name__=='__main__':main()
