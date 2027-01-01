"""Canonical incremental typed-role checkpoint relative to exact existing
old grammar atom IDs at a completed frame boundary. Actual RCR1 frame
reset law stores only conditional transition counts, not direct control,
unused observed raw history or duplicate atom spellings. Old PPM state
common and not priced twice. No raw values printed or published.
"""
from pathlib import Path
from recovered_source_base import fields,u
from recovered_causal_role_grammar import Bank,Grammar,Adaptive
from phase165_joint_raw_grammar import Gen
from causal_native_package import Reader,finish,blob
from collections import Counter
import json,sys,time

def context_wire(C,ids):
 rows=tuple(sorted((ids[x],tuple(sorted((ids[y],c)for y,c in row.items()if c)))for x,row in C.items()if sum(row.values())))
 return b'RCS1'+u(len(rows))+b''.join(u(x)+u(len(row))+b''.join(u(y)+u(c)for y,c in row)for x,row in rows)
def context_read(w,atoms):
 R=Reader(w);assert R.raw(4)==b'RCS1';C={};last=-1
 for _ in range(R.uint()):
  x=R.uint();assert last<x<len(atoms);last=x;row=Counter();prev=-1;n=R.uint();assert n>0
  for _ in range(n):
   y,c=R.uint(),R.uint();assert prev<y<len(atoms)and c>0;prev=y;row[atoms[y]]=c
  C[atoms[x]]=row
 finish(R,context_wire(C,{w:i for i,w in enumerate(atoms)}));return C

def direct_wire(C,ids):
 row=tuple(sorted((ids[y],c)for y,c in C.items()if c))
 return b'RDS1'+u(len(row))+b''.join(u(y)+u(c)for y,c in row)
def direct_read(w,atoms):
 R=Reader(w);assert R.raw(4)==b'RDS1';C=Counter();last=-1
 for _ in range(R.uint()):
  y,c=R.uint(),R.uint();assert last<y<len(atoms)and c>0;last=y;C[atoms[y]]=c
 finish(R,direct_wire(C,{w:i for i,w in enumerate(atoms)}));return C

def run(I,G,ri,ro,mode,phase):
 assert mode==0,'continuous context needs explicit retained input key; not silently omitted';t=time.monotonic();M=Adaptive(G);B=Bank(G,ri,ro,mode)
 for a,b in I:
  B.frame()
  for j,w in enumerate((a,b)):
   for body,d in G.blocks(w,bool(j)):B.complete(body)
   M.update(w,j)
 A=Gen.read(M.frozen().wire());atoms=tuple(w for w,c in A.atoms);ids={w:i for i,w in enumerate(atoms)};C={x:v for x,v in B.C.items()if sum(v.values())};d=B.direct
 X=context_wire(C,ids);Y=direct_wire(d,ids);assert context_read(X,atoms)==C and direct_read(Y,atoms)==d
 old=phase['old_cp_bytes'];D,Q=phase['results'];bd=8*len(Y);bc=8*len(X);R=dict(scope='actual additional learned role state at complete TRAIN frame boundary, canonical atom-ID wire, old grammar+PPM common, no raw values or full wall/GPU claim',frames=len(I),old_grammar_frozen_wire_bytes=len(A.wire()),old_global_atoms=len(atoms),conditional_rows=len(C),conditional_nonzero=sum(len(v)for v in C.values()),conditional_count=sum(sum(v.values())for v in C.values()),direct_nonzero=len(d),direct_count=sum(d.values()),conditional_state_bytes=len(X),direct_state_bytes=len(Y),actual_max_conditional_count_bits=max(c.bit_length()for v in C.values()for c in v.values()),actual_max_direct_count_bits=max(c.bit_length()for c in d.values()),conditional_paid_after_add_state=[v-bc for v in Q['paid_delta_bits']],direct_paid_after_add_state=[v-bd for v in D['paid_delta_bits']],conditional_advantage_after_add_state=[Q['paid_delta_bits'][0]-bc-(D['paid_delta_bits'][1]-bd),Q['paid_delta_bits'][1]-bc-(D['paid_delta_bits'][0]-bd)],seconds=time.monotonic()-t);return R,X,Y
if __name__=='__main__':
 G=Grammar.read(Path(sys.argv[1]).read_bytes());phase=json.loads(Path(sys.argv[2]).read_text());R,x,y=run(fields(),G,tuple(phase['context_input_role']),tuple(phase['output_role']),phase['context_mode'],phase);Path(sys.argv[3]+'.json').write_text(json.dumps(R,indent=2));Path(sys.argv[3]+'.context.private.bin').write_bytes(x);Path(sys.argv[3]+'.direct.private.bin').write_bytes(y);print(json.dumps(R))
