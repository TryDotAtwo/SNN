"""Causal typed operation proposal on deterministic completed grammar parse.
Adaptively counts next opaque argument identity given PRIOR typed argument.
This conditional capture stream is a descriptor admission, NOT raw-field
likelihood (actual all-path branch intervention required before training).
New argument raw escape conditioned outside the known set cancels exactly.
No gold answers or target-side context. No fixed role pair, no raw equality.
"""
from recovered_source_base import fields,u
from collections import Counter,defaultdict
from raw_typed_grammar import Grammar
from big_factor_log_intervals import bounded
from fractions import Fraction as F
from pathlib import Path
import time,sys,json,resource

def run(G,I):
 t=time.monotonic();N=Counter();base=defaultdict(Counter);C=defaultdict(Counter);tot=Counter();K=defaultdict(Counter);uses=Counter();hits=Counter();seen=Counter();role_set=set();
 # Each mode uses own causal context. frame reset follows actual sequence
 # contract; history is only prior complete blocks, not current argument.
 global_last={}
 for a,b in I:
  frame_last={}
  for j,w in enumerate((a,b)):
   for z,d in G.blocks(w,bool(j)):
    i,V=G.parse(z);new=[]
    for k,v in enumerate(V):
     r=(i,k);role_set.add(r);new.append((r,v));p=base[r][v] or 1;D=N[r]+1
     for mode,H in enumerate((frame_last,global_last)):
      for a0,x in H.items():
       pair=(mode,a0,r);key=(pair,x);n=tot[key];cx=C[key][v];num=D*cx+p;den=(n+1)*p
       if num!=den:K[pair][num]+=1;K[pair][den]-=1
       uses[pair]+=1;hits[pair]+=cx>0;seen[pair]+=n>0
       C[key][v]+=1;tot[key]+=1
     base[r][v]+=1;N[r]+=1
    for r,v in new:frame_last[r]=v;global_last[r]=v
 # Selection pays actual six fields (mode,typed input/output, unit
 # escape convention implicit in magic) and an enabled bit. Count
 # tables rebuilt causally, no serialized learned answer labels.
 rows=[];selected=None
 for pair in sorted(uses):
  mode,a,b=pair;wire=b'RTP1'+u(mode)+u(a[0])+u(a[1])+u(b[0])+u(b[1]);fee=8*len(wire);l,h,_=bounded(K[pair].items(),F(1,128));q=dict(mode='frame'if mode==0 else'continuous',input_role=list(a),output_role=list(b),uses=uses[pair],prior_context_exposed=seen[pair],conditional_copy_hits=hits[pair],raw_bits=[float(l),float(h)],paid_bits=[float(l)-fee,float(h)-fee],wire_bytes=len(wire));rows.append(q)
  if selected is None or float(l)-fee>selected[0]:selected=(float(l)-fee,wire,q)
 rows.sort(key=lambda q:-q['paid_bits'][0]);pub=dict(scope='actual source/query TRAIN input-only causal typed capture-stream proposal; conditional role selection already assumed, not raw likelihood. Unit escape its own explicit codec. No current body context/answer labels.',frames=len(I),roles=len(role_set),captures=sum(N.values()),candidate_pairs=len(rows),positive_pairs=sum(q['paid_bits'][0]>0 for q in rows),best=rows[0] if rows else None,rows=rows,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return pub,selected[1] if selected and selected[0]>0 else b''
if __name__=='__main__':
 R,w=run(Grammar.read(Path(sys.argv[1]).read_bytes()),fields());Path(sys.argv[2]+'.json').write_text(json.dumps(R,indent=2));Path(sys.argv[2]+'.private.bin').write_bytes(w);print(json.dumps({k:v for k,v in R.items() if k!='rows'}))
