"""Actual lossless typed transition state count-code size diagnostic.
Literal joint counts determine predecessor row totals (nonterminal
fragment type totals plus actual BOS count). Enumerative support
subset + positive composition code, exact integer code lengths.
No implemented decoder claimed; compare required physical savings.
"""
from pathlib import Path
from raw_context_type_tree import read,type_of
from raw_context_type_projection import read_overrides
from phase429_natural_raw_ppm import fields
from causal_native_package import Reader
from recovered_source_base import u
from collections import Counter,defaultdict
from math import comb
import json
def bits(n):return (n-1).bit_length()
def main():
 T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());O=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes());L=__import__('pickle').loads(Path('phase485_contextual_types.private.bin').read_bytes());K=max(L)+1
 r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();out=[]
 F=fields()
 for m in ('tree','distributional'):
  C=defaultdict(Counter);N=Counter()
  def typ(w):return O.get(w,type_of(T,w))if m=='distributional'else type_of(T,w)
  for c,q,y in F:
   W=c.split(bytes([d]));prev=None;N[None]+=1
   for j,w in enumerate(W):
    a=typ(w);C[prev][a]+=1
    if j<len(W)-1:N[a]+=1
    prev=a
  assert all(N[k]==sum(C[k].values())for k in N) and all(k in N for k in C)
  countcost=0;support=composition=0;rows=0;cells=0
  for k in (None,*range(K)):
   a=C[k];n=N[k];m0=len(a)
   # Row totals inferred from physical literal dictionary and frame
   # count, row list fixed by type tree; encode k support explicitly.
   countcost+=8*len(u(m0));rows+=bool(m0);cells+=m0
   if m0:
    support+=bits(comb(K,m0));composition+=bits(comb(n-1,m0-1))
   else:assert n==0
  total=countcost+support+composition;out.append(dict(mode=m,rows=rows,nonzero_cells=cells,derived_row_totals=True,encoded_k_bits=countcost,support_bits=support,composition_bits=composition,enumerative_transition_bits=total,enumerative_transition_bytes=(total+7)//8))
 R=dict(scope='actual lossless rowwise count code size upper (bits known), no decoder built; predecessor row totals exactly derived from actual literal joint dictionary, no state compression claim beyond code construction',models=out)
 Path('phase496_type_transition_state_bound.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
