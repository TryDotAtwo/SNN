"""Frozen IVK1; manufactured prior-tape probe specified before reading any factual output; no source example read.
Rational exact hidden best-path comparator verifies any difference is marginalization, not numerical Viterbi bugs."""
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import hashlib
from mention_index import Mentions
from mention_integer import IntPrior
from mention_pointer import context
from mention_map import from_model,Budget
from mention_vector import model_vector
from invocation_deploy import Invocation
def exact_path(M,I,cut):
 H=[I.literal(s) for s in I.stream(cut)][::-1];n=len(H);c=context(M.tree,I,cut,0);den=2*sum(c.values())+len(M.shapes)
 A=IntPrior(n,*M.k);p=[(F(A.r(i),A.S),(i,)) for i in range(n)];cache={1:max(p,key=lambda t:(t[0],tuple(-j for j in t[1])))}
 for k in range(1,max(map(len,M.shapes))+1):
  p=[max(((v*F(A.trans(i,j),A.S*A.D),path+(j,)) for i,(v,path) in enumerate(p)),key=lambda t:(t[0],tuple(-h for h in t[1]))) for j in range(n)]
  cache[k+1]=max(p,key=lambda t:(t[0],tuple(-j for j in t[1])))
 best=None
 for index,g in enumerate(M.shapes):
  v,path=cache[len(g)+1];v*=F(2*c.get(index,0)+1,den);s=b''.join(H[a]+b for a,b in zip(path,g+(M.bound,)))
  if best is None or v>best[0] or v==best[0] and s<best[1]:best=(v,s)
 return best
def check():
 blob=Path('invocation_adjacent.bin').read_bytes();M=Invocation(blob);prefix=b'4 4 4 4 4 4 4 then 7 '+M.trigger
 raw=bytearray();I=Mentions(raw,24,255)
 for c in prefix:raw.append(c);I.observe(c)
 cut=I.cut();t=perf_counter();path_mass,seed=exact_path(M,I,cut);path_seconds=perf_counter()-t
 t=perf_counter();r=from_model(M,I,cut,seed=seed,buffer_bytes=24);map_seconds=perf_counter()-t
 seedmass=model_vector(M,I,cut,seed,24)[1];assert r['certified'] and r['lower']>=seedmass>=path_mass
 return dict(benchmark_scope='frozen check, invented raw history, no new fit/DEV/TEST',wire_sha=hashlib.sha256(blob).hexdigest(),
             raw_bytes=len(prefix),mentions=cut.n,unique_spellings=2,shapes=len(M.shapes),learned_pointer_tickets=M.k,
             best_hidden_path_spell=seed.decode('ascii','backslashreplace'),best_hidden_path_mass=float(path_mass),
             best_hidden_spell_total_mass=float(seedmass),raw_marginal_MAP=r['string'].decode('ascii','backslashreplace'),
             MAP_mass=float(r['lower']),strict_reversal=r['lower']>seedmass,certified=r['certified'],expanded=r['expanded'],calls=r['calls'],
             peak_entries=r['peak_entries'],peak_logical_payload_bytes=r['peak_logical_payload_bytes'],separate_viterbi_seconds=path_seconds,
             marginal_MAP_seconds_incl_seed_scoring=map_seconds)
if __name__=='__main__':print(check())
