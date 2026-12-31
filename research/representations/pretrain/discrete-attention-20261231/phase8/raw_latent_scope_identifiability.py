import raw_latent_scope_protocol as gg
import math,json,collections
out={}
for n,m in [(3,2),(5,3)]:
 g=gg.groups('development',n,m,65400);summary={}
 for cat in ['all','known_both']:
  cells=collections.defaultdict(collections.Counter)
  for z in g:
   for e in z:
    if cat=='all' or e.known_required:cells[e.prefix][e.answer]+=1
  N=sum(sum(v.values()) for v in cells.values())
  summary[cat]=dict(groups=len(g),n=N,distinct_prefixes=len(cells),max_possible_correct=sum(max(v.values()) for v in cells.values()),ambiguous_prefixes=sum(len(v)>1 for v in cells.values()),H_outcome_given_prefix_bits=sum(sum(c*math.log2(sum(v.values())/c) for c in v.values()) for v in cells.values())/N)
 out[str((n,m))]=summary
print(json.dumps(out))