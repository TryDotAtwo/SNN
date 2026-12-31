"""Source-only path support diagnostic on expanded FIT, no heldout IDs."""
from clutrr_phase68_schema import Schema,records
from pathlib import Path
from collections import Counter,defaultdict
from time import perf_counter
import json
if __name__=='__main__':
 S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());R=list(records(Path('clutrr_phase72_fit.raw').read_bytes()));t=perf_counter();L=Counter();G=defaultdict(Counter);D=defaultdict(Counter);M=Counter();E=set();U=Counter();DF=set();MF=set()
 for i,w,q,y in R:
  ps,k=S.parse(w,q);L[k if ps else 0]+=1
  if not ps:continue
  G[tuple(sorted(tuple(p)for p in ps))][y]+=1;U[k,len(ps)]+=1
  for p in ps:
   for e in p:
    E.add(e);d,z=e
    if k==1:
     D[e][y]+=1
     for h,v in enumerate(z):DF.update((d,h,x)for x in v)
    else:
     M[e]+=1
     for h,v in enumerate(z):MF.update((d,h,x)for x in v)
 K={e:next(iter(v))for e,v in D.items()if len(v)==1};Z=dict(records=len(R),length=dict(L),connected_signatures=len(G),connected_singletons=sum(sum(v.values())==1 for v in G.values()),connected_conflict_cells=sum(len(v)>1 for v in G.values()),connected_conflict_records=sum(sum(v.values())for v in G.values()if len(v)>1),direct_unique_edges=len(D),direct_conflict_edges=sum(len(v)>1 for v in D.values()),edge_signatures=len(E),multi_edge_occurrences=sum(M.values()),known_direct_multi_occurrences=sum(M[e]for e in K),shared_zone_direction_features=len(DF&MF),source_seconds=perf_counter()-t,path_count_dist={str(k):v for k,v in U.items()});Path('clutrr_phase72_support.json').write_text(json.dumps(Z,indent=2));print(Z)
