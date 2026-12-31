"""One constructed existing menu control, no rerun of old exact root comparator."""
import json,resource
from pathlib import Path
from time import perf_counter
from pretrain_experiments_fused_signed_score_20261231 import run,controls,reciprocal_controls,packed_layout
fixture={}
exec(Path("signed_interval_score_test.py").read_text().split("# Same frozen menu")[0],fixture)
B=fixture["C"];docs=fixture["docs"]
x=run(B,docs,seconds=.183,max_table_entries=None)
print(json.dumps({"actual":x,"known_winner":1,"parity":x["selected"]==1,"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},sort_keys=True),flush=True)
t=perf_counter();n=controls()
print(json.dumps({"checks":n,"seconds":perf_counter()-t,"rss":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},sort_keys=True),flush=True)
if x["status"]=="certified":
 t=perf_counter();z=reciprocal_controls();elapsed=perf_counter()-t
 N=sum(len(a)+k for a,k in docs);D=len(docs);P=x["plans"];E=x["trials"][-1]["table_entries"]
 L=packed_layout(B,P,N,D,E)
 S=packed_layout(B,P,N,D,E,retain_base=True)
 K=packed_layout(B,P,N,D,E,csr_records=sum(p["records"]for p in P))
 print(json.dumps(dict(reciprocal_checks=z,seconds=elapsed,layout=L,delta_layout=S,csr_optional=K,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
