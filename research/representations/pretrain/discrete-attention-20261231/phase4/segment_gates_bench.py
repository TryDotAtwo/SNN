import time,pathlib,base64,json
from segment_adapter_bench import makebg
from segment_adapter import sources
from segment_gates import fit_mode
from test_segment_gates import test_gates
def gated(source,heads):
    start=time.perf_counter()
    p=pathlib.Path(source)
    docs=[base64.b64decode(s) for s in json.loads(p.read_text())['docs_base64']]
    qs=makebg(docs);records=[]
    for c in heads:
        T=time.perf_counter(); arr=[sources(c['op'],d) for d in docs]
        refs,anch=zip(*arr)
        B=len(json.dumps(c,sort_keys=True,separators=(',',':')).encode())
        ent=dict(source=c,cap=B,retrieval_sec=time.perf_counter()-T,methods={})
        for m in ('strict','kmp','segment'):
            T=time.perf_counter();b,a=fit_mode(docs,qs,refs,anch,m,4,B,2)
            ent['methods'][m]=dict(best=b,scope=a,cpu_sec=time.perf_counter()-T)
        records.append(ent)
    return dict(records=records,cpu_sec=time.perf_counter()-start)
