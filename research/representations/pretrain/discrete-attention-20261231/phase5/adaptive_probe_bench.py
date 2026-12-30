import time,pathlib,base64,json,math,resource
from segment_adapter_bench import makebg
from adaptive_probe import fit,raw_logprobs
def train_probes(name,cs):
    start=time.perf_counter();p=pathlib.Path(name)
    docs=[base64.b64decode(x) for x in json.loads(p.read_text())['docs_base64']];qs=makebg(docs);base=math.fsum(z for q in qs for z in map(math.log,q));os=[]
    for c in cs:
        t=time.perf_counter();s=fit(docs,qs,c,4,2)
        for obj in s['completed']:
            val=math.fsum(z for d,q in zip(docs,qs) for z in raw_logprobs(obj['wire_hex'],d,q))-base
            assert math.isclose(val,obj['raw_gain_nats'],abs_tol=1e-6)
            obj['raw_wire_replay']=val
        s['wall_sec_with_replays']=time.perf_counter()-t;os.append(s)
    return dict(inputs=name,runs=os,wall_sec=time.perf_counter()-start,peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
