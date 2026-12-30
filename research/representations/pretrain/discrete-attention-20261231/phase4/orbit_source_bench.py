import time,pathlib,base64,json,math
from segment_adapter_bench import makebg

from orbit_source import fit,replay
def orbtrain(name,cs):
    t=time.perf_counter();p=pathlib.Path(name)
    docs=[base64.b64decode(o) for o in json.loads(p.read_text())['docs_base64']]
    qs=makebg(docs);base=math.fsum(y for x in qs for y in map(math.log,x));out=[]
    for head in cs:
        u=fit(docs,qs,head,4)
        for mode in ['plain','with_bank']:
            c=u[mode];v=math.fsum(z for d,q in zip(docs,qs) for z in replay(c['wire_hex'],d,q))-base
            assert math.isclose(c['gain_nats'],v,abs_tol=1e-6)
            c['replayed_nats']=v
        out.append(u)
    return dict(inputs=name,heads=out,wall_sec=time.perf_counter()-t)
