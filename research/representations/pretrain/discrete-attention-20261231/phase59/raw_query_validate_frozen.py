"""Single frozen source/query-only validation: never open answer fields.
Two frozen proper models, same input frames, exact directed likelihood.
"""
from raw_query_context_copy import Model,ContextFrame,law,gain,score
from raw_query_context import decode
from big_factor_log_intervals import bounded
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
import json,hashlib,base64,sys,resource
def main(i,b,c,o):
    t=perf_counter();B=Path(b).read_bytes();C=Path(c).read_bytes();X=Model.read(B);Y=Model.read(C);assert X.base==Y.base==B;T=decode(B)
    D=[]
    for row in open(i):
        r=json.loads(row);assert set(r)=={'id','source','query'};D.append(ContextFrame(base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True),T))
    prep=perf_counter()-t;t0=perf_counter();P=law(X,D);ta=perf_counter()-t0;t0=perf_counter();Q=law(Y,D);tb=perf_counter()-t0
    V=lambda Z:bounded(score(Z).items(),F(1,4))[:2]
    a,b=V(P);c,d=V(Q);l,u=gain(P,Q,len(C)-len(B));R=dict(scope='independent frozen source/query-only validation; neither answer nor semantic test fit',rows=len(D),query_bytes=sum(f.L for f in D),input_sha256=hashlib.sha256(Path(i).read_bytes()).hexdigest(),base_sha256=hashlib.sha256(B).hexdigest(),copy_sha256=hashlib.sha256(C).hexdigest(),base_bytes=len(B),copy_bytes=len(C),base_NLL=[str(a),str(b)],copy_NLL=[str(c),str(d)],paid_gain=[str(l),str(u)],paid_gain_display=list(map(float,(l,u))),prep_seconds=prep,base_exact_seconds=ta,copy_exact_seconds=tb,total_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(o).write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(*sys.argv[1:])
