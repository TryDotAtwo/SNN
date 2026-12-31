"""Fresh-world weighted versus same-time unweighted continuation, FIT only.
Uses a frozen raw parser/role and complete unweighted checkpoint as shared
starting point; no access to any TEST member. Full checkpoint and scores.
"""
from pathlib import Path
import sys,json,hashlib
from time import perf_counter
from fractions import Fraction as F
from raw_graph_role_deploy import RawGraph
from raw_graph_role_fit import describe,fit_reserved,rscore,score,offprob,rawlaw
from raw_lexical_odds import read_frames
from raw_record_schema import field
from weighted_composition_chart_v1 import Weighted,WeightedRules
from weighted_composition_fit_v1 import fit
from grouped_composition_learner import exact_laws

def main(inp,ans,meta,cp,out,seconds):
    t=perf_counter();seconds=float(seconds);J=json.loads(Path(meta).read_text())
    for p,k in [(inp,'input_sha'),(ans,'answer_sha')]:assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==J[k]
    z=Path(cp).read_bytes();R=RawGraph(z);assert R.kind=='compose'
    I,Y=read_frames(inp,ans);N=len(I);T=describe(R.role,[(R.role.S.split(x['source']),R.role.Q.split(x['query']))for x in I],Y,float('inf'))
    S,D,H,Z,dep=T;assert S==R.S and R.N==N
    A=[R.oh+s+R.ot for s in S];P,_=exact_laws(R.M,D)
    def full(head):
        return b'RGC1'+field(R.role.pack())+field(R.off)+field(head)
    def summary(law,code):
        P0=[offprob(R.C,y,N)if x[0] is None else rawlaw(law[x[0]][x[-1]],y,N)for x,y in zip(Z,Y)]
        l,u=score(P0);return dict(bytes=len(code),sha256=hashlib.sha256(code).hexdigest(),raw_NLL=[float(l),float(u)],paid=[float(l+8*len(code)),float(u+8*len(code))])
    base=summary(P,z);setup=perf_counter()-t
    s=perf_counter();U,Pu,u=fit_reserved(R.M,D,A,N,s+seconds)
    if Pu is None:U,Pu=R.M,P
    c1=full(U.wire());unweighted=summary(Pu,c1);tw=perf_counter()-s
    s=perf_counter();W,Pw,w=fit(Weighted(R.M,{}),D,A,N,seconds)
    if Pw is None:W,Pw=Weighted(R.M,{}),P
    c2=full(W.wire());weighted=summary(Pw,c2);t2=perf_counter()-s
    yes=weighted['paid'][1]<min(base['paid'][0],unweighted['paid'][0])
    d=dict(scope='new FIT only; shared frozen parser and baseline checkpoint',setup_seconds=setup,unweighted_seconds=tw,weighted_seconds=t2,total_seconds=perf_counter()-t,cap_each_seconds=seconds,depth=dict(dep),base=base,unweighted=unweighted,weighted=weighted,unweighted_fit=u,weighted_fit=w,qualifies=yes)
    Path(out+'_result.json').write_text(json.dumps(d,indent=2))
    if yes:
        Path(out+'_weighted.bin').write_bytes(c2);Path(out+'_unweighted.bin').write_bytes(c1)
    print(json.dumps({k:v for k,v in d.items()if k not in ('unweighted_fit','weighted_fit')}))
if __name__=='__main__':main(*sys.argv[1:])
