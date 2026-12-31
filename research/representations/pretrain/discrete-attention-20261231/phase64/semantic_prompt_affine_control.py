"""Same actual frozen source-side CP/control, one additional arbitrary
candidate trie and prior-onset guard. No natural raw/test data or fit."""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
import json,sys,hashlib
from semantic_prompt_affine import Compiler,Heads,response,endpoint
from semantic_prompt_control import PROMPT,direct,q
from raw_semantic_context import ContextModel
from raw_semantic_launch import pack
def wires():
    C=ContextModel.read(Path('graphlog_rule13_semantic_context.bin').read_bytes())
    h=Path('graphlog_rule13_heads_weighted.bin').read_bytes();b=Path('graphlog_rule13_raw_ppm_copy.bin').read_bytes()
    return tuple(pack(C,bytes.fromhex('225d5d'),'weighted',h,a,z,b)for a,z in((1,1),(3,1)))
def setup():
    W=wires();M=Compiler(W[0]);A=M.M.A
    # Existing actual20 words plus prefix-censor, longer-after-native,
    # and unrelated raw cylinders. All prospective analytic controls.
    C=A+(A[0][:4],A[0]+b'x',b'?')
    H=Heads(W,C);p0=PROMPT
    p1=PROMPT+A[0]+b'\n'+PROMPT
    return W,H,C,(p0,p1)
def prepare(path):
    W,H,C,P=setup();cases=[H.C.compile(p)for p in P]
    assert not cases[0].pre and all(j==0 for j,v in cases[0].branch)
    assert cases[1].pre
    x=H.C.packet(cases);Path(path).write_bytes(x)
    print(json.dumps(dict(bytes=len(x),sha=hashlib.sha256(x).hexdigest(),candidates=len(C),cases=[c.stats for c in cases]),sort_keys=True))
def check(path,old):
    t=perf_counter();W,H,C,P=setup();R=list(map(json.loads,Path(path).read_text().splitlines()))
    x,y,meta=R;ref,_=map(json.loads,Path(old).read_text().splitlines())
    assert x['affine_guard']and x['affine']and x['exact']and not x['prefix_free_candidates']
    assert not y['affine_guard']and not y['affine']and y['exact']
    V,s=H.rows(P[0]);assert s['guard']and s['native_active']
    assert H.rows(P[1])[0] is None
    A=x['exact_exposures'];N=H.C.M.A;check=0
    # Exact recombination at both gates; first gate 20 old independently
    # checked native cylinders are reused, not re-evaluated.
    for k,(g,z)in enumerate(V):
        c=Compiler(W[k],C);values=response(A,z,g);com=response(A,z,g,complete=True)
        root_rows,_=c.all_rows(P[0],float('inf'));norm=[direct(P[0],c,root_rows,j)[1]for j in(False,True)]
        for i,w in enumerate(C):
            if k==0 and i<len(N):
                for j,key in enumerate(('base','semantic')):
                    assert values[i][j]==q(ref['scores'][i]['exact_'+key]);assert com[i][j]==q(ref['scores'][i]['exact_'+key+'_complete']);check+=2
            else:
                raw=P[0]+w;rows,_=c.all_rows(raw,float('inf'))
                for j in (0,1):
                    a,b=direct(raw,c,rows,bool(j));assert values[i][j]==b/norm[j] and com[i][j]==a/norm[j];check+=2
            if k==0:
                for j,key in enumerate(('base','semantic')):
                    assert values[i][j]==q(x['scores'][i]['exact_'+key]) and com[i][j]==q(x['scores'][i]['exact_'+key+'_complete']);check+=2
    # Verify strict prefix/longer-native exposure cases themselves.
    p=A['rows'][len(N)];d={j:(q(c),q(a))for j,c,a in p['native']}
    assert d and all(c==1 and a==0 for c,a in d.values())
    p=A['rows'][len(N)+1];d={j:(q(c),q(a))for j,c,a in p['native']};assert 0 in d and 0<d[0][0]<1
    assert not A['rows'][len(N)+2]['native']
    # Guard-negative complete prior activation: current Pair fallback
    # already verified; one independent stopped/censored case confirms
    # actual branch selection and unchanged raw semantics.
    c=H.C;raw=P[1]+C[0];rows,_=c.all_rows(raw,float('inf'));rn,_=c.all_rows(P[1],float('inf'))
    for j,key in enumerate(('base','semantic')):
        a,b=direct(raw,c,rows,bool(j));z=direct(P[1],c,rn,bool(j))[1]
        assert q(y['scores'][0]['exact_'+key])==b/z and q(y['scores'][0]['exact_'+key+'_complete'])==a/z;check+=2
    p=lambda r:{k:v for k,v in r.items()if k not in('scores','exposures','exact_exposures')}
    print(json.dumps(dict(scope='source-only CP control, no natural or test data',checks=check,positive=p(x),negative=p(y),aggregate=meta,seconds=perf_counter()-t),sort_keys=True))
if __name__=='__main__':
    if sys.argv[1]=='prep':prepare(sys.argv[2])
    elif sys.argv[1]=='check':check(*sys.argv[2:])
    else:raise ValueError('mode')

