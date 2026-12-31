from fractions import Fraction as F
from random import Random
from collections import defaultdict
from itertools import product
from time import perf_counter
from frontier import *
import json
rng=Random(991)
P=(('a','b','c'),('u','v','w'));B={0:0,1:0,2:1,3:1}
Ps=tuple(Palette.explicit(x) for x in P)
cases=45;caps=0;countcheck=0;editchecks=0
for trial in range(cases):
    n=rng.randrange(3,8);rows=[[] for _ in range(n)];final=[F(rng.randrange(3),3) for _ in range(n)]
    j=0
    for v in range(n-1):
        for _ in range(rng.randrange(1,5)):
            to=rng.randrange(v+1,n);A=[]
            for _ in range(rng.randrange(3)):
                b=rng.randrange(4);A.append((b,rng.choice(P[B[b]])))
            rows[v].append(Edge(to,F(rng.randrange(4),4),tuple(A),j));j+=1
    C=Compiler(rows,final,Ps,B,cache=trial%2==0)
    expect=direct(rows,final,P,B);r=C.score(retain=True);q=Compiler(rows,final,Ps,B,project=False).score()
    assert r['lo']==r['hi']==q['lo']==expect
    for cap in (1,3):
        a=C.score(frontier_cap=cap,transition_cap=12)
        assert a['lo']<=expect<=a['hi'] and a['work']<=12;caps+=1
    # simultaneous changes including verified birth from zero structural edge,
    # then a second edit on committed exact alpha.
    override={i:F(rng.randrange(5),4) for i in range(j) if rng.randrange(4)==0}
    d=C.reweight(r['retained'],override,commit=True);rr=C.score(override,retain=True)
    assert d['score']==rr['lo'] and d['retained'].alpha==rr['retained'].alpha;editchecks+=1
    ov2={i:F(rng.randrange(5),4) for i in range(j) if rng.randrange(5)==0}
    z=C.reweight(d['retained'],ov2,commit=True);rr2=C.score({**override,**ov2},retain=True)
    assert z['score']==rr2['lo'] and z['retained'].alpha==rr2['retained'].alpha;editchecks+=1
    if expect:
        r=C.score(expected=True);ii=next((i for i,e in enumerate(C.edges) if e[1]>0),None)
        if ii is not None:
            w=C.edges[ii][1];v=C.score({ii:w*2})
            assert v['lo']==expect*(1+r['counts'].get(ii,F(0)));countcheck+=1

# Proper byte-level raw transducer (not target token alignment), source
# has repeated same binder. Candidate atomic spellings overlap.
src=(b'a!',b'/',b'a!');binders=(0,None,0);palette=(b'x',b'xy',b'z')
rows=[(F(1,8),F(1,8),F(3,8),F(1,8),F(1,8),((F(1,8),b'v'),)),
      (F(1,4),F(1,4),F(0),F(1,4),F(1,4),()),
      (F(1,8),F(1,8),F(3,8),F(1,8),F(1,8),((F(1,8),b'v'),)),
      (F(0),F(0),F(0),F(1,4),F(3,4),())]
alph=b'a!/xyzv'
def base(prefix):
    w=[F(0)]*256
    for c in alph:w[c]=F(1,len(alph))
    return tuple(w)
def raw(w,prefix):
    G,F0=raw_edit_lattice(src,binders,palette,w,rows,base,prefix)
    v=Compiler(G,F0,(Palette.explicit(palette),),{0:0}).score()['lo']
    q=direct(G,F0,(palette,),{0:0});assert v==q
    return v
rawcases=0
for x in (b'',b'x',b'xy',b'v/',b'a!',b'x/x'):
    p=raw(x,True);e=raw(x,False);s=sum((raw(x+bytes([c]),True) for c in alph),F(0))
    assert p==e+s
    if not x:assert p==1
    rawcases+=len(alph)+2
print(json.dumps({'generic_DAG_cases':cases,'cap_controls':caps,'exact_tied_edit_controls':editchecks,'posterior_single_edge_controls':countcheck,'raw_prefix_STOP_consistency_controls':rawcases}))

# Liveness control: separate local name incidence of each repeated binder.
# Full constraints grow 2^m histories; retired pairs removed with same count.
m=9;R=[[] for _ in range(2*m+1)];F0=[F(0)]*(2*m)+[F(1)]
for b in range(m):
    for j in (0,1):
        a=(b,j)
        R[2*b].append(Edge(2*b+1,F(1,2),((b,a),),('first',b)))
        R[2*b+1].append(Edge(2*b+2,F(1,2),((b,a),),('again',b)))
P0=Palette.explicit([(b,j) for b in range(m) for j in (0,1)])
t=perf_counter();C=Compiler(R,F0,(P0,),{b:0 for b in range(m)});v=C.score(retain=True);t0=perf_counter()-t
t=perf_counter();D=Compiler(R,F0,(P0,),{b:0 for b in range(m)},project=False);q=D.score();t1=perf_counter()-t
assert v['lo']==q['lo']
print(json.dumps({'structural_control':{'binders':m,'names':2*m,'projected_full_s':t0,'unprojected_full_s':t1,'projected_visits':v['state_visits'],'full_visits':q['state_visits'],'projected_work':v['work'],'full_work':q['work'],'projected_peak':v['peak_processed_records'],'full_peak':q['peak_processed_records'],'likelihood':str(v['lo'])}}))
