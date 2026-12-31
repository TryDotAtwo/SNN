from pretrain_architecture_recursive_guard_20261231 import *
from pretrain_architecture_recursive_probe_20261231 import *
from itertools import product
import json,random,resource
def ge(i,k):return Ineq(tuple(-int(j==i)for j in range(2)),-k)
I=((1,0),(0,1));W=((0,1),(1,0))

dims={'f':2}
schema={'c0':Schema('f','f',(ge(0,1),),I,(-1,0)),
        's0':Schema('f','f',(ge(0,1),),W,(0,-1)),
        'c1':Schema('f','f',(ge(1,1),),I,(0,-1)),
        's1':Schema('f','f',(ge(1,1),),W,(-1,0)),
        'left':Schema('f','f',(ge(0,1),ge(1,1)),((1,0),(0,0)),(0,0)),
        'right':Schema('f','f',(ge(0,1),ge(1,1)),((0,0),(0,1)),(0,0))}
def features(c):
    a,b=c;return (int(not a),int(not b),int(len(a)<=len(b)))
def sizes(c):return tuple(map(len,c))
def menu(c):
    a,b=c
    def r(*parts):return (Branch(F(1),tuple(parts)),)
    V={0:r(b''),1:r(a),2:r(b),3:r(a+b),4:r(b+a)}
    if a:
        V[5]=r(a[:1],Invoke((a[1:],b),'c0'));V[6]=r(a[:1],Invoke((b,a[1:]),'s0'))
    if b:
        V[7]=r(b[:1],Invoke((a,b[1:]),'c1'));V[8]=r(b[:1],Invoke((b[1:],a),'s1'))
    if a and b:
        V[9]=r(Invoke((a,b''),'left'),Invoke((b'',b),'right'))
    return V
proof=sct(dims,schema);assert proof['status']=='proved'
audit=Audit(dims,schema,proof,lambda c:'f',sizes,features,menu)
# Prove actual admissible length-signatures by rational polyhedra, not
# train observation; tree can ignore logically impossible signatures.
S=Solver(2);P0=(ge(0,0),ge(1,0));F0=(Ineq((1,0),0),Ineq((0,1),0),Ineq((1,-1),0))
admissible={s for s in product((0,1),repeat=3)if S.sat(P0+tuple(g if v else g.neg()for v,g in zip(s,F0)))}
assert admissible=={(1,1,1),(1,0,1),(0,1,0),(0,0,0),(0,0,1)}

def stochastic(c):
    M=menu(c)
    if c[0]:
        M[10]=(Branch(F(1,2),(c[0][:1],Invoke((c[0][1:],c[1]),'c0'))),Branch(F(1,2),(c[1],)))
    return M
def literal_law(D,c,p,memo):
    if c in memo:return memo[c]
    n=D.nodes[c];R=defaultdict(F)
    for b in n.menu[D.resolve(c,p.get(n.tag,0))]:
        z={b'':F(1)}
        for x in b.parts:
            Y={x:F(1)}if isinstance(x,bytes)else literal_law(D,x.config,p,memo)
            C=defaultdict(F)
            for u,a in z.items():
                for v,b0 in Y.items():C[u+v]+=a*b0
            z=C
        for y,a in z.items():R[y]+=b.weight*a
    memo[c]=dict(R);return memo[c]

checks=0
# Concrete finite stochastic support: exact TV and event witness against
# independent full raw string enumeration, no target likelihood fitness.
for c in ((b'ab',b'x'),(b'abc',b'xy'),(b'',b'xy')):
    D=Dag(Audit(dims,schema,proof,lambda c:'f',sizes,features,stochastic),[c])
    A={t:10 for t in D.tags};B={t:6 for t in D.tags}
    L=literal_law(D,c,A,{});R=literal_law(D,c,B,{})
    tv=sum(abs(L.get(y,0)-R.get(y,0))for y in set(L)|set(R))/2
    for cap in (0,1,None):
        V=compare(D,c,A,B,max_prefixes=cap,structural=False)
        assert V['lower']<=tv<=V['upper']
        if cap is None:assert V['status']=='exact'and V['lower']==tv
        def mass(Q):
            return sum(Q.get(p,0)if k=='stop'else sum(v for y,v in Q.items()if y.startswith(p))for k,p in V['witness'])
        assert mass(L)-mass(R)==V['lower'];checks+=1
    assert compare(D,c,A,A)['mode']=='structural';checks+=1

# Frozen winner, no fit; construct alternative correct branch only, and
# compute actual extra code and unlabeled exact probe disagreement.
old=bytes.fromhex('524750070852473103010100060001');gate=F(7,8)
p={s:decode_model(old,s)[1]for s in admissible};correct=dict(p);correct[(1,0,1)]=2
from pretrain_architecture_partition_share_20261231 import rat
new=b'RGP'+rat(gate)+tree_code(correct,3,0,admissible)
Q=decode_model(new,(1,0,1));assert Q==(gate,2)
D=Dag(audit,[(b'ab',b'xy'),(b'',b'xy'),(b'',b'')]);probe=[]
for c in D.roots:
    V=compare(D,c,p,correct);probe.append(dict(first_length=len(c[0]),second_length=len(c[1]),native_TV=str(V['lower']),full_reserve_TV=str(gate*V['lower']),mode=V['mode'],stats=V['stats']))
assert [x['native_TV']for x in probe]==['0','1','0'];checks+=1
# Exact minimum probability-discount plan over finite declared fixture,
# verify against exhaustive repeat menu; not an actual data request.
d=[(F(1,2),F(1),F(1,4)),(F(1),F(1,3),F(1,2)),(F(3,4),F(1,2),F(1))]
c=[F(2),F(1),F(3)];caps=[4,5,3];eps=F(1,4)
R=robust_plan(d,c,caps,eps,3);G=(eps/2)**2
V=[(sum(a*b for a,b in zip(c,n)),n)for n in product(*(range(k+1)for k in caps))if all(prod(d[i][j]**n[i]for i in range(3))<=G for j in range(3))]
assert R['status']=='exact' and R['cost']==(min(V)[0]if V else None);checks+=1
# exact pair plan for actual fixed probe TV lower 7/8; requested epsilon
# merely an explicit test argument, no prior invented.
P=robust_plan(((F(1),),(F(15,64),),(F(1),)),(1,1,1),(4,4,4),F(1,8),2)
assert P['repeats']==(0,3,0);checks+=1
print(json.dumps(dict(controls=checks,old_code_bytes=len(old),correct_code_bytes=len(new),correct_code=new.hex(),
    extra_code_bits=8*(len(new)-len(old)),probes=probe,certified_ml_example_plan=dict(repeats=P['repeats'],cost=str(P['cost']),goal=str(P['goal'])),
    small_plan_status=R['status'],small_plan_cost=str(R['cost']),small_plan_repeats=R['repeats'],source='constructed fixed-policy probes only',
    peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
