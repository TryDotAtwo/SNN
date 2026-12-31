from pretrain_architecture_recursive_guard_20261231 import *
from itertools import product
from time import perf_counter
import random,json,math,hashlib,resource

def ge(i,k):return Ineq(tuple(-int(j==i)for j in range(2)),-k)
I=((1,0),(0,1));W=((0,1),(1,0))
# Non-in-situ finite typed cycles: phase F swaps without decreasing,
# phase G consumes first then swaps. No fixed argument ranking per edge.
Q={'swap':Schema('F','G',(),W,(0,0)),
   'consume':Schema('G','F',(ge(0,1),),W,(0,-1))}
typed=sct({'F':2,'G':2},Q);assert typed['status']=='proved'
bad=sct({'F':2},{'loop':Schema('F','F',(),I,(0,0))});assert bad['status']=='uncertified'
cap=sct({'F':2,'G':2},Q,max_graphs=0);assert cap['status']=='unresolved'
checks=3
# Generic two raw tapes menu designed from local byte/copy/consume/swap
# and multi-call split operations. No target outputs enter menu/schema.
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
assert admissible=={(1,1,1),(1,0,1),(0,1,0),(0,0,0),(0,0,1)};checks+=1
# Independent full string enumeration for stochastic recursive mixtures
# and repeated call occurrences; probability tensors compose independent.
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
c=(b'abc',b'xy');D=Dag(Audit(dims,schema,proof,lambda c:'f',sizes,features,stochastic),[c]);p={t:10 for t in D.tags}
L=literal_law(D,c,p,{})
ob=Observer(b'abc');m={t:tuple(range(11))for t in D.tags};V0,_=upper(D,ob,{},m);u=next(iter(D.tags));Q0,_=upper_edit(D,ob,V0,{u:6},m,u);Z0,_=upper(D,ob,{u:6},m);assert Q0==Z0;checks+=1
for y,z in L.items():
    O=Observer(y);V=exact(D,O,p);assert O.event(V[0][c])==z
    U=Observer(y[:1],True);Q=exact(D,U,p);assert U.event(Q[0][c])==sum(a for x,a in L.items()if x.startswith(y[:1]));checks+=2
    # one tied edit and then a second, using updated selected dependency
    # graph even if transfer unchanged
    P=dict(p);P[(0,0,0)]=6;N=edit(D,O,V,P);E=exact(D,O,P);assert N[0]==E[0]and N[1]==E[1];checks+=1
    P[(0,1,0)]=1;M=edit(D,O,N,P);assert M[0]==exact(D,O,P)[0];checks+=1
# Once fixed, learner target is generic alternate concatenation; source menu
# above not changed. One deterministic constructed raw regression control.
rng=random.Random(311226);examples=[]
for i in range(6):
    a=bytes(rng.randrange(4)for _ in range(2+rng.randrange(3)));b=bytes(rng.randrange(4)for _ in range(2+rng.randrange(3)))
    y=b''.join(a[j:j+1]+b[j:j+1]for j in range(max(len(a),len(b))))
    examples.append(((a,b),y))
def base(y):return F(1,2*8**len(y)) # geometric 1/2 length, uniform four raw bytes
gate=F(7,8);t=perf_counter();D=Dag(audit,[c for c,y in examples]);prep=perf_counter()-t
t=perf_counter();Z=synthesize(D,examples,3,range(10),gate,base,max_search=2000,admissible=admissible);fit=perf_counter()-t
# Strong same observable guard tree nonrecursive direct whole-source
# copy/concat comparator, separate exact DAG without recursive overhead.
B=Audit({'f':2},{},sct({'f':2},{}),lambda c:'f',sizes,features,lambda c:{a:r for a,r in menu(c).items()if a<5})
t=perf_counter();D0=Dag(B,[c for c,y in examples]);Z0=synthesize(D0,examples,3,range(5),gate,base,max_search=2000,admissible=admissible);tb=perf_counter()-t
def log(x):return math.log(x.numerator)-math.log(x.denominator)
if Z['cp']:
    p={s:decode_model(Z['cp'],s)[1]for s in admissible};assert all(decode_model(Z['cp'],s)[0]==gate for s in admissible)
    for c,y in examples:
        L=literal_law(D,c,p,{});O=Observer(y);V=exact(D,O,p);assert O.event(V[0][c])==L.get(y,0);checks+=1
    # exact selected data likelihood and actual arbitrary length inference
    assert prod((1-gate)*base(y)+gate*literal_law(D,c,p,{}).get(y,0)for c,y in examples)==Z['raw']
    # one fixed constructed extrapolation with untrained lengths, not
    # independently natural data, no changing program after it
    c=(b'\x00\x01\x02\x03\x01\x02',b'\x03\x02\x00\x01\x02')
    L=literal_law(Dag(audit,[c]),c,p,{})
    target=b''.join(c[0][j:j+1]+c[1][j:j+1]for j in range(max(map(len,c))))
    held=L.get(target,F(0))
else:held=F(0)
def dump(R):return dict(status=R['status'],raw_nll=-log(R['raw']),paid_log=log(R['paid']),cp=R['cp'].hex(),code_bytes=len(R['cp']),policy={str(k):v for k,v in R['policy'].items()},stats=R['stats'],paid_upper_log=log(R['upper']))
print(json.dumps(dict(controls=checks,typed_certificate=typed['closure_stats'],union_certificate=proof['closure_stats'],
    union_solver=proof['solver_stats'],actual_nodes=len(D.nodes),actual_tag_counts={str(k):v for k,v in D.tags.items()},dag_seconds=prep,
    raw_examples=len(examples),raw_output_bytes=sum(len(y)for c,y in examples),raw_sha=hashlib.sha256(b''.join(a+b+y for (a,b),y in examples)).hexdigest(),
    recursive=dump(Z),direct=dump(Z0),recursive_seconds=fit+prep,direct_seconds=tb,extra_length_target_probability=str(held),
    paid_gain_vs_direct=log(Z['paid']/Z0['paid']),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source='constructed only')),flush=True)
