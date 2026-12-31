from fractions import Fraction as F
import random,json,resource,math
from time import perf_counter
from pretrain_architecture_batch_count_20261231 import *
class Native:
    def __init__(self,A0,S,K):self.A=A0;self.S=S;self.K=K
    def init(self,r):
        D={('address',x):r.randrange(self.K)for x in range(self.A+1)}
        for s in range(self.S):
            D['feedback',s]=r.randrange(2);D['write',s]=r.randrange(3);D['e',s]=r.randrange(5)-2
            D['cut',s]=r.randrange(3)
            for i in (0,1):D['state',s,i]=r.randrange(self.S)
        return D
    def query(self,E,ctx):
        prev=E.read(('r',0),self.A);s=E.read(('r',1),0);a=E.parameter(('address',prev))
        v=E.read(('mem',s,a),None);b=E.parameter(('address',v))if v is not None else a
        q=s,b,0
        if E.parameter(('feedback',s)):
            if E.total(q)>F(2)**E.parameter(('e',s)):q=s,a,1
        return q,(s,a,v)
    def observe(self,E,ctx,x,q,aux):
        s,a,v=aux;op=E.parameter(('write',s))
        if op==1:E.write(('mem',s,a),x)
        elif op==2:E.delete(('mem',s,a))
        hit=E.count(q,x)>E.parameter(('cut',s))if E.parameter(('feedback',s))else v==x
        E.write(('r',0),x);E.write(('r',1),E.parameter(('state',s,int(hit))))
    def head(self):
        return Head(self.A,lambda q,D:tuple(F(2)**D['e',q[0]]*F(i+1,self.A*(self.A+1)//2)for i in range(self.A)),
            {('e',s)for s in range(self.S)})
    def alternatives(self,k):
        return range(self.K)if k[0]=='address'else range(self.S)if k[0]=='state'else range(-2,3)if k[0]=='e'else range(2)if k[0]=='feedback'else range(3)

Head=C.Head
rng=random.Random(311226);checks=0;stats=Counter()
for it in range(16):
    P=Native(4+rng.randrange(3),2+rng.randrange(2),3+rng.randrange(3));D=P.init(rng)
    H=P.head()
    if it%4==0:H=Head(H.alphabet,H.prior,None)
    tape=[(None,rng.randrange(P.A))for i in range(40+rng.randrange(21))]
    init={((0,0,0),0):2,((0,1,1),1):1};B=C.Trace(P,tape,D,counts=init);z=C.evidence(B,H)
    edits=[{k:rng.choice(list(P.alternatives(k)))for k in rng.sample(list(D),1+rng.randrange(3))}for i in range(12)]
    edits.append({})
    R=Batch(B,edits).run();assert R.status=='exact';ratios,S=score_batch(R,H)
    assert parameter_payload(R.edits)==R.ps
    for j,e in enumerate(edits):
        u=C.score(B,H,e,final=True);v=C.full(B,e,H,True)
        assert R.delta(j)==u['count_delta']==v['count_delta'] and R.final_store(j)==u['final_store']==v['final_store'] and ratios[j]==u['ratio']==v['likelihood']/z,(it,j,e)
        checks+=1
    for cap in (0,3,12):
        got={}
        for Q in iter_batches(B,H,edits,mask_cap=cap,factor_cap=cap):
            if Q['status']=='exact':
                got.update(zip(Q['indices'],Q['ratios']))
                if Q['mode']=='batch':assert Q['walk']['peak_mask_payload']<=cap and Q['score']['peak_factor_mask_payload']<=cap
        assert [got[j]for j in range(len(edits))]==ratios;checks+=1
    for fc in (0,5,None):
        rr,ss=score_batch(R,H,max_factor_mask_bytes=fc);assert rr==ratios
        if fc is not None:assert ss['peak_factor_mask_payload']<=fc
        checks+=1
    stats.update(R.stats)
    assert all(q['status']!='exact' or not R.edits[q['indices'][0]] for q in iter_batches(B,H,edits,0,0,0,False));checks+=1
# ABSENT and explicit default can be observationally equal. Actual differences
# are retained despite grouping the read.
class Defaults:
    def query(self,E,c):
        a=E.read('a',0)
        return 1 if a==3 else 0,None
    def observe(self,E,c,x,q,a):
        if c==0:
            if E.parameter('delete'):E.delete('a')
            else:E.write('a',E.parameter('v'))
        elif c==2:E.write('a',3)
        elif c==3:E.delete('a')
B=C.Trace(Defaults(),[(i,i%2)for i in range(6)],{'delete':0,'v':2})
H=Head(2,lambda q,D:(F(2),F(3)),())
E=[{'delete':1},{'v':0},{'v':3},{}]
R=Batch(B,E).run();z,_=score_batch(R,H)
for i,e in enumerate(E):
    v=C.score(B,H,e,final=True)
    assert R.delta(i)==v['count_delta'] and R.final_store(i)==v['final_store'] and z[i]==v['ratio'];checks+=1
# Independent positive integer factor counts.
BC=BitCounts();n=[0]*37
for i in range(240):
    M=rng.randrange(1<<len(n));BC.add(M)
    for j in range(len(n)):n[j]+=(M>>j)&1
O=[F(1)]*len(n);BC.apply(F(2,3),O);assert O==[F(2,3)**i for i in n];checks+=1
print(json.dumps(dict(controls=checks,control_representative_executions=stats['group_executions'],control_active_candidate_events=stats['active_candidate_events'])),flush=True)
# One prereg synthetic complete all-one-cell alternative benchmark, no
# natural body. Useful to choose representation vs fastest direct count-only.
rng=random.Random(321226);P=Native(12,3,12);D=P.init(rng);H=P.head()
tape=[(None,rng.randrange(P.A))for i in range(512)]
E=[{k:v}for k,a in D.items()for v in P.alternatives(k)if v!=a]
tm=perf_counter();B0=Plain(P,tape,D);prep0=perf_counter()-tm
tm=perf_counter();C0=C.RiseCache();R0=[];n0=0
for e in E:
    r=C.full(B0,e);z,s=C.evidence_ratio(B0,r,H,e,C0);R0.append(z);n0+=r['stats']['recomputed']
t0=perf_counter()-tm
tm=perf_counter();B=C.Trace(P,tape,D);prep=perf_counter()-tm
tm=perf_counter();C1=C.RiseCache();R1=[];n1=0;st=Counter()
for e in E:
    r=C.score(B,H,e,C1);R1.append(r['ratio']);n1+=r['stats']['recomputed'];st.update(r['stats'])
t1=perf_counter()-tm
tm=perf_counter();R=Batch(B,E).run();t2=perf_counter()-tm
tm=perf_counter();R2,s=score_batch(R,H);t3=perf_counter()-tm
assert R0==R1==R2
print(json.dumps(dict(benchmark=dict(events=len(tape),candidates=len(E),plain_preparation_seconds=prep0,index_preparation_seconds=prep,
    direct_total_seconds=prep0+t0,direct_evaluation_seconds=t0,direct_events=n0,direct_rising_factors=C0.factors,
    frontier_total_seconds=prep+t1,frontier_evaluation_seconds=t1,frontier_recomputed=n1,frontier_rising_factors=C1.factors,
    batch_total_seconds=prep+t2+t3,batch_walk_seconds=t2,batch_score_seconds=t3,batch_walk=R.stats,batch_score=s,trace=B.stats,
    process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    exact=True,board='constructed only'))),flush=True)
