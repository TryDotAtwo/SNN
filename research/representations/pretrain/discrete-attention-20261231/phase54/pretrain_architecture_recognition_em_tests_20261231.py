from pretrain_architecture_recognition_em_20261231 import *

from itertools import product
from random import Random
import time,json
begin=time.perf_counter();checks=0
# Generic mixed latent reference and random recognition probabilities.
old=Model(b'ab',3,(5,3),[
    [[2,1],[1,3]],[[1,2],[2,1]],[[1,1],[0,1]]])
docs=Counter({b'aba':2,b'bab':1,b'aab':1,b'':1,b'ac':1})
par=(0,1,0);rng=Random(79)
def init(d,t,s,G):
    if len(G)==1:return ((G[0],F(1)),)
    n=rng.randrange(5);return tuple((i,p) for i,p in zip(G,(F(n,4),F(4-n,4))) if p)
R=Recognition(old,docs,par,init)
Q,T=R.mstep(range(1,7));assert R.paid(Q)==T;checks+=1
# Every coordinate exact finite optimum against all row compositions.
for key in R.keys:
    s=key[2]
    if len(R.groups[s])==1:continue
    oldlaw=R.R[key];opt=R.optimize_coord(Q,key,4);assert opt is not None
    loc=R.local_delta(Q,key,opt);oldscore=R.paid(Q);R.edit(key,opt);best=R.paid(Q);assert sign(termdiff(termdiff(best,oldscore),loc))==0;checks+=1;R.edit(key,oldlaw)
    g=R.groups[s]
    for rank in range(comb(4+len(g)-1,len(g)-1)):
        row=comp_unrank(rank,4,len(g));a=tuple((i,F(n,4)) for i,n in zip(g,row) if n)
        R.edit(key,a);v=R.paid(Q)
        if v is not None:assert sign(termdiff(best,v))>=0;checks+=1
        R.edit(key,oldlaw)
# Sweep exact count edit and monotonic objective; independently rebuild.
before=R.paid(Q);z=R.sweep(Q,4);after=R.paid(Q);assert sign(termdiff(after,before))>=0;checks+=1
R2=Recognition(old,docs,par,lambda d,t,s,G:R.R[d,t,s]);assert R2.pi==R.pi and R2.rows==R.rows and R2.route_score==R.route_score;checks+=1
# Information identity in arbitrary context-dependent recognition.
info=R.information(24);oc=continuous_complete(plain_counts(Stats(old,docs)),24);nc=continuous_complete((R.pi,R.rows),24);e=interval(R.route_score,24)
assert nc[0]-oc[1]-e[1]<=info['continuous_gain'][1] and info['continuous_gain'][0]<=nc[1]-oc[0]-e[0];checks+=1
# Exact whole raw paid score bounds the improved variational objective.
delta=exact_paid_delta(old,Q,docs);l,u=log2_i(delta,24);a,b=interval(after,24);assert a<=u;checks+=1
# Iid population: deliberately look at the *next raw byte* in training only.
iid=Model(b'ab',1,(2,),[[[1]],[[1]],[[0]]])
D=Counter(bytes(w) for w in product(b'ab',repeat=2));Dlist=tuple(D.items())
r=Recognition(iid,D,(0,0),lambda d,t,s,G:((int(Dlist[d][0][t]==98),F(1)),) if t<len(Dlist[d][0]) else ((0,F(1,2)),(1,F(1,2))))
I=r.information(30)
assert I['prediction'][0]<=8<=I['prediction'][1] and I['transition_penalty'][0]<=4<=I['transition_penalty'][1] and I['start_penalty'][0]<=4<=I['start_penalty'][1] and I['continuous_gain'][0]<=0<=I['continuous_gain'][1];checks+=4
# Analytic separating witness: immediate pair evidence exactly zero, but a
# training-only two-symbol context yields a genuinely causal learned cycle.
# This is a construction/proof, not a corpus-fit or quality benchmark.
# Four-state deterministic rows at b2 and uniform initial mass have fixed
# wire shape; choose minimal even horizon satisfying derived paid inequality.
qwire=9+2+(comp_bits(4,4)+4*comp_bits(4,12)+7)//8
extra=qwire-len(iid.pack());L=2+2*extra+1
if L%2:L+=1
docs=Counter({bytes((a,b)[t%2] for t in range(L)):1 for a,b in product(b'ab',repeat=2)})
W=tuple(docs.items());st=Stats(iid,docs)
# All incoming/next byte joint counts rank1 (including BOS).
pair=st.pairs[0];N=sum(pair.values());pa=defaultdict(F);pb=defaultdict(F)
for (a,b),v in pair.items():pa[a]+=v;pb[b]+=v
assert all(pair.get((a,b),0)*N==u*v for a,u in pa.items() for b,v in pb.items());checks+=1
# Generic recognition feature used only to exhibit the witness: cyclic
# observed two-byte window. No transition or target semantics supplied.
def feature(d,t,s,G):
    w=W[d][0];return ((2*int(w[t%len(w)]==98)+int(w[(t+1)%len(w)]==98),F(1)),)
R=Recognition(iid,docs,(0,0,0,0),feature);q,v=R.mstep(range(1,7))
assert len(q.pack())==qwire and q.b==2
assert all(probability(q,w)==F(1,4) and probability(iid,w)==F(1,1<<L) for w in docs);checks+=2
inf=R.information(30);gain=4*(L-2);paid=gain-8*extra
assert inf['continuous_gain'][0]<=gain<=inf['continuous_gain'][1] and paid>0;checks+=1
lo,hi=interval(v,30);assert lo<=paid<=hi and sign(v)>0;checks+=1
z=exact_paid_delta(iid,q,docs);assert z==1<<paid;checks+=1
# Actual causal decoder, exact prefix posterior and no recognition input.
for w in docs:
    p=q.initial();z=F(1)
    for x in w:
        law=q.law(p);p,u=q.observe(p,x);assert law[x]==u and sum(law)==1;z*=u;checks+=1
    assert z==F(1,4)

# Exact product-grid recognition DP vs complete assignment enumeration.
D=Counter({b'ab':2});r=Recognition(old,D,(0,1,0),lambda d,t,s,G:((G[0],F(1)),))
q2,_=r.mstep(range(3,6))
# Use a positive Q so every finite grid assignment is feasible.
def posrow(n):
    x=[1]*n;x[0]+=16-n;return x
p=posrow(3);rs=[posrow(9) for i in range(3)]
q2=Model(b'ab',4,p,[[rr[y*3:(y+1)*3] for rr in rs] for y in range(3)])
key=[k for k in r.keys if k[2]==0];laws=grid_laws(r.groups[0],2);best=None
for v in product(laws,repeat=len(key)):
    for k,x in zip(key,v):r.edit(k,x)
    z0=r.paid(q2)
    if best is None or sign(termdiff(z0,best))>0:best=z0
x=exact_recognition_dp(r,q2,2,commit=False);assert x['status']=='exact_grid' and sign(termdiff(x['paid'],best))==0;checks+=1
assert exact_recognition_dp(r,q2,2,max_edges=x['plan']['edges']-1,commit=False)['status']=='unresolved_cap';checks+=1
pplan=x['plan'];opt=exact_recognition_dp(r,q2,2,commit=True);assert sign(termdiff(r.paid(q2),best))==0;checks+=1
# A whole trajectory move can be necessary: zero cross-clone transition
# prevents every one-site coordinate edit, but a global path flips labels.
D=Counter({b'aa':1});rr=Recognition(iid,D,(0,0))
qq=Model(b'ab',1,(1,1),[[[1,0],[0,2]],[[1,0],[0,0]],[[0,0],[0,0]]])
pre=rr.paid(qq);res0=rr.sweep(qq,1);assert res0['accepted']==0;checks+=1
res1=exact_recognition_dp(rr,qq,1,commit=True);assert res1['improved']
gain_terms=termdiff(rr.paid(qq),pre);assert gain_terms=={2:F(2)};checks+=1
assert all(r0==((1,F(1)),) for r0 in rr.R.values());checks+=1
print('RESULT:'+json.dumps(dict(checks=checks,wall=time.perf_counter()-begin,generic_sweep=z if isinstance(z,dict) else 'verified',horizon=L,
    base_wire=len(iid.pack()),candidate_wire=len(q.pack()),unrestricted_info_gain=gain,paid_gain=paid,raw_probability_ratio_per_doc=1<<(L-2),
    cp=q.pack().hex(),base_cp=iid.pack().hex(),recognition_inference_bytes=0,witness_prediction=list(map(str,inf['prediction'])),witness_transition_penalty=list(map(str,inf['transition_penalty'])),witness_start_penalty=list(map(str,inf['start_penalty'])),adjacent_information_zero=True,global_grid_plan=pplan,zero_cross_coordinate_accepted=0,global_DP_gain_bits=2,zero_cross_DP_plan=res1['plan'])),flush=True)
