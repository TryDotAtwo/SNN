from pretrain_architecture_persistent_object_20261231 import *

from time import perf_counter
from random import Random
import json
st=perf_counter();checks=0
# Hidden alias ambiguity and parameter tying are different.
schema=Schema({0:0},{0:(2,(F(1,2),F(1,2)))})
E=[('B',0,'u','k',()),('B',0,'v','k',())]
a=E+[('U',0,('u','u'),0),('R','u'),('R','v')]
b=E+[('U',0,('u','v'),0),('R','u'),('R','v')]
data=FactorData(schema,[(1,[(F(1,2),a),(F(1,2),b)])])
R=ObjectRecognition(data,2)
assert data.birth_weight['k']==2
for x,y in product(range(2),repeat=2):
    assert R.counts[1,0,(x,y)][0]==(F(3,8) if x==y else F(1,8));checks+=1
q=ObjectModel(schema,2,2,{(1,0,(x,y)):(3,1) if x==y else (1,3) for x,y in product(range(2),repeat=2)})
assert R.coordinate(q,'k',4,4)['status']=='unresolved_cap';checks+=1
best=None
for i in range(5):
    j=R.local_score(q,'k',(F(i,4),F(4-i,4)))
    if best is None or scmp(j,best)>0:best=j
z=R.coordinate(q,'k',4,5);assert z['mode']=='tied_polynomial_grid'
assert scmp(R.local_score(q,'k',z['route']),best)==0;checks+=1
r0=ObjectRecognition(data,2,lambda k:R.R[k]);assert r0.counts=={k:row for k,row in R.counts.items() if any(row)} or all(r0.counts.get(k,[0]*len(v))==v for k,v in R.counts.items());checks+=1
# Exact sparse override selection vs all subsets, including row size price.
m,s0=fit_width(R,2);rows=[]
for K,row in R.counts.items():
    if any(row):
        z=rowfit(row,4)
        if z is not None:rows.append((K,z))
for bits in product((0,1),repeat=len(rows)):
    q0=ObjectModel(schema,2,2,{K:z for f,(K,z) in zip(bits,rows) if f})
    assert scmp(s0,R.paid(q0))>=0;checks+=1

# Actual one-step architecture wrapper: same small alias trace, no new data.
zz=one_step_object(data,2,None,range(3),2,(1000,10000,100),replay=(True,16,10000))
assert zz['status'] in ('certified_paid','positive_raw','not_improving_candidate');checks+=1
# Release and new lifetime with same tied key are independent draws.
schema2=Schema({0:0,1:1},{0:(2,(F(1,2),F(1,2)))})
E=[('B',0,'a','K',()),('B',1,'b','L',('a',)),('U',0,('a','a'),0),('R','a'),
   ('B',1,'c','K',('b',)),('U',0,('b','c'),1),('R','b'),('R','c')]
q=ObjectModel(schema2,2,2,{(0,1,(0,)):(3,1),(0,1,(1,)):(1,3),(1,0,(0,0)):(3,1),(1,0,(1,1)):(1,3)})
z=trace_ratio(schema2,q,E);w=F(0)
for i,j,k in product(range(2),repeat=3):
    w+=q.law((0,0,()))[i]*q.law((0,1,(i,)))[j]*2*q.law((1,0,(i,i)))[0]*q.law((0,1,(j,)))[k]*2*q.law((1,0,(j,k)))[1]
assert z['status']=='exact' and z['ratio']==w and z['maxlive']==2 and z['peak']==4;checks+=1
assert trace_ratio(schema2,q,E,max_terms=3)['status']=='unresolved_cap';checks+=1
rt=ObjectRuntime(q);rt.bind('a',0);assert rt.birth_law(1,('a',))==q.law((0,1,(0,)))
rt.bind('b',1);assert rt.use_law(0,('a','a'))==q.law((1,0,(0,0))) and rt.payload_bits()==2
rt.release('a');rt.bind('c',0);assert rt.payload_bits()==2;checks+=3
# Generic conditional birth with tied key in two distinct lifetimes:
# information identity and entropy counted per birth, not use.
data2=FactorData(schema2,[(1,[(F(1),E)])]);R2=ObjectRecognition(data2,2,lambda key:(F(1,4),F(3,4)))
I=object_information(R2,24)
assert I['birth_penalty'][1]>=0;checks+=1
# Linear-entropy coordinate exact against exhaustive grid for non-tied factor.
schema3=Schema({0:0},{0:(1,(F(1,2),F(1,2)))})
F0=FactorData(schema3,[(1,[(F(1),[('B',0,'a','K',()),('U',0,('a',),0)])])])
r=ObjectRecognition(F0,2);q=ObjectModel(schema3,2,2,{(1,0,(0,)):(3,1),(1,0,(1,)):(1,3)})
best=None
for i in range(5):
    j=r.local_score(q,'K',(F(i,4),F(4-i,4)))
    if best is None or scmp(j,best)>0:best=j
z=r.coordinate(q,'K',4)
assert z['mode']=='linear_entropy' and scmp(r.local_score(q,'K',z['route']),best)==0;checks+=1


# Arbitrary object factor graph exact recognition vs all grid assignments.
# Keys K,L tie across distinct lifetimes/conditional birth factors.
rg=ObjectRecognition(data2,2,lambda k:(F(1,2),F(1,2)))
# Rebuild a proper candidate for the actual schema2, not tied control schema.
qg=ObjectModel(schema2,2,2,{(0,1,(0,)):(3,1),(0,1,(1,)):(1,3),(1,0,(0,0)):(3,1),(1,0,(1,1)):(1,3)})
laws=[tuple(F(x,2) for x in comp_unrank(i,2,2)) for i in range(3)]
best=None
for a,b in product(laws,repeat=2):
    rg.edit('K',a);rg.edit('L',b);z=rg.paid(qg)
    if z is not None and (best is None or scmp(z,best)>0):best=z
z=object_joint_grid(rg,qg,2,commit=False);assert z['status']=='exact_joint_grid' and scmp(z['paid'],best)==0;checks+=1
assert object_joint_grid(rg,qg,2,max_cells=z['plan']['peak_resident_table_cells']-1,commit=False)['status']=='unresolved_cap';checks+=1
z=object_joint_grid(rg,qg,2,commit=True);assert scmp(rg.paid(qg),best)==0;checks+=1
joint_small={k:v for k,v in z['plan'].items() if k not in ('keys','grid_den','domains','order')}

# One constructive persistent-memory witness, not empirical corpus.
# n from explicit label-assignment state cap16. All 2^n label worlds and
# two hidden ambiguous address choices, schedule independent of labels.
# Choose smallest k from analytic *fixed* p=3/4 sufficient paid inequality.
n=4;M=2**(n+1)
fixed=ObjectModel(schema3,2,2,{(1,0,(0,)):(3,1),(1,0,(1,)):(1,3)})
wire=len(fixed.pack());k=1
def fixed_paid(k):return {2:F(-M*(n*k+n+1)-8*wire),3:F(M)*(n*k+F(3,4))}
while sign(fixed_paid(k))<=0:k+=1
schedule=[i for i in range(n) for j in range(k)];Random(41).shuffle(schedule)
raw=Counter()
for z0 in product(range(2),repeat=n):
    for a0 in (0,1):raw[tuple(z0[i] for i in schedule)+(z0[a0],)]+=1
docs=[];truth={}
for d,(w,mult) in enumerate(raw.items()):
    pre=[('B',0,i,(d,i),()) for i in range(n)]
    for i in range(n):truth[d,i]=w[schedule.index(i)]
    pre += [('U',0,(i,),b) for i,b in zip(schedule,w)]
    ts=[]
    for a0 in (0,1):ts.append((F(1,2),pre+[('U',0,(a0,),w[-1])]+[('R',i) for i in range(n)]))
    docs.append((mult,ts))
t=perf_counter();data=FactorData(schema3,docs);R=ObjectRecognition(data,2,lambda key:tuple(F(j==truth[key]) for j in range(2)))
assert scmp(R.paid(fixed),fixed_paid(k))==0;checks+=1
m,s=fit_model(R,range(7));assert m.supports_old() and ObjectModel.unpack(schema3,m.pack()).pack()==m.pack();checks+=1
assert sign(s)>0;checks+=1
rr=raw_ratio(data,m,True);assert rr['status']=='exact' and rr['paid_ratio']>1;checks+=1
lo,hi=interval(s,24);a,b=log2_i(rr['paid_ratio'],24);assert lo<=b;checks+=1
inf=object_information(R,24);real=(float(a),float(b));bound=(float(lo),float(hi))
# Static same-old-context marginal exactly uniform (even each fixed use address).
row=[F(0),F(0)]
for (kind,c,ls),x in R.counts.items():
    if kind==1:
        for i,v in enumerate(x):row[i]+=v
assert row[0]==row[1];checks+=1
# Actual hidden address posterior after conditioning new raw, NOT an oracle.
for d,(mult,alts) in enumerate(data.docs):
    if truth[d,0]!=truth[d,1]:
        new=[]
        for w,E in alts:new.append(w*trace_ratio(schema3,m,E)['ratio'])
        post=[x/sum(new) for x in new];break
assert post!=[F(1,2),F(1,2)];checks+=1
jp=factor_plan(R,2);jp={k:v for k,v in jp.items() if k not in ('keys','grid_den','domains','order')}
out=dict(joint_small_plan=joint_small,witness_joint_plan=jp,checks=checks,wall=perf_counter()-st,fit_wall=perf_counter()-t,n_objects=n,repeat_uses=k,raw_observations=sum(m for m,ts in docs),unique_raw_docs=len(raw),raw_output_bytes=sum(len(w)*v for w,v in raw.items()),
 old_trace_alternatives=data.num_traces,aggregate_factor_cells=len(data.factors),recognition_keys=len(data.keys),birth_entropy_count=str(sum(data.birth_weight.values())),peak_live=data.peak_live,
 sampled_label_payload_bits=data.peak_live,exact_ratio_peak_terms=rr['peak_terms'],exact_ratio_work=rr['work'],fixed_wire=wire,actual_wire=len(m.pack()),width=m.b,actual_cp=m.pack().hex(),rows={str(K):v for K,v in m.rows.items()},
 fixed_paid_interval=list(map(str,interval(fixed_paid(k),24))),paid_ELBO=list(map(str,(lo,hi))),paid_full_raw=list(map(str,(a,b))),ELBO_bits=bound,raw_bits=real,
 hidden_address_old=[.5,.5],hidden_address_new=list(map(str,post)),information={k:list(map(str,v)) for k,v in inf.items()})
print('RESULT:'+json.dumps(out),flush=True)
