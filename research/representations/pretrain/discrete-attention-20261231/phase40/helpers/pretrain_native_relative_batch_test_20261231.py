"""General exact kernel, physical packing, series and all-use controls."""
from fractions import Fraction as F
from random import Random
from collections import defaultdict
from time import perf_counter
import json,hashlib,sys
import pretrain_native_relative_kernel_20261231 as C
import pretrain_native_relative_packed_20261231 as P
import pretrain_native_relative_series_20261231 as S
import pretrain_native_relative_learn_20261231 as L

rng=Random(941073);ct=defaultdict(int);start=perf_counter()
# Strong all-use tied candidate set on a sparse independent-component
# recording tape. No language quality inference; compare same exact score
# and actual wire. Include topology, feature, query and state birth edits.
n=12;A=3;B=C.Model(tuple(((i,1),) for i in range(n)),tuple(((i,1),) for i in range(n)),
                    tuple(tuple((j,1+(i==j)) for j in range(n)) for i in range(n)),tuple((1,1,1) for i in range(n)))
P1=list(B.P);P1[0]=((0,1),(1,1));U1=list(B.U);U1[0]=((0,2),)
R1=list(B.R);R1[3]=tuple((j,2 if j==7 else w) for j,w in R1[3])
U2=list(B.U);U2[0]=B.U[0]+((n,1),);R2=list(B.R);R2[3]=B.R[3]+((n,1),)
pr=list(B.prior);pr[2]=(2,1,1)
models=(B,C.Model(tuple(P1),B.U,B.R,B.prior),C.Model(B.P,tuple(U1),B.R,B.prior),
        C.Model(B.P,B.U,tuple(R1),B.prior),C.Model(B.P+((),),B.U,B.R,B.prior),
        C.Model(B.P+(((n,1),),),tuple(U2),tuple(R2),B.prior),C.Model(B.P,B.U,B.R,tuple(pr)))
tape=tuple((j%n,j%3,(7*j+3)%n,(j*j+1)%3) for j in range(96))
t=perf_counter();r=L.score_tape(models,tape,require_polynomial=True,return_probabilities=True)
base_time=perf_counter()-t
assert r['status']=='certified';directs=[];exact=[]
for i,M in enumerate(models):
    p,c=L.direct_tape(M,tape);directs.append(c);assert p==r['probabilities'][i]
    v=F(1,1<<(8*len(r['deployed'][i]['wire'])))
    for x in p:v*=x
    exact.append(v)
assert r['winner']==max(range(len(models)),key=lambda i:(exact[i],-i))
ct['all_use_sparse_candidates']=len(models);ct['all_use_exact_probability_checks']=len(models)*len(tape)
batch=dict(winner=r['winner'],quotient=r['quotient'],core_ops=r['reference_and_score_ops']+sum(x['core_ops'] for x in r['candidate_reports']),
           direct_ops=sum(directs),candidate_reports=r['candidate_reports'],source_model_wires=[len(C.pack(x)) for x in models],
           deployed_model_wires=[len(x['wire']) for x in r['deployed']],score_records=r['exact_score_records'],
           score_integer_bits=r['exact_score_integer_bits'],reference_peak_records=r['reference_peak_records'],seconds=base_time)
# Same complete planning/price/comparison pipeline, force full direct
# candidate replay instead of delta. No differing evidence or code.
r2=L.score_tape(models,tape,require_polynomial=True,return_probabilities=True,candidate_mode='direct')
assert r2['probabilities']==r['probabilities'] and r2['scores']==r['scores'] and r2['winner']==r['winner']
batch.update(direct_same_pipeline_seconds=r2['seconds'],direct_same_pipeline_core=r2['reference_and_score_ops']+sum(x['core_ops'] for x in r2['candidate_reports']),
             direct_same_pipeline_reports=r2['candidate_reports'])
print(json.dumps(dict(batch=batch,controls=dict(ct))),flush=True)
