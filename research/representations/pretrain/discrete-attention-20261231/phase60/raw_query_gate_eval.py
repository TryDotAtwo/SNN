"""Frozen QCG1 vs QCC1 input-only transfer evaluator.
No learner imported, no answer labels, no filtering by target outcome.
Caller supplies one prospectively generated source/query panel and SHA.
"""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import base64,json,sys,resource
import raw_query_gate as G
from raw_query_copy import gain,score
from big_factor_log_intervals import bounded

QCC_SHA='3874c549e0a477465693663716ea82b2f036fbb0727fcb5206cf27564ee2f1b5'
QCG_SHA='b37ba052330058ed97be47f927eba473d4021ed8773589b8be71311ad5b800cd'
QCT_SHA='563e0006ba2e150c742848f4ae1f1cc89e411bd82f953854a2cbd02fd6c4de90'
RAW_CAP=435294
N=1000
PIN='066f73fc70bfaa92ed2476fd3c41b4951ad6e63a'
DOMAIN='RAW_QUERY_GATE_VALIDATION'
ORDER='trial_round_robin_hop5_then6'
SEEDS={str(h):int.from_bytes(sha256(f'{PIN}:{DOMAIN}:hop:{h}'.encode()).digest()[:4],'big') for h in (5,6)}

def check_manifest(M):
    if M['generator_pin']!=PIN or M['seed_domain']!=DOMAIN or M['seeds']!=SEEDS or M['order']!=ORDER or M['full_frames']!=N:raise ValueError('prospective independent generator manifest')
    n=M['accepted_frames'];raw=M['raw_source_plus_query_bytes'];nxt=M.get('next_frame_raw_bytes',0)
    if type(n)is not int or not 0<n<=N or type(raw)is not int or not 0<=raw<=RAW_CAP:raise ValueError('panel admission')
    if n<N and (type(nxt)is not int or nxt<=0 or raw+nxt<=RAW_CAP):raise ValueError('maximal full-frame prefix certificate')
    return n,raw

def read_wires(qcc,qcg):
    qcc=bytes(qcc);qcg=bytes(qcg)
    if (len(qcc),sha256(qcc).hexdigest())!=(1116,QCC_SHA) or (len(qcg),sha256(qcg).hexdigest())!=(1142,QCG_SHA):raise ValueError('frozen exact CP identity')
    M=G.Model.read(qcc);C=G.Model.read(qcg)
    if M.base!=C.base or sha256(M.base).hexdigest()!=QCT_SHA or len(M.base)!=1107 or M.K!=C.K or M.K!=19:raise ValueError('frozen common base/K')
    if len(set(M.rows))!=1 or M.rows[0][1]<=0 or len(set(C.rows))!=3:raise ValueError('frozen operation type')
    # Same frozen base/index, old/new models; no query-dependent
    # model/prefix cap or target choice.
    I=M.I;C=G.Model(I,C.K,C.rows)
    return I,M,C

def rowlaw(F0):
    return tuple(map(str,bounded(score(F0).items(),F(1,4))[:2]))

def evaluate(path,expected_sha,qcc,qcg,manifest):
    t=perf_counter()
    # Both model CPs verified before any panel body open.
    I,M,C=read_wires(qcc,qcg);n,raw0=check_manifest(manifest)
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=expected_sha:raise ValueError('prospectively generated input-only panel hash')
    D=[];ids=set();raw_bytes=0;query_bytes=0
    for l in raw.splitlines():
        r=json.loads(l)
        if set(r)!= {'id','source','query'} or r['id'] in ids:raise ValueError('exact unique input-only frame ABI')
        ids.add(r['id']);x=base64.b64decode(r['source'],validate=True);q=base64.b64decode(r['query'],validate=True)
        raw_bytes+=len(x)+len(q);query_bytes+=len(q);D.append((x,q))
    # Root generated the predeclared round-robin full-frame prefix
    # under byte cap. No target/prediction-dependent omission.
    if len(D)!=n or raw_bytes!=raw0 or raw_bytes>RAW_CAP:raise ValueError('fixed prospective panel not admitted')
    prep=perf_counter()-t;P=[];Q=[];B=[];worse=tie=better=0
    for x,q in D:
        f=G.GateFrame(I,x,q);a=f.exact(M);b=f.exact(C);P.append(a);Q.append(b);B.append(f.base)
        s=b[0]*a[1]-a[0]*b[1]
        if s>0:better+=1
        elif s<0:worse+=1
        else:tie+=1
    scored=perf_counter()-t-prep;fee=len(qcg)-len(qcc)
    p=gain(P,Q,fee);r=(p[0]+8*fee,p[1]+8*fee)
    hops=[]
    for i,h in enumerate((5,6)):
        pp=P[i::2];qq=Q[i::2]
        if pp:a,b=gain(pp,qq,0);g=tuple(map(str,(a,b)))
        else:g=None
        hops.append(dict(hop=h,rows=len(pp),raw_gain_bits=g))
    return dict(scope='one-shot source-conditioned raw complete-query likelihood incl STOP, no answers and no selection',input_SHA=expected_sha,
        input_JSONL_bytes=len(raw),raw_source_plus_query_bytes=raw_bytes,raw_cap=RAW_CAP,query_bytes=query_bytes,rows=len(D),
        model_base_SHA=QCT_SHA,incumbent_SHA=QCC_SHA,candidate_SHA=QCG_SHA,QCT_bytes=1107,QCC_bytes=len(qcc),QCG_bytes=len(qcg),K=19,
        QCT_NLL_bits=rowlaw(B),QCC_NLL_bits=rowlaw(P),QCG_NLL_bits=rowlaw(Q),raw_gain_bits=tuple(map(str,r)),paid_gain_bits=tuple(map(str,p)),
        paid_fee_bits=8*fee,strictly_positive=p[0]>0,strictly_nonpositive=p[1]<=0,unresolved_sign=p[0]<=0<p[1],better_rows=better,equal_rows=tie,worse_rows=worse,
        generator_pin=PIN,seed_domain=DOMAIN,seeds=SEEDS,order=ORDER,full_frames=N,next_frame_raw_bytes=manifest.get('next_frame_raw_bytes',0),hops=hops,prep_seconds=prep,score_seconds=scored,total_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

if __name__=='__main__':
    # Files: authorized input-only JSONL, pinned input SHA, actual
    # frozen QCC binary, frozen QCG binary, generator manifest JSON.
    path,sha,a,b,manifest=sys.argv[1:]
    print(json.dumps(evaluate(path,sha,Path(a).read_bytes(),Path(b).read_bytes(),json.loads(Path(manifest).read_text())),sort_keys=True))
