#!/usr/bin/env python3
"""Frozen RT1 external evaluation. Only audited byte decoder sees raw prefixes.
No label, source AST, path or target length passed to model.
"""
import os,sys,math,json,time,hashlib,collections,resource
from functools import lru_cache
from sympy_trace_eval import rawdocs,Support,mapped_cases,digest
import raw_rewrite_deploy as R
DATA=sys.argv[1];WORK=sys.argv[2]
TRAIN=rawdocs(DATA+'/sympy_docstrings_train.json');TEST=rawdocs(DATA+'/sympy_docstrings_diag.json')
assert digest(TRAIN)=='ebc2e21a3d9f2abe08ea22b908facd7e386de6d905ec59073f31564a5dacfa5a'
assert digest(TEST)=='a5b301cca5d54351238500e79d55b23bc27a6952836f6664ae0e8a8394701b5a'
EXPECTED={'joint':'ebb6ae01746c96053224255f8853182f5995fc18252c6c3eccddee7536afafcf','open':'f3363f2591875ffd187a4d8077f2dd72129aac777b41e56945eac716be0a2aa6','literal':'4991fe9162b1ee279e26aca9fd2a79e78cd0172d91bfe308df7fa76a09760999'}
t=time.perf_counter();P={};meta={}
for k,sha in EXPECTED.items():
    blob=open(WORK+'/raw_rewrite_'+k+'.bin','rb').read();assert hashlib.sha256(blob).hexdigest()==sha
    P[k]=R.unpack(blob);meta[k]=dict(sha256=sha,wire_bytes=len(blob),rules=len(P[k]))
P['base']=[]
S=Support(TRAIN);support_sec=time.perf_counter()-t
t0=time.perf_counter();B=R.train_bg(TRAIN,4);bgsec=time.perf_counter()-t0
print('READY support',support_sec,'WB4 rows',len(B),'secs',bgsec,file=sys.stderr,flush=True)
@lru_cache(maxsize=None)
def bgmode(order,h):
    return max(range(256),key=lambda y:(R.bgp(B,h,y,order),-y))
def base_lps(d,order):
    h=[256]*order;out=[]
    for x in d:
        out.append(math.log(R.bgp(B,h,x,order)));h=(h+[x])[-order:]
    return out
def direct_segment(d,base,rules):
    # Independent full observed-line mixture replay. This is exactly the law
    # in Decoder; no learned target used before preceding observed LF.
    lp=list(base);prev=None;at=0
    lines=d.split(b'\n')
    for i,r in enumerate(lines):
        y=r+(b'\n' if i<len(lines)-1 else b'')
        if not y:break
        if prev is not None:
            g,target=R.proposal(rules,prev)
            if target is not None:
                a=math.log1p(-g/4);b=math.log(g/4);old=0.;s=0.
                for j,x in enumerate(y):
                    s+=base[at+j]
                    if j>=len(target) or x!=target[j]:b=-math.inf
                    new=R.lad(a+s,b)
                    lp[at+j]=new-old;old=new
        if i<len(lines)-1:prev=r
        at+=len(y)
    assert at==len(d)
    return lp
def generate(prefix,order,rules,cap):
    m=R.Decoder(B,rules,order)
    for x in prefix:m.observe(x)
    out=bytearray()
    for _ in range(cap):
        a=bgmode(order,tuple(m.hist))
        b=m.target[m.pos] if m.target is not None else a
        x=min(a,b) if m.logp(a)==m.logp(b) else a if m.logp(a)>m.logp(b) else b
        out.append(x);m.observe(x)
        if x==10:break
    return bytes(out)
A={(order,k):dict(loglik=0.,docs=collections.Counter(),cases=collections.defaultdict(collections.Counter),case_docs=collections.defaultdict(set)) for order in (2,4) for k in P}
N=0;maxreferr=0.;t_eval=time.perf_counter();generated=0;casecounts=collections.Counter()
for i,d in enumerate(TEST):
    N+=len(d);lp0={order:base_lps(d,order) for order in (2,4)}
    cases=[]
    for r in mapped_cases(d):
        strata=S.strata(r)
        for z in strata:casecounts[z]+=1
        cases.append((r,strata))
    for order in (2,4):
        base=lp0[order];base_sum=math.fsum(base)
        for k,rules in P.items():
            lp=direct_segment(d,base,rules) if rules else base
            if i==0:
                ref=R.Decoder(B,rules,order);q=[ref.observe(x) for x in d]
                err=max((abs(a-b) for a,b in zip(q,lp)),default=0);assert err<1e-8;maxreferr=max(maxreferr,err)
            a=A[order,k];doc=math.fsum(lp);a['loglik']+=doc
            diff=doc-base_sum
            a['docs']['better' if diff>1e-9 else 'worse' if diff< -1e-9 else 'tied']+=1
            for r,zz in cases:
                start=len(r['pre']);end=start+len(r['target']);val=math.fsum(lp[start:end])
                pred=None
                if 'novel_single_LF' in zz:
                    pred=generate(r['pre'],order,rules,S.linecap);generated+=1
                last=r['pre'].rsplit(b'\n',2)[-2] if r['pre'].endswith(b'\n') and b'\n' in r['pre'] else None
                g,target=R.proposal(rules,last) if last is not None else (0,None)
                for z in zz:
                    c=a['cases'][z];c['n']+=1;c['answer_bytes']+=len(r['target']);c['answer_nats']-=val;c['sum_true_string_probability']+=math.exp(val);a['case_docs'][z].add(i)
                    c['proposal_present']+=target is not None
                    c['proposal_exact_target']+=target==r['target']
                    if pred is not None:c['generated']+=1;c['complete_exact']+=pred==r['target'];c['LF_stopped']+=pred.endswith(b'\n')
    if i%200==199:print('evaluated docs',i+1,'of',len(TEST),'elapsed',time.perf_counter()-t_eval,file=sys.stderr,flush=True)
out={}
for (order,k),a in A.items():
    out[f'WB{order}/{k}']=dict(bpb=-a['loglik']/(N*math.log(2)),gain_vs_same_base_nats=a['loglik']-A[order,'base']['loglik'],paired_docs=dict(a['docs']),strata={z:{**c,'docs':len(a['case_docs'][z]),'answer_bpb':c['answer_nats']/(c['answer_bytes']*math.log(2)),'mean_true_string_prob':c['sum_true_string_probability']/c['n']} for z,c in sorted(a['cases'].items())})
print(json.dumps(dict(train_docs=len(TRAIN),train_bytes=sum(map(len,TRAIN)),eval_docs=len(TEST),eval_bytes=N,train_digest=digest(TRAIN),eval_digest=digest(TEST),frozen_CP=meta,trained_WB4_rows=len(B),trained_WB2_rows=sum(len(h)<=2 for h in B),support_sec=support_sec,background_fit_sec=bgsec,evaluation_sec=time.perf_counter()-t_eval,total_sec=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,greedy_global_train_line_cap=S.linecap,strict_mapping_casecounts=dict(casecounts),greedy_scope='novel_single_LF, also subset strict_noncopy_composition',generated_calls=generated,independent_direct_vs_decoder_max_first_doc_log_error=maxreferr,official_sealed_opened=False,results=out),indent=2))
