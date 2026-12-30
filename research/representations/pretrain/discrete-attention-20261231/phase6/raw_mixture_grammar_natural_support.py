"""Offline support-and-cost preflight for whole-field recurrent copy experts.
A reference bound, never an inference predictor; supports censored final records.
"""
import math,itertools
from record_fold import bgtrain,trace_bg,rows
from record_fold_deploy import ladd
def ceiling(doc,o,i,lps):
    # lps is the normalized common causal background's observed log probabilities.
    rr=rows(doc,o,i);end=0;prior=[];seen=set();ub=0.;hits=0;gross_b=0
    for t,(fields,tar,done) in enumerate(rr):
        lp=math.fsum(lps[end:end+len(tar)]);end+=len(tar)
        if t:
            if done:hit=tar[:-1] in seen
            else:hit=any((y+bytes([o])).startswith(tar) for y in seen)
            if hit:
                # The maximum allowed rate is 3/4. The rate=0 option ensures zero elsewhere.
                u=ladd(math.log(.25),math.log(.75)-lp);ub+=max(0.,u);hits+=1;gross_b+=len(tar)
        if done:
            prior.append(len(fields));seen.update(fields)
    return ub,hits,len(rr),gross_b,prior
def report(bg,docs,sep):
    import collections
    pairs=list(itertools.permutations(sep,2));Totals=collections.defaultdict(lambda:[0.,0,0,0,set()]);nb=sum(map(len,docs));nll=0.;oracle=0.
    for d in docs:
        lps=trace_bg(bg,d);nll-=math.fsum(lps);vals=[]
        for o,i in pairs:
            u,h,r,b,a=ceiling(d,o,i,lps);z=Totals[o,i];z[0]+=u;z[1]+=h;z[2]+=r;z[3]+=b;z[4].update(a);vals.append(u)
        oracle+=max(vals,default=0.)
    scores=[]
    for (o,i),(u,h,r,b,ar) in Totals.items():
        eligible=sorted(a for a in ar if 2<=a<=255); armax=max(eligible,default=0)
        # Number of fixed schemas that unstructured native compilation would visit, not time.
        n=sum(4*math.perm(a,k+1)*armax*(armax+1)*k for a in eligible for k in range(1,a))
        scores.append(dict(o=o,i=i,pair_ub_nats=u,hits=h,records=r,eligible_target_bytes=b,actual_max_arity=max(ar,default=0),schema_count=str(n)))
    return dict(documents=len(docs),bytes=nb,pairs=len(pairs),baseline_bpb=nll/nb/math.log(2),mixture_ub_nats=oracle,optimistic_bpb_floor=max(0,nll-oracle)/nb/math.log(2),scores=scores)
def paragraphs(x):return [p+b'\n\n' for p in x.split(b'\n\n')[:-1]]
