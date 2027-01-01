"""Exact input-description marginal acquisition using actual anchor incidence.
Works for arbitrary token delimiters and variable-arity templates. No answer.
One-byte template reference envelope proven from actual CP cap; generic
full scoring fallback outside it. No semantic exclusion from input code.
"""
from collections import Counter,defaultdict
from time import perf_counter
from pathlib import Path
import json,sys,base64,resource
from raw_typed_grammar import Grammar,Tok,template_offers,delimiter_profiles
from causal_native_package import u,blob
from predictive_state_operations import Work,Refused

def indexed(fields,tok,profile,W,records,cap):
    M=Grammar(tok,profile['source'],profile['query']);C=Counter();framing=0
    for s,q in fields:
        for x,b in ((s,False),(q,True)):
            A=tuple(M.blocks(x,b));C.update(w for w,d in A);framing+=len(u(len(A)))+sum(len(u(d))for w,d in A);W.charge(len(x)+len(A),len(C),'actual blocks inventory')
    if cap>=128:raise Refused('one-byte template-reference envelope; generic full scoring available')
    T,report=template_offers(C.elements(),tok,W,records);T=tuple(t for t in T if len(Grammar(tok,M.source_delims,M.query_delims,(t,)).wire())<=cap)
    A=tuple(C);N=[C[w]for w in A];old=[1+len(blob(w))for w in A];base=len(M.wire())+framing+sum(a*n for a,n in zip(old,N));now=base
    P=defaultdict(list);S=defaultdict(list);prefix={t.anchors[0]for t in T if t.anchors[0]};suffix={t.anchors[-1]for t in T if t.anchors[-1]};pl={len(a)for a in prefix};sl={len(a)for a in suffix};used=len(A)
    for i,w in enumerate(A):
        for k in pl:
            if k<=len(w)and w[:k]in prefix:P[w[:k]].append(i);used+=1
        for k in sl:
            if k<=len(w)and w[-k:]in suffix:S[w[-k:]].append(i);used+=1
        W.charge(len(pl)+len(sl),used,'actual anchored block index')
    U=range(len(A));Q=[];offered=0;complete=True
    try:
        for t in T:
            p=P[t.anchors[0]]if t.anchors[0]else U;s=S[t.anchors[-1]]if t.anchors[-1]else U
            J=p if len(p)<=len(s)else s;D=[];fee=len(blob(t.wire()))
            for i in J:
                v=t.match(A[i]);W.charge(1+len(A[i]),used+len(D),'actual exact anchor match')
                if v is None:continue
                z=1+sum(len(blob(w))for w in v)
                if z<old[i]:D.append((i,z))
            offered+=1
            if D:
                used+=len(D)+1;W.charge(1,used,'actual reusable positive input debit');Q.append((t,fee,tuple(D)))
    except Refused:complete=False
    path=[(M,now)];accepted=0
    # Input-only negative marginal can never improve after other templates
    # decrease the same block minima. This is not answer exclusion.
    while Q:
        try:
            best=None;nextQ=[]
            for t,fee,D in Q:
                W.charge(len(D)+1,used,'actual input grammar marginal')
                g=sum(N[i]*max(0,old[i]-z)for i,z in D)-fee
                if g<=0:continue
                m=Grammar(tok,M.source_delims,M.query_delims,M.templates+(t,))
                if len(m.wire())>cap:continue
                nextQ.append((t,fee,D))
                g+=fee-(len(m.wire())-len(M.wire()))
                if g>0 and (best is None or (g,t.wire())>(best[0],best[1].wire())):best=(g,t,D,m)
            if best is None:break
            g,t,D,M=best;now-=g;accepted+=1;path.append((M,now));Q=[x for x in nextQ if x[0]!=t]
            for i,z in D:old[i]=min(old[i],z)
        except Refused:complete=False;break
    # Actual complete code score of retained winner (not semantic eval):
    actual=len(M.wire())+framing+sum(N[i]*(len(u(j))+sum(len(blob(v))for v in V))for i,w in enumerate(A)for j,V in (M.parse(w),));assert actual==now
    return path,dict(report,offered=offered,candidate_count=len(T),complete=complete,accepted=accepted,base=base,final=actual)

if __name__=='__main__':
    I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])));cap=int(sys.argv[2]);records=int(sys.argv[3]);sec=float(sys.argv[4]);t=perf_counter();W=Work(sys.maxsize,records,sec);T=Tok();P,report=delimiter_profiles(I,T,W,records);out=[];idx=0
    for j,r in enumerate(P):
        if perf_counter()-t>=sec:break
        try:
            A,q=indexed(I,T,r,W,records,cap);path=[]
            for G,b in A:
                p=idx;idx+=1;Path(f'phase160_grammar_{p}.private.bin').write_bytes(G.wire());path.append(dict(index=p,bytes=len(G.wire()),input_bytes=b,templates=len(G.templates),arity=max(len(z.namespaces)for z in G.templates)))
            out.append(dict(rank=j,path=path,report=q,elapsed=perf_counter()-t))
        except Refused as e:out.append(dict(rank=j,deferred=str(e)));break
        if j>=int(sys.argv[5]):break
    R=dict(scope='TRAIN inputs only, actual paid input grammar proposal not answer selection',profiles=len(P),profile_complete=report,results=out,seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase160_indexed_raw_grammar.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
