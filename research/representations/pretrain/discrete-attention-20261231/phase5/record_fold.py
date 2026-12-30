"""Raw-record fold learner. All candidate schemas derived from actual train record arities and the
previous independently learned reversible separator dictionary (two ordered-role assignments).
No question tokens, answer masks, special entity IDs, target size or evaluator used in fit.
Finite grid D=4 inherited from earlier protocol. Background causal WB order 2.
The exact factorization is in the associated proof; selection uses double precision logs.
"""
import base64,collections,itertools,json,math,time,struct,sys,os
from collections import Counter,defaultdict
def bgtrain(ds):
    counts=defaultdict(Counter)
    for d in ds:
        h=[256,256]
        for b in d:
            for k in range(3):counts[tuple(h[-k:]) if k else ()][b]+=1
            h=(h+[b])[-2:]
    return {k:(sum(v.values()),len(v),v) for k,v in counts.items()}
def bgp(bg,h,b):
    n,k,c=bg[()];v=(c[b]+.5)/(n+128)
    for i in (1,2):
        if x:=bg.get(tuple(h[-i:])):
            n,k,c=x;v=(c[b]+k*v)/(n+k)
    return v
def trace_bg(bg,d):
    h=[256,256]; out=[]
    for b in d:
        out.append(math.log(bgp(bg,h,b)));h=(h+[b])[-2:]
    return out
def rows(d,o,i):
    ob=bytes([o]);ib=bytes([i]);rr=d.split(ob);ans=[]
    for t,r in enumerate(rr):
        if t==len(rr)-1 and not r:break
        complete=t<len(rr)-1
        ans.append((tuple(x for x in r.split(ib) if x),r+(ob if complete else b''),complete))
    return ans
def folds(m,k):
    # [left, len-right) interval; arbitrary read depth from actual length, not fixed number of hops.
    return [(a,b,rev,acc) for a in range(m) for b in range(m-a) for rev in (0,1) for acc in range(k)]
def read(mem,r,fold,k,max_depth=None):
    a,b,rev,acc=fold
    if len(r)<=a+b:return None,0
    seq=r[a:len(r)-b if b else len(r)]
    if rev:seq=seq[::-1]
    if k==1:
        # Repeated unary relation applied once per consumed argument is not well-defined; use one read.
        if len(seq)!=1 or (max_depth is not None and max_depth<1):return None,0
        return mem.get((seq[0],)),1
    if (len(seq)-1)%(k-1):return None,0
    if max_depth is not None and (len(seq)-1)//(k-1)>max_depth:return None,0
    x=seq[0]
    for j in range(1,len(seq),k-1):
        args=seq[j:j+k-1];key=args[:acc]+(x,)+args[acc:]
        x=mem.get(key)
        if x is None:return None,0
    return x,(len(seq)-1)//(k-1)
def encode(spec,gates):
    o,i,a,ki,v,fold=spec;left,right,rev,acc=fold
    # Explicit byte ABI, includes source separator roles, all index fields, and two rates.
    return bytes([1,o,i,a,len(ki),*ki,v,left,right,rev,acc,*gates])
def evaluate_candidate(rd,spec,max_depth=None):
    o,i,a,ki,v,fold=spec;k=len(ki);ob=bytes([o]); hit=[[],[]]; miss=[0,0];depth=Counter()
    for rr,lp in rd:
        mem={}
        for idx in range(len(rr)-1):
            r,raw,complete=rr[idx]
            if not complete:break
            if len(r)==a:mem[tuple(r[j] for j in ki)]=r[v]
            pred,dep=read(mem,r,fold,k,max_depth);g=int(len(r)==a)
            if pred is None or (max_depth is not None and dep>max_depth):continue
            nxt=rr[idx+1]
            out=pred+ob
            match=out==nxt[1] if nxt[2] else out.startswith(nxt[1])
            if match:hit[g].append(lp[idx+1]);depth[dep]+=1
            else:miss[g]+=1
    # All unaffected rows have exactly baseline probability. Finite grid independent factors.
    chosen=[];gain=0
    for h,n in zip(hit,miss):
        sc=[0.0]+[math.fsum((max(math.log1p(-j/4),math.log(j/4)-x)+math.log1p(math.exp(-abs(math.log1p(-j/4)-(math.log(j/4)-x))))) for x in h)+n*math.log1p(-j/4) for j in range(1,4)]
        j=max(range(4),key=lambda j:sc[j]);chosen.append(j);gain+=sc[j]
    buf=encode(spec,chosen);net=gain-len(buf)*8*math.log(2) if any(chosen) else 0
    return net,gain,chosen,buf,depth,sum(map(len,hit)),sum(miss)
def fit(ds,seps,max_depth=None):
    t=time.perf_counter();bg=bgtrain(ds);logs=[trace_bg(bg,d) for d in ds];raw=-math.fsum(map(math.fsum,logs)); best=(0.0,0.0,[0,0],b"",Counter(),0,0,None); n=0; summaries=[]
    for o,i in itertools.permutations(seps,2):
        rd=[]
        for d,ls in zip(ds,logs):
            rr=rows(d,o,i);start=0;lp=[]
            for r,s,c in rr:
                lp.append(math.fsum(ls[start:start+len(s)]));start+=len(s)
            assert start==len(d)
            rd.append((rr,lp))
        arities=sorted({len(r) for rr,_ in rd for r,s,c in rr if c and 2<=len(r)<=255})
        m=max(arities,default=0)
        st=time.perf_counter();localn=0;localbest=None
        for a in arities:
            for k in range(1,a):
                for ix in itertools.permutations(range(a),k+1):
                    ki,v=ix[:-1],ix[-1]
                    for fold in folds(m,k):
                        spec=(o,i,a,ki,v,fold);rest=evaluate_candidate(rd,spec,max_depth);n+=1;localn+=1
                        if localbest is None or rest[0]>localbest[0]:localbest=rest+(spec,)
                        if rest[0]>best[0]:best=rest+(spec,)
        summaries.append(dict(outer=o,inner=i,arities=arities,examined=localn,best_net=localbest[0] if localbest else None,seconds=time.perf_counter()-st));print(summaries[-1],file=sys.stderr,flush=True)
    net,gain,gates,buf,depth,hit,miss,spec=best
    return dict(spec=spec,gates=gates,wire_hex=buf.hex(),wire_bytes=len(buf),net_nats=net,gain_nats=gain,bg_bpb=raw/(sum(map(len,ds))*math.log(2)),fit_bpb=(raw-gain)/(sum(map(len,ds))*math.log(2)),match_depth=dict(depth),hits=hit,misses=miss,train_docs=len(ds),train_bytes=sum(map(len,ds)),candidates=n,role_summaries=summaries,seconds=time.perf_counter()-t)
if __name__=="__main__":
    ds=[base64.b64decode(x) for x in json.load(open(sys.argv[1]))["docs_base64"]]
    print(json.dumps(fit(ds,tuple(map(int,sys.argv[2:]))),indent=2))

