"""Train-only proper causal graph residual; graph extractor and background are frozen.
Every proposed raw next segment is scored, never answer-label driven. Model families:
state-free connected pairs, label presence, one learned Z2 permutation action (path parity).
Not noncommutative / order-sensitive composition. No test data.
"""
import base64,collections,json,math,time,sys
from collections import Counter,defaultdict,deque
import numpy as np
from lexical_edges import closed,edges,var
from record_fold import bgtrain,trace_bg
from natural_graph_preflight import compatible
def adj(es):
    g=defaultdict(list)
    for _,u,r,v in es:g[u].append((v,r));g[v].append((u,r))
    return g
def component(g,s):
    C={s};q=[s]
    for u in q:
        for v,_ in g[u]:
            if v not in C:C.add(v);q.append(v)
    return C
def parity(g,s,t,r,C):
    # First-hit law on t: if all possible walks share parity, return exactly.
    # Remove absorbing target before assigning potentials; terminal edges are then checked.
    a={s:0};q=[s];outs=set();bad=False
    for u in q:
        for v,k in g[u]:
            ch=a[u]^(k==r)
            if v==t:outs.add(ch);continue
            if v not in a:a[v]=ch;q.append(v)
            elif a[v]!=ch:bad=True
    if not bad and len(outs)==1:return float(next(iter(outs))),True
    ix={u:i for i,u in enumerate(q)};A=np.eye(len(q));z=np.zeros(len(q))
    for u,i in ix.items():
        w=1/len(g[u])
        for v,k in g[u]:
            b=w*(-1 if k==r else 1)
            if v==t:z[i]+=b
            else:A[i,ix[v]]-=b
    f=np.linalg.solve(A,z)[ix[s]];p=.5*(1-f)
    if not -1e-10<=p<=1+1e-10:raise ArithmeticError(p)
    return min(1.,max(0.,float(p))),False
def contexts(ds,m):
    bg=bgtrain(ds);Y=[];P=[];free=[];features=defaultdict(dict);present=defaultdict(dict);calls=flat=0
    for d in ds:
        spans=list(closed(d,m['mask']));es=list(edges(m,d));ls=trace_bg(bg,d)
        j=0;prev=[]
        for k in range(1,len(spans)):
            start=spans[k][0]
            if start>=len(d):continue
            u,v=spans[k-1][1],spans[k][1]
            while j<len(es) and es[j][0]<spans[k-1][0]:prev.append(es[j]);j+=1
            g=adj(prev)
            left=[x for x in g if compatible(u,x,'substring')];right=[x for x in g if compatible(v,x,'substring')]
            allpairs=[(x,y) for x in left for y in right if x!=y]
            if not allpairs:continue
            Ccache={};pairs=[]
            for x,y in allpairs:
                if x not in Ccache:Ccache[x]=component(g,x)
                C=Ccache[x]
                if y in C:pairs.append((x,y,C))
            if not pairs:continue
            end=next((a+1 for a in range(start,len(d)) if d[a] in m['mask']),None)
            if end is None:raise ValueError("unfinished final segment unsupported in this scorer; use proper prefix marginal")
            z=len(Y);Y.append(d[start:end]);P.append(math.fsum(ls[start:end]));den=len(allpairs)
            free.append(len(pairs)/den)
            for s,t,C in pairs:
                ty={r for u in C for _,r in g[u]}
                for r in ty:
                    present[r][z]=present[r].get(z,0)+1/den
                    w,ok=parity(g,s,t,r,C);calls+=1;flat+=ok
                    if w:features[r][z]=features[r].get(z,0)+w/den
    return Y,P,free,features,present,calls,flat
def fit(Y,P,weights,name):
    ans=dict(net=0.,raw_gain=0.,active=False,name=name); best_active=None; raw_best=None
    for r,w in weights.items():
        for j in (1,2,3):
            gg=j/4
            base=math.fsum(math.log1p(-gg*x) for x in w.values())
            gain=defaultdict(float)
            for i,x in w.items():
                loga=math.log(gg*x)-math.log1p(-gg*x)-P[i]
                gain[Y[i]]+=max(loga,0)+math.log1p(math.exp(-abs(loga)))
            for a,x in gain.items():
                # actual model-module wire, option type + type ID (if present), gate, emitted raw length+bytes.
                wire=bytes([1 if name=='statefree' else 2 if name=='presence' else 3])+ (b'' if r is None else var(r))+bytes([j])+var(len(a))+a
                raw=base+x;net=raw-len(wire)*8*math.log(2)
                item=dict(raw_gain=raw,net=net,active=True,name=name,label=r,tick=j,emitted_bytes=len(a),module_bytes=len(wire),nonzero=len(w))
                if best_active is None or net>best_active['net']:best_active=item
                if raw_best is None or raw>raw_best['raw_gain']:raw_best=item
                if net>ans['net']:ans=dict(item,emitted_hex=a.hex(),wire_hex=wire.hex())
    return dict(ans,best_active=best_active,raw_best=raw_best)
def main(docsfile,graphfile):
    t=time.perf_counter();ds=[base64.b64decode(s) for s in json.load(open(docsfile))['docs_base64']];m=json.load(open(graphfile))
    Y,P,free,features,present,calls,flat=contexts(ds,m);prep=time.perf_counter()-t
    f={None:{i:x for i,x in enumerate(free)}}
    out=[fit(Y,P,f,'statefree'),fit(Y,P,present,'presence'),fit(Y,P,features,'parity')]
    print(json.dumps(dict(docs=len(ds),raw_bytes=sum(map(len,ds)),active_contexts=len(Y),different_label_features=len(features),path_solves=calls,deterministic_shortcuts=flat,feature_prep_s=prep,models=out,elapsed_s=time.perf_counter()-t),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
