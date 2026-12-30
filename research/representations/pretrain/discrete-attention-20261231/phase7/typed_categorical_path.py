"""Full raw next-segment fit on frozen typed writer; exact shared active mask.
No answer location or relation label provided. D4 categorical heads, float likelihood DP.
"""
import base64,json,math,time,sys,collections
from collections import defaultdict,Counter
import numpy as np
from lexical_edges import closed,var
from typed_writer import events,getsh
from record_fold import bgtrain,trace_bg
from natural_graph_preflight import union_components
from natural_path_train import parity,component
D=4
def collect(ds,aff,m):
    Y=[];P=[];graphs=[];bg=bgtrain(ds);sh=getsh(m['shape']);mask=aff['mask']
    for doc in ds:
        sp=list(closed(doc,mask));es=list(events(sh,doc,mask));L=trace_bg(bg,doc);j=0;old=[]
        for k in range(1,len(sp)):
            start=sp[k][0];s,t=sp[k-1][1],sp[k][1]
            while j<len(es) and es[j][0]<sp[k-1][0]:old.append(es[j]);j+=1
            C=union_components(old)
            if start>=len(doc) or s==t or s not in C or C.get(s)!=C.get(t):continue
            end=next((a+1 for a in range(start,len(doc)) if doc[a] in mask),None)
            if end is None:raise ValueError('unfinished next raw segment not in this completed-event fit')
            # Observe once per physical mention closure/endpoint pair; no duplicate vote per cue count.
            groups=defaultdict(set)
            for off,u,c,v in old:groups[off,u,v].add(c)
            g=defaultdict(list)
            for (_,u,v),cues in groups.items():g[u].append((v,frozenset(cues)));g[v].append((u,frozenset(cues)))
            comp=component(g,s);cues=set(c for u in comp for _,r in g[u] for c in r)
            Y.append(doc[start:end]);P.append(math.exp(math.fsum(L[start:end])));graphs.append((s,t,g,comp,cues))
    return Y,np.asarray(P),graphs
def row_bytes(m,alloc):
    return bytes([m,len(alloc)])+b''.join(var(len(y))+y+bytes([n]) for y,n in sorted(alloc.items()) if n)
def one(Y,P,ix):
    # Complete state-independent groups with positive BG reserve and fixed D tickets. Exact finite code cost.
    if not len(ix):return -16*math.log(2),0.,row_bytes(D,{})
    ys=sorted({Y[i] for i in ix});group={y:np.array([i for i in ix if Y[i]==y]) for y in ys};best=None
    for m in range(1,D+1):
        cap=D-m; base=float(np.log(m*P[ix]/D).sum());tab={0:(base,base,{})}
        for y in ys:
            vals=[float(np.log1p(n/(m*P[group[y]])).sum()) for n in range(cap+1)];nxt={}
            for used,(net,raw,A) in tab.items():
                for n in range(cap-used+1):
                    cost=0 if n==0 else (len(var(len(y)))+len(y)+1)*8*math.log(2)
                    z=(net+vals[n]-cost,raw+vals[n],dict(A,**{}) if not n else {**A,y:n});key=used+n
                    if key not in nxt or z[0]>nxt[key][0]:nxt[key]=z
            tab=nxt
        net,raw,A=tab[cap];wire=row_bytes(m,A);net-=2*8*math.log(2)
        if best is None or net>best[0]:best=(net,raw,wire)
    return best
def soft_two(Y,P,w):
    # Global finite row-capacity DP; both state heads interact through actual likelihood.
    ys=sorted(set(Y));group={y:np.array([i for i,x in enumerate(Y) if x==y]) for y in ys};best=None
    for m0 in range(1,D+1):
      for m1 in range(1,D+1):
        cap0,cap1=D-m0,D-m1
        delta=((1-w)*m0+w*m1)*P/D
        base=float(np.log(delta).sum());tab={(0,0):(base,base,{}, {})}
        for y in ys:
            ix=group[y];T={}
            for a in range(cap0+1):
              for b in range(cap1+1):
                gain=float(np.log1p(((1-w[ix])*a+w[ix]*b)/(D*delta[ix])).sum())
                nbytes=(int(a>0)+int(b>0))*(len(var(len(y)))+len(y)+1)
                T[a,b]=(gain,gain-nbytes*8*math.log(2))
            nxt={}
            for (u,v),(net,raw,A,B) in tab.items():
             for a in range(cap0-u+1):
              for b in range(cap1-v+1):
                gain,gn=T[a,b];key=u+a,v+b
                z=net+gn
                if key not in nxt or z>nxt[key][0]:nxt[key]=(z,raw+gain,({**A,y:a} if a else A),({**B,y:b} if b else B))
            tab=nxt
        net,raw,A,B=tab[cap0,cap1];wire=row_bytes(m0,A)+row_bytes(m1,B);net-=4*8*math.log(2)
        if best is None or net>best[0]:best=(net,raw,wire)
    return best
def empirical(Y,P):
    # Strong state-free unconstrained literal distribution trained from all observed complete raw labels.
    Yc=Counter(Y);n=len(Y);q=np.array([Yc[y]/n for y in Y]);lp=np.log(P);z=q/P-1
    j=max(range(256),key=lambda k:float(np.log1p(k/256*z).sum()))
    gain=float(np.log1p(j/256*z).sum());wire=bytes([5,j])+var(len(Yc))+b''.join(var(len(y))+y+var(k) for y,k in sorted(Yc.items()))
    return dict(raw_gain=gain,net=gain-len(wire)*8*math.log(2),module_bytes=len(wire),rate=j)
def main(docs,aff,typed):
 t0=time.perf_counter();ds=[base64.b64decode(x) for x in json.load(open(docs))['docs_base64']]
 Y,P,gr=collect(ds,json.load(open(aff)),json.load(open(typed)));n=len(Y);base=float(np.log(P).sum());cues=sorted(set(c for s,t,g,C,cs in gr for c in cs))
 ix=np.arange(n);free=one(Y,P,ix);res={'statefree_D4':dict(raw_gain=free[1]-base,net=free[0]-base-8*math.log(2),module_bytes=1+len(free[2])), 'statefree_empirical':empirical(Y,P)}
 bestB=None;bestP=None;calls=flat=0;signatures=set();prep=time.perf_counter()-t0
 cache={}
 def lookup(mask):
    key=bytes(mask)
    if key not in cache:cache[key]=one(Y,P,np.where(mask)[0])
    return cache[key]
 for cue in cues:
    # presence in entire connected component, same active mask and emitter field cost.
    w=np.array([cue in cs for s,t,g,C,cs in gr]);a=lookup(~w);b=lookup(w);code=1+len(var(len(cue)))+len(cue)
    z=dict(raw_gain=a[1]+b[1]-base,net=a[0]+b[0]-base-code*8*math.log(2),cue_bytes=len(cue),module_bytes=code+len(a[2])+len(b[2]))
    if bestB is None or z['net']>bestB['net']:bestB=z
    # A reversible involution per physical bridge carrying this cue, not per token occurrence.
    W=np.zeros(n)
    for i,(s,t,g,C,cs) in enumerate(gr):
      if cue not in cs:continue
      gg={u:[(v,cue in r) for v,r in E] for u,E in g.items()}
      W[i],ok=parity(gg,s,t,True,C);calls+=1;flat+=ok
    # Identical causal posterior vectors in this candidate class share exact training head scores;
    # floating numerical equivalence only. Different out-of-train semantics not identified.
    key=W.tobytes();signatures.add(key)
    if np.all((W==0)|(W==1)):
      A=lookup(W==0);B=lookup(W==1);a=(A[0]+B[0],A[1]+B[1],A[2]+B[2])
    else:
      # Full soft DP costly; no shortcuts from rounded pi.
      a=soft_two(Y,P,W)
    z=dict(raw_gain=a[1]-base,net=a[0]-base-code*8*math.log(2),cue_bytes=len(cue),module_bytes=code+len(a[2]),soft_contexts=int(np.count_nonzero((W>0)&(W<1))))
    if bestP is None or z['net']>bestP['net']:bestP=z
 res.update(presence_D4=bestB,parity_D4=bestP)
 print(json.dumps(dict(eligible=n,output_types=len(set(Y)),cue_types=len(cues),base_active_nats=base,models=res,first_hit_solves=calls,flat_solves=flat,posterior_signatures=len(signatures),prep_s=prep,wall_s=time.perf_counter()-t0),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
