"""Generic raw occurrence/identity graph, exact refinement and physical split CP.
No token semantics or target labels in graph. TRAIN-only source direct control.
One-atom split only, not a bound on combinations or learned programs.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import log2
from time import perf_counter
from pathlib import Path
import re,json,sys,resource
from raw_lexical_odds import read_frames,put,get
from big_factor_log_intervals import bounded

TOKEN=re.compile(rb'\w+|[^\w\s]')

def graph(row,literal):
    adj=[];labels=[];identity={}
    def node(k):
        n=len(adj);adj.append([]);labels.append(k);return n
    def edge(a,b,k):adj[a].append((k,b));adj[b].append((k^1,a))
    for channel,key in enumerate(('source','query')):
        prev=None
        for m in TOKEN.finditer(row[key]):
            w=m.group();o=node((channel,b''));i=identity.get(w)
            if i is None:i=node((2,w if literal else b''));identity[w]=i
            edge(o,i,2)
            if prev is not None:edge(prev,o,0)
            prev=o
    return labels,adj

class Refinement:
    def __init__(self,rows,literal):
        self.literal=literal;self.nodes=[];self.intern={};self.support={};self.graphs=[]
        for f,row in enumerate(rows):
            ls,adj=graph(row,literal);c=[self.add((0,k,w)) for k,w in ls];self.graphs.append((c,adj));self.mark(c,f)
    def add(self,k):
        p=self.intern.get(k)
        if p is None:p=len(self.nodes);self.nodes.append(k);self.intern[k]=p
        return p
    def mark(self,C,f):
        b=1<<f
        for c in set(C):self.support[c]=self.support.get(c,0)|b
    def step(self):
        oldclasses=set();newclasses=set()
        for f,(C,A) in enumerate(self.graphs):
            oldclasses.update(C);D=[self.add((1,c,tuple(sorted((k,C[j])for k,j in a)))) for c,a in zip(C,A)]
            newclasses.update(D);self.mark(D,f);self.graphs[f]=(D,A)
        return len(oldclasses),len(newclasses)
    def wire(self,r):
        need={r};stack=[r]
        while stack:
            i=stack.pop();k=self.nodes[i]
            if k[0]:
                for j in (k[1],*(v for _,v in k[2])):
                    if j not in need:need.add(j);stack.append(j)
        order=sorted(need);idx={j:i for i,j in enumerate(order)};z=bytearray(b'WLG1'+bytes([self.literal])+put(len(order)))
        for i in order:
            k=self.nodes[i];z.append(k[0]);
            if not k[0]:z.append(k[1]);z+=put(len(k[2]))+k[2]
            else:
                z+=put(idx[k[1]])+put(len(k[2]))
                for e,v in sorted((e,idx[v])for e,v in k[2]):z.append(e);z+=put(v)
        assert order[-1]==r
        return bytes(z)

def present(wire,row):
    assert wire[:4]==b'WLG1';literal=wire[4];n,p=get(wire,5);defs=[];depth=[]
    for i in range(n):
        k=wire[p];p+=1
        if k==0:
            a=wire[p];p+=1;l,p=get(wire,p);b=wire[p:p+l];p+=l;defs.append((0,a,b));depth.append(0)
        else:
            a,p=get(wire,p);l,p=get(wire,p);A=[]
            for _ in range(l):e=wire[p];p+=1;v,p=get(wire,p);A.append((e,v))
            assert all(v<i and depth[v]==depth[a]for _,v in A);defs.append((1,a,tuple(A)));depth.append(depth[a]+1)
    assert p==len(wire);lookup={d:i for i,d in enumerate(defs)};L,A=graph(row,literal);C=[lookup.get((0,k,w),-1)for k,w in L]
    for d in range(1,depth[-1]+1):
        C=[lookup.get((1,c,tuple(sorted((e,C[j])for e,j in adj))),-1) if c>=0 and all(C[j]>=0 for _,j in adj) else -1 for c,adj in zip(C,A)]
    return n-1 in C

def prior(counts):return [F(n)+F(1,1<<(9*len(a)+1))for a,n in counts]
def probs(S,c):return [(F(n)+F(1,1<<(9*len(a)+1)))/(sum(c)+1)for a,n in zip(S,c)]
def addratio(R,p,q,n):
    R[p.numerator]+=n;R[p.denominator]-=n;R[q.numerator]-=n;R[q.denominator]+=n

def score(S,N,H,fee,upper=False):
    P=probs(S,N);R=Counter({2:-fee})
    for C in (H,tuple(a-b for a,b in zip(N,H))):
        if not sum(C):continue
        Q=[F(n,sum(C))for n in C]if upper else probs(S,C)
        for n,p,q in zip(C,Q,P):
            if n:addratio(R,p,q,n)
    return bounded(R.items(),F(1,128))[:2]

def pack(S,N):return b'WLA1'+put(len(S))+b''.join(put(len(a))+a+put(n)for a,n in zip(S,N))
def splitwire(base,w,H,N):return base+put(len(w))+w+b''.join(put(a)for a in H)+b''.join(put(n-a)for a,n in zip(H,N))

def run(I,Y,seconds):
    t=perf_counter();end=t+seconds;S=sorted(set(Y));N=tuple(Y.count(a)for a in S);mask=[sum(1<<i for i,y in enumerate(Y)if y==a)for a in S];base=pack(S,N);best=None;reports=[];seen={};upper={};evaluated=0;refused=0
    for literal in (False,True):
        ref=Refinement(I,literal);rounds=[];start=0
        while True:
            if perf_counter()>=end:break
            roots=list(range(start,len(ref.nodes)));start=len(ref.nodes);cands=[];hists=set()
            for r in roots:
                B=ref.support[r];H=tuple((B&m).bit_count()for m in mask)
                if H==N or not any(H):continue
                # unconditional entropy ceiling exact coarse: each observed
                # answer can at best probability one, both groups included.
                # numerical entropy only priority, never certified pruning.
                hists.add(H)
                if H not in upper:
                    upper[H]=sum(n*log2(n/sum(C)/float(p))for C in (H,tuple(a-b for a,b in zip(N,H)))if sum(C)for n,p in zip(C,probs(S,N))if n)
                cands.append((upper[H],r,B,H))
            cands.sort(reverse=True);done=0;positive=0;largest=max((c[0]for c in cands),default=0)
            for est,r,B,H in cands:
                if perf_counter()>=end:refused+=len(cands)-done;break
                done+=1
                # A split needs at least 4 magic bytes, flag, count and one
                # root tag; plus lengths, counts. Exact upper certificate.
                if est<56:
                    q=score(S,N,H,56,True)
                    if q[1]<0:continue
                w=ref.wire(r);z=splitwire(base,w,H,N);fee=8*(len(z)-len(base));old=seen.get(B)
                if old is not None and old<=fee:continue
                seen[B]=fee
                ub=score(S,N,H,fee,True)
                if ub[1]<=0:continue
                lo,hi=score(S,N,H,fee);evaluated+=1
                if lo>0:
                    positive+=1
                    if best is None or lo>best[0]:best=(lo,hi,w,H,z,B)
            rounds.append(dict(roots=len(roots),unique_hist=len(hists),largest_free_split_numeric=largest,evaluated=done,positive=positive))
            if perf_counter()>=end:break
            a,b=ref.step()
            if a==b:
                # Each old class has exactly one new descendant with same
                # support, strictly larger wire; no future support gains.
                break
        reports.append(dict(literal=literal,rounds=rounds,seconds=perf_counter()-t))
    R=dict(scope='TRAIN source-only raw graph split control; no heldout; one split only',frames=len(Y),labels=len(S),rounds=reports,exact_paid_evaluated=evaluated,deferred=refused,elapsed=perf_counter()-t,complete=perf_counter()<end)
    if best is not None:
        lo,hi,w,H,z,B=best;actual=sum(int(present(w,row))<<i for i,row in enumerate(I));assert actual==B
        total=sum(max(C)for C in (H,tuple(a-b for a,b in zip(N,H))));R.update(paid=[float(lo),float(hi)],baseline_correct=max(N),split_correct=total,bytes=len(z),base_bytes=len(base),raw=[float(lo)+8*(len(z)-len(base)),float(hi)+8*(len(z)-len(base))]);return R,z
    R.update(paid=[0,0],baseline_correct=max(N),split_correct=max(N),bytes=len(base),base_bytes=len(base));return R,base

if __name__=='__main__':
    I,Y=read_frames(*sys.argv[1:3]);R,z=run(I,Y,float(sys.argv[3]));R['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase157_raw_graph_split.json').write_text(json.dumps(R,indent=2));Path('phase157_raw_graph_split.private.bin').write_bytes(z);print(json.dumps(R))
