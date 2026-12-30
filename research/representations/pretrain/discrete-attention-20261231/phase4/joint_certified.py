
"""Exact positive multiplicative objective for exogenous raw gate/operation graph.
No continuous logs used for decisions. Integer physical code bits only.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import product
from math import prod

def pw2(b):return F(1<<b) if b>=0 else F(1,1<<(-b))

def ratio_interval(j,a,k,b,y,p,D):
    """New pair j,a over old pair k,b; shared frozen p in exact [lo,hi].
    OFF (None) or zero gate gives probability p. Endpoint extrema are exact
    for one row since this is positive linear-fractional in p.
    """
    l,u=(p,p) if isinstance(p,F) else p
    if not 0<l<=u<=1:raise ValueError("positive background interval")
    def q(j,a,x):return x if j==0 or a is None else (F(D-j,D)*x+F(j,D)*int(a==y))
    vals=[q(j,a,x)/q(k,b,x) for x in (l,u)]
    return min(vals),max(vals)

class Edge:
    def __init__(self,rows,D):
        self.N=sum(rows.values());self.D=D;self.base=[F(1)]*D;self.bonus=[{} for _ in range(D)]
        self.unique=len(rows)
        self.ylabels={y for y,p in rows}
        groups=defaultdict(Counter)
        for (y,p),n in rows.items():groups[y][p]+=n
        self.products=0;self.factor_cache={}
        for j in range(1,D):
            self.base[j]=F(D-j,D)**self.N
            total=self.bonus[j]
            for y,ps in groups.items():
                # Actual exact p or certified p interval; matching boosts
                # decrease in p, false common factors do not need rounding.
                lo=hi=F(1)
                for p,n in ps.items():
                    L,U=(p,p) if isinstance(p,F) else p
                    if not 0<L<=U<=1:raise ValueError("positive p")
                    lo*= (1+F(j,D-j)/U)**n
                    hi*= (1+F(j,D-j)/L)**n
                    self.products+=2
                total[y]=(lo,hi)
    def value(self,j,a):
        if j==0 or a is None:return F(1),F(1)
        if a not in self.bonus[j]:return self.base[j],self.base[j]
        k=(j,a)
        if k not in self.factor_cache:
            L,U=self.bonus[j][a];b=self.base[j];self.factor_cache[k]=(b*L,b*U)
        return self.factor_cache[k]
    def max_label_upper(self,j,labels):
        # OFF remains in labels and nonmatching active values <=1.
        if None not in labels:raise ValueError("requires OFF")
        if not j:return F(1)
        return max([F(1)]+[self.value(j,a)[1] for a in labels if a in self.ylabels])
    def max_gate_upper(self,a,gates):
        if 0 not in gates:raise ValueError("requires OFF")
        if a not in self.ylabels:return F(1)
        return max(self.value(j,a)[1] for j in gates)

class Graph:
    def __init__(self,rows,D):
        if type(D)is not int or D<2:raise ValueError("den")
        self.D=D
        obs=defaultdict(Counter);labels=defaultdict(set)
        for z,v,y,p in rows:
            if v is None:continue
            obs[z,v][y,p]+=1;labels[v].add(y)
        self.Z=sorted(set(z for z,v in obs));self.V=sorted(labels)
        self.E={k:Edge(r,D) for k,r in obs.items()}
        self.ZV={z:[] for z in self.Z};self.VZ={v:[] for v in self.V}
        for z,v in self.E:self.ZV[z].append(v);self.VZ[v].append(z)
        self.GL={z:list(range(D)) for z in self.Z}
        # Label not observed anywhere at v can never hit. OFF weakly dominates
        # it with nonnegative code bits; no unobserved target-specific filter.
        self.FL={v:[None]+sorted(labels[v]) for v in self.V}
        self.rows=sum(e.N for e in self.E.values())
        self.unique_rows=sum(e.unique for e in self.E.values())
    def clone_domains(self):return {z:list(v) for z,v in self.GL.items()},{v:list(a) for v,a in self.FL.items()}
    def prune(self,gate_saved,value_saved):
        """OFF dominance using MIN guaranteed actual saved code bits.
        Every removed label's optimistic upper gain <=2^saved. OFF tie preferred.
        No global budget constraint that makes OFF infeasible.
        """
        G,V=self.clone_domains();trace=[];passes=0;tests=0
        while True:
            passes+=1;change=False
            for v in self.V:
                keep=[None]
                for a in V[v][1:]:
                    u=prod((self.E[z,v].max_gate_upper(a,G[z]) for z in self.VZ[v]),start=F(1));tests+=1
                    if u<=pw2(value_saved):change=True;trace.append(('V',v,a,u))
                    else:keep.append(a)
                V[v]=keep
            for z in self.Z:
                keep=[0]
                for j in G[z][1:]:
                    u=prod((self.E[z,v].max_label_upper(j,V[v]) for v in self.ZV[z]),start=F(1));tests+=1
                    if u<=pw2(gate_saved):change=True;trace.append(('G',z,j,u))
                    else:keep.append(j)
                G[z]=keep
            if not change:break
        return G,V,dict(passes=passes,tests=tests,pruned=len(trace),
          min_optimistic_slack=min((pw2(gate_saved if t[0]=='G' else value_saved)/t[3] for t in trace),default=F(1)))
    def exact_factor(self,z,v,j,a):
        x,y=self.E[z,v].value(j,a)
        if x!=y:raise ValueError("exact optimizer requires exact p")
        return x
    def raw(self,g,f):
        lo=hi=F(1)
        for (z,v),e in self.E.items():
            a,b=e.value(g.get(z,0),f.get(v))
            lo*=a;hi*=b
        return lo,hi
    def dual_upper(self,G,V,gate_bits,value_bits,mG=None,mV=None):
        """Multiplicative dual for ANY same positive exact rational messages.
        mG[(z,v)][j] and mV[(z,v)][a]; missing message is exactly one.
        Sound upper even when interval factors and infeasible numerical LP dual.
        Header cost separate; no exp/log accuracy required.
        """
        mG=mG or {};mV=mV or {}
        def m(tab,e,a):
            v=tab.get(e,{}).get(a,F(1))
            if v<=0:raise ValueError("positive reparameterization scale")
            return v
        U=F(1)
        for z in self.Z:
            U*=max(pw2(-gate_bits*bool(j))*prod((m(mG,(z,v),j) for v in self.ZV[z]),start=F(1)) for j in G[z])
        for v in self.V:
            U*=max(pw2(-value_bits*(a is not None))*prod((m(mV,(z,v),a) for z in self.VZ[v]),start=F(1)) for a in V[v])
        for (z,v),e in self.E.items():
            U*=max(e.value(j,a)[1]/(m(mG,(z,v),j)*m(mV,(z,v),a)) for j in G[z] for a in V[v])
        return U

def score_cost(raw,bits,unit):return raw*pw2(-((bits+unit-1)//unit*unit))

def solve_gate_side(graph,G,V,gate_bits,value_bits,header_bits,unit=1,off_bits=0,assignment_cap=None):
    """Exact best code-rounded score after fixed domains. Enumeration of gate
    assignments with exact independent decoder factors; modulus DP retains
    max linear score for each code residue and active flag. User-supplied
    assignment_cap is a resource refusal, not a truncated exact result.
    """
    if any(type(x)is not int or x<0 for x in (gate_bits,value_bits,header_bits,off_bits)) or type(unit)is not int or unit<1:
        raise ValueError("integer cost")
    if any(0 not in G[z] for z in graph.Z) or any(None not in V[v] for v in graph.V):raise ValueError('OFF domains mandatory')
    zvars=[z for z in graph.Z if len(G[z])>1];vvars=[v for v in graph.V if len(V[v])>1]
    total=prod(len(G[z]) for z in zvars)
    stats=dict(gate_assignments=total,visited=0,decoder_factor_products=0,residue_combinations=0,
               z_active_variables=len(zvars),v_active_variables=len(vvars))
    if assignment_cap is not None and total>assignment_cap:
        return None,stats
    best=(pw2(-off_bits),F(1),off_bits,{},{});best_active=None
    # All-off code handled separately; canonical active needs >=1 gate,decoder.
    for choices in product(*(G[z] for z in zvars)):
        g={z:j for z,j in zip(zvars,choices) if j}
        stats['visited']+=1
        if not g:continue
        gb=gate_bits*len(g)
        # max linear score, raw factor, bits, labels for each (residue,any active)
        dp={(0,False):(F(1),F(1),0,{})}
        for v in vvars:
            candidates=[]
            for a in V[v]:
                raw=prod((graph.exact_factor(z,v,g.get(z,0),a) for z in graph.VZ[v]),start=F(1));stats['decoder_factor_products']+=1
                b=value_bits*(a is not None)
                candidates.append((raw*pw2(-b),raw,b,a))
            nxt={}
            for (r,active),(old,oldraw,oldbits,of) in dp.items():
                for val,raw,b,a in candidates:
                    stats['residue_combinations']+=1
                    k=((r+b)%unit,active or a is not None)
                    score=old*val;fs=of if a is None else {**of,v:a}
                    out=(score,oldraw*raw,oldbits+b,fs)
                    # Stable order prioritizes earlier OFF/low grid in a tie.
                    if k not in nxt or score>nxt[k][0] or (score==nxt[k][0] and tuple(fs.get(w,-1) for w in vvars)<tuple(nxt[k][3].get(w,-1) for w in vvars)):nxt[k]=out
            dp=nxt
        for (_,active),(val,raw,b,f) in dp.items():
            if not active:continue
            bits=header_bits+gb+b
            score=score_cost(raw,bits,unit)
            a=(score,raw,bits,g,f)
            if best_active is None or score>best_active[0] or (score==best_active[0] and (tuple(g.get(z,0) for z in graph.Z),tuple(f.get(v,-1) for v in graph.V))<(tuple(best_active[3].get(z,0) for z in graph.Z),tuple(best_active[4].get(v,-1) for v in graph.V))):best_active=a
            if score>best[0]:best=a
    return (best,best_active),stats

# Independent actual CLUTRR train row reconstruction, no use of float trained values.
def actual_rows(docs,order=2):
    if order<1:raise ValueError("BOS order")
    count=defaultdict(Counter)
    for doc in docs:
        old=[256]*order
        for x in doc:
            count[()][x]+=1
            for k in range(1,order+1):count[tuple(old[-k:])][x]+=1
            old=(old+[x])[-order:]
    prepared={key:(sum(v.values()),len(v),v) for key,v in count.items()}
    def source(d):
        # Actual frozen native syntax: delimiter e; latest span h0, preceding
        # h1; write (h1,h1)->h0, read (h0,h0); independent KMP recurrence.
        def seg():
            l=0
            for t,x in enumerate(d):
                if x==101:yield l,t+1,d[l:t];l=t+1
            if l<len(d):yield l,len(d),None
        def failure(v):
            pi=[0]*len(v)
            for t in range(1,len(v)):
                j=pi[t-1]
                while j and v[t]!=v[j]:j=pi[j-1]
                if v[t]==v[j]:j+=1
                pi[t]=j
            return pi
        bank={};history=[];out=[None]*len(d);memo={}
        for l,h,closed in seg():
            v=bank.get((history[0],history[0])) if history else None
            if v:
                if v not in memo:memo[v]=failure(v)
                pi=memo[v];j=0
                # Proper suffix match may include previous raw segments.
                for t in range(max(0,l-len(v)+1),h):
                    if t>=l:out[t]=v[j]
                    x=d[t]
                    while j and x!=v[j]:j=pi[j-1]
                    if x==v[j]:j+=1
                    if j==len(v):j=pi[-1]
            if closed:
                history=([closed]+history)[:3]
                if len(history)>1:bank[history[1],history[1]]=history[0]
        return out
    rows=[]
    N,_,r=prepared[()]
    for doc in docs:
        old=[256]*order;proposals=source(doc)
        for x,v in zip(doc,proposals):
            if v is not None:
                p=F(2*r[x]+1,2*N+256)
                for k in range(1,order+1):
                    n,d,c=prepared[tuple(old[-k:])];p=(c[x]+d*p)/(n+d)
                rows.append((old[-1],v,x,p))
            old=(old+[x])[-order:]
    return rows

def summarize_result(res):
    import math
    if res is None:return None
    def one(x):
        if x is None:return None
        s,r,b,g,f=x
        lg=lambda q:math.log(q.numerator)-math.log(q.denominator)
        return dict(score_log_display=lg(s),raw_log_display=lg(r),raw_bits_display=lg(r)/math.log(2),
                    exact_score_gt_1=s>1,linear_bits=b,gate=g,decoder=f,
                    raw_num_bits=r.numerator.bit_length(),raw_den_bits=r.denominator.bit_length())
    return dict(best_global_including_off=one(res[0]),best_active_in_reduced_domains=one(res[1]))

def actual_regression(docs,assignment_cap):
    import time,math
    start=time.perf_counter();rows=actual_rows(docs);prep=time.perf_counter()-start
    t=time.perf_counter();graph=Graph(rows,4);factor_time=time.perf_counter()-t
    report=dict(raw_docs=len(docs),raw_bytes=sum(map(len,docs)),active_source_rows=len(rows),
       Z=len(graph.Z),V=len(graph.V),edges=len(graph.E),unique_rows=graph.unique_rows,
       dense_factor_entries=sum(4*len(graph.FL[v]) for z,v in graph.E),
       sparse_bonus_entries=sum(sum(len(b) for b in e.bonus) for e in graph.E.values()),
       prep_s=prep,factor_s=factor_time)
    gain=graph.raw({101:1,114:1},{93:9,32:32,108:108});assert gain[0]==gain[1]
    g=gain[0]
    report['reported_candidate']=dict(raw_nats=math.log(g.numerator)-math.log(g.denominator),num_bits=g.numerator.bit_length(),den_bits=g.denominator.bit_length(),
       greater_than_pow2={b:g>pw2(b) for b in (89,104,109,110,111,112)})
    for name,unit,saveG,saveV in [('ideal',1,11,16),('padded',8,8,16)]:
        t=time.perf_counter();G,V,prune=graph.prune(saveG,saveV);pt=time.perf_counter()-t
        prune['min_optimistic_slack_log_display']=math.log(prune.pop('min_optimistic_slack'))
        t=time.perf_counter();res,stats=solve_gate_side(graph,G,V,11,16,40,unit,off_bits=0,assignment_cap=assignment_cap)
        report[name]=dict(prune=prune,prune_s=pt,domains=[sum(map(len,G.values())),sum(map(len,V.values()))],
           gate_sizes={str(z):len(v) for z,v in G.items() if len(v)>1},
           value_sizes={str(v):len(a) for v,a in V.items() if len(a)>1},
           solve_s=time.perf_counter()-t,stats=stats,solution=summarize_result(res))
    return report

def exact_controls():
    """Tiny independent all-assignment oracle for code/rounding semantics, not quality."""
    import random
    rng=random.Random(278);N=0;M=0
    for trial in range(36):
        D=2+trial%3
        rows=[]
        for z in range(1+trial%3):
            for v in range(1+(trial//3)%3):
                for k in range(1+rng.randrange(3)):
                    rows.append((z,v,rng.randrange(3),F(rng.randrange(1,8),8)))
        graph=Graph(rows,D);G,V=graph.clone_domains()
        gb=1+trial%5;vb=1+(trial//2)%5;hb=trial%4;unit=1+trial%4
        direct=F(1)
        for gs in product(*(G[z] for z in graph.Z)):
            g={z:j for z,j in zip(graph.Z,gs) if j}
            for fs in product(*(V[v] for v in graph.V)):
                f={v:a for v,a in zip(graph.V,fs) if a is not None}
                if not g or not f:continue
                raw=prod((ratio_interval(g.get(z,0),f.get(v),0,None,y,p,D)[0] for z,v,y,p in rows),start=F(1))
                assert graph.raw(g,f)==(raw,raw)
                direct=max(direct,score_cost(raw,hb+gb*len(g)+vb*len(f),unit));N+=1
        prG,prV,_=graph.prune((gb//unit)*unit,(vb//unit)*unit)
        res,_=solve_gate_side(graph,prG,prV,gb,vb,hb,unit)
        assert res[0][0]==direct
        # Arbitrary positive rational dual messages, and p intervals containing
        # these actual values. Header/rounding omitted from dual upper by design.
        ir=[(z,v,y,(p/2,min(F(1),2*p))) for z,v,y,p in rows];ig=Graph(ir,D)
        igG,igV=ig.clone_domains()
        MG={(z,v):{j:F(1+rng.randrange(5),1+rng.randrange(5)) for j in igG[z]} for z,v in ig.E}
        MV={(z,v):{a:F(1+rng.randrange(5),1+rng.randrange(5)) for a in igV[v]} for z,v in ig.E}
        ub=ig.dual_upper(igG,igV,gb,vb,MG,MV)
        for gs in product(*(G[z] for z in graph.Z)):
            g={z:j for z,j in zip(graph.Z,gs) if j}
            for fs in product(*(V[v] for v in graph.V)):
                f={v:a for v,a in zip(graph.V,fs) if a is not None}
                true=graph.raw(g,f)[0];lo,hi=ig.raw(g,f)
                assert lo<=true<=hi
                assert ub>=true*pw2(-gb*len(g)-vb*len(f));M+=1
    return dict(exact_assignment_controls=N,interval_dual_controls=M,graphs=36)

if __name__=="__main__":
    import sys,json,base64
    if len(sys.argv)!=2:raise SystemExit("usage: python joint_certified.py authorized_train_docs_base64.json")
    docs=[base64.b64decode(x) for x in json.load(open(sys.argv[1]))['docs_base64']]
    print(json.dumps(dict(controls=exact_controls(),actual=actual_regression(docs,None)),indent=2))
