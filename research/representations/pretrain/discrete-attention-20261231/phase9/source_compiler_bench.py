"""Exact per-prefix expected-call envelope for the frozen cache arbiter; no test-dependent tuning."""
from fractions import Fraction as F
from collections import Counter,defaultdict
import json,math
from native_flow_bench import data
from native_flow_codec import next_counts,exact_back
from native_flow import baserows
def hull_point(B,P,C,g,t):
 # b minimum paid base calls, d>=0 extra base call mass; C strictly positive on its listed support.
 # Min cP/cC * d + max_i (g_i−d P_i/C_i, 0); max lines gives a convex 1D piecewise affine graph.
 rates=[(F(g[i],256),P[i]/C[i]) for i in C];rates.append((F(0),F(0)))
 cand={F(0)}
 for j,(a,m) in enumerate(rates):
    for aa,mm in rates[:j]:
        if m!=mm:
            x=(a-aa)/(m-mm)
            if x>0:cand.add(x)
 def point(x):return max(a-m*x for a,m in rates)
 d=min(cand,key=lambda x:(t*x+point(x),x))
 return B+d,point(d)
def report(head):
 tr,te=data();rows=baserows(tr);D=set(head['mask']);r=head['rate'];g=defaultdict(lambda:r,{int(k):v for k,v in head['entries'].items()});cache={};instances={};A=defaultdict(list);threshold=[];active=0;holes=0;equal=0
 for raw in te:
    history=defaultdict(Counter);prev=None;s=b'';h=(256,256)
    for x in raw:
        c=next_counts(history.get(prev,{}),s) if prev is not None else {}
        if not c:
            a,b,a1,b1=F(1),F(0),F(1),F(0)
        else:
            active+=1;holes+=int(len(c)<256);assert len(c)<256
            k=h,tuple(sorted(c.items()))
            if k not in instances:
                if h not in cache:cache[h]=exact_back(rows,h)
                v,d=cache[h];n=sum(c.values());P={i:F(v[i],d) for i in c};C={i:F(z,n) for i,z in c.items()};a=1-sum(z*g[i]/256 for i,z in C.items());b=F(max(g[i] for i in c),256)
                thr=min(P[i]/C[i] for i in c if g[i]==b*256) if b else F(0)
                a1,b1=hull_point(a,P,C,g,F(1))
                instances[k]=(a,b,thr,a1,b1)
            a,b,thr,a1,b1=instances[k];threshold.append(float(thr));equal+=int(a1==a)
        for k,z in [('P',a),('C',b),('equalP',a1),('equalC',b1)]:A[k].append(float(z))
        if x in D:
            if s:
                if prev is not None:history[prev][s,x]+=1
                prev=s
            s=b''
        else:s+=bytes([x])
        h=(h[-1],x)
 n=len(A['P']);threshold.sort()
 return dict(N=n,active=active,all_active_have_missing_P_positive_byte=holes,lexicographic_P_optimum_mean=math.fsum(A['P'])/n,lexicographic_C_at_P_optimum_mean=math.fsum(A['C'])/n,C_mean_before_prethin=active/n,lexicographic_also_equal_cost_optimal_among_active=equal,equal_cost_optimal_mean_P=math.fsum(A['equalP'])/n,equal_cost_optimal_mean_C=math.fsum(A['equalC'])/n,active_P_to_C_cost_threshold=dict(median=threshold[(active-1)//2],p90=threshold[math.ceil(.9*active)-1],max=max(threshold)))
