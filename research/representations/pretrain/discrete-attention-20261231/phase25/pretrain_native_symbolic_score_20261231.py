"""Exact activation screen for generated multi-variable symbolic programs.
All raw adjacent source instances, WB4 frozen base, actual code fields.
This is not full grammar training or conditional evaluation."""
import json,math,time
from collections import defaultdict,Counter
import pretrain_native_symbolic_screen_20261231 as S
from gsm_raw_arithmetic import basefit,uv,field
from mixed_native_lm import probs

def rulewire(rule,g):
    sk,const,program=rule;w=bytes([g])+uv(len(sk))
    for t,v in sk:w+=bytes([t])+(uv(v) if t else field(v))
    w+=uv(len(const))
    for i,v in const:w+=uv(i)+field(v)
    w+=uv(len(program))
    for t,v in program:w+=bytes([t])+(uv(v) if t else field(v))
    return w

def emit(program,V):return b''.join(V[v] if t else v for t,v in program)+b'\n'
def lp(B,d,a,b):
    h=0;k=min(4,a)
    for y in d[a-k:a]:h=(h<<8)|y
    z=0.;mask=(1<<32)-1
    for y in d[a:b]:
        z+=math.log(probs(B,h,k,y));h=((h<<8)|y)&mask;k=min(4,k+1)
    return z
def gain(hit,miss):
    out=(0.,0)
    for j in (1,2,3):
        g=j/4;b=math.log1p(-g);a=math.log(g);v=miss*b
        for q in hit:
            s=a-q;v+=max(b,s)+math.log1p(math.exp(-abs(b-s)))
        if v>out[0]:out=v,j
    return out
def run():
    t=time.perf_counter();D,d,held=S.readfit();G,N,U=S.groups(D);C,stats,sup,best=S.candidates(G)
    C=[r for r in C if len({v for t,v in r[2] if t})>=2]
    by=defaultdict(list)
    for i,r in enumerate(sorted(C,key=repr)):by[r[0]].append((i,r))
    C=sorted(C,key=repr);A=[[] for _ in C];miss=[0]*len(C);rows=[0]*len(C);src=[set() for _ in C];call=[set() for _ in C];source_events=defaultdict(list)
    B=basefit(D,4);base_s=time.perf_counter()-t;active=0
    for di,doc in enumerate(D):
        R=doc.split(b'\n');a=0
        for i,x in enumerate(R[:-1]):
            n=a+len(x)+1
            if i+1>=len(R):break
            y=R[i+1];complete=i+1<len(R)-1
            if not complete and not y:break
            sk,V,K=S.source(x)
            if sk in by:
                hit=[(j,r) for j,r in by[sk] if all(V[k]==v for k,v in r[1])]
                if hit:
                    target=y+(b'\n' if complete else b'');q=lp(B,doc,n,n+len(target));active+=1
                    source_events[x].append((target,complete,q))
                    for j,r in hit:
                        rows[j]+=1;src[j].add(x);out=emit(r[2],V)
                        good=(out==target if complete else out.startswith(target))
                        if good:
                            A[j].append(q)
                            if b'(' in x and b')' in x:call[j].add(x)
                        else:miss[j]+=1
            a=n
    R=[];net_pos=0;ub_pos=0
    for i,r in enumerate(C):
        g,j=gain(A[i],miss[i]);w=rulewire(r,j);bytes_=len(b'SYM1'+uv(1))+len(w)
        price=bytes_*8*math.log(2);net=g-price;ub=-sum(A[i])-price
        net_pos+=net>0;ub_pos+=ub>0
        R.append(dict(candidate=i,refs=len({v for t,v in r[2] if t}),activations=rows[i],hits=len(A[i]),misses=miss[i],
                      distinct_sources=len(src[i]),hit_call_like_sources=len(call[i]),wire=bytes_,gate=j,raw_gain=g,net=net,optimistic_net_upper=ub))
    # Strong per-source literal rule control on the union of their actual
    # matching rows; all rows for each source included by fixed pattern.
    literal_gain=0.;literal_bytes=0;literal_select=0
    for x,L in source_events.items():
        best=(0.,0.,0)
        for y in {o[:-1] for o,c,q in L if c}:
            H=[q for o,c,q in L if (o==y+b'\n' if c else (y+b'\n').startswith(o))]
            g,j=gain(H,len(L)-len(H));cost=len(b'RT1\n'+uv(1))+1+1+len(field(x))+len(field(y))
            z=g-cost*8*math.log(2)
            if z>best[0]:best=(z,g,cost)
        if best[0]>0:literal_select+=1;literal_gain+=best[1];literal_bytes+=best[2]
    return dict(fit_digest=d,candidates=len(C),base_fit_order=4,base_s=base_s,all_activated_raw_rows_union=active,
        positive_individual_net=net_pos,positive_optimistic_upper=ub_pos,all_rules=sorted(R,key=lambda x:-x['net']),
        local_literal_control=dict(selected=literal_select,raw_gain=literal_gain,charged_standalone_wire_bytes=literal_bytes,
            net=literal_gain-literal_bytes*8*math.log(2)),wall_s=time.perf_counter()-t,
        scope='Generated >=2 varying ref lexical programs only; no full fit, all activation hits/misses/censored, actual standalone wire. No conditional data score. Literal control restricted to exact activated source union, not full root one-capture baseline.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
